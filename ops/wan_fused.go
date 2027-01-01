package ops

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Fused kernels for the Wan video DiT's blocks on CUDA (kernels/cuda/src/
// wan.cu): each folds a chain of F32 elementwise passes into one and writes
// F32 or BF16 (out, the dtype of the next GEMM's input). WanFusedOK reports
// whether they run for x; models/wan.go keeps the unfused ops elsewhere.
// Optional tensors may be nil.

// WanFusedOK reports whether the fused Wan kernels run on x's device.
func WanFusedOK(x *tensor.Tensor) bool {
	if x == nil || !device.IsCUDA(x.Device()) {
		return false
	}
	_, err := registry.Lookup(registry.Key{Op: "wan_res_ln", Dev: x.Device().Kind(), DType: dtype.F32})
	return err == nil
}

func wanContig(op string, ts ...*tensor.Tensor) ([]*tensor.Tensor, error) {
	out := make([]*tensor.Tensor, len(ts))
	for i, t := range ts {
		if t == nil {
			continue
		}
		if t.DType() != dtype.F32 {
			return nil, fmt.Errorf("%s: input %d is %v, want F32", op, i, t.DType())
		}
		c, err := ensureContig(t)
		if err != nil {
			return nil, err
		}
		out[i] = c
	}
	return out, nil
}

func wanOut(op string, dt dtype.DType, shape []int, dev device.Device) (*tensor.Tensor, registry.Kernel, error) {
	if dt != dtype.F32 && dt != dtype.BF16 {
		return nil, nil, fmt.Errorf("%s: output %v, want F32 or BF16", op, dt)
	}
	k, err := registry.Lookup(registry.Key{Op: op, Dev: dev.Kind(), DType: dt})
	if err != nil {
		return nil, nil, err
	}
	out, err := tensor.Empty(dt, shape, dev)
	return out, k, err
}

// WanMod is a per-batch modulation row set: Mod (B, n, C) F32 (the block's
// scale_shift_table plus the timestep projection), chunk i of batch b
// being Mod[b, i, :]. Mod may also hold B·G row sets for G equal groups of
// each batch element's rows (Wan2.2 TI2V's per-frame timesteps: group g of
// batch b takes Mod[b·G + g]).
type WanMod struct {
	Mod *tensor.Tensor
}

// chunk returns the (B, C) view of chunk i (its rows n·C apart), nil for
// i < 0 or no table.
func (m WanMod) chunk(i int) (*tensor.Tensor, error) {
	if m.Mod == nil || i < 0 {
		return nil, nil
	}
	return m.Mod.Narrow(1, i, 1)
}

// WanLN is the LayerNorm after a residual: an affine (W, B; optional),
// then with Mod set the AdaLN modulation ·(1 + scale) + shift, scale and
// shift being chunks Scale and Shift of Mod. Eps 0 means 1e-6.
type WanLN struct {
	W, B         *tensor.Tensor
	Mod          WanMod
	Scale, Shift int
	Eps          float64
	Out          dtype.DType // F32 or BF16
}

// WanFusedMaxDim is the widest row WanResLN and WanQK take (WAN_SLOTS /
// WAN_PAIRS in kernels/cuda/src/wan.cu: 5120, Wan2.2 A14B's width).
const WanFusedMaxDim = 5120

// WanResLN is x' = x + (y + bias)·gate (y set; bias (C) and the per-batch
// gate chunk g of mod optional, -1: none) or x' = x, then the LayerNorm ln
// of x' at ln.Out. x, y (B, S, C) F32 (C a multiple of 4, at most
// WanFusedMaxDim).
// Returns x' (x itself without y) and the norm.
func WanResLN(x, y, bias *tensor.Tensor, mod WanMod, g int, ln WanLN) (xo, n *tensor.Tensor, err error) {
	if x.Rank() != 3 || x.Dim(2)%4 != 0 || x.Dim(2) > WanFusedMaxDim || (y != nil && !y.Shape().Equal(x.Shape())) ||
		(ln.W == nil) != (ln.B == nil) {
		return nil, nil, fmt.Errorf("WanResLN: x %v, y %v", x.Shape(), shapeOf(y))
	}
	B, S, C := x.Dim(0), x.Dim(1), x.Dim(2)
	gate, err := mod.chunk(g)
	if err != nil {
		return nil, nil, err
	}
	scale, err := ln.Mod.chunk(ln.Scale)
	if err != nil {
		return nil, nil, err
	}
	shift, err := ln.Mod.chunk(ln.Shift)
	if err != nil {
		return nil, nil, err
	}
	if (scale == nil) != (shift == nil) {
		return nil, nil, fmt.Errorf("WanResLN: scale and shift go together")
	}
	var strides [3]int // gate, scale, shift: batch row distance
	groups := 0        // modulation row sets per batch element
	for i, m := range []*tensor.Tensor{gate, scale, shift} {
		if m == nil {
			continue
		}
		g := m.Dim(0) / B
		if g < 1 || m.Dim(0)%B != 0 || S%g != 0 || (groups != 0 && g != groups) || m.Dim(2) != C ||
			m.DType() != dtype.F32 || !m.Device().SameAs(x.Device()) {
			return nil, nil, fmt.Errorf("WanResLN: modulation %v for x %v", m.Shape(), x.Shape())
		}
		groups = g
		s := m.Strides().Slice()
		if s[2] != 1 {
			return nil, nil, fmt.Errorf("WanResLN: modulation rows must be contiguous")
		}
		strides[i] = s[0]
	}
	if scale != nil && strides[1] != strides[2] {
		return nil, nil, fmt.Errorf("WanResLN: scale and shift from different tables")
	}
	in, err := wanContig("WanResLN", x, y, bias, nil, ln.W, ln.B)
	if err != nil {
		return nil, nil, err
	}
	n, k, err := wanOut("wan_res_ln", ln.Out, x.Shape().Dims(), x.Device())
	if err != nil {
		return nil, nil, err
	}
	xo = x
	if y != nil {
		if xo, err = tensor.Empty(dtype.F32, x.Shape().Dims(), x.Device()); err != nil {
			return nil, nil, err
		}
	} else {
		xo = in[0]
	}
	eps := ln.Eps
	if eps == 0 {
		eps = 1e-6
	}
	var xout *tensor.Tensor
	if y != nil {
		xout = xo
	}
	ctx := &registry.Context{Inputs: []*tensor.Tensor{in[0], in[1], in[2], gate, in[4], in[5], scale, shift, xout}, Output: n,
		Attrs: map[string]any{"rows": B * S, "cols": C, "rpb": S / max(groups, 1), "gate_stride": strides[0], "mod_stride": strides[1], "eps": eps}}
	if err := k(ctx); err != nil {
		return nil, nil, err
	}
	return xo, n, nil
}

func shapeOf(t *tensor.Tensor) any {
	if t == nil {
		return "none"
	}
	return t.Shape()
}

// WanQK is q or k from its projection y (B, S, C) F32: + bias (C,
// optional), RMSNorm over all C (the heads together) times gamma (C), then,
// when cos is set, the interleaved RoPE with tables cos / sin (S·dh values:
// (1, S, 1, dh)) per head of dh. Returns (B, S, C) at out (F32 or BF16).
func WanQK(y, bias, gamma, cos, sin *tensor.Tensor, dh int, eps float64, out dtype.DType) (*tensor.Tensor, error) {
	if y.Rank() != 3 || y.Dim(2)%2 != 0 || y.Dim(2) > WanFusedMaxDim || dh <= 0 || y.Dim(2)%dh != 0 || dh%2 != 0 || gamma == nil ||
		(cos == nil) != (sin == nil) || (cos != nil && (cos.NumElements() != y.Dim(1)*dh || sin.NumElements() != cos.NumElements())) {
		return nil, fmt.Errorf("WanQK: y %v, head dim %d, tables %v", y.Shape(), dh, shapeOf(cos))
	}
	in, err := wanContig("WanQK", y, bias, gamma, cos, sin)
	if err != nil {
		return nil, err
	}
	o, k, err := wanOut("wan_qk", out, y.Shape().Dims(), y.Device())
	if err != nil {
		return nil, err
	}
	return o, k(&registry.Context{Inputs: in, Output: o, Attrs: map[string]any{"rows": y.Dim(0) * y.Dim(1), "cols": y.Dim(2),
		"dh": dh, "S": y.Dim(1), "eps": eps}})
}

// WanBias is y + bias (bias (C) optional: a cast) at out, with gelu set
// tanh-GELU of it. y (..., C) F32, C a multiple of 4.
func WanBias(y, bias *tensor.Tensor, gelu bool, out dtype.DType) (*tensor.Tensor, error) {
	C := y.Dim(-1)
	if C%4 != 0 || (bias != nil && bias.NumElements() != C) {
		return nil, fmt.Errorf("WanBias: y %v", y.Shape())
	}
	in, err := wanContig("WanBias", y, bias)
	if err != nil {
		return nil, err
	}
	op := "wan_bias"
	if gelu {
		op = "wan_bias_gelu"
	}
	o, k, err := wanOut(op, out, y.Shape().Dims(), y.Device())
	if err != nil {
		return nil, err
	}
	return o, k(&registry.Context{Inputs: in, Output: o, Attrs: map[string]any{"n": y.NumElements(), "cols": C, "gelu": gelu}})
}

// WanChanRMSOK reports whether WanChanRMS runs on x's device (CUDA).
func WanChanRMSOK(x *tensor.Tensor) bool {
	if x == nil || !device.IsCUDA(x.Device()) {
		return false
	}
	_, err := registry.Lookup(registry.Key{Op: "wan_chan_rms", Dev: x.Device().Kind(), DType: dtype.F32})
	return err == nil
}

// WanChanRMS is the Wan VAE's channel RMSNorm on x (N, C, ...) F32:
// x · rsqrt(mean over C of x² + eps) · gamma (C), then SiLU with silu set,
// at out (F32 or BF16), with no permute to channels-last (CUDA).
func WanChanRMS(x, gamma *tensor.Tensor, eps float64, silu bool, out dtype.DType) (*tensor.Tensor, error) {
	if x.Rank() < 2 || gamma.NumElements() != x.Dim(1) {
		return nil, fmt.Errorf("WanChanRMS: x %v, gamma %v", x.Shape(), gamma.Shape())
	}
	in, err := wanContig("WanChanRMS", x, gamma)
	if err != nil {
		return nil, err
	}
	o, k, err := wanOut("wan_chan_rms", out, x.Shape().Dims(), x.Device())
	if err != nil {
		return nil, err
	}
	N, C := x.Dim(0), x.Dim(1)
	return o, k(&registry.Context{Inputs: in, Output: o, Attrs: map[string]any{"n": N, "c": C, "s": x.NumElements() / max(N*C, 1),
		"eps": eps, "silu": silu}})
}

// WanAttention is softmax(q·kᵀ/√D)·v per head, exact F32, on the
// projections' layout: q (B, Sq, H, D), k, v (B, Sk, H, D) F32 on CUDA;
// returns (B, Sq, H, D). Two cuBLAS GEMMs per head around an in-place
// exp, as AttentionGEMM, with no permute copies.
func WanAttention(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	if q.Rank() != 4 || k.Rank() != 4 || !k.Shape().Equal(v.Shape()) || k.Dim(0) != q.Dim(0) || k.Dim(2) != q.Dim(2) ||
		k.Dim(3) != q.Dim(3) {
		return nil, fmt.Errorf("WanAttention: q %v, k %v, v %v", q.Shape(), k.Shape(), v.Shape())
	}
	in, err := wanContig("WanAttention", q, k, v)
	if err != nil {
		return nil, err
	}
	kern, err := registry.Lookup(registry.Key{Op: "wan_attention", Dev: q.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return nil, err
	}
	out, err := tensor.Empty(dtype.F32, q.Shape().Dims(), q.Device())
	if err != nil {
		return nil, err
	}
	return out, kern(&registry.Context{Inputs: in, Output: out})
}

// WanFlashOK reports whether WanFlashAttention runs on dev: CUDA with room for
// the 61.5 KiB of shared memory a block of its 32-key-tile kernel takes (86
// KiB with 64-key tiles, where the GPU allows it).
func WanFlashOK(dev device.Device) bool {
	if !device.IsCUDA(dev) {
		return false
	}
	_, err := registry.Lookup(registry.Key{Op: "wan_flash_attention", Dev: dev.Kind(), DType: dtype.F32})
	return err == nil && flashSmemFits(dev, ((64+32)*132+64*48)*4)
}

// WanFlashAttention is WanAttention as one F32 FlashAttention kernel (no
// scores in memory; F32 FMAs, online softmax): head dim 128 on CUDA.
func WanFlashAttention(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	if q.Rank() != 4 || k.Rank() != 4 || !k.Shape().Equal(v.Shape()) || k.Dim(0) != q.Dim(0) || k.Dim(2) != q.Dim(2) ||
		k.Dim(3) != q.Dim(3) || q.Dim(3) != 128 {
		return nil, fmt.Errorf("WanFlashAttention: q %v, k %v, v %v", q.Shape(), k.Shape(), v.Shape())
	}
	in, err := wanContig("WanFlashAttention", q, k, v)
	if err != nil {
		return nil, err
	}
	kern, err := registry.Lookup(registry.Key{Op: "wan_flash_attention", Dev: q.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return nil, err
	}
	out, err := tensor.Empty(dtype.F32, q.Shape().Dims(), q.Device())
	if err != nil {
		return nil, err
	}
	return out, kern(&registry.Context{Inputs: in, Output: out})
}

// WanAttentionBF16 is WanAttention on BF16 tensor cores (the flash kernel,
// head dim 64 or 128): BF16 q (B, Sq, H, D), k, v (B, Sk, H, D); F32 out.
func WanAttentionBF16(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	if q.Rank() != 4 || k.Rank() != 4 || !k.Shape().Equal(v.Shape()) || k.Dim(0) != q.Dim(0) || k.Dim(2) != q.Dim(2) ||
		k.Dim(3) != q.Dim(3) || (q.Dim(3) != 64 && q.Dim(3) != 128) {
		return nil, fmt.Errorf("WanAttentionBF16: q %v, k %v, v %v", q.Shape(), k.Shape(), v.Shape())
	}
	for _, t := range []*tensor.Tensor{q, k, v} {
		if t.DType() != dtype.BF16 || !t.Device().SameAs(q.Device()) {
			return nil, fmt.Errorf("WanAttentionBF16: want BF16 on one device, got %v on %v", t.DType(), t.Device())
		}
	}
	return flashBF16SeqMajorSk(q, k, v)
}

// flashBF16SeqMajorSk is flashBF16SeqMajor without the equal-length check:
// the kernel streams Sk key rows for every query tile.
func flashBF16SeqMajorSk(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	var in [3]*tensor.Tensor
	var err error
	for i, t := range []*tensor.Tensor{q, k, v} {
		if in[i], err = ensureContig(t); err != nil {
			return nil, err
		}
	}
	kern, err := registry.Lookup(registry.Key{Op: "flash_attention_bf16", Dev: q.Device().Kind(), DType: dtype.BF16})
	if err != nil {
		return nil, err
	}
	out, err := tensor.Empty(dtype.F32, q.Shape().Dims(), q.Device())
	if err != nil {
		return nil, err
	}
	if err := kern(&registry.Context{Inputs: in[:], Output: out,
		Attrs: map[string]any{"scale": 1.0 / math.Sqrt(float64(q.Dim(3))), "causal": false, "seq_major": true}}); err != nil {
		return nil, err
	}
	return out, nil
}

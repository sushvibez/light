package ops

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Fused kernels for MiniMax-H3's DiT blocks on CUDA (kernels/cuda/src/
// h3.cu), and "Into" forms of the ops between them. A block moves about
// 16 GB of activations at 1344x768x124; writing into buffers the model
// reuses (safe: all work runs in order on one stream) keeps that out of the
// allocator, whose blocks come back only at a collection.

// H3FusedOK reports whether the fused MiniMax-H3 kernels run on x's device.
func H3FusedOK(x *tensor.Tensor) bool { return x != nil && H3FusedOn(x.Device()) }

// H3FusedOn reports whether the fused MiniMax-H3 kernels are registered for
// dev: CUDA (a test registers reference kernels for the CPU).
func H3FusedOn(dev device.Device) bool {
	_, err := registry.Lookup(registry.Key{Op: "h3_qk", Dev: dev.Kind(), DType: dtype.BF16})
	return err == nil
}

// H3FusedMaxDim is the widest row H3ResRMS takes (H3_SLOTS in h3.cu).
const H3FusedMaxDim = 6144

// H3Mod is a modulation table per token: token s takes row Idx[s] (I64) of
// Table, (R, n·D) F32 holding n chunks of D.
type H3Mod struct {
	Table, Idx *tensor.Tensor
}

func (m H3Mod) chunk(i, D int) (*tensor.Tensor, error) {
	if m.Table == nil || m.Table.Rank() != 2 || m.Table.DType() != dtype.F32 || !m.Table.IsContiguous() || (i+1)*D > m.Table.Dim(1) {
		return nil, fmt.Errorf("H3ResRMS: no chunk %d of %d in the modulation table", i, D)
	}
	return m.Table.Narrow(1, i*D, D)
}

// H3ResRMS updates x (S, D) F32 in place, x += y · gate (y (S, D) F32 or
// nil; gate chunk g of gm), then with out set (S, D; F32 or BF16) writes
// the modulated RMSNorm x · rsqrt(mean x² + eps) · w · (1 + scale) + shift,
// chunks scale and shift of nm. D is a multiple of 4, at most H3FusedMaxDim.
func H3ResRMS(x, y *tensor.Tensor, gm H3Mod, g int, out, w *tensor.Tensor, nm H3Mod, scale, shift int, eps float64) error {
	if x.Rank() != 2 || x.DType() != dtype.F32 || !x.IsContiguous() || x.Dim(1)%4 != 0 || x.Dim(1) > H3FusedMaxDim {
		return fmt.Errorf("H3ResRMS: x %v %v", x.DType(), x.Shape())
	}
	S, D := x.Dim(0), x.Dim(1)
	in := make([]*tensor.Tensor, 8)
	at := map[string]any{"eps": eps}
	idxOK := func(m H3Mod) bool {
		return m.Idx != nil && m.Idx.DType() == dtype.I64 && m.Idx.IsContiguous() && m.Idx.NumElements() == S
	}
	var err error
	if y != nil {
		if y.DType() != dtype.F32 || !y.IsContiguous() || !y.Shape().Equal(x.Shape()) || !idxOK(gm) {
			return fmt.Errorf("H3ResRMS: y %v %v for x %v", y.DType(), y.Shape(), x.Shape())
		}
		in[0], in[2] = y, gm.Idx
		if in[1], err = gm.chunk(g, D); err != nil {
			return err
		}
		at["gstride"] = gm.Table.Dim(1)
	}
	if out != nil {
		if (out.DType() != dtype.F32 && out.DType() != dtype.BF16) || !out.IsContiguous() || !out.Shape().Equal(x.Shape()) || !idxOK(nm) ||
			w == nil || w.DType() != dtype.F32 || !w.IsContiguous() || w.NumElements() != D {
			return fmt.Errorf("H3ResRMS: out %v %v for x %v", out.DType(), out.Shape(), x.Shape())
		}
		in[3], in[6], in[7] = w, nm.Idx, out
		if in[4], err = nm.chunk(scale, D); err != nil {
			return err
		}
		if in[5], err = nm.chunk(shift, D); err != nil {
			return err
		}
		at["nstride"] = nm.Table.Dim(1)
	}
	k, err := registry.Lookup(registry.Key{Op: "h3_res_rms", Dev: x.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return err
	}
	return k(&registry.Context{Inputs: in, Output: x, Attrs: at})
}

// H3QKInto is q or k from its projection y (S, H·128) F32: RMSNorm per head
// times w (128), then rotate-half RoPE on each head's first R channels with
// the tables cos / sin (S·R values, R a multiple of 8, at most 128), into
// out (S·H·128 values) BF16.
func H3QKInto(out, y, w, cos, sin *tensor.Tensor, eps float64) error {
	S := y.Dim(0)
	R := cos.NumElements() / max(S, 1)
	if y.Rank() != 2 || y.Dim(1)%128 != 0 || w.NumElements() != 128 || R%8 != 0 || R > 128 || cos.NumElements() != S*R ||
		sin.NumElements() != S*R || out.DType() != dtype.BF16 || out.NumElements() != y.NumElements() || !out.IsContiguous() {
		return fmt.Errorf("H3QKInto: y %v, w %v, tables %v, out %v %v", y.Shape(), w.Shape(), cos.Shape(), out.DType(), out.Shape())
	}
	for _, t := range []*tensor.Tensor{y, w, cos, sin} {
		if t.DType() != dtype.F32 || !t.IsContiguous() {
			return fmt.Errorf("H3QKInto: want contiguous F32, got %v %v", t.DType(), t.Shape())
		}
	}
	k, err := registry.Lookup(registry.Key{Op: "h3_qk", Dev: y.Device().Kind(), DType: dtype.BF16})
	if err != nil {
		return err
	}
	return k(&registry.Context{Inputs: []*tensor.Tensor{y, w, cos, sin}, Output: out,
		Attrs: map[string]any{"heads": y.Dim(1) / 128, "r": R, "eps": eps}})
}

// packed reports whether t is n contiguous elements of dt, at any offset.
func packed(t *tensor.Tensor, dt dtype.DType, n int) bool {
	return t.DType() == dt && t.IsContiguous() && t.NumElements() == n
}

// plain reports whether t can be handed to a kernel that reads or writes
// its storage from the start: contiguous, offset 0.
func plain(t *tensor.Tensor, dt dtype.DType, n int) bool {
	return t.DType() == dt && t.IsContiguous() && t.Offset() == 0 && t.NumElements() == n
}

// MatMulMixedF32OutInto is MatMulMixedF32Out into out (M, N) F32; a and out
// may be row slices of larger tensors (out with BF16 operands only).
func MatMulMixedF32OutInto(out, a, b *tensor.Tensor) error {
	if a.Rank() != 2 || b.Rank() != 2 || a.Dim(1) != b.Dim(0) || a.DType() != b.DType() ||
		(a.DType() != dtype.BF16 && a.DType() != dtype.F16) || out.Rank() != 2 || out.Dim(0) != a.Dim(0) || out.Dim(1) != b.Dim(1) ||
		!packed(out, dtype.F32, a.Dim(0)*b.Dim(1)) || (a.DType() == dtype.F16 && out.Offset() != 0) {
		return fmt.Errorf("MatMulMixedF32OutInto: %v %v x %v %v into %v %v", a.DType(), a.Shape(), b.DType(), b.Shape(), out.DType(), out.Shape())
	}
	k, err := registry.Lookup(registry.Key{Op: "matmul_mixed", Dev: a.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return err
	}
	return k(&registry.Context{Inputs: []*tensor.Tensor{a, b}, Output: out})
}

// CastInto is Cast into out; both contiguous at offset 0.
func CastInto(out, x *tensor.Tensor) error {
	if !plain(out, out.DType(), x.NumElements()) || !plain(x, x.DType(), x.NumElements()) {
		return fmt.Errorf("CastInto: %v %v into %v %v", x.DType(), x.Shape(), out.DType(), out.Shape())
	}
	k, err := registry.Lookup(registry.Key{Op: "cast", Dev: x.Device().Kind(), DType: x.DType()})
	if err != nil {
		return err
	}
	return k(&registry.Context{Inputs: []*tensor.Tensor{x}, Output: out})
}

// SiLUMulBF16Into is SiLUMulBF16 into out (CUDA); g, u and out may be
// slices of larger tensors at offsets of multiples of 4 elements.
func SiLUMulBF16Into(out, g, u *tensor.Tensor) error {
	n := g.NumElements()
	if !packed(g, dtype.F32, n) || !packed(u, dtype.F32, n) || !packed(out, dtype.BF16, n) ||
		g.Offset()%4 != 0 || u.Offset()%4 != 0 || out.Offset()%4 != 0 {
		return fmt.Errorf("SiLUMulBF16Into: %v %v, %v %v into %v %v", g.DType(), g.Shape(), u.DType(), u.Shape(), out.DType(), out.Shape())
	}
	k, err := registry.Lookup(registry.Key{Op: "silu_mul_bf16", Dev: g.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return err
	}
	return k(&registry.Context{Inputs: []*tensor.Tensor{g, u}, Output: out})
}

// FlashAttentionBF16SeqMajorInto is FlashAttentionBF16SeqMajor (no causal
// mask) into out, F32 of q's shape (B, S, NH, 64 or 128).
func FlashAttentionBF16SeqMajorInto(out, q, k, v *tensor.Tensor) error {
	for _, t := range []*tensor.Tensor{q, k, v} {
		if t.Rank() != 4 || !t.Shape().Equal(q.Shape()) || !plain(t, dtype.BF16, q.NumElements()) {
			return fmt.Errorf("FlashAttentionBF16SeqMajorInto: %v %v", t.DType(), t.Shape())
		}
	}
	if !plain(out, dtype.F32, q.NumElements()) || !out.Shape().Equal(q.Shape()) {
		return fmt.Errorf("FlashAttentionBF16SeqMajorInto: out %v %v", out.DType(), out.Shape())
	}
	kern, err := registry.Lookup(registry.Key{Op: "flash_attention_bf16", Dev: q.Device().Kind(), DType: dtype.BF16})
	if err != nil {
		return err
	}
	return kern(&registry.Context{Inputs: []*tensor.Tensor{q, k, v}, Output: out,
		Attrs: map[string]any{"scale": 1.0 / math.Sqrt(float64(q.Dim(3))), "causal": false, "seq_major": true}})
}

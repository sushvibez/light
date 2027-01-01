package ops

import (
	"fmt"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Kernels for the Stable Diffusion UNet on CUDA (kernels/cuda/src/sd.cu).

// SDFlashOK reports whether SDFlashAttention runs F32 attention with head
// dim d on dev.
func SDFlashOK(d int, dev device.Device) bool {
	if !device.IsCUDA(dev) {
		return false
	}
	switch d {
	case 40, 64, 80, 128:
	default:
		return false
	}
	_, err := registry.Lookup(registry.Key{Op: "sd_flash_attention", Dev: dev.Kind(), DType: dtype.F32})
	dp, bk := (d+15)/16*16, 64
	if d == 128 {
		bk = 32 // the smallest: sd_flash_f32_d128_k32 where 64-key tiles do not fit
	}
	return err == nil && flashSmemFits(dev, ((64+bk)*(dp+4)+64*(bk+16))*4)
}

// flashSmemFits reports whether a block of an F32 flash kernel may use
// smem bytes of dynamic shared memory on dev (the sizes mirror
// kernels/cuda's sdFlashSmem). True when the limit cannot be read (the
// kernel then reports any problem).
func flashSmemFits(dev device.Device, smem int) bool {
	ord := dev.Ordinal()
	v, ok := smemOptin.Load(ord)
	if !ok {
		n, err := device.CUDASharedMemOptin(ord)
		if err != nil {
			return true
		}
		v, _ = smemOptin.LoadOrStore(ord, n)
	}
	return smem <= v.(int)
}

var smemOptin sync.Map // CUDA ordinal -> device.CUDASharedMemOptin

// sdRows returns t's row distance when t (B, S, C) is rows of unit-stride
// columns spaced evenly over the batch (a contiguous tensor or a column
// slice of one), with 16-byte aligned rows; ok false otherwise.
func sdRows(t *tensor.Tensor) (ld int, ok bool) {
	if t.Rank() != 3 {
		return 0, false
	}
	st := t.Strides().Slice()
	if st[2] != 1 || (t.Dim(0) > 1 && st[0] != st[1]*t.Dim(1)) || st[1]%4 != 0 || t.Offset()%4 != 0 {
		return 0, false
	}
	return st[1], true
}

// SDFlashAttention is multi-head softmax(Q Kᵀ / √D) V in exact F32 (one
// FlashAttention kernel: F32 FMAs, online softmax, no scores in memory) on
// the projections' layout: q (B, Sq, H·D), k and v (B, Sk, H·D), each
// contiguous or a column slice of a fused projection; out (B, Sq, H·D)
// contiguous. Head dims 40, 64, 80 and 128 (SDFlashOK).
func SDFlashAttention(q, k, v *tensor.Tensor, heads int) (*tensor.Tensor, error) {
	if q.Rank() != 3 || k.Rank() != 3 || !k.Shape().Equal(v.Shape()) || k.Dim(0) != q.Dim(0) || k.Dim(2) != q.Dim(2) ||
		heads <= 0 || q.Dim(2)%heads != 0 {
		return nil, fmt.Errorf("SDFlashAttention: q %v, k %v, v %v, %d heads", q.Shape(), k.Shape(), v.Shape(), heads)
	}
	in := []*tensor.Tensor{q, k, v}
	ld := make([]int, 3)
	for i, t := range in {
		if t.DType() != dtype.F32 || !t.Device().SameAs(q.Device()) {
			return nil, fmt.Errorf("SDFlashAttention: input %d is %v on %v, want F32 on %v", i, t.DType(), t.Device(), q.Device())
		}
		var ok bool
		if ld[i], ok = sdRows(t); !ok {
			c, err := t.Contiguous()
			if err != nil {
				return nil, err
			}
			in[i], ld[i] = c, c.Dim(2)
		}
	}
	kern, err := registry.Lookup(registry.Key{Op: "sd_flash_attention", Dev: q.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return nil, err
	}
	out, err := tensor.Empty(dtype.F32, q.Shape().Dims(), q.Device())
	if err != nil {
		return nil, err
	}
	return out, kern(&registry.Context{Inputs: in, Output: out,
		Attrs: map[string]any{"heads": heads, "ldq": ld[0], "ldk": ld[1], "ldv": ld[2]}})
}

// SDFusedOK reports whether the SD UNet's fused F32 kernels (SDGroupNorm,
// SDBiasRes, SDTokRes, SDResLN, SDGeGLU) run for x.
func SDFusedOK(x *tensor.Tensor) bool {
	if x == nil || x.DType() != dtype.F32 || !device.IsCUDA(x.Device()) {
		return false
	}
	_, err := registry.Lookup(registry.Key{Op: "sd_group_norm", Dev: x.Device().Kind(), DType: dtype.F32})
	return err == nil
}

func sdF32(op string, ts ...*tensor.Tensor) error {
	for i, t := range ts {
		if t == nil {
			continue
		}
		if t.DType() != dtype.F32 || !t.IsContiguous() || t.Offset()%4 != 0 {
			return fmt.Errorf("%s: input %d is %v (contiguous %v, offset %d), want contiguous aligned F32", op, i, t.DType(), t.IsContiguous(), t.Offset())
		}
	}
	return nil
}

func is16(dt dtype.DType) bool { return dt == dtype.BF16 || dt == dtype.F16 }

// sdTensors is sdF32 for operands that may also be BF16 or F16 (a
// convolution's or a GEMM's input or output under F32 streams).
func sdTensors(op string, ts ...*tensor.Tensor) error {
	for i, t := range ts {
		if t != nil && ((t.DType() != dtype.F32 && !is16(t.DType())) || !t.IsContiguous() || t.Offset()%4 != 0) {
			return fmt.Errorf("%s: operand %d is %v (contiguous %v, offset %d), want contiguous aligned F32, BF16 or F16", op, i, t.DType(), t.IsContiguous(), t.Offset())
		}
	}
	return nil
}

func sdKernel(op string, dev device.Device) (registry.Kernel, error) {
	return registry.Lookup(registry.Key{Op: op, Dev: dev.Kind(), DType: dtype.F32})
}

// sdGroupNormSplit is how many blocks sum each (n, group) span of SDGroupNorm
// (about 256 blocks in all, at least 2048 values each).
func sdGroupNormSplit(ng, span int) int {
	s := (256 + ng - 1) / ng
	s = min(s, 16, max(1, span/2048))
	return max(s, 1)
}

// SDGroupNorm is GroupNorm(groups, eps) of x + cb (x (N, C, H, W); cb (N,
// C) a per-sample channel bias or nil) with the affine gamma, beta,
// followed by SiLU when silu is set; transposed writes the token layout
// (N, H·W, C) instead of (N, C, H, W). H·W must be a multiple of 4.
func SDGroupNorm(x, cb, gamma, beta *tensor.Tensor, groups int, eps float64, silu, transposed bool) (*tensor.Tensor, error) {
	return SDGroupNormTo(x.DType(), x, cb, gamma, beta, groups, eps, silu, transposed)
}

// SDGroupNormTo is SDGroupNorm with a result of type dt: F32, BF16 or F16 from
// F32, and from 16 bits (not transposed) x's own type. cb, gamma and beta are F32
// in all of them, and so is the arithmetic.
func SDGroupNormTo(dt dtype.DType, x, cb, gamma, beta *tensor.Tensor, groups int, eps float64, silu, transposed bool) (*tensor.Tensor, error) {
	if x.Rank() != 4 || groups <= 0 || x.Dim(1)%groups != 0 || (x.Dim(2)*x.Dim(3))%4 != 0 ||
		(cb != nil && (cb.Rank() != 2 || cb.Dim(0) != x.Dim(0) || cb.Dim(1) != x.Dim(1))) {
		return nil, fmt.Errorf("SDGroupNorm: x %v, cb %v, %d groups", x.Shape(), cb, groups)
	}
	if err := sdF32("SDGroupNorm", cb, gamma, beta); err != nil {
		return nil, err
	}
	if xt := x.DType(); !x.IsContiguous() || x.Offset()%4 != 0 || !(xt == dtype.F32 && (dt == dtype.F32 || is16(dt)) ||
		is16(xt) && dt == xt && !transposed) {
		return nil, fmt.Errorf("SDGroupNorm: x %v (contiguous %v, offset %d) to %v, transposed %v", xt, x.IsContiguous(), x.Offset(), dt, transposed)
	}
	N, C, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	ng := N * groups
	split := sdGroupNormSplit(ng, C/groups*H*W)
	part, err := tensor.Empty(dtype.F32, []int{ng * split * 2}, x.Device())
	if err != nil {
		return nil, err
	}
	stats, err := tensor.Empty(dtype.F32, []int{ng * 2}, x.Device())
	if err != nil {
		return nil, err
	}
	shape := []int{N, C, H, W}
	if transposed {
		shape = []int{N, H * W, C}
	}
	out, err := tensor.Empty(dt, shape, x.Device())
	if err != nil {
		return nil, err
	}
	k, err := sdKernel("sd_group_norm", x.Device())
	if err != nil {
		return nil, err
	}
	return out, k(&registry.Context{Inputs: []*tensor.Tensor{x, cb, gamma, beta, part, stats}, Output: out,
		Attrs: map[string]any{"groups": groups, "split": split, "eps": eps, "silu": silu, "transposed": transposed}})
}

// SDBiasRes is a + b1 + b2 + res for a (N, C, H, W), per-channel biases b1,
// b2 (C) and a residual res shaped as a; any of b1, b2, res may be nil. The
// sum is F32; a may be in 16 bits, and then res F32 or a's type.
func SDBiasRes(a, b1, b2, res *tensor.Tensor) (*tensor.Tensor, error) {
	if a.Rank() != 4 || (a.Dim(2)*a.Dim(3))%4 != 0 || (res != nil && !res.Shape().Equal(a.Shape())) {
		return nil, fmt.Errorf("SDBiasRes: a %v, res %v", a.Shape(), res)
	}
	if err := sdF32("SDBiasRes", b1, b2); err != nil {
		return nil, err
	}
	if err := sdTensors("SDBiasRes", a, res); err != nil {
		return nil, err
	}
	if res != nil && res.DType() != dtype.F32 && res.DType() != a.DType() {
		return nil, fmt.Errorf("SDBiasRes: %v a with a %v residual", a.DType(), res.DType())
	}
	out, err := tensor.Empty(dtype.F32, a.Shape().Dims(), a.Device())
	if err != nil {
		return nil, err
	}
	k, err := sdKernel("sd_bias_res", a.Device())
	if err != nil {
		return nil, err
	}
	return out, k(&registry.Context{Inputs: []*tensor.Tensor{a, b1, b2, res}, Output: out})
}

// SDBiasRelu is ReLU(a + b + res) for a (N, C, H, W) in F32, BF16 or F16, an
// F32 per-channel bias b (C) or nil, and res as a or nil, in a's type.
func SDBiasRelu(a, b, res *tensor.Tensor) (*tensor.Tensor, error) {
	if a.Rank() != 4 || (a.Dim(2)*a.Dim(3))%4 != 0 || (b != nil && b.NumElements() != a.Dim(1)) ||
		(res != nil && (!res.Shape().Equal(a.Shape()) || res.DType() != a.DType())) {
		return nil, fmt.Errorf("SDBiasRelu: a %v, b %v, res %v", a.Shape(), b, res)
	}
	if err := sdF32("SDBiasRelu", b); err != nil {
		return nil, err
	}
	if err := sdTensors("SDBiasRelu", a, res); err != nil {
		return nil, err
	}
	out, err := tensor.Empty(a.DType(), a.Shape().Dims(), a.Device())
	if err != nil {
		return nil, err
	}
	k, err := sdKernel("sd_bias_relu", a.Device())
	if err != nil {
		return nil, err
	}
	return out, k(&registry.Context{Inputs: []*tensor.Tensor{a, b, res}, Output: out})
}

// SDTokRes is the token stream h (N, H·W, C) back in the image layout plus
// a per-channel bias (or nil) and the residual res (N, C, H, W), in F32; h
// may be in 16 bits.
func SDTokRes(h, bias, res *tensor.Tensor) (*tensor.Tensor, error) {
	if h.Rank() != 3 || res.Rank() != 4 || h.Dim(0) != res.Dim(0) || h.Dim(2) != res.Dim(1) || h.Dim(1) != res.Dim(2)*res.Dim(3) {
		return nil, fmt.Errorf("SDTokRes: h %v, res %v", h.Shape(), res.Shape())
	}
	if err := sdF32("SDTokRes", bias, res); err != nil {
		return nil, err
	}
	if err := sdTensors("SDTokRes", h); err != nil {
		return nil, err
	}
	out, err := tensor.Empty(dtype.F32, res.Shape().Dims(), res.Device())
	if err != nil {
		return nil, err
	}
	k, err := sdKernel("sd_tok_res", h.Device())
	if err != nil {
		return nil, err
	}
	return out, k(&registry.Context{Inputs: []*tensor.Tensor{h, bias, res}, Output: out})
}

// SDResLN is the residual x + h + hb (h, hb optional; hb a (C) bias) and
// its LayerNorm with weight w, bias b over the last dim (C <= 1280), in one
// pass. With inPlace the sum is written into x and x returned; without w
// the LayerNorm is skipped (y nil). The sum is F32. y has h's type (x's
// without h): 16 bits for a 16-bit GEMM; a 16-bit x is not written to.
func SDResLN(x, h, hb, w, b *tensor.Tensor, eps float64, inPlace bool) (sum, y *tensor.Tensor, err error) {
	C := x.Dim(x.Rank() - 1)
	if C > 1280 || (h != nil && !h.Shape().Equal(x.Shape())) || (w != nil && b == nil) {
		return nil, nil, fmt.Errorf("SDResLN: x %v, h %v", x.Shape(), h)
	}
	if err := sdF32("SDResLN", hb, w, b); err != nil {
		return nil, nil, err
	}
	if err := sdTensors("SDResLN", x, h); err != nil {
		return nil, nil, err
	}
	yt := x.DType()
	if h != nil {
		if yt = h.DType(); x.DType() != dtype.F32 && x.DType() != yt {
			return nil, nil, fmt.Errorf("SDResLN: %v x with %v h", x.DType(), yt)
		}
	}
	sum = x
	if !inPlace || x.DType() != dtype.F32 {
		if sum, err = tensor.Empty(dtype.F32, x.Shape().Dims(), x.Device()); err != nil {
			return nil, nil, err
		}
	}
	if w != nil {
		if y, err = tensor.Empty(yt, x.Shape().Dims(), x.Device()); err != nil {
			return nil, nil, err
		}
	}
	k, err := sdKernel("sd_res_ln", x.Device())
	if err != nil {
		return nil, nil, err
	}
	return sum, y, k(&registry.Context{Inputs: []*tensor.Tensor{x, h, hb, w, b, sum, y}, Attrs: map[string]any{"eps": eps}})
}

// SDGeGLU is diffusers' GEGLU on a bias-free projection y (..., 2I) with
// its bias (2I): (y[..., :I] + bias[:I]) · GELU_erf(y[..., I:] + bias[I:]),
// in y's type (F32, BF16 or F16).
func SDGeGLU(y, bias *tensor.Tensor) (*tensor.Tensor, error) {
	I2 := y.Dim(y.Rank() - 1)
	if I2%8 != 0 || bias == nil || bias.NumElements() != I2 {
		return nil, fmt.Errorf("SDGeGLU: y %v, bias %v", y.Shape(), bias)
	}
	if err := sdF32("SDGeGLU", bias); err != nil {
		return nil, err
	}
	if err := sdTensors("SDGeGLU", y); err != nil {
		return nil, err
	}
	dims := append([]int(nil), y.Shape().Dims()...)
	dims[len(dims)-1] = I2 / 2
	out, err := tensor.Empty(y.DType(), dims, y.Device())
	if err != nil {
		return nil, err
	}
	k, err := sdKernel("sd_geglu", y.Device())
	if err != nil {
		return nil, err
	}
	return out, k(&registry.Context{Inputs: []*tensor.Tensor{y, bias}, Output: out})
}

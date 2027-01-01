package ops

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Fused kernels for MiniMax-H3's ViT video decoder on CUDA (kernels/cuda/
// src/h3vae.cu). Each gives the bits of the unfused ops it replaces: the
// bias add and the activation, norm, RoPE and residual kernels after the
// decoder's BF16 GEMMs, and the casts to BF16 before the next one.

// H3VAEFusedOn reports whether the decoder's fused kernels run on dev.
func H3VAEFusedOn(dev device.Device) bool {
	_, err := registry.Lookup(registry.Key{Op: "h3vae", Dev: dev.Kind(), DType: dtype.F32})
	return err == nil
}

func h3vaeRun(k string, out *tensor.Tensor, in []*tensor.Tensor, attrs map[string]any) (*tensor.Tensor, error) {
	for _, t := range in {
		if t.DType() != dtype.F32 || !t.IsContiguous() || !t.Device().SameAs(out.Device()) {
			return nil, fmt.Errorf("h3vae %s: want contiguous F32 inputs on %v, got %v %v on %v", k, out.Device(), t.DType(), t.Shape(), t.Device())
		}
	}
	kern, err := registry.Lookup(registry.Key{Op: "h3vae", Dev: out.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return nil, err
	}
	attrs["k"] = k
	if err := kern(&registry.Context{Inputs: in, Output: out, Attrs: attrs}); err != nil {
		return nil, err
	}
	return out, nil
}

// H3VAEQKBF16 is q or k of the decoder's attention from its projection y
// (S, H·64) F32 before the bias: y + bias, RMSNorm per 64-wide head with
// weight w, rotate-half RoPE on each head's first R channels with the
// tables cos / sin (S·R values, R even) - RMSNorm, then h3RoPE - in BF16,
// (S, H·64).
func H3VAEQKBF16(y, bias, w, cos, sin *tensor.Tensor, eps float64) (*tensor.Tensor, error) {
	S, D := y.Dim(0), y.Dim(y.Rank()-1)
	R := cos.NumElements() / max(S, 1)
	if y.Rank() != 2 || D%64 != 0 || bias.NumElements() != D || w.NumElements() != 64 || R%2 != 0 || R > 64 ||
		cos.NumElements() != S*R || sin.NumElements() != S*R {
		return nil, fmt.Errorf("H3VAEQKBF16: y %v, bias %v, w %v, tables %v", y.Shape(), bias.Shape(), w.Shape(), cos.Shape())
	}
	out, err := tensor.Empty(dtype.BF16, []int{S, D}, y.Device())
	if err != nil {
		return nil, err
	}
	return h3vaeRun("qk", out, []*tensor.Tensor{y, bias, w, cos, sin}, map[string]any{"cols": 64, "heads": D / 64, "r": R, "eps": eps})
}

// H3VAEBiasBF16 is y + b (y (M, N) F32, b (N)) rounded to BF16.
func H3VAEBiasBF16(y, b *tensor.Tensor) (*tensor.Tensor, error) {
	if y.Rank() != 2 || b.NumElements() != y.Dim(1) {
		return nil, fmt.Errorf("H3VAEBiasBF16: y %v, b %v", y.Shape(), b.Shape())
	}
	out, err := tensor.Empty(dtype.BF16, y.Shape().Dims(), y.Device())
	if err != nil {
		return nil, err
	}
	return h3vaeRun("bias", out, []*tensor.Tensor{y, b}, map[string]any{"cols": y.Dim(1)})
}

// H3VAESwiGLUBF16 is (u + bu) · silu(g + bg) rounded to BF16 (g, u (M, N)
// F32, bg, bu (N)): the decoder's gated MLP product for its down GEMM.
func H3VAESwiGLUBF16(g, bg, u, bu *tensor.Tensor) (*tensor.Tensor, error) {
	if g.Rank() != 2 || !g.Shape().Equal(u.Shape()) || bg.NumElements() != g.Dim(1) || bu.NumElements() != g.Dim(1) {
		return nil, fmt.Errorf("H3VAESwiGLUBF16: g %v, u %v, bg %v, bu %v", g.Shape(), u.Shape(), bg.Shape(), bu.Shape())
	}
	out, err := tensor.Empty(dtype.BF16, g.Shape().Dims(), g.Device())
	if err != nil {
		return nil, err
	}
	return h3vaeRun("swiglu", out, []*tensor.Tensor{g, bg, u, bu}, map[string]any{"cols": g.Dim(1)})
}

// H3VAERes is x + (y + b) · s (x, y (M, N) F32, b, s (N)): a scaled
// residual branch with its projection's bias.
func H3VAERes(x, y, b, s *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 2 || !x.Shape().Equal(y.Shape()) || b.NumElements() != x.Dim(1) || s.NumElements() != x.Dim(1) {
		return nil, fmt.Errorf("H3VAERes: x %v, y %v, b %v, s %v", x.Shape(), y.Shape(), b.Shape(), s.Shape())
	}
	out, err := tensor.Empty(dtype.F32, x.Shape().Dims(), x.Device())
	if err != nil {
		return nil, err
	}
	return h3vaeRun("res", out, []*tensor.Tensor{x, y, b, s}, map[string]any{"cols": x.Dim(1)})
}

package ops

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Fused kernels for the Z-Image DiT block on CUDA (kernels/cuda/src/
// zimage.cu). Each gives the bits of the unfused ops it replaces: the
// RMSNorms, the interleaved RoPE, the residual adds after the block's BF16
// GEMMs, and the casts to BF16 before the next one.

// ZImageFusedOn reports whether the block's fused kernels run on dev.
func ZImageFusedOn(dev device.Device) bool {
	_, err := registry.Lookup(registry.Key{Op: "zimage", Dev: dev.Kind(), DType: dtype.F32})
	return err == nil
}

func zimageRun(k string, out *tensor.Tensor, in []*tensor.Tensor, attrs map[string]any) (*tensor.Tensor, error) {
	for _, t := range in {
		if t.DType() != dtype.F32 || !t.IsContiguous() || !t.Device().SameAs(out.Device()) {
			return nil, fmt.Errorf("zimage %s: want contiguous F32 inputs on %v, got %v %v on %v", k, out.Device(), t.DType(), t.Shape(), t.Device())
		}
	}
	kern, err := registry.Lookup(registry.Key{Op: "zimage", Dev: out.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return nil, err
	}
	attrs["k"] = k
	if err := kern(&registry.Context{Inputs: in, Output: out, Attrs: attrs}); err != nil {
		return nil, err
	}
	return out, nil
}

// ZImageQKBF16 is q or k of the block's attention from its projection y
// (B, S, H, Dh) F32: RMSNorm per head with weight w (Dh), then the
// interleaved-pair RoPE with the tables cos / sin (1, S, 1, Dh) -
// RMSNorm, then applyFluxRoPE - in BF16, (B, S, H, Dh). Dh is a multiple of
// 32 up to 256.
func ZImageQKBF16(y, w, cos, sin *tensor.Tensor, eps float64) (*tensor.Tensor, error) {
	if y.Rank() != 4 || y.Dim(0) != 1 {
		return nil, fmt.Errorf("ZImageQKBF16: y %v, want (1, S, H, Dh)", y.Shape())
	}
	S, H, Dh := y.Dim(1), y.Dim(2), y.Dim(3)
	if Dh%32 != 0 || Dh > 256 || w.NumElements() != Dh || cos.NumElements() != S*Dh || sin.NumElements() != S*Dh {
		return nil, fmt.Errorf("ZImageQKBF16: y %v, w %v, tables %v %v", y.Shape(), w.Shape(), cos.Shape(), sin.Shape())
	}
	out, err := tensor.Empty(dtype.BF16, y.Shape().Dims(), y.Device())
	if err != nil {
		return nil, err
	}
	return zimageRun("qk", out, []*tensor.Tensor{y, w, cos, sin}, map[string]any{"cols": Dh, "heads": H, "eps": eps})
}

// ZImageRMSNormBF16 is RMSNorm(x, w) over x's last axis (x (..., D) F32,
// w (D)) rounded to BF16: ops.RMSNorm, then ops.Cast.
func ZImageRMSNormBF16(x, w *tensor.Tensor, eps float64) (*tensor.Tensor, error) {
	D := x.Dim(x.Rank() - 1)
	if w.NumElements() != D {
		return nil, fmt.Errorf("ZImageRMSNormBF16: x %v, w %v", x.Shape(), w.Shape())
	}
	out, err := tensor.Empty(dtype.BF16, x.Shape().Dims(), x.Device())
	if err != nil {
		return nil, err
	}
	return zimageRun("rms", out, []*tensor.Tensor{x, w}, map[string]any{"cols": D, "eps": eps})
}

// ZImageRMSNormResidual is x + RMSNorm(a, w) (x, a (..., D) F32 of one
// shape, w (D)): ops.RMSNorm, then ops.Add.
func ZImageRMSNormResidual(x, a, w *tensor.Tensor, eps float64) (*tensor.Tensor, error) {
	D := x.Dim(x.Rank() - 1)
	if !x.Shape().Equal(a.Shape()) || w.NumElements() != D {
		return nil, fmt.Errorf("ZImageRMSNormResidual: x %v, a %v, w %v", x.Shape(), a.Shape(), w.Shape())
	}
	out, err := tensor.Empty(dtype.F32, x.Shape().Dims(), x.Device())
	if err != nil {
		return nil, err
	}
	return zimageRun("res", out, []*tensor.Tensor{x, a, w}, map[string]any{"cols": D, "eps": eps})
}

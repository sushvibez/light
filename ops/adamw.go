package ops

import (
	"errors"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// AdamWHyper is one parameter's AdamW update constants for one step, all
// computed by the caller in float32: Beta1, Beta2, OneMinusBeta1 = 1-β1,
// OneMinusBeta2 = 1-β2, BiasCorr1 = 1-β1^t, BiasCorr2 = 1-β2^t, Eps, LR, and
// Decay = 1-lr·wd (applied only when WeightDecay is set).
type AdamWHyper struct {
	Beta1, Beta2, OneMinusBeta1, OneMinusBeta2 float32
	BiasCorr1, BiasCorr2, Eps, LR, Decay       float32
	WeightDecay                                bool
}

// AdamWUpdate applies one AdamW step to p in place on its device, updating
// the moments m and v in place too, as one kernel:
//
//	m = β1·m + (1-β1)·g
//	v = β2·v + (1-β2)·g²
//	p = (wd ? p·decay : p) - lr · (m / bc1) / (√(v / bc2) + ε)
//
// with each float32 operation rounded in that order (no fused multiply-add)
// where the device allows. It reports false and writes nothing when the
// device has no fused kernel or the tensors are not contiguous, zero-offset
// F32 tensors of one shape on one device; the caller then takes the
// tensor-op path. The kernel arguments are plain scalars: no tensors are
// allocated.
func AdamWUpdate(p, g, m, v *tensor.Tensor, h *AdamWHyper) (bool, error) {
	dev := p.Device()
	for _, t := range [...]*tensor.Tensor{p, g, m, v} {
		if t.DType() != dtype.F32 || !t.IsContiguous() || t.Offset() != 0 ||
			!t.Shape().Equal(p.Shape()) || !t.Device().SameAs(dev) {
			return false, nil
		}
	}
	k, err := registry.Lookup(registry.Key{Op: "adamw_update", Dev: dev.Kind(), DType: dtype.F32})
	if errors.Is(err, registry.ErrKernelNotFound) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if p.NumElements() == 0 {
		return true, nil
	}
	// In-place writes, as CopyFrom: invalidate saved autograd values.
	p.Storage().BumpVersion()
	m.Storage().BumpVersion()
	v.Storage().BumpVersion()
	ctx := registry.Context{
		Inputs: []*tensor.Tensor{g, m, v},
		Output: p,
		Attrs:  map[string]any{"h": [10]float32{h.Beta1, h.Beta2, h.OneMinusBeta1, h.OneMinusBeta2, h.BiasCorr1, h.BiasCorr2, h.Eps, h.LR, h.Decay, b2f(h.WeightDecay)}},
	}
	return true, k(&ctx)
}

func b2f(b bool) float32 {
	if b {
		return 1
	}
	return 0
}

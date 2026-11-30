package models

import (
	"fmt"
	"strings"

	"light/device"
	"light/dtype"
	"light/nn"
	"light/ops"
	"light/tensor"
)

// Weight-only FP8 transformer folders (scripts/verify/make_flux3_fp8_real.py,
// make_zimage_fp8_real.py): 2-D weights F8E4M3, optionally with a per-tensor
// F32 <name>.weight_scale (W ≈ codes · scale; ComfyUI's "scaled fp8" calls
// it scale_weight), everything else as the source checkpoint stored it.

// fp8WeightScale returns the per-tensor scale of weight `name` in hf (0 when
// it has none), removing the scale tensor.
func fp8WeightScale(hf map[string]*tensor.Tensor, name string) (float32, error) {
	base := strings.TrimSuffix(name, ".weight")
	for _, k := range []string{base + ".weight_scale", base + ".scale_weight"} {
		s, ok := hf[k]
		if !ok {
			continue
		}
		if s.NumElements() != 1 {
			return 0, fmt.Errorf("%s has %d elements; only per-tensor FP8 scales are supported", k, s.NumElements())
		}
		s32, err := ops.Cast(s, dtype.F32)
		if err != nil {
			return 0, err
		}
		if s32, err = s32.Contiguous(); err != nil {
			return 0, err
		}
		delete(hf, k)
		return tensor.MustSlice[float32](s32)[0], nil
	}
	return 0, nil
}

// dequantFP8Scales widens every scaled F8E4M3 weight in hf to F32 times its
// scale (on the host, the scale tensors removed), so a loader that casts at
// load reads the dequantized values; unscaled FP8 weights are left for the
// cast.
func dequantFP8Scales(hf map[string]*tensor.Tensor) error {
	for name, t := range hf {
		if t.DType() != dtype.F8E4M3 || !strings.HasSuffix(name, ".weight") {
			continue
		}
		sc, err := fp8WeightScale(hf, name)
		if err != nil {
			return err
		}
		if sc == 0 {
			continue
		}
		w, err := ops.Cast(t, dtype.F32)
		if err != nil {
			return err
		}
		if w, err = ops.Affine(w, float64(sc), 0); err != nil {
			return err
		}
		hf[name] = w
	}
	return nil
}

// loadLinearKeepFP8 fills a placeholder Linear (nil weight) from hf: an
// F8E4M3 weight stays 8-bit, widened inside the matmul (nn.Linear.F8WeightOnly
// with its per-tensor scale; BF16 GEMMs on CUDA under Mixed16), any other at
// the weight-storage scope's dtype. The bias, if any, is F32.
func loadLinearKeepFP8(l *nn.Linear, hf map[string]*tensor.Tensor, name string, dev device.Device) error {
	src, ok := hf[name+".weight"]
	if !ok {
		return fmt.Errorf("missing tensor %q", name+".weight")
	}
	if src.Rank() != 2 {
		return fmt.Errorf("%s.weight: rank %d, want 2", name, src.Rank())
	}
	wdt, mixed := nn.WeightStorage(src.Dim(1))
	fp8 := src.DType() == dtype.F8E4M3
	if fp8 {
		wdt = dtype.F8E4M3
	}
	w, err := tensor.Zeros(wdt, src.Shape().Dims(), dev)
	if err != nil {
		return err
	}
	if err := l.SetWeight(w); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	if fp8 {
		if l.WScale, err = fp8WeightScale(hf, name+".weight"); err != nil {
			return err
		}
		l.F8WeightOnly = true
	}
	l.Mixed16 = mixed && wdt != dtype.F32
	if err := copyExactCast(l.W, hf, name+".weight"); err != nil {
		return err
	}
	if l.B != nil {
		return copyExactCast(l.B, hf, name+".bias")
	}
	return nil
}

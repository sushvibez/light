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

// prepareLlamaFP8 readies a Llama-family checkpoint whose linears are
// weight-only FP8 (2-D F8E4M3 weights with an optional per-tensor
// `weight_scale`, e.g. scripts/verify/make_flux2_encoder_fp8_real.py).
// Under 16-bit weight storage (an F32 model loaded inside
// nn.WithWeightStorage16, as LoadMinistralFromHF keeps FP8) the FP8
// linears stay F8E4M3: it returns their scales by weight name and sets
// cfg.LazyLinear, so no 16-bit weight is ever allocated for them (install
// with installLlamaFP8 after NewLlama). Otherwise (F32 storage, BF16
// models, MoE) the scaled weights are dequantized to F32 in hf, which the
// regular mapping then casts; it returns nil.
func prepareLlamaFP8(cfg *LlamaConfig, hf map[string]*tensor.Tensor, weightDT dtype.DType) (map[string]float32, error) {
	fp8 := false
	for name, t := range hf {
		if t.DType() == dtype.F8E4M3 && t.Rank() == 2 && strings.HasSuffix(name, ".weight") {
			fp8 = true
			break
		}
	}
	if !fp8 {
		return nil, nil
	}
	keep := weightDT == dtype.F32 && cfg.NumExperts == 0 && !cfg.HeadwiseGate && !cfg.LazyLinear
	if keep {
		dt, _ := nn.WeightStorage(cfg.HiddenSize)
		keep = dt != dtype.F32
	}
	if !keep {
		return nil, dequantFP8Scales(hf)
	}
	scales := map[string]float32{}
	for name, t := range hf {
		if t.DType() != dtype.F8E4M3 || t.Rank() != 2 || !strings.HasSuffix(name, ".weight") {
			continue
		}
		sc, err := fp8WeightScale(hf, name)
		if err != nil {
			return nil, err
		}
		if sc == 0 {
			sc = 1
		}
		scales[name] = sc
	}
	cfg.LazyLinear = true
	return scales, nil
}

// installLlamaFP8 installs the decoder linears (names under prefix) of a
// lazily built (placeholder) Llama from hf: the FP8 ones as F8E4M3 weights
// times their per-tensor scale (F8WeightOnly, removed from hf), any other
// at the 16-bit storage dtype (left in hf for mapHFToLlama, which copies
// it in place).
func installLlamaFP8(m *Llama, hf map[string]*tensor.Tensor, prefix string, scales map[string]float32, dev device.Device) error {
	for mod, l := range llamaLinears(m, prefix) {
		name := mod + ".weight"
		w, ok := hf[name]
		if !ok {
			continue // e.g. a tied head; mapHFToLlama reports what is missing
		}
		dt, mixed := nn.WeightStorage(l.InFeatures())
		sc, fp8 := scales[name]
		if !fp8 {
			if w.DType() != dt {
				var err error
				if w, err = ops.Cast(w, dt); err != nil {
					return fmt.Errorf("%s: %w", name, err)
				}
				hf[name] = w
			}
		}
		t, err := w.To(dev)
		if err != nil {
			return err
		}
		if err := l.SetWeight(t); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		l.Mixed16 = mixed
		if fp8 {
			l.F8WeightOnly, l.WScale = true, sc
			delete(hf, name)
		}
	}
	return nil
}

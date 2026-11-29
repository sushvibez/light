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

// LoadMinistralFromHF loads the text model of a Ministral 3 checkpoint
// (`mistral3` multimodal wrapper, e.g. mistralai/Ministral-3-3B-Instruct-2512,
// or a bare `ministral3` text model) as a *Llama: a Llama decoder with
// YaRN RoPE and Llama 4's position-dependent query scaling
// (`llama_4_scaling_beta`). The Pixtral vision tower and the multimodal
// projector are skipped.
//
// FP8 checkpoints (per-tensor F8E4M3 weights with a scalar
// `weight_scale_inv`, static `activation_scale`) are dequantized at load
// exactly as transformers does without an FP8 GPU: f32(w) · scale, rounded
// once to BF16 (the scale's dtype, even for an F32 model); the static
// activation scales only matter to FP8 kernels. Under 16-bit weight storage
// (nn.WithWeightStorage16, as the other FP8 loaders keep FP8 there) the
// FP8 linears stay F8E4M3 instead (nn.Linear.F8WeightOnly with WScale: half
// the bytes of BF16, the codes widened inside the matmul, f32(w) · scale
// without the BF16 rounding).
func LoadMinistralFromHF(repo string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	cfg, err := fetchLlamaConfig(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	cfg.SkipInit = true
	raw, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadMinistralFromHF: %w", err)
	}
	keep := false
	if weightDT == dtype.F32 {
		dt, _ := nn.WeightStorage(cfg.HiddenSize)
		keep = dt != dtype.F32
	}
	hf, scales, err := ministralTextTensorsKeep(raw, keep)
	if err != nil {
		return nil, err
	}
	if len(scales) > 0 {
		cfg.LazyLinear = true // the FP8 linears are installed below; nothing allocated at 16 bits first
	}
	m, err := NewLlama(cfg, dev)
	if err != nil {
		return nil, err
	}
	if len(scales) > 0 {
		if err := installMinistralFP8(m, hf, scales, dev); err != nil {
			return nil, fmt.Errorf("LoadMinistralFromHF: %w", err)
		}
	}
	if err := mapHFToLlama(m, hf); err != nil {
		return nil, fmt.Errorf("LoadMinistralFromHF: %w", err)
	}
	return m, nil
}

// ministralTextTensorsKeep renames the language model's tensors to the
// plain Llama layout (`language_model.model.X` / `model.language_model.X` →
// `model.X`, `language_model.lm_head` → `lm_head`), dequantizes FP8 linears
// and drops the vision tower, projector and FP8 scale tensors. With keep
// the FP8 weights stay F8E4M3 codes instead, their per-tensor scales
// returned by (renamed) weight name.
func ministralTextTensorsKeep(raw map[string]*tensor.Tensor, keep bool) (map[string]*tensor.Tensor, map[string]float32, error) {
	// transformers dequantizes into the scale's dtype (BF16) whatever the
	// model dtype; an F32 load then widens those BF16 weights exactly.
	deqDT := dtype.BF16
	out := make(map[string]*tensor.Tensor, len(raw))
	scales := map[string]float32{}
	rename := func(k string) (string, bool) {
		for _, p := range []string{"language_model.model.", "model.language_model."} {
			if strings.HasPrefix(k, p) {
				return "model." + strings.TrimPrefix(k, p), true
			}
		}
		switch k {
		case "language_model.lm_head.weight", "lm_head.weight":
			return "lm_head.weight", true
		}
		if strings.HasPrefix(k, "model.") && !strings.HasPrefix(k, "model.vision_tower.") && !strings.HasPrefix(k, "model.multi_modal_projector.") {
			return k, true // a bare ministral3 text checkpoint
		}
		return "", false // vision tower, projector
	}
	for k, t := range raw {
		if strings.HasSuffix(k, ".weight_scale_inv") || strings.HasSuffix(k, ".activation_scale") {
			continue
		}
		name, ok := rename(k)
		if !ok {
			continue
		}
		if t.DType() == dtype.F8E4M3 {
			base := strings.TrimSuffix(k, ".weight")
			s, ok := raw[base+".weight_scale_inv"]
			if !ok {
				return nil, nil, fmt.Errorf("ministral: FP8 weight %s has no weight_scale_inv", k)
			}
			if s.NumElements() != 1 {
				return nil, nil, fmt.Errorf("ministral: %s.weight_scale_inv has %d elements; only per-tensor FP8 scales are supported", base, s.NumElements())
			}
			s32, err := ops.Cast(s, dtype.F32)
			if err != nil {
				return nil, nil, err
			}
			if s32, err = s32.Reshape(1, 1); err != nil {
				return nil, nil, err
			}
			if keep && t.Rank() == 2 {
				if s32, err = s32.Contiguous(); err != nil {
					return nil, nil, err
				}
				scales[name] = tensor.MustSlice[float32](s32)[0]
				out[name] = t
				continue
			}
			if t, err = ops.DequantizeF8Block(t, s32, t.Dim(0), t.Dim(1), deqDT); err != nil {
				return nil, nil, fmt.Errorf("ministral: %s: %w", k, err)
			}
		}
		out[name] = t
	}
	return out, scales, nil
}

// installMinistralFP8 installs the decoder linears of a lazily built
// (placeholder) Llama from hf: the FP8 ones as F8E4M3 weights times their
// per-tensor scale (F8WeightOnly, removed from hf), any other at the 16-bit
// storage dtype (left in hf for mapHFToLlama, which copies it in place).
func installMinistralFP8(m *Llama, hf map[string]*tensor.Tensor, scales map[string]float32, dev device.Device) error {
	for mod, l := range llamaLinears(m, "model.") {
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

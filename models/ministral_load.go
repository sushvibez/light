package models

import (
	"fmt"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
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
	return loadMinistral(repo, dev, weightDT, CausalLMOptions{})
}

func loadMinistral(repo string, dev device.Device, weightDT dtype.DType, o CausalLMOptions) (*Llama, error) {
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
	enc, err := planEncoder(&cfg, raw, o) // text-encoder use: trimmed (before any dequantization) / streamed
	if err != nil {
		return nil, err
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
	m, err := enc.newLlama(cfg, dev)
	if err != nil {
		return nil, err
	}
	enc.beforeMap(m, hf, "model.")
	if len(scales) > 0 {
		if err := installLlamaFP8(m, hf, "model.", scales, dev); err != nil {
			return nil, fmt.Errorf("LoadMinistralFromHF: %w", err)
		}
	}
	if err := mapHFToLlamaPrefix(m, hf, "model."); err != nil {
		return nil, fmt.Errorf("LoadMinistralFromHF: %w", err)
	}
	if err := enc.finish(m, hf, "model.", scales, dev, ""); err != nil { // renamed tensors: the mapped pages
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
func ministralTextTensorsKeep(raw map[string]*tensor.Tensor, keep bool) (map[string]*tensor.Tensor, map[string]fp8Scale, error) {
	// transformers dequantizes into the scale's dtype (BF16) whatever the
	// model dtype; an F32 load then widens those BF16 weights exactly.
	deqDT := dtype.BF16
	out := make(map[string]*tensor.Tensor, len(raw))
	scales := map[string]fp8Scale{}
	rename := func(k string) (string, bool) {
		if strings.HasSuffix(k, "image_newline") { // LLaVA-NeXT's row separator: vision side
			return "", false
		}
		for _, p := range []string{"language_model.model.", "model.language_model."} {
			if strings.HasPrefix(k, p) {
				return "model." + strings.TrimPrefix(k, p), true
			}
		}
		switch k {
		case "language_model.lm_head.weight", "lm_head.weight":
			return "lm_head.weight", true
		}
		if strings.HasPrefix(k, "language_model.") { // Mistral3Model saved without its LM head (Nemotron 3.5 Embed)
			return "model." + strings.TrimPrefix(k, "language_model."), true
		}
		if strings.HasPrefix(k, "model.") && !strings.HasPrefix(k, "model.vision_tower.") && !strings.HasPrefix(k, "model.multi_modal_projector.") {
			return k, true // a bare ministral3 text checkpoint
		}
		return "", false // vision tower, projector
	}
	for k, t := range raw {
		if strings.HasSuffix(k, ".weight_scale_inv") || strings.HasSuffix(k, ".weight_scale") || strings.HasSuffix(k, ".activation_scale") {
			continue
		}
		name, ok := rename(k)
		if !ok {
			continue
		}
		if t.DType() == dtype.F8E4M3 {
			base := strings.TrimSuffix(k, ".weight")
			s, ok := raw[base+".weight_scale_inv"]
			if !ok { // make_flux2_encoder_fp8_real.py's name (also W ≈ codes · scale)
				s, ok = raw[base+".weight_scale"]
			}
			if !ok {
				return nil, nil, fmt.Errorf("ministral: FP8 weight %s has no weight_scale_inv / weight_scale", k)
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
				scales[name] = fp8Scale{s: tensor.MustSlice[float32](s32)[0]}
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

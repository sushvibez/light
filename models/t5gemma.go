package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// LoadT5GemmaEncoder loads the encoder half of a T5Gemma checkpoint
// (google/t5gemma-9b-9b-prefixlm-it, Vidu S3's text encoder) from a local
// folder: Gemma 2 layers (sandwich norms, attention logit softcap, query
// pre-attention scalar) without the causal mask. It runs on the Gemma3
// skeleton; read its output with T5GemmaEncode. The decoder's tensors are
// not loaded.
func LoadT5GemmaEncoder(dir string, dev device.Device, weightDT dtype.DType) (*Gemma3, error) {
	return LoadT5GemmaEncoderOpts(dir, dev, weightDT, T5GemmaOptions{})
}

// T5GemmaOptions adjusts LoadT5GemmaEncoderOpts.
type T5GemmaOptions struct {
	// NoAttnSoftcap drops the attention logit softcap (50 in the config),
	// as transformers 4.x does under attn_implementation="sdpa": its
	// sdpa_attention_forward ignores the softcap argument without a
	// warning (transformers 5 refuses sdpa for T5Gemma instead). Vidu S3
	// loads T5Gemma that way (engine/text_encoder/t5gemma.py, transformers
	// < 5), so its caption states are uncapped ones (a real run with the
	// cap measured 10 % between Light's T5Gemma 9B states and Vidu's).
	NoAttnSoftcap bool
}

// LoadT5GemmaEncoderOpts is LoadT5GemmaEncoder with options.
func LoadT5GemmaEncoderOpts(dir string, dev device.Device, weightDT dtype.DType, opts T5GemmaOptions) (*Gemma3, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var top struct {
		ModelType string          `json:"model_type"`
		Encoder   json.RawMessage `json:"encoder"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("t5gemma config: %w", err)
	}
	if top.ModelType != "t5gemma" || len(top.Encoder) == 0 {
		return nil, fmt.Errorf("t5gemma: %s has model_type %q (want t5gemma with an encoder config)", dir, top.ModelType)
	}
	// transformers 5 writes the module's rope_parameters flat
	// ({"rope_theta": ...}), not per layer type as Gemma 3 does.
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(top.Encoder, &fields); err != nil {
		return nil, fmt.Errorf("t5gemma encoder config: %w", err)
	}
	if rp, ok := fields["rope_parameters"]; ok {
		var flat struct {
			Theta *float64 `json:"rope_theta"`
		}
		if json.Unmarshal(rp, &flat) == nil && flat.Theta != nil {
			delete(fields, "rope_parameters")
			fields["rope_theta"], _ = json.Marshal(*flat.Theta)
		}
	}
	enc, err := json.Marshal(fields)
	if err != nil {
		return nil, err
	}
	var hf gemmaHFConfig
	if err := json.Unmarshal(enc, &hf); err != nil {
		return nil, fmt.Errorf("t5gemma encoder config: %w", err)
	}
	hf.ModelType = "gemma2"
	cfg, err := gemma3ConfigFromHF(hf)
	if err != nil {
		return nil, err
	}
	cfg.Bidirectional = true
	if opts.NoAttnSoftcap {
		cfg.AttnLogitSoftcap = 0
	}
	cfg.WeightDType = weightDT
	if cfg.MaxPosition == 0 {
		cfg.MaxPosition = 8192
	}
	all, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	hfw := map[string]*tensor.Tensor{}
	for k, v := range all {
		rest, ok := strings.CutPrefix(k, "model.encoder.")
		if !ok {
			if rest, ok = strings.CutPrefix(k, "encoder."); !ok {
				continue
			}
		}
		rest = strings.Replace(rest, ".pre_self_attn_layernorm.", ".input_layernorm.", 1)
		rest = strings.Replace(rest, ".post_self_attn_layernorm.", ".post_attention_layernorm.", 1)
		hfw["model."+rest] = v
	}
	m, err := NewGemma3(cfg, dev)
	if err != nil {
		return nil, err
	}
	if err := loadGemma3Weights(m, hfw, "model.", dev); err != nil {
		return nil, fmt.Errorf("t5gemma encoder: %w", err)
	}
	return m, nil
}

// T5GemmaEncode returns the encoder's last hidden state (1, T, D) at F32
// for tokens (1, T) I64 (every token attended: no padding).
func T5GemmaEncode(m *Gemma3, tokens *tensor.Tensor) (*tensor.Tensor, error) {
	if !m.Cfg.Bidirectional {
		return nil, fmt.Errorf("t5gemma: not an encoder (load it with LoadT5GemmaEncoder)")
	}
	hs, err := m.HiddenStates(tokens)
	if err != nil {
		return nil, err
	}
	h := hs[len(hs)-1]
	if h.DType() != dtype.F32 {
		return ops.Cast(h, dtype.F32)
	}
	return h, nil
}

package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
)

// TestGPT2CausalLMMatchesTransformers checks GPT-2 through the chat engine's
// loader (model_type gpt2) against transformers' GPT2LMHeadModel
// (scripts/verify/ref_gpt2_tiny.py): prompt logits and greedy tokens with
// the KV cache, on GPT-2's own settings and on the config options the
// larger GPT-2s and their derivatives may set (n_inner, erf GELU,
// scale_attn_weights off, scale_attn_by_inverse_layer_idx, an untied head).
// CPU and WebGPU.
func TestGPT2CausalLMMatchesTransformers(t *testing.T) {
	for _, dir := range []string{"testdata/gpt2-tiny", testfix.Path(filepath.Join("testdata", "gpt2-tiny", "flags"))} {
		t.Run(filepath.Base(dir), func(t *testing.T) {
			checkLMRef(t, dir, 1e-4, func(dev device.Device) (CausalLM, error) {
				m, err := LoadChatModelFromHF(dir, dev, dtype.F32)
				if err != nil {
					return nil, err
				}
				if _, ok := m.(*GPT2); !ok {
					t.Fatalf("model_type gpt2 loaded as %T", m)
				}
				return m, nil
			})
		})
	}
}

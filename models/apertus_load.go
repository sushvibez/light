package models

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// apertusHFConfig holds the config.json fields of an Apertus checkpoint
// beyond the Llama ones: model_type "apertus" (Apertus-8B / 70B-2509,
// v1.1) at the top level, or "apertus1p5" (Apertus 1.5) with the language
// model under text_config ("apertus1p5_text").
type apertusHFConfig struct {
	ModelType       string `json:"model_type"`
	HiddenAct       string `json:"hidden_act"`
	VocabSize       int    `json:"vocab_size"`
	OutputVocabSize *int   `json:"output_vocab_size"`
	QKNorm          *bool  `json:"qk_norm"`
	PostNorm        *bool  `json:"post_norm"`
	MLPBias         bool   `json:"mlp_bias"`
	TieWordEmbed    bool   `json:"tie_word_embeddings"`
}

// fetchApertusConfig maps an Apertus config onto LlamaConfig: a Llama
// decoder with per-head Q/K RMSNorm before RoPE (Qwen3-style, always on in
// transformers' ApertusAttention), a non-gated MLP down(xIELU(up(x))) and
// Llama-3 RoPE scaling. The second result is the LM head's width when it is
// pruned below the input vocabulary (Apertus 1.5: 131072 text tokens out of
// 266752 inputs, the rest image and audio codes), else 0.
func fetchApertusConfig(repo string) (LlamaConfig, int, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return LlamaConfig{}, 0, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return LlamaConfig{}, 0, err
	}
	var hf apertusHFConfig
	if err := json.Unmarshal(textConfigJSON(raw), &hf); err != nil {
		return LlamaConfig{}, 0, fmt.Errorf("apertus config: %w", err)
	}
	if a := hf.HiddenAct; a != "" && a != "xielu" {
		return LlamaConfig{}, 0, fmt.Errorf("apertus: hidden_act %q not supported (xielu)", a)
	}
	// transformers ignores these two flags (Q/K norm always, pre-norm
	// layers); refuse a config that asks for anything else.
	if hf.QKNorm != nil && !*hf.QKNorm {
		return LlamaConfig{}, 0, fmt.Errorf("apertus: qk_norm false not supported")
	}
	if hf.PostNorm != nil && *hf.PostNorm {
		return LlamaConfig{}, 0, fmt.Errorf("apertus: post_norm true not supported")
	}
	if hf.MLPBias {
		return LlamaConfig{}, 0, fmt.Errorf("apertus: mlp_bias not supported")
	}
	cfg, err := fetchLlamaConfig(repo)
	if err != nil {
		return LlamaConfig{}, 0, err
	}
	cfg.QKNorm = true
	cfg.XIELUMLP = true
	cfg.NumExperts = 0
	out := 0
	if o := hf.OutputVocabSize; o != nil && *o > 0 && *o < hf.VocabSize {
		if hf.TieWordEmbed {
			return LlamaConfig{}, 0, fmt.Errorf("apertus: a pruned head (output_vocab_size %d) tied to the %d-row embedding", *o, hf.VocabSize)
		}
		out = *o
	}
	return cfg, out, nil
}

// apertus15MediaPrefixes name Apertus 1.5's vision and audio tokenizers
// (model-vision_tokenizer-model.safetensors, 0.9 GB, and
// model-wavtokenizer-model.safetensors, 0.3 GB), which a text-only load
// neither fetches nor reads.
var apertus15MediaPrefixes = []string{"model.vision_tokenizer.", "model.audio_tokenizer."}

// TextOnlySkippedTensors returns the tensor-name prefixes of the parts of
// a model_type's checkpoint that Light's text-only load does not read (see
// hub.DownloadModelSafetensorsSkipping), or nil.
func TextOnlySkippedTensors(modelType string) []string {
	if modelType == "apertus1p5" {
		return apertus15MediaPrefixes
	}
	return nil
}

func hasAnyPrefix(s string, prefixes []string) bool {
	for _, p := range prefixes {
		if strings.HasPrefix(s, p) {
			return true
		}
	}
	return false
}

// LoadApertusFromHF loads an Apertus checkpoint (swiss-ai/Apertus-8B-2509,
// Apertus-v1.1-*, or the language model of Apertus 1.5, e.g.
// swiss-ai/Apertus-v1.5-8B) as a *Llama. Text only: for Apertus 1.5 the
// vision and audio tokenizers are not loaded, and the token embedding keeps
// its first output_vocab_size rows (the text vocabulary the LM head
// predicts; the image and audio code rows are only reachable from images or
// sound), so input and output vocabularies agree.
//
// Tensor names: attention_layernorm / feedforward_layernorm are the input
// and post-attention norms, mlp.act_fn.{alpha_p, alpha_n, beta, eps} the
// per-layer xIELU scalars (beta and eps default to 0.5 and -1e-6 when the
// checkpoint leaves the buffers out).
func LoadApertusFromHF(repo string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	cfg, outVocab, err := fetchApertusConfig(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	cfg.SkipInit = true
	paths, err := hub.DownloadModelSafetensorsSkipping(context.Background(), repo, "main", TextOnlySkippedTensors("apertus1p5"))
	if err != nil {
		return nil, fmt.Errorf("LoadApertusFromHF: %w", err)
	}
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("LoadApertusFromHF: %w", err)
	}
	for name := range hf {
		if hasAnyPrefix(name, apertus15MediaPrefixes) {
			delete(hf, name) // a shard shared with the language model
		}
	}
	prefix := llamaHFPrefix(hf)
	acts := make([]*xielu, cfg.NumLayers)
	for i := range cfg.NumLayers {
		p := prefix + "layers." + strconv.Itoa(i) + "."
		for from, to := range map[string]string{"attention_layernorm": "input_layernorm", "feedforward_layernorm": "post_attention_layernorm"} {
			if t, ok := hf[p+from+".weight"]; ok {
				hf[p+to+".weight"] = t
				delete(hf, p+from+".weight")
			}
		}
		if acts[i], err = apertusXIELU(hf, p+"mlp.act_fn."); err != nil {
			return nil, fmt.Errorf("LoadApertusFromHF: %w", err)
		}
	}
	if outVocab > 0 {
		name := prefix + "embed_tokens.weight"
		emb, ok := hf[name]
		if !ok {
			return nil, fmt.Errorf("LoadApertusFromHF: missing tensor %q", name)
		}
		if emb.Rank() != 2 || emb.Dim(0) != cfg.VocabSize {
			return nil, fmt.Errorf("LoadApertusFromHF: %s is %v, want (%d, %d)", name, emb.Shape(), cfg.VocabSize, cfg.HiddenSize)
		}
		if hf[name], err = emb.Narrow(0, 0, outVocab); err != nil {
			return nil, err
		}
		cfg.VocabSize = outVocab
	}
	m, err := NewLlama(cfg, dev)
	if err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		b.XIELU = acts[i]
	}
	if err := mapHFToLlamaPrefix(m, hf, prefix); err != nil {
		return nil, fmt.Errorf("LoadApertusFromHF: %w", err)
	}
	return m, nil
}

// apertusXIELU reads one layer's xIELU scalars under prefix
// ("model.layers.N.mlp.act_fn.") and removes them from hf.
func apertusXIELU(hf map[string]*tensor.Tensor, prefix string) (*xielu, error) {
	vals := map[string]float64{"beta": 0.5, "eps": -1e-6}
	for _, k := range []string{"alpha_p", "alpha_n", "beta", "eps"} {
		t, ok := hf[prefix+k]
		if !ok {
			if _, def := vals[k]; def {
				continue
			}
			return nil, fmt.Errorf("missing tensor %q", prefix+k)
		}
		v, err := scalarOf(t, prefix+k)
		if err != nil {
			return nil, err
		}
		vals[k] = v
		delete(hf, prefix+k)
	}
	return newXIELU(vals["alpha_p"], vals["alpha_n"], vals["beta"], vals["eps"]), nil
}

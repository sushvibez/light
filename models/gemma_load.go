package models

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

type gemmaHFConfig struct {
	ModelType            string         `json:"model_type"`
	TextConfig           *gemmaHFConfig `json:"text_config"` // multimodal checkpoints (model_type gemma3) nest the text model
	VocabSize            int            `json:"vocab_size"`
	HiddenSize           int            `json:"hidden_size"`
	IntermediateSize     int            `json:"intermediate_size"`
	NumHiddenLayers      int            `json:"num_hidden_layers"`
	NumAttentionHeads    int            `json:"num_attention_heads"`
	NumKeyValueHeads     int            `json:"num_key_value_heads"`
	HeadDim              int            `json:"head_dim"`
	MaxPositionEmbed     int            `json:"max_position_embeddings"`
	RopeTheta            float64        `json:"rope_theta"`
	RopeLocalBaseFreq    float64        `json:"rope_local_base_freq"`
	RmsNormEps           float64        `json:"rms_norm_eps"`
	QueryPreAttnScalar   float64        `json:"query_pre_attn_scalar"`
	SlidingWindow        int            `json:"sliding_window"`
	SlidingWindowPattern int            `json:"sliding_window_pattern"`
	LayerTypes           []string       `json:"layer_types"`
	FinalLogitSoftcap    *float64       `json:"final_logit_softcapping"`
	AttnLogitSoftcap     *float64       `json:"attn_logit_softcapping"`
	RopeScaling          *gemmaRopeHF   `json:"rope_scaling"`
	// RopeParameters is transformers >= 5's RoPE config replacing
	// rope_theta, rope_local_base_freq and rope_scaling: per layer type
	// (full_attention / sliding_attention; Gemma 3) or one flat entry for
	// every layer (Gemma 1 / 2), read by ropeParams.
	RopeParameters json.RawMessage `json:"rope_parameters"`
}

type gemmaRopeParams struct {
	gemmaRopeHF
	Theta float64 `json:"rope_theta"`
}

// ropeParams returns rope_parameters per layer type; a flat entry applies
// to both.
func (hf gemmaHFConfig) ropeParams() map[string]gemmaRopeParams {
	if len(hf.RopeParameters) == 0 || string(hf.RopeParameters) == "null" {
		return nil
	}
	var flat gemmaRopeParams
	if json.Unmarshal(hf.RopeParameters, &flat) == nil && flat.Theta > 0 {
		return map[string]gemmaRopeParams{"full_attention": flat, "sliding_attention": flat}
	}
	var per map[string]gemmaRopeParams
	if json.Unmarshal(hf.RopeParameters, &per) != nil {
		return nil
	}
	return per
}

type gemmaRopeHF struct {
	Type    string  `json:"rope_type"`
	TypeOld string  `json:"type"`
	Factor  float64 `json:"factor"`
}

func fetchGemma3Config(repo string) (Gemma3Config, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return Gemma3Config{}, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return Gemma3Config{}, err
	}
	var hf gemmaHFConfig
	if err := json.Unmarshal(raw, &hf); err != nil {
		return Gemma3Config{}, fmt.Errorf("fetchGemma3Config: %w", err)
	}
	return gemma3ConfigFromHF(hf)
}

// gemma3ConfigFromHF converts a Gemma 2 / 3 config.json.
func gemma3ConfigFromHF(hf gemmaHFConfig) (Gemma3Config, error) {
	if hf.ModelType == "paligemma" && hf.TextConfig != nil {
		// PaliGemma 1 / 2: the Gemma 1 / Gemma 2 language model; the SigLIP
		// tower and projector are LoadPaliGemmaVisionFromHF's.
		hf = paligemmaTextDefaults(*hf.TextConfig)
	}
	if hf.ModelType == "gemma3" && hf.TextConfig != nil {
		// Gemma3ForConditionalGeneration (4B/12B/27B): text-only load of the
		// language model; the SigLIP tower and projector are skipped.
		hf = *hf.TextConfig
		hf.ModelType = "gemma3_text"
	}
	if hf.ModelType != "gemma3_text" && hf.ModelType != "gemma2" && hf.ModelType != "gemma" {
		return Gemma3Config{}, fmt.Errorf("fetchGemma3Config: model_type %q not supported (gemma3, gemma3_text, gemma2, gemma, paligemma)", hf.ModelType)
	}
	if hf.ModelType == "gemma" && hf.HeadDim == 0 {
		hf.HeadDim = 256 // GemmaConfig's default
	}
	rp := hf.ropeParams()
	if full, ok := rp["full_attention"]; ok {
		hf.RopeTheta = full.Theta
		if full.Type != "" && full.Type != "default" {
			r := full.gemmaRopeHF
			hf.RopeScaling = &r
		}
	}
	if local, ok := rp["sliding_attention"]; ok {
		hf.RopeLocalBaseFreq = local.Theta
	}
	ropeScale := 1.0
	if rs := hf.RopeScaling; rs != nil && rs.Factor != 0 && rs.Factor != 1 {
		if t := rs.Type + rs.TypeOld; t != "linear" {
			return Gemma3Config{}, fmt.Errorf("fetchGemma3Config: rope_scaling type %q not supported (linear)", t)
		}
		ropeScale = rs.Factor
	}
	if hf.HeadDim == 0 {
		hf.HeadDim = hf.HiddenSize / hf.NumAttentionHeads
	}
	if hf.NumKeyValueHeads == 0 {
		hf.NumKeyValueHeads = hf.NumAttentionHeads
	}
	if hf.RopeTheta == 0 {
		hf.RopeTheta = 10000
	}
	if hf.RopeLocalBaseFreq == 0 {
		hf.RopeLocalBaseFreq = hf.RopeTheta
	}
	if hf.RmsNormEps == 0 {
		hf.RmsNormEps = 1e-6
	}
	cfg := Gemma3Config{
		VocabSize: hf.VocabSize, HiddenSize: hf.HiddenSize, IntermediateSize: hf.IntermediateSize,
		NumLayers: hf.NumHiddenLayers, NumHeads: hf.NumAttentionHeads, NumKVHeads: hf.NumKeyValueHeads,
		HeadDim: hf.HeadDim, MaxPosition: hf.MaxPositionEmbed, RopeBase: hf.RopeTheta,
		RopeLocalBase: hf.RopeLocalBaseFreq, RmsEps: hf.RmsNormEps, QueryPreAttnScalar: hf.QueryPreAttnScalar,
		SlidingWindow: hf.SlidingWindow, RopeScale: ropeScale,
	}
	cfg.NoQKNorm = hf.ModelType == "gemma2" || hf.ModelType == "gemma"
	cfg.Gemma1 = hf.ModelType == "gemma"
	if cfg.Gemma1 {
		cfg.SlidingWindow = 0 // full attention everywhere
	}
	if hf.FinalLogitSoftcap != nil {
		cfg.FinalLogitSoftcap = *hf.FinalLogitSoftcap
	}
	if hf.AttnLogitSoftcap != nil {
		cfg.AttnLogitSoftcap = *hf.AttnLogitSoftcap
	}
	switch {
	case len(hf.LayerTypes) > 0:
		cfg.SlidingLayers = make([]bool, len(hf.LayerTypes))
		for i, t := range hf.LayerTypes {
			cfg.SlidingLayers[i] = t == "sliding_attention"
		}
	case hf.SlidingWindowPattern > 0:
		// Gemma 3: every pattern-th layer is global, the rest local.
		cfg.SlidingLayers = make([]bool, hf.NumHiddenLayers)
		for i := range cfg.SlidingLayers {
			cfg.SlidingLayers[i] = (i+1)%hf.SlidingWindowPattern != 0
		}
	case hf.ModelType == "gemma2":
		// Gemma 2 alternates local (even) / global (odd).
		cfg.SlidingLayers = make([]bool, hf.NumHiddenLayers)
		for i := range cfg.SlidingLayers {
			cfg.SlidingLayers[i] = i%2 == 0
		}
	}
	return cfg, nil
}

// LoadGemma3FromHF loads a Gemma 3 text checkpoint (e.g. `google/gemma-3-1b-it`
// or the ungated mirror `unsloth/gemma-3-1b-it`). weightDT is dtype.F32 or
// dtype.BF16; norm gains are always kept as F32 (1+w) like the reference.
func LoadGemma3FromHF(repo string, dev device.Device, weightDT dtype.DType) (*Gemma3, error) {
	cfg, err := fetchGemma3Config(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	hf, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadGemma3FromHF: %w", err)
	}
	m, err := NewGemma3(cfg, dev)
	if err != nil {
		return nil, err
	}
	// Multimodal checkpoints prefix the text model: language_model.model.*
	// (hub layout) or model.language_model.* (transformers ≥ 4.52 layout).
	prefix := "model."
	for _, p := range []string{"model.", "language_model.model.", "model.language_model."} {
		if _, ok := hf[p+"embed_tokens.weight"]; ok {
			prefix = p
			break
		}
	}
	if err := loadGemma3Weights(m, hf, prefix, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// loadGemma3Weights copies a Gemma 2 / 3 checkpoint's tensors (names under
// prefix: embed_tokens, layers.N.*, norm) into m.
func loadGemma3Weights(m *Gemma3, hf map[string]*tensor.Tensor, prefix string, dev device.Device) error {
	cfg := m.Cfg
	if err := copyExactCast(m.TokenEmb.Weight, hf, prefix+"embed_tokens.weight"); err != nil {
		return err
	}
	normPlusOne := func(dst **tensor.Tensor, name string) error {
		if err := copyExactCast(*dst, hf, name); err != nil {
			return err
		}
		one, err := tensor.New([]float32{1}, []int{1}, dev)
		if err != nil {
			return err
		}
		w, err := ops.Add(*dst, one)
		if err != nil {
			return err
		}
		// The fused rmsnorm kernel wants weight and activation at one
		// dtype; HF keeps (1+w) in F32 and casts the product, so BF16 here
		// costs one extra rounding of the gain (≈0.4 %), within BF16 noise.
		if act := cfg.activationDType(); act != dtype.F32 {
			if w, err = ops.Cast(w, act); err != nil {
				return err
			}
		}
		*dst = w
		return nil
	}
	for i, b := range m.Blocks {
		p := prefix + "layers." + strconv.Itoa(i) + "."
		norms := []struct {
			n    **tensor.Tensor
			name string
		}{
			{&b.InNorm.Weight, p + "input_layernorm.weight"},
			{&b.PreFFNorm.Weight, p + "pre_feedforward_layernorm.weight"},
		}
		if cfg.Gemma1 { // Gemma 1's post_attention_layernorm is the pre-MLP norm
			norms[1].name = p + "post_attention_layernorm.weight"
		} else {
			norms = append(norms, struct {
				n    **tensor.Tensor
				name string
			}{&b.PostAttnNorm.Weight, p + "post_attention_layernorm.weight"}, struct {
				n    **tensor.Tensor
				name string
			}{&b.PostFFNorm.Weight, p + "post_feedforward_layernorm.weight"})
		}
		for _, pair := range norms {
			if err := normPlusOne(pair.n, pair.name); err != nil {
				return err
			}
		}
		if b.QNorm != nil {
			if err := normPlusOne(&b.QNorm.Weight, p+"self_attn.q_norm.weight"); err != nil {
				return err
			}
			if err := normPlusOne(&b.KNorm.Weight, p+"self_attn.k_norm.weight"); err != nil {
				return err
			}
		}
		for _, pair := range []struct {
			l    *tensor.Tensor
			name string
		}{
			{b.QProj.W, p + "self_attn.q_proj.weight"},
			{b.KProj.W, p + "self_attn.k_proj.weight"},
			{b.VProj.W, p + "self_attn.v_proj.weight"},
			{b.OProj.W, p + "self_attn.o_proj.weight"},
			{b.GateProj.W, p + "mlp.gate_proj.weight"},
			{b.UpProj.W, p + "mlp.up_proj.weight"},
			{b.DownProj.W, p + "mlp.down_proj.weight"},
		} {
			if err := copyExactCast(pair.l, hf, pair.name); err != nil {
				return err
			}
		}
	}
	return normPlusOne(&m.FinalNorm.Weight, prefix+"norm.weight")
}

// paligemmaTextDefaults fills a PaliGemma text_config (often sparse) with
// GemmaConfig's / Gemma2Config's defaults, without the final softcap.
func paligemmaTextDefaults(t gemmaHFConfig) gemmaHFConfig {
	if t.ModelType == "" {
		t.ModelType = "gemma"
	}
	if t.HeadDim == 0 {
		t.HeadDim = 256
	}
	if t.MaxPositionEmbed == 0 {
		t.MaxPositionEmbed = 8192
	}
	// PaliGemmaForConditionalGeneration takes lm_head's logits as they are:
	// Gemma 2's final_logit_softcapping is not applied (tanh is monotonic,
	// so greedy replies are the same either way).
	t.FinalLogitSoftcap = nil
	if t.ModelType == "gemma2" {
		if t.QueryPreAttnScalar == 0 {
			t.QueryPreAttnScalar = 256
		}
		if t.SlidingWindow == 0 {
			t.SlidingWindow = 4096
		}
		if t.AttnLogitSoftcap == nil {
			v := 50.0
			t.AttnLogitSoftcap = &v
		}
	}
	return t
}

// LoadChatModelFromHF dispatches on config.json's model_type across every
// decoder family Light supports and returns the CausalLM interface.
func LoadChatModelFromHF(repo string, dev device.Device, weightDT dtype.DType) (CausalLM, error) {
	if file, ok := RWKVPth(repo); ok { // a BlinkDL .pth: no config.json
		return LoadRWKV(file, dev, weightDT)
	}
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		if IsMistral5(repo) { // params.json + tekken.json, no config.json
			return LoadMistral5Chat(repo, dev)
		}
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var hf struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &hf); err != nil {
		return nil, err
	}
	switch hf.ModelType {
	case "gemma3", "gemma3_text", "gemma2", "gemma", "paligemma":
		return LoadGemma3FromHF(repo, dev, weightDT)
	case "gemma4", "gemma4_text":
		return LoadGemma4FromHF(repo, dev, weightDT)
	case "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
		"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text":
		return LoadQwen35FromHF(repo, dev, weightDT)
	case "muse_glimmer", "muse_glimmer_text":
		return LoadMuseGlimmerFromHF(repo, dev, weightDT)
	case "deepseek_v2", "deepseek_v3":
		return LoadDeepseekV2FromHF(repo, dev, weightDT)
	case "minimax":
		return LoadMiniMaxFromHF(repo, dev, weightDT)
	case "glm5_next":
		return LoadGLM5ChatFromHF(repo, dev)
	case "deepseek_v41":
		return LoadDeepseekV41ChatFromHF(repo, dev)
	case "kimi_k31":
		return LoadKimiK31ChatFromHF(repo, dev)
	case "inkling2_loop", "inkling2_loop_text":
		return LoadInkling2ChatFromHF(repo, dev)
	case "dory2":
		return LoadDory2ChatFromHF(repo, dev)
	case "nemotron_h":
		return LoadNemotronHFromHF(repo, dev, weightDT)
	case "mamba":
		return LoadMambaFromHF(repo, dev, weightDT)
	case "rwkv5", "rwkv6":
		return LoadRWKV(repo, dev, weightDT)
	case "lfm3":
		return LoadLFM3FromHF(repo, dev, weightDT)
	case "falcon", "RefinedWebModel", "RefinedWeb":
		return LoadFalconFromHF(repo, dev, weightDT)
	case "gpt2": // F32 weights (16-bit storage comes from the engine's w16 / bf16 conversion)
		return LoadGPT2FromHF(repo, dev)
	default:
		return LoadCausalLMFromHF(repo, dev, weightDT)
	}
}

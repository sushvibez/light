package models

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
)

// llamaHFConfig is the subset of a LLaMA-family HuggingFace config.json that
// differs from Qwen2's: the rope_scaling block and the eos_token_id field,
// which may be an int or a list.
type llamaHFConfig struct {
	RopeScaling *hfRopeParams `json:"rope_scaling"`
	// transformers ≥ 5 writes rope settings to rope_parameters instead: either
	// one flat block, or one block per layer type ("full_attention" /
	// "sliding_attention", Mellum 2.1).
	RopeParameters json.RawMessage `json:"rope_parameters"`
	// Per-layer "dense" / "sparse" FFN (Mellum 2.1).
	MLPLayerTypes []string `json:"mlp_layer_types"`
	// Phi-3 keeps original_max_position_embeddings at the top level.
	OriginalMaxPositions int             `json:"original_max_position_embeddings"`
	MaxPositions         int             `json:"max_position_embeddings"`
	EOSTokenID           json.RawMessage `json:"eos_token_id"`
	ModelType            string          `json:"model_type"`
	// Sliding-window attention. Mistral v0.1: sliding_window=4096 (null in
	// v0.2+). Qwen2 lists sliding_window but gates it on use_sliding_window
	// and applies it only to layers >= max_window_layers. Gemma 2/3 list
	// per-layer layer_types ("sliding_attention" / "full_attention").
	SlidingWindow    *int     `json:"sliding_window"`
	UseSlidingWindow *bool    `json:"use_sliding_window"`
	MaxWindowLayers  *int     `json:"max_window_layers"`
	LayerTypes       []string `json:"layer_types"`
	NumHiddenLayers  int      `json:"num_hidden_layers"`
	// is_causal false: a bidirectional text model (Nemotron 3.5 Embed).
	IsCausal *bool `json:"is_causal"`
	// SmolLM3: no_rope_layers[i] = 1 keeps RoPE on layer i, 0 makes it a
	// NoPE layer; absent, every no_rope_layer_interval-th layer is NoPE.
	NoRopeLayers        []int `json:"no_rope_layers"`
	NoRopeLayerInterval int   `json:"no_rope_layer_interval"`
}

// noRopeLayers is SmolLM3's per-layer NoPE switch (true = no RoPE).
func (hf *llamaHFConfig) noRopeLayers() []bool {
	out := make([]bool, hf.NumHiddenLayers)
	interval := hf.NoRopeLayerInterval
	if interval <= 0 {
		interval = 4
	}
	for i := range out {
		if hf.NoRopeLayers != nil {
			out[i] = i < len(hf.NoRopeLayers) && hf.NoRopeLayers[i] == 0
		} else {
			out[i] = (i+1)%interval == 0
		}
	}
	return out
}

// hfRopeParams is one HF rope_scaling / rope_parameters block.
type hfRopeParams struct {
	RopeType             string    `json:"rope_type"`
	Type                 string    `json:"type"` // older configs use "type"
	RopeTheta            float64   `json:"rope_theta"`
	Factor               float64   `json:"factor"`
	LowFreqFactor        float64   `json:"low_freq_factor"`
	HighFreqFactor       float64   `json:"high_freq_factor"`
	OriginalMaxPositions int       `json:"original_max_position_embeddings"`
	ShortFactor          []float64 `json:"short_factor"` // longrope
	LongFactor           []float64 `json:"long_factor"`  // longrope
	BetaFast             float64   `json:"beta_fast"`    // yarn
	BetaSlow             float64   `json:"beta_slow"`
	AttentionFactor      float64   `json:"attention_factor"`
	MScale               float64   `json:"mscale"`
	MScaleAllDim         float64   `json:"mscale_all_dim"`
	Llama4ScalingBeta    float64   `json:"llama_4_scaling_beta"` // Llama 4 / Ministral 3 query scaling
}

// scaling converts the block to a RopeScaling (nil for plain RoPE).
// origFallback / maxPositions are the config's top-level
// original_max_position_embeddings and max_position_embeddings.
func (p *hfRopeParams) scaling(origFallback, maxPositions int) (*RopeScaling, error) {
	if p == nil {
		return nil, nil
	}
	typ := p.RopeType
	if typ == "" {
		typ = p.Type
	}
	orig := p.OriginalMaxPositions
	if orig == 0 {
		orig = origFallback
	}
	switch typ {
	case "llama3":
		return &RopeScaling{
			Type: "llama3", Factor: p.Factor,
			LowFreqFactor: p.LowFreqFactor, HighFreqFactor: p.HighFreqFactor,
			OriginalMaxPositions: p.OriginalMaxPositions,
		}, nil
	case "longrope":
		return &RopeScaling{
			Type: "longrope", ShortFactor: p.ShortFactor, LongFactor: p.LongFactor,
			OriginalMaxPositions: orig, MaxPositions: maxPositions,
		}, nil
	case "yarn":
		return &RopeScaling{
			Type: "yarn", Factor: p.Factor, OriginalMaxPositions: orig, MaxPositions: maxPositions,
			BetaFast: p.BetaFast, BetaSlow: p.BetaSlow, AttnFactor: p.AttentionFactor,
			MScale: p.MScale, MScaleAllDim: p.MScaleAllDim,
		}, nil
	case "", "default":
		return nil, nil
	case "linear":
		// Position interpolation; factor 1 (Apertus v1.1 writes it beside a
		// default rope_parameters block) is plain RoPE.
		if p.Factor == 0 || p.Factor == 1 {
			return nil, nil
		}
		return nil, fmt.Errorf("rope type linear with factor %g not supported", p.Factor)
	case "mrope":
		// Qwen2.5-VL: plain RoPE frequencies; the MRoPE section split is
		// read by the Qwen loader (qwen_load.go), and for text-only
		// positions it is plain RoPE.
		return nil, nil
	default:
		return nil, fmt.Errorf("rope type %q not supported", typ)
	}
}

// ropeParameters splits rope_parameters into the full-attention (or only)
// block and the sliding-attention block, which is nil unless the config
// keys its rope settings by layer type.
func (hf *llamaHFConfig) ropeParameters() (full, sliding *hfRopeParams, err error) {
	if len(hf.RopeParameters) == 0 || string(hf.RopeParameters) == "null" {
		return nil, nil, nil
	}
	var byType map[string]json.RawMessage
	if err := json.Unmarshal(hf.RopeParameters, &byType); err != nil {
		return nil, nil, fmt.Errorf("rope_parameters: %w", err)
	}
	_, hasFull := byType["full_attention"]
	_, hasSliding := byType["sliding_attention"]
	if !hasFull && !hasSliding {
		var flat hfRopeParams
		if err := json.Unmarshal(hf.RopeParameters, &flat); err != nil {
			return nil, nil, fmt.Errorf("rope_parameters: %w", err)
		}
		return &flat, nil, nil
	}
	parse := func(key string) (*hfRopeParams, error) {
		raw, ok := byType[key]
		if !ok {
			return nil, nil
		}
		var p hfRopeParams
		if err := json.Unmarshal(raw, &p); err != nil {
			return nil, fmt.Errorf("rope_parameters.%s: %w", key, err)
		}
		return &p, nil
	}
	if full, err = parse("full_attention"); err != nil {
		return nil, nil, err
	}
	if sliding, err = parse("sliding_attention"); err != nil {
		return nil, nil, err
	}
	return full, sliding, nil
}

// slidingWindowConfig derives (SlidingWindow, SlidingLayers) from the HF
// config using the model-family conventions documented on llamaHFConfig.
func (hf *llamaHFConfig) slidingWindowConfig() (int, []bool) {
	if hf.SlidingWindow == nil || *hf.SlidingWindow <= 0 {
		return 0, nil
	}
	if hf.UseSlidingWindow != nil && !*hf.UseSlidingWindow {
		return 0, nil
	}
	w := *hf.SlidingWindow
	if len(hf.LayerTypes) > 0 {
		layers := make([]bool, len(hf.LayerTypes))
		any := false
		for i, t := range hf.LayerTypes {
			layers[i] = t == "sliding_attention"
			any = any || layers[i]
		}
		if !any {
			return 0, nil
		}
		return w, layers
	}
	if hf.MaxWindowLayers != nil && hf.NumHiddenLayers > 0 && *hf.MaxWindowLayers > 0 {
		if *hf.MaxWindowLayers >= hf.NumHiddenLayers {
			return 0, nil
		}
		layers := make([]bool, hf.NumHiddenLayers)
		for i := range layers {
			layers[i] = i >= *hf.MaxWindowLayers
		}
		return w, layers
	}
	return w, nil
}

// LoadLlama3FromHF downloads (or reads from the HF cache) a LLaMA-3.x
// checkpoint such as `meta-llama/Llama-3.2-1B-Instruct` and loads it into
// a Llama with F32 weights. Llama-3 RoPE frequency scaling is applied when
// the config carries a `rope_scaling` block.
func LoadLlama3FromHF(repo string, dev device.Device) (*Llama, error) {
	return loadLlama3(repo, dev, dtype.F32)
}

// LoadLlama3FromHFMixed is LoadLlama3FromHF with BF16 weights (half the
// GPU memory; matmuls on tensor cores with F32 accumulate).
func LoadLlama3FromHFMixed(repo string, dev device.Device) (*Llama, error) {
	return loadLlama3(repo, dev, dtype.BF16)
}

func loadLlama3(repo string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	return loadLlama3Opts(repo, dev, weightDT, CausalLMOptions{})
}

func loadLlama3Opts(repo string, dev device.Device, weightDT dtype.DType, o CausalLMOptions) (*Llama, error) {
	cfg, err := fetchLlamaConfig(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	cfg.SkipInit = true
	if cfg.NumExperts > 0 { // Mixtral: experts streamed under LIGHT_EXPERT_SLOTS, as for Qwen3-MoE
		cfg.ExpertSlots = envExpertSlots()
	}
	q4, err := fetchInt4Config(repo)
	if err != nil {
		return nil, err
	}
	if q4 != nil {
		cfg.LazyLinear = true
	}
	tensors, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadLlama3FromHF: %w", err)
	}
	if cfg.NumExperts > 0 {
		renameMixtralMoE(tensors) // Mixtral's Hub layout → the mlp.* names mapHFMoE reads
	}
	enc, err := planEncoder(&cfg, tensors, o) // text-encoder use: trimmed / streamed
	if err != nil {
		return nil, err
	}
	if o.enabled() && q4 != nil {
		return nil, fmt.Errorf("LoadLlama3FromHF: encoder options with 4-bit weights are not supported")
	}
	fp8, err := prepareLlamaFP8(&cfg, tensors, weightDT) // FP8 linears: kept under 16-bit storage
	if err != nil {
		return nil, fmt.Errorf("LoadLlama3FromHF: %w", err)
	}
	llama, err := enc.newLlama(cfg, dev)
	if err != nil {
		return nil, err
	}
	prefix := llamaHFPrefix(tensors)
	enc.beforeMap(llama, tensors, prefix)
	if q4 != nil {
		if err := installInt4Llama(llama, tensors, q4, dev); err != nil {
			return nil, err
		}
	}
	if fp8 != nil {
		if err := installLlamaFP8(llama, tensors, llamaHFPrefix(tensors), fp8, dev); err != nil {
			return nil, fmt.Errorf("LoadLlama3FromHF: %w", err)
		}
	}
	if err := mapHFToLlamaPrefix(llama, tensors, prefix); err != nil {
		return nil, err
	}
	if err := enc.finish(llama, tensors, prefix, fp8, dev, repo); err != nil {
		return nil, err
	}
	linkExpertStreams(llama)
	return llama, nil
}

// fetchLlamaConfig reads config.json for any LLaMA-architecture repo
// (llama, qwen2, mistral, ...) and returns a LlamaConfig including RoPE
// scaling. It reuses the Qwen2 field mapping for everything else.
func fetchLlamaConfig(repo string) (LlamaConfig, error) {
	cfg, err := fetchQwenConfig(repo)
	if err != nil {
		return LlamaConfig{}, err
	}
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return LlamaConfig{}, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return LlamaConfig{}, err
	}
	raw = textConfigJSON(withTextDefaults(raw))
	var hf llamaHFConfig
	if err := json.Unmarshal(raw, &hf); err != nil {
		return LlamaConfig{}, fmt.Errorf("fetchLlamaConfig: parse: %w", err)
	}
	cfg.SlidingWindow, cfg.SlidingLayers = hf.slidingWindowConfig()
	cfg.Bidirectional = hf.IsCausal != nil && !*hf.IsCausal
	if cfg.RopeScaling, err = hf.RopeScaling.scaling(hf.OriginalMaxPositions, hf.MaxPositions); err != nil {
		return LlamaConfig{}, fmt.Errorf("fetchLlamaConfig: rope_scaling: %w", err)
	}
	full, sliding, err := hf.ropeParameters()
	if err != nil {
		return LlamaConfig{}, fmt.Errorf("fetchLlamaConfig: %w", err)
	}
	if full != nil {
		if full.RopeTheta > 0 {
			cfg.RopeBase = full.RopeTheta
		}
		if full.Llama4ScalingBeta != 0 {
			cfg.Llama4ScalingBeta = full.Llama4ScalingBeta
			cfg.Llama4ScalingOrig = full.OriginalMaxPositions
			if cfg.Llama4ScalingOrig == 0 {
				cfg.Llama4ScalingOrig = hf.OriginalMaxPositions
			}
		}
		if cfg.RopeScaling == nil {
			if cfg.RopeScaling, err = full.scaling(hf.OriginalMaxPositions, hf.MaxPositions); err != nil {
				return LlamaConfig{}, fmt.Errorf("fetchLlamaConfig: rope_parameters: %w", err)
			}
		}
	}
	if sliding != nil && cfg.SlidingWindow > 0 {
		cfg.SlidingRopeBase = sliding.RopeTheta
		if cfg.SlidingRopeBase == 0 {
			cfg.SlidingRopeBase = cfg.RopeBase
		}
		if cfg.SlidingRopeScaling, err = sliding.scaling(hf.OriginalMaxPositions, hf.MaxPositions); err != nil {
			return LlamaConfig{}, fmt.Errorf("fetchLlamaConfig: rope_parameters.sliding_attention: %w", err)
		}
	}
	if hf.ModelType == "smollm3" {
		cfg.NoRopeLayers = hf.noRopeLayers()
	}
	// mlp_layer_types: "dense" layers keep the SwiGLU MLP in an MoE model.
	for i, t := range hf.MLPLayerTypes {
		if t == "dense" {
			cfg.MLPOnlyLayers = append(cfg.MLPOnlyLayers, i)
		}
	}
	return cfg, nil
}

// LoadPhi3FromHF loads a Phi-3 / Phi-3.5 checkpoint (e.g.
// `microsoft/Phi-3.5-mini-instruct`). Phi-3 is the Llama architecture with
// fused `qkv_proj` / `gate_up_proj` weights and LongRoPE scaling; the fused
// weights are split on load so the model is a plain *Llama. weightDT is
// dtype.F32 or dtype.BF16 (3.8B params: 15 GB vs 7.6 GB). GPTQ / AWQ
// checkpoints (Phi-4's 4-bit exports quantize the fused qkv_proj and
// gate_up_proj as single modules) keep their linears in 4 bits; the fused
// ones are split along the output rows (installInt4Phi3).
func LoadPhi3FromHF(repo string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	cfg, err := fetchLlamaConfig(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	cfg.SkipInit = true
	q4, err := fetchInt4Config(repo)
	if err != nil {
		return nil, err
	}
	if q4 != nil {
		cfg.LazyLinear = true
	}
	tensors, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadPhi3FromHF: %w", err)
	}
	if err := splitPhi3Fused(tensors, cfg); err != nil {
		return nil, err
	}
	llama, err := NewLlama(cfg, dev)
	if err != nil {
		return nil, err
	}
	if q4 != nil {
		if err := installInt4Phi3(llama, tensors, q4, dev); err != nil {
			return nil, fmt.Errorf("LoadPhi3FromHF: %w", err)
		}
		if err := installInt4Llama(llama, tensors, q4, dev); err != nil {
			return nil, fmt.Errorf("LoadPhi3FromHF: %w", err)
		}
	}
	if err := mapHFToLlama(llama, tensors); err != nil {
		return nil, err
	}
	return llama, nil
}

// splitPhi3Fused rewrites Phi-3's fused projections into the standard Llama
// keys: `self_attn.qkv_proj.weight` (Q·HD + 2·KH·HD, D) → q/k/v rows in that
// order, and `mlp.gate_up_proj.weight` (2·IM, D) → gate rows then up rows
// (Phi3MLP: `gate, up = up_states.chunk(2, dim=-1)`). Rows are narrowed and
// contiguified on CPU; the fused entries are dropped.
func splitPhi3Fused(hf map[string]*tensor.Tensor, cfg LlamaConfig) error {
	qRows := cfg.NumHeads * cfg.HeadDim
	kvRows := cfg.NumKVHeads * cfg.HeadDim
	split := func(fused string, parts []string, rows []int) error {
		t, ok := hf[fused]
		if !ok {
			return nil // already in split form
		}
		total := 0
		for _, r := range rows {
			total += r
		}
		if t.Rank() != 2 || t.Dim(0) != total {
			return fmt.Errorf("%s: shape %v, want (%d, D)", fused, t.Shape(), total)
		}
		off := 0
		for i, name := range parts {
			v, err := t.Narrow(0, off, rows[i])
			if err != nil {
				return fmt.Errorf("%s: %w", fused, err)
			}
			c, err := v.Contiguous()
			if err != nil {
				return fmt.Errorf("%s: %w", fused, err)
			}
			hf[name] = c
			off += rows[i]
		}
		delete(hf, fused)
		return nil
	}
	for i := 0; i < cfg.NumLayers; i++ {
		p := fmt.Sprintf("model.layers.%d.", i)
		if err := split(p+"self_attn.qkv_proj.weight",
			[]string{p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
			[]int{qRows, kvRows, kvRows}); err != nil {
			return err
		}
		if err := split(p+"mlp.gate_up_proj.weight",
			[]string{p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"},
			[]int{cfg.IntermediateSize, cfg.IntermediateSize}); err != nil {
			return err
		}
	}
	return nil
}

// LoadCausalLMFromHF picks the loader from config.json's model_type and
// returns the model: "llama" (Llama 2/3.x, incl. Llama-3 RoPE scaling),
// "qwen2"/"qwen2_5", "mistral" all share the Llama architecture. weightDT is
// dtype.F32 or dtype.BF16. Weight-only FP8 checkpoints (2-D F8E4M3 weights,
// per-tensor scales) of the llama / qwen / mistral3 families keep their
// linears at 8 bits under nn.WithWeightStorage16 and are dequantized
// otherwise.
func LoadCausalLMFromHF(repo string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	if IsGGUF(repo) { // a quantized text encoder (no LM head)
		return loadLlamaGGUFOpts(repo, dev, CausalLMOptions{}, true)
	}
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var hf llamaHFConfig
	if err := json.Unmarshal(raw, &hf); err != nil {
		return nil, fmt.Errorf("LoadCausalLMFromHF: parse config: %w", err)
	}
	switch hf.ModelType {
	case "llama", "mistral", "smollm3", "mixtral":
		return loadLlama3(repo, dev, weightDT)
	case "phi", "starcoder2", "stablelm", "olmo2", "mpt":
		return loadCandleFamily(repo, hf.ModelType, dev, weightDT)
	case "qwen2", "qwen2_5", "qwen3", "qwen3_moe", "mellum", "sdar", "mimo", "qwen3_vl", "qwen2_5_vl", "Dream",
		"Emu3": // Emu3.5's decoder: Qwen3's layout (q / k norms), its own model_type
		return loadQwen2(repo, dev, weightDT)
	case "qwen3_vl_moe":
		return loadQwen3VLMoE(repo, dev, weightDT)
	case "qwen2_5_omni": // the thinker's text decoder (text chat)
		return LoadQwen25OmniThinkerLM(repo, dev, weightDT)
	case "phi3":
		return LoadPhi3FromHF(repo, dev, weightDT)
	case "glm", "glm4":
		return LoadGLMFromHF(repo, dev, weightDT)
	case "nemotron":
		return LoadNemotronFromHF(repo, dev, weightDT)
	case "mistral3", "ministral3", "ministral":
		return LoadMinistralFromHF(repo, dev, weightDT)
	case "llava", "llava_next":
		// LLaVA 1.5 / 1.6, Pixtral 12B: the text model (Llama / Mistral)
		// under language_model.*; the vision side is LoadLlavaFromHF's.
		return LoadMinistralFromHF(repo, dev, weightDT)
	case "granite", "granitemoehybrid":
		return LoadGraniteFromHF(repo, dev, weightDT)
	case "spark2_5":
		return LoadSparkFromHF(repo, dev, weightDT)
	case "llada":
		return LoadLLaDA(repo, dev, weightDT)
	case "k2_horizon": // Jais 3
		return LoadJais3FromHF(repo, dev, weightDT)
	case "apertus", "apertus1p5":
		return LoadApertusFromHF(repo, dev, weightDT)
	default:
		return nil, fmt.Errorf("LoadCausalLMFromHF: model_type %q not supported (llama, mistral, mixtral, qwen2, qwen3, qwen3_moe, mellum, sdar, phi3, glm, glm4, nemotron, mimo, granite, granitemoehybrid, mistral3, ministral3, spark2_5, k2_horizon, apertus, apertus1p5, smollm3, phi, starcoder2, stablelm, olmo2, mpt; gemma loads with LoadGemma3FromHF)", hf.ModelType)
	}
}

// EOSTokenIDs returns the end-of-sequence token ids for a repo, from
// generation_config.json when present (Llama-3 lists several: end_of_text,
// eom, eot) and config.json otherwise. Both accept an int or a list.
func EOSTokenIDs(repo string) ([]int64, error) {
	var ids []int64
	if p, err := hub.Download(repo, "main", "generation_config.json"); err == nil {
		if got, err := eosFromJSON(p); err == nil && len(got) > 0 {
			ids = got
		}
	}
	if len(ids) == 0 {
		p, err := hub.Download(repo, "main", "config.json")
		if err != nil {
			return nil, err
		}
		got, err := eosFromJSON(p)
		if err != nil {
			return nil, err
		}
		ids = got
	}
	return ids, nil
}

// BOSTokenID returns the token the HF tokenizer prepends to every encoding,
// if any. The authoritative signal is tokenizer.json's post_processor: a
// TemplateProcessing whose `single` template starts with a SpecialToken
// (Llama-3: <|begin_of_text|> = 128000). config.json's bos_token_id is NOT
// used — Qwen2 sets it to <|endoftext|> yet its tokenizer adds nothing, and
// prepending it degrades generation.
func BOSTokenID(repo string) (int64, bool) {
	p, err := hub.Download(repo, "main", "tokenizer.json")
	if err != nil {
		return 0, false
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return 0, false
	}
	var tj struct {
		AddedTokens []struct {
			ID      int64  `json:"id"`
			Content string `json:"content"`
		} `json:"added_tokens"`
		Model struct {
			Vocab map[string]int64 `json:"vocab"`
		} `json:"model"`
		PostProcessor json.RawMessage `json:"post_processor"`
	}
	if err := json.Unmarshal(raw, &tj); err != nil || len(tj.PostProcessor) == 0 {
		return 0, false
	}
	name, ok := leadingSpecialToken(tj.PostProcessor)
	if !ok {
		return 0, false
	}
	for _, at := range tj.AddedTokens {
		if at.Content == name {
			return at.ID, true
		}
	}
	if id, ok := tj.Model.Vocab[name]; ok {
		return id, true
	}
	return 0, false
}

// leadingSpecialToken walks a post_processor block (TemplateProcessing, or a
// Sequence containing one) and returns the special token that opens the
// `single` template, if the template starts with one.
func leadingSpecialToken(raw json.RawMessage) (string, bool) {
	var pp struct {
		Type       string            `json:"type"`
		Processors []json.RawMessage `json:"processors"`
		Single     []struct {
			SpecialToken *struct {
				ID string `json:"id"`
			} `json:"SpecialToken"`
		} `json:"single"`
	}
	if err := json.Unmarshal(raw, &pp); err != nil {
		return "", false
	}
	switch pp.Type {
	case "TemplateProcessing":
		if len(pp.Single) > 0 && pp.Single[0].SpecialToken != nil {
			return pp.Single[0].SpecialToken.ID, true
		}
	case "Sequence":
		for _, sub := range pp.Processors {
			if name, ok := leadingSpecialToken(sub); ok {
				return name, true
			}
		}
	}
	return "", false
}

func eosFromJSON(path string) ([]int64, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var hf struct {
		EOSTokenID json.RawMessage `json:"eos_token_id"`
	}
	if err := json.Unmarshal(raw, &hf); err != nil {
		return nil, err
	}
	if len(hf.EOSTokenID) == 0 {
		return nil, nil
	}
	var one int64
	if err := json.Unmarshal(hf.EOSTokenID, &one); err == nil {
		return []int64{one}, nil
	}
	var many []int64
	if err := json.Unmarshal(hf.EOSTokenID, &many); err != nil {
		return nil, fmt.Errorf("eos_token_id: %w", err)
	}
	return many, nil
}

// HFModelType returns config.json's model_type for a Hub repo (for a
// BlinkDL RWKV .pth file, or a folder holding one and no config.json,
// rwkv5 or rwkv6 from its tensor names).
func HFModelType(repo string) (string, error) {
	if file, ok := RWKVPth(repo); ok { // a BlinkDL .pth: no config.json
		return RWKVPthModelType(file)
	}
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return "", err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	var hf struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &hf); err != nil {
		return "", err
	}
	return hf.ModelType, nil
}

// textConfigJSON returns the text_config object of a multimodal wrapper
// config (mistral3, …) whose language-model fields are nested there, or
// raw itself when the top level already describes the decoder.
func textConfigJSON(raw []byte) []byte {
	var top struct {
		HiddenSize int             `json:"hidden_size"`
		TextConfig json.RawMessage `json:"text_config"`
	}
	if json.Unmarshal(raw, &top) == nil && top.HiddenSize == 0 && len(top.TextConfig) > 0 {
		return top.TextConfig
	}
	return raw
}

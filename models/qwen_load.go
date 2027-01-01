package models

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// loadSafetensorsAuto downloads either the single-file or sharded layout for
// a HF repo and returns the merged tensor map. Tensors are always loaded to
// CPU regardless of `dev`; the per-parameter copy step (copyExactCast) is
// what casts BF16→F32 and transfers to the target device. Loading to CPU
// avoids ever staging both the source dtype (BF16, ~2N bytes) and the F32
// model (~4N bytes) on the GPU at the same time, which OOMs even on a 16 GB
// card for 3B+ params.
func loadSafetensorsAuto(repo string) (map[string]*tensor.Tensor, error) {
	paths, err := hub.DownloadModelSafetensors(repo, "main")
	if err != nil {
		return nil, err
	}
	tensors, _, err := safetensors.LoadFiles(paths, device.CPU())
	return tensors, err
}

// qwenHFConfig is the subset of Qwen2's HuggingFace `config.json` we map.
type qwenHFConfig struct {
	VocabSize         int     `json:"vocab_size"`
	HiddenSize        int     `json:"hidden_size"`
	IntermediateSize  int     `json:"intermediate_size"`
	NumHiddenLayers   int     `json:"num_hidden_layers"`
	NumAttentionHeads int     `json:"num_attention_heads"`
	NumKeyValueHeads  int     `json:"num_key_value_heads"`
	HeadDim           int     `json:"head_dim"` // optional; defaults to hidden/heads
	MaxPositionEmbed  int     `json:"max_position_embeddings"`
	RopeTheta         float64 `json:"rope_theta"`
	RmsNormEps        float64 `json:"rms_norm_eps"`
	TieWordEmbed      bool    `json:"tie_word_embeddings"`
	PartialRotary     float64 `json:"partial_rotary_factor"` // Phi-4-mini 0.75
	AttentionBias     bool    `json:"attention_bias"`        // LLaMA-style flag
	ModelType         string  `json:"model_type"`
	// Qwen3-MoE
	NumExperts          int   `json:"num_experts"`
	NumLocalExperts     int   `json:"num_local_experts"` // same count, as transformers 5.21 serialises Mellum / Mixtral configs
	NumExpertsPerTok    int   `json:"num_experts_per_tok"`
	MoEIntermediateSize int   `json:"moe_intermediate_size"`
	NormTopKProb        bool  `json:"norm_topk_prob"`
	DecoderSparseStep   int   `json:"decoder_sparse_step"`
	MLPOnlyLayers       []int `json:"mlp_only_layers"`
	RopeParameters      *struct {
		RopeTheta    float64 `json:"rope_theta"`
		MRoPESection []int   `json:"mrope_section"` // Qwen3-VL text
	} `json:"rope_parameters"` // transformers ≥ 5 nests rope_theta here
	RopeScaling *struct {
		MRoPESection []int `json:"mrope_section"` // Qwen3-VL text, hub (transformers 4.57) layout
	} `json:"rope_scaling"`
	ImageTokenID int64           `json:"image_token_id"` // Qwen3-VL
	TextConfig   json.RawMessage `json:"text_config"`    // multimodal wrappers (qwen3_asr) nest the decoder config
}

// LoadQwen2FromHF downloads a pretrained Qwen2 model (e.g. `Qwen/Qwen2-0.5B-Instruct`,
// `Qwen/Qwen2.5-0.5B-Instruct`) and copies its weights into a fresh Llama
// at F32 weight dtype. The first run downloads ~1 GB into
// `~/.cache/huggingface/hub/`; subsequent runs reuse it.
func LoadQwen2FromHF(repo string, dev device.Device) (*Llama, error) {
	return loadQwen2(repo, dev, dtype.F32)
}

// LoadQwen2FromHFMixed loads Qwen2 with Linear / embedding weights kept at
// BF16 — half the GPU memory of the F32 path. Activations stay F32, so
// every non-matmul op (RMSNorm, softmax, RoPE, residuals) runs at full
// precision; only the GEMMs go through cublasGemmEx with BF16 inputs and
// F32 accumulate.
//
// On a 16 GB GPU this drops 3B-param models from ~12 GB to ~6 GB and lets
// 7B-class models fit too.
func LoadQwen2FromHFMixed(repo string, dev device.Device) (*Llama, error) {
	return loadQwen2(repo, dev, dtype.BF16)
}

func loadQwen2(repo string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	return loadQwen2Opts(repo, dev, weightDT, CausalLMOptions{})
}

func loadQwen2Opts(repo string, dev device.Device, weightDT dtype.DType, o CausalLMOptions) (*Llama, error) {
	cfg, err := fetchLlamaConfig(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	cfg.SkipInit = true // we're about to overwrite every weight from disk
	cfg.ExpertSlots = envExpertSlots()
	q4, err := fetchInt4Config(repo)
	if err != nil {
		return nil, err
	}
	if q4 != nil {
		cfg.LazyLinear = true // 4-bit / plain weights installed below; nothing allocated at full size
	}
	tensors, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadQwen2FromHF: %w", err)
	}
	enc, err := planEncoder(&cfg, tensors, o) // text-encoder use: trimmed / streamed
	if err != nil {
		return nil, err
	}
	if o.enabled() && q4 != nil {
		return nil, fmt.Errorf("LoadQwen2FromHF: encoder options with 4-bit weights are not supported")
	}
	fp8, err := prepareLlamaFP8(&cfg, tensors, weightDT) // FP8 linears: kept under 16-bit storage
	if err != nil {
		return nil, fmt.Errorf("LoadQwen2FromHF: %w", err)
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
			return nil, fmt.Errorf("LoadQwen2FromHF: %w", err)
		}
	}
	if err := mapHFToLlamaPrefix(llama, tensors, prefix); err != nil {
		return nil, err
	}
	if err := enc.finish(llama, tensors, prefix, fp8, dev, repo); err != nil {
		return nil, err
	}
	linkExpertStreams(llama)
	// MiMo-7B ships one multi-token-prediction layer: keep it as a draft
	// head for speculative decoding (the forward never uses it).
	if llama.MTP, err = loadMTPHead(llama, tensors, "model.mtp_layers.0."); err != nil {
		return nil, err
	}
	return llama, nil
}

func fetchQwenConfig(repo string) (LlamaConfig, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return LlamaConfig{}, fmt.Errorf("fetchQwenConfig: %w", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return LlamaConfig{}, err
	}
	raw = withTextDefaults(raw)
	var hf qwenHFConfig
	if err := json.Unmarshal(raw, &hf); err != nil {
		return LlamaConfig{}, fmt.Errorf("fetchQwenConfig: parse: %w", err)
	}
	if hf.HiddenSize == 0 && len(hf.TextConfig) > 0 {
		if err := json.Unmarshal(hf.TextConfig, &hf); err != nil {
			return LlamaConfig{}, fmt.Errorf("fetchQwenConfig: parse text_config: %w", err)
		}
	}
	if hf.RopeTheta == 0 && hf.RopeParameters != nil {
		hf.RopeTheta = hf.RopeParameters.RopeTheta
	}
	if hf.RmsNormEps == 0 {
		hf.RmsNormEps = 1e-6
	}
	if hf.RopeTheta == 0 {
		hf.RopeTheta = 10000
	}
	if hf.NumKeyValueHeads == 0 {
		hf.NumKeyValueHeads = hf.NumAttentionHeads
	}
	if hf.NumExperts == 0 {
		hf.NumExperts = hf.NumLocalExperts
	}
	var mropeSection []int
	var imageToken int64
	vl := hf.ModelType == "qwen3_vl_text" || hf.ModelType == "qwen3_vl_moe_text"
	vl25 := hf.ModelType == "qwen2_5_vl" || hf.ModelType == "qwen2_5_vl_text"
	if vl || vl25 {
		switch {
		case hf.RopeParameters != nil && len(hf.RopeParameters.MRoPESection) == 3:
			mropeSection = hf.RopeParameters.MRoPESection
		case hf.RopeScaling != nil && len(hf.RopeScaling.MRoPESection) == 3:
			mropeSection = hf.RopeScaling.MRoPESection
		}
		if mropeSection != nil {
			imageToken = hf.ImageTokenID
		}
	}
	if hf.ModelType == "qwen3_vl_moe_text" {
		hf.NormTopKProb = true // Qwen3VLMoeTextTopKRouter always renormalises the top-k
	}
	if hf.ModelType == "mixtral" {
		// MixtralTopKRouter: softmax over every expert in F32, top-k, the k
		// weights renormalised (the config has no norm_topk_prob); the
		// experts are intermediate_size wide.
		hf.NormTopKProb = true
		if hf.MoEIntermediateSize == 0 {
			hf.MoEIntermediateSize = hf.IntermediateSize
		}
	}
	headDim := hf.HeadDim
	if headDim == 0 {
		headDim = hf.HiddenSize / hf.NumAttentionHeads
	}
	// Qwen2 always carries Q/K/V bias regardless of the `attention_bias` flag;
	// LLaMA/Mistral do not. We pick by model_type. MiMo-7B (`mimo`) is Qwen2
	// plus multi-token-prediction layers that the forward pass never runs
	// (their `model.mtp_layers.*` weights are ignored here).
	qkvBias := hf.AttentionBias
	if hf.ModelType == "qwen2" || hf.ModelType == "qwen2_5" || hf.ModelType == "mimo" || hf.ModelType == "Dream" || vl25 {
		qkvBias = true
	}
	return LlamaConfig{
		VocabSize:           hf.VocabSize,
		HiddenSize:          hf.HiddenSize,
		IntermediateSize:    hf.IntermediateSize,
		NumLayers:           hf.NumHiddenLayers,
		NumHeads:            hf.NumAttentionHeads,
		NumKVHeads:          hf.NumKeyValueHeads,
		HeadDim:             headDim,
		MaxPosition:         hf.MaxPositionEmbed,
		RopeBase:            hf.RopeTheta,
		RmsEps:              hf.RmsNormEps,
		TieEmbed:            hf.TieWordEmbed,
		PartialRotary:       hf.PartialRotary,
		QKVBias:             qkvBias,
		QKNorm:              hf.ModelType == "qwen3" || hf.ModelType == "qwen3_moe" || hf.ModelType == "mellum" || hf.ModelType == "sdar" || hf.ModelType == "Emu3" || vl,
		NumExperts:          hf.NumExperts,
		NumExpertsPerTok:    hf.NumExpertsPerTok,
		MoEIntermediateSize: hf.MoEIntermediateSize,
		NormTopKProb:        hf.NormTopKProb,
		DecoderSparseStep:   hf.DecoderSparseStep,
		MLPOnlyLayers:       hf.MLPOnlyLayers,
		MRoPESection:        mropeSection,
		ImageTokenID:        imageToken,
		MRoPEContiguous:     vl25 && mropeSection != nil,
	}, nil
}

func mapHFToLlama(m *Llama, hf map[string]*tensor.Tensor) error {
	return mapHFToLlamaPrefix(m, hf, llamaHFPrefix(hf))
}

// llamaHFPrefix is the prefix of a HF Llama-family decoder's tensors:
// "model." for a causal LM, "" for a bare base model, "model.language_model."
// or "language_model." for the text model of a VLM.
func llamaHFPrefix(hf map[string]*tensor.Tensor) string {
	prefix := "model."
	if _, ok := hf["model.embed_tokens.weight"]; !ok {
		if _, ok := hf["embed_tokens.weight"]; ok {
			prefix = "" // a bare base model (Qwen3Model: a diffusion text encoder)
		} else if _, ok := hf["model.language_model.embed_tokens.weight"]; ok {
			prefix = "model.language_model." // the text model of a VLM (Qwen3-VL)
		} else if _, ok := hf["language_model.embed_tokens.weight"]; ok {
			prefix = "language_model." // the same saved without its LM head (Qwen3VLModel)
		}
	}
	return prefix
}

// mapHFToLlamaPrefix copies a HF Llama-family decoder whose tensors start
// with prefix ("model." for a plain LM, "model.language_model." inside a
// multimodal wrapper such as Qwen3-ASR). The LM head is read from
// "lm_head.weight" when untied.
func mapHFToLlamaPrefix(m *Llama, hf map[string]*tensor.Tensor, prefix string) error {
	if emb := prefix + "embed_tokens.weight"; hf[emb] != nil && hf[emb] == m.TokenEmb.Weight {
		delete(hf, emb) // the checkpoint's table itself (a streamed encoder's)
	} else if err := copyExactCast(m.TokenEmb.Weight, hf, emb); err != nil {
		return err
	}
	// Linear weights go through copyLinearW: 4-bit layers are already
	// installed, placeholders (4-bit loaders) take a cast-and-move.
	linDT := m.Cfg.WeightDType
	if linDT != dtype.BF16 {
		linDT = dtype.F32
	}
	dev := m.scaleDev // the model's device (the embedding may be in host memory)
	lin := func(l *nn.Linear, name string) error { return copyLinearW(l, hf, name, linDT, dev) }
	for i, blk := range m.Blocks {
		p := prefix + "layers." + strconv.Itoa(i) + "."
		if err := copyExactCast(blk.N1.Weight, hf, p+"input_layernorm.weight"); err != nil {
			return err
		}
		if err := lin(blk.QProj, p+"self_attn.q_proj.weight"); err != nil {
			return err
		}
		if err := lin(blk.KProj, p+"self_attn.k_proj.weight"); err != nil {
			return err
		}
		if err := lin(blk.VProj, p+"self_attn.v_proj.weight"); err != nil {
			return err
		}
		if err := lin(blk.OProj, p+"self_attn.o_proj.weight"); err != nil {
			return err
		}
		if m.Cfg.QKVBias {
			if err := copyExactCast(blk.QProj.B, hf, p+"self_attn.q_proj.bias"); err != nil {
				return err
			}
			if err := copyExactCast(blk.KProj.B, hf, p+"self_attn.k_proj.bias"); err != nil {
				return err
			}
			if err := copyExactCast(blk.VProj.B, hf, p+"self_attn.v_proj.bias"); err != nil {
				return err
			}
		}
		if blk.QNorm != nil {
			if err := copyExactCast(blk.QNorm.Weight, hf, p+"self_attn.q_norm.weight"); err != nil {
				return err
			}
			if err := copyExactCast(blk.KNorm.Weight, hf, p+"self_attn.k_norm.weight"); err != nil {
				return err
			}
		}
		if err := copyExactCast(blk.N2.Weight, hf, p+"post_attention_layernorm.weight"); err != nil {
			return err
		}
		if blk.MoE != nil {
			if blk.MoE.GateUpQ4 != nil { // 4-bit experts already installed: only the router
				router := p + "mlp.gate.weight"
				if _, ok := hf[router]; !ok {
					router = p + "mlp.router.weight"
				}
				if err := lin(blk.MoE.Gate, router); err != nil {
					return err
				}
				continue
			}
			if err := mapHFMoE(blk.MoE, hf, p+"mlp."); err != nil {
				return err
			}
			continue
		}
		if blk.GateProj != nil { // non-gated MLPs (Apertus) have up / down only
			if err := lin(blk.GateProj, p+"mlp.gate_proj.weight"); err != nil {
				return err
			}
		}
		if err := lin(blk.UpProj, p+"mlp.up_proj.weight"); err != nil {
			return err
		}
		if err := lin(blk.DownProj, p+"mlp.down_proj.weight"); err != nil {
			return err
		}
	}
	if err := copyExactCast(m.FinalNorm.Weight, hf, prefix+"norm.weight"); err != nil {
		return err
	}
	if !m.Cfg.TieEmbed && m.LMHead != nil {
		if _, ok := hf["lm_head.weight"]; !ok && prefix == "" {
			return nil // headless base model: only its hidden states are used
		}
		if err := lin(m.LMHead, "lm_head.weight"); err != nil {
			return err
		}
	}
	return nil
}

// copyExactCast copies hf[name] into dst, casting to dst's dtype when the
// source storage differs (e.g. HF Qwen2 ships BF16; the F32 path casts
// up, the mixed-precision path keeps BF16 verbatim). Source is on CPU,
// destination on whichever device the model lives on; CopyFrom streams the
// bytes directly so we don't allocate a transient on the destination.
//
// After a successful copy the entry is deleted from `hf` so its CPU buffer
// becomes eligible for GC.
func copyExactCast(dst *tensor.Tensor, hf map[string]*tensor.Tensor, name string) error {
	if err := copyExactCastKeep(dst, hf, name); err != nil {
		return err
	}
	delete(hf, name) // the mapped pages are no longer needed
	return nil
}

// copyExactCastKeep is copyExactCast leaving hf as it is, for loaders that
// read a tensor more than once (weights streamed per forward pass) or
// from several goroutines.
func copyExactCastKeep(dst *tensor.Tensor, hf map[string]*tensor.Tensor, name string) error {
	src, ok := hf[name]
	if !ok {
		return fmt.Errorf("HF Llama: missing tensor %q", name)
	}
	// Stable Diffusion stores Transformer2DModel's `proj_in`/`proj_out` and
	// old AutoencoderKL projections as Conv2d 1×1 — so HF ships shape
	// (out, in, 1, 1) where our Linear holds (out, in). Squeeze unit
	// trailing dims so the shapes match without forcing the model to use
	// Conv2d 1×1.
	if !dst.Shape().Equal(src.Shape()) {
		if reduced := squeezeTrailingOnes(src, dst.Rank()); reduced != nil {
			src = reduced
		}
	}
	if !dst.Shape().Equal(src.Shape()) {
		return fmt.Errorf("%s: shape mismatch (model %v, HF %v)", name, dst.Shape(), src.Shape())
	}
	if src.DType() != dst.DType() {
		castSrc, err := ops.Cast(src, dst.DType()) // on src.Device() — typically CPU
		if err != nil {
			return fmt.Errorf("%s: cast %v→%v: %w", name, src.DType(), dst.DType(), err)
		}
		src = castSrc
	}
	if err := dst.CopyFrom(src); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	return nil
}

// squeezeTrailingOnes reduces `t`'s rank down to `targetRank` by removing
// trailing unit dimensions, returning a reshaped view. Returns nil when the
// trailing dims aren't all 1 (caller falls back to the shape-mismatch error).
func squeezeTrailingOnes(t *tensor.Tensor, targetRank int) *tensor.Tensor {
	if t.Rank() <= targetRank {
		return nil
	}
	dims := t.Shape().Dims()
	for i := targetRank; i < len(dims); i++ {
		if dims[i] != 1 {
			return nil
		}
	}
	r, err := t.Reshape(dims[:targetRank]...)
	if err != nil {
		return nil
	}
	return r
}

// streamHFMoE attaches an ExpertStream reading experts from the (memory-
// mapped) checkpoint tensors in either layout mapHFMoE takes, cast to the
// router's dtype.
func streamHFMoE(m *nn.SparseMoE, hf map[string]*tensor.Tensor, p string) error {
	wdt, dev := m.Gate.W.DType(), m.Gate.W.Device()
	cast := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		var err error
		if t.DType() != wdt {
			if t, err = ops.Cast(t, wdt); err != nil {
				return nil, err
			}
		}
		return t.Contiguous()
	}
	var load func(e int) (*tensor.Tensor, *tensor.Tensor, error)
	if fgu, ok := hf[p+"experts.gate_up_proj"]; ok {
		fdn := hf[p+"experts.down_proj"]
		if fdn == nil || fgu.Rank() != 3 {
			return fmt.Errorf("streamHFMoE: %sexperts.gate_up_proj / down_proj", p)
		}
		delete(hf, p+"experts.gate_up_proj")
		delete(hf, p+"experts.down_proj")
		load = func(e int) (*tensor.Tensor, *tensor.Tensor, error) {
			gu, err := fgu.Narrow(0, e, 1)
			if err == nil {
				gu, err = gu.Contiguous()
			}
			if err == nil {
				gu, err = gu.Reshape(fgu.Dim(1), fgu.Dim(2))
			}
			if err == nil {
				gu, err = cast(gu)
			}
			if err != nil {
				return nil, nil, err
			}
			dn, err := fdn.Narrow(0, e, 1)
			if err == nil {
				dn, err = dn.Contiguous()
			}
			if err == nil {
				dn, err = dn.Reshape(fdn.Dim(1), fdn.Dim(2))
			}
			if err == nil {
				dn, err = cast(dn)
			}
			return gu, dn, err
		}
	} else {
		E := m.Gate.OutFeatures()
		type ex struct{ g, u, d *tensor.Tensor }
		exs := make([]ex, E)
		for e := range E {
			pe := p + "experts." + strconv.Itoa(e) + "."
			g, okG := hf[pe+"gate_proj.weight"]
			u, okU := hf[pe+"up_proj.weight"]
			d, okD := hf[pe+"down_proj.weight"]
			if !okG || !okU || !okD {
				return fmt.Errorf("streamHFMoE: expert %d tensors missing under %s", e, pe)
			}
			exs[e] = ex{g, u, d}
			for _, n := range []string{"gate_proj", "up_proj", "down_proj"} {
				delete(hf, pe+n+".weight")
			}
		}
		load = func(e int) (*tensor.Tensor, *tensor.Tensor, error) {
			gu, err := ops.Concat([]*tensor.Tensor{exs[e].g, exs[e].u}, 0)
			if err == nil {
				gu, err = cast(gu)
			}
			if err != nil {
				return nil, nil, err
			}
			dn, err := cast(exs[e].d)
			return gu, dn, err
		}
	}
	s, err := nn.NewExpertStream(m.StreamSlots, dev, load)
	if err != nil {
		return err
	}
	m.Stream = s
	return nil
}

// mapHFMoE fills an nn.SparseMoE from either HF expert layout:
//
//   - transformers ≥ 5 fused: `experts.gate_up_proj` (E, 2I, H),
//     `experts.down_proj` (E, H, I), router `router.weight` or `gate.weight`
//   - hub checkpoints: `gate.weight` (E, H) and per-expert
//     `experts.{e}.gate_proj|up_proj|down_proj.weight`
//
// Per-expert matrices are stacked into the fused layout with ops.Concat /
// ops.Stack on the CPU, then copied once to the model device.
func mapHFMoE(m *nn.SparseMoE, hf map[string]*tensor.Tensor, p string) error {
	routerName := p + "gate.weight"
	if _, ok := hf[routerName]; !ok {
		routerName = p + "router.weight"
	}
	if err := copyExactCast(m.Gate.W, hf, routerName); err != nil {
		return err
	}
	if m.StreamSlots > 0 {
		return streamHFMoE(m, hf, p)
	}
	if _, ok := hf[p+"experts.gate_up_proj"]; ok {
		if err := copyExactCast(m.GateUp, hf, p+"experts.gate_up_proj"); err != nil {
			return err
		}
		return copyExactCast(m.Down, hf, p+"experts.down_proj")
	}
	E := m.GateUp.Dim(0)
	gu := make([]*tensor.Tensor, E)
	dn := make([]*tensor.Tensor, E)
	for e := range E {
		pe := p + "experts." + strconv.Itoa(e) + "."
		g, okG := hf[pe+"gate_proj.weight"]
		u, okU := hf[pe+"up_proj.weight"]
		d, okD := hf[pe+"down_proj.weight"]
		if !okG || !okU || !okD {
			return fmt.Errorf("mapHFMoE: expert %d tensors missing under %s", e, pe)
		}
		cat, err := ops.Concat([]*tensor.Tensor{g, u}, 0)
		if err != nil {
			return err
		}
		gu[e], dn[e] = cat, d
		delete(hf, pe+"gate_proj.weight")
		delete(hf, pe+"up_proj.weight")
		delete(hf, pe+"down_proj.weight")
	}
	stackedGU, err := ops.Stack(gu, 0)
	if err != nil {
		return err
	}
	stackedDN, err := ops.Stack(dn, 0)
	if err != nil {
		return err
	}
	hf[p+"experts.gate_up_proj"] = stackedGU
	hf[p+"experts.down_proj"] = stackedDN
	if err := copyExactCast(m.GateUp, hf, p+"experts.gate_up_proj"); err != nil {
		return err
	}
	return copyExactCast(m.Down, hf, p+"experts.down_proj")
}

// envExpertSlots is LIGHT_EXPERT_SLOTS (0 when unset or invalid): the
// resident experts per MoE layer when streaming them from the checkpoint.
func envExpertSlots() int {
	n, err := strconv.Atoi(os.Getenv("LIGHT_EXPERT_SLOTS"))
	if err != nil || n < 0 {
		return 0
	}
	return n
}

// linkExpertStreams points each streamed MoE layer at the next one, so a
// decode step prefetches the next layer's predicted experts.
func linkExpertStreams(m *Llama) {
	var prev *nn.SparseMoE
	for _, b := range m.Blocks {
		if b.MoE == nil || b.MoE.Stream == nil {
			continue
		}
		if prev != nil {
			prev.Next = b.MoE
		}
		prev = b.MoE
	}
}

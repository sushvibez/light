package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"light/device"
	"light/dtype"
	"light/hub"
	"light/nn"
	"light/ops"
	"light/tensor"
)

// Decoder families from Candle's model list that run on the Llama forward
// with LlamaConfig switches (SmolLM3 goes through loadLlama3: it is Llama
// plus NoPE layers):
//
//   - phi (phi-1, phi-1.5, phi-2): LayerNorm, parallel attention + MLP on one
//     norm, partial rotary, dense gelu_new MLP, biases on every projection and
//     the LM head, optional qk_layernorm;
//   - gemma (v1): GeGLU (tanh GELU), embeddings × √D, (1 + w) RMSNorm, tied head;
//   - starcoder2: LayerNorm with bias, dense GELU-tanh MLP, use_bias on every
//     projection, sliding window;
//   - stablelm (StableLM 2): LayerNorm, partial rotary, qkv bias, optional
//     per-head qk LayerNorm and parallel residual;
//   - olmo2: no pre-norms, RMSNorm on the attention / MLP outputs, q / k
//     RMSNorm over the whole projection;
//   - mpt: ALiBi (no RoPE), bias-free LayerNorm, fused Wqkv, exact-GELU
//     dense MLP, clip_qkv, tied head.

// candleHFConfig holds the config.json fields these families add to what
// fetchLlamaConfig reads.
type candleHFConfig struct {
	ModelType           string          `json:"model_type"`
	HiddenSize          int             `json:"hidden_size"`
	LayerNormEps        *float64        `json:"layer_norm_eps"`
	NormEpsilon         *float64        `json:"norm_epsilon"`
	RmsNormEps          *float64        `json:"rms_norm_eps"`
	HiddenAct           string          `json:"hidden_act"`
	TieWordEmbeddings   *bool           `json:"tie_word_embeddings"`
	PartialRotary       *float64        `json:"partial_rotary_factor"`
	RopeParameters      json.RawMessage `json:"rope_parameters"`
	QKLayerNorm         bool            `json:"qk_layernorm"`
	UseQKVBias          bool            `json:"use_qkv_bias"`
	UseParallelResidual bool            `json:"use_parallel_residual"`
	UseBias             *bool           `json:"use_bias"`
	MLPBias             bool            `json:"mlp_bias"`

	// MPT
	VocabSize        int      `json:"vocab_size"`
	DModel           int      `json:"d_model"`
	NHeads           int      `json:"n_heads"`
	NLayers          int      `json:"n_layers"`
	ExpansionRatio   float64  `json:"expansion_ratio"`
	MaxSeqLen        int      `json:"max_seq_len"`
	LayerNormEpsilon *float64 `json:"layer_norm_epsilon"`
	AttnConfig       *struct {
		Alibi        bool     `json:"alibi"`
		AlibiBiasMax float64  `json:"alibi_bias_max"`
		ClipQKV      *float64 `json:"clip_qkv"`
		SoftmaxScale *float64 `json:"softmax_scale"`
		QKLn         bool     `json:"qk_ln"`
		AttnType     string   `json:"attn_type"`
	} `json:"attn_config"`
}

// partialRotary is partial_rotary_factor, top-level (older configs) or in
// rope_parameters (transformers ≥ 5), def when absent.
func (hf *candleHFConfig) partialRotary(def float64) float64 {
	if hf.PartialRotary != nil {
		return *hf.PartialRotary
	}
	var rp struct {
		PartialRotary *float64 `json:"partial_rotary_factor"`
	}
	if len(hf.RopeParameters) > 0 && json.Unmarshal(hf.RopeParameters, &rp) == nil && rp.PartialRotary != nil {
		return *rp.PartialRotary
	}
	return def
}

func firstFloat(def float64, vs ...*float64) float64 {
	for _, v := range vs {
		if v != nil {
			return *v
		}
	}
	return def
}

// denseAct maps a hidden_act to LlamaConfig.DenseMLP.
func denseAct(act, def string) (string, error) {
	if act == "" {
		act = def
	}
	switch act {
	case "gelu_new", "gelu_pytorch_tanh", "gelu_tanh":
		return "gelu_tanh", nil
	case "gelu":
		return "gelu", nil
	}
	return "", fmt.Errorf("hidden_act %q not supported (gelu, gelu_new, gelu_pytorch_tanh)", act)
}

// fetchCandleFamilyConfig maps a phi / gemma / starcoder2 / stablelm /
// olmo2 / mpt config.json onto LlamaConfig.
func fetchCandleFamilyConfig(repo, modelType string) (LlamaConfig, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return LlamaConfig{}, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return LlamaConfig{}, err
	}
	var hf candleHFConfig
	if err := json.Unmarshal(raw, &hf); err != nil {
		return LlamaConfig{}, fmt.Errorf("%s config: %w", modelType, err)
	}
	if modelType == "mpt" {
		return mptConfig(&hf)
	}
	cfg, err := fetchLlamaConfig(repo)
	if err != nil {
		return LlamaConfig{}, err
	}
	tie := func(def bool) bool {
		if hf.TieWordEmbeddings != nil {
			return *hf.TieWordEmbeddings
		}
		return def
	}
	switch modelType {
	case "phi":
		if cfg.DenseMLP, err = denseAct(hf.HiddenAct, "gelu_new"); err != nil {
			return LlamaConfig{}, fmt.Errorf("phi: %w", err)
		}
		cfg.RmsEps = firstFloat(1e-5, hf.LayerNormEps)
		cfg.LayerNorm, cfg.ParallelBlock = true, true
		cfg.QKVBias, cfg.OBias, cfg.MLPBias = true, true, true
		cfg.PartialRotary = hf.partialRotary(0.5)
		cfg.QKLayerNorm = hf.QKLayerNorm
		cfg.TieEmbed = tie(false)
		cfg.LMHeadBias = !cfg.TieEmbed
	case "gemma":
		switch hf.HiddenAct {
		case "", "gelu", "gelu_pytorch_tanh", "gelu_new", "gelu_tanh": // transformers maps the legacy "gelu" to tanh
		default:
			return LlamaConfig{}, fmt.Errorf("gemma: hidden_act %q not supported", hf.HiddenAct)
		}
		cfg.GELUTanhMLP = true
		cfg.RmsEps = firstFloat(1e-6, hf.RmsNormEps)
		cfg.EmbedMultiplier = math.Sqrt(float64(cfg.HiddenSize))
		cfg.TieEmbed = tie(true)
	case "starcoder2":
		if cfg.DenseMLP, err = denseAct(hf.HiddenAct, "gelu_pytorch_tanh"); err != nil {
			return LlamaConfig{}, fmt.Errorf("starcoder2: %w", err)
		}
		cfg.RmsEps = firstFloat(1e-5, hf.NormEpsilon)
		cfg.LayerNorm = true
		bias := hf.UseBias == nil || *hf.UseBias
		cfg.QKVBias, cfg.OBias, cfg.MLPBias = bias, bias, bias
		cfg.TieEmbed = tie(true)
	case "stablelm":
		if a := hf.HiddenAct; a != "" && a != "silu" {
			return LlamaConfig{}, fmt.Errorf("stablelm: hidden_act %q not supported (silu)", a)
		}
		cfg.RmsEps = firstFloat(1e-5, hf.LayerNormEps)
		cfg.LayerNorm = true
		cfg.PartialRotary = hf.partialRotary(0.25)
		cfg.QKVBias = hf.UseQKVBias
		cfg.QKLayerNorm, cfg.QKHeadNorm = hf.QKLayerNorm, hf.QKLayerNorm
		cfg.ParallelBlock = hf.UseParallelResidual
		cfg.TieEmbed = tie(false)
	case "olmo2":
		if a := hf.HiddenAct; a != "" && a != "silu" {
			return LlamaConfig{}, fmt.Errorf("olmo2: hidden_act %q not supported (silu)", a)
		}
		cfg.RmsEps = firstFloat(1e-5, hf.RmsNormEps)
		cfg.NoPreNorm, cfg.PostNorms = true, true
		cfg.QKNorm, cfg.QKNormFull = true, true
		cfg.TieEmbed = tie(false)
	default:
		return LlamaConfig{}, fmt.Errorf("model_type %q is not a Candle-list family", modelType)
	}
	if hf.MLPBias {
		cfg.MLPBias = true
	}
	return cfg, nil
}

func mptConfig(hf *candleHFConfig) (LlamaConfig, error) {
	ac := hf.AttnConfig
	if ac == nil || !ac.Alibi {
		return LlamaConfig{}, fmt.Errorf("mpt: only ALiBi checkpoints are supported (attn_config.alibi)")
	}
	if ac.QKLn {
		return LlamaConfig{}, fmt.Errorf("mpt: attn_config.qk_ln not supported")
	}
	if t := ac.AttnType; t != "" && t != "multihead_attention" {
		return LlamaConfig{}, fmt.Errorf("mpt: attn_type %q not supported", t)
	}
	if r := hf.ExpansionRatio; r != 0 && r != 4 {
		return LlamaConfig{}, fmt.Errorf("mpt: expansion_ratio %v (transformers' MptMLP is 4·d_model)", r)
	}
	if hf.NHeads <= 0 || hf.DModel%hf.NHeads != 0 {
		return LlamaConfig{}, fmt.Errorf("mpt: d_model %d not divisible by n_heads %d", hf.DModel, hf.NHeads)
	}
	D := hf.DModel
	cfg := LlamaConfig{
		VocabSize: hf.VocabSize, HiddenSize: D, IntermediateSize: 4 * D,
		NumLayers: hf.NLayers, NumHeads: hf.NHeads, NumKVHeads: hf.NHeads, HeadDim: D / hf.NHeads,
		MaxPosition: hf.MaxSeqLen, RopeBase: 10000, RmsEps: firstFloat(1e-5, hf.LayerNormEpsilon),
		TieEmbed: true, LayerNorm: true, DenseMLP: "gelu",
		Alibi: true, AlibiBiasMax: ac.AlibiBiasMax,
	}
	if cfg.MaxPosition == 0 {
		cfg.MaxPosition = 2048
	}
	if ac.ClipQKV != nil {
		cfg.ClipQKV = *ac.ClipQKV
	}
	if ac.SoftmaxScale != nil {
		cfg.AttnScale = *ac.SoftmaxScale
	}
	return cfg, nil
}

// loadCandleFamily loads a phi / gemma / starcoder2 / stablelm / olmo2 /
// mpt checkpoint (an HF repo or a local directory) as a *Llama. weightDT is
// dtype.F32 or dtype.BF16.
func loadCandleFamily(repo, modelType string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	cfg, err := fetchCandleFamilyConfig(repo, modelType)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	cfg.SkipInit = true
	if modelType == "gemma" && weightDT == dtype.BF16 {
		// transformers' normalizer is √D as a BF16 tensor
		cfg.EmbedMultiplier = float64(bf16RoundF32(float32(cfg.EmbedMultiplier)))
	}
	hf, err := loadCheckpointTensors(repo)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", modelType, err)
	}
	if err := canonicalCandleNames(hf, modelType, cfg); err != nil {
		return nil, err
	}
	if !cfg.TieEmbed {
		if _, ok := hf["lm_head.weight"]; !ok {
			cfg.TieEmbed, cfg.LMHeadBias = true, false
		}
	}
	m, err := NewLlama(cfg, dev)
	if err != nil {
		return nil, err
	}
	if err := mapCandleFamily(m, hf); err != nil {
		return nil, fmt.Errorf("%s: %w", modelType, err)
	}
	return m, nil
}

// canonicalCandleNames renames a family's tensors to the Llama layout
// mapCandleFamily reads (model.layers.N.{self_attn,mlp}.*_proj,
// input_layernorm, post_attention_layernorm, model.norm), splits MPT's fused
// Wqkv and stores Gemma's RMSNorm gains as 1 + w (in F32).
func canonicalCandleNames(hf map[string]*tensor.Tensor, modelType string, cfg LlamaConfig) error {
	var repl []string
	switch modelType {
	case "phi":
		repl = []string{".self_attn.dense.", ".self_attn.o_proj.", ".mlp.fc1.", ".mlp.up_proj.", ".mlp.fc2.", ".mlp.down_proj.",
			"model.final_layernorm.", "model.norm."}
	case "starcoder2":
		repl = []string{".mlp.c_fc.", ".mlp.up_proj.", ".mlp.c_proj.", ".mlp.down_proj."}
	case "mpt":
		repl = []string{"transformer.blocks.", "model.layers.", "transformer.wte.", "model.embed_tokens.",
			"transformer.norm_f.", "model.norm.", ".norm_1.", ".input_layernorm.", ".norm_2.", ".post_attention_layernorm.",
			".attn.out_proj.", ".self_attn.o_proj.", ".ffn.", ".mlp."}
	}
	if len(repl) > 0 {
		r := strings.NewReplacer(repl...)
		for k, v := range hf {
			if n := r.Replace(k); n != k {
				delete(hf, k)
				hf[n] = v
			}
		}
	}
	if modelType == "mpt" {
		D := cfg.HiddenSize
		for i := range cfg.NumLayers {
			p := "model.layers." + strconv.Itoa(i) + "."
			w, ok := hf[p+"attn.Wqkv.weight"]
			if !ok {
				return fmt.Errorf("mpt: missing tensor %q", p+"attn.Wqkv.weight")
			}
			if w.Rank() != 2 || w.Dim(0) != 3*D {
				return fmt.Errorf("mpt: %sattn.Wqkv.weight shape %v, want (%d, %d)", p, w.Shape(), 3*D, D)
			}
			for j, n := range []string{"q_proj", "k_proj", "v_proj"} {
				part, err := w.Narrow(0, j*D, D)
				if err != nil {
					return err
				}
				if hf[p+"self_attn."+n+".weight"], err = part.Contiguous(); err != nil {
					return err
				}
			}
			delete(hf, p+"attn.Wqkv.weight")
		}
	}
	if modelType == "gemma" {
		for k, v := range hf {
			if !strings.HasSuffix(k, "layernorm.weight") && k != "model.norm.weight" {
				continue
			}
			w, err := ops.Cast(v, dtype.F32)
			if err != nil {
				return err
			}
			one, err := tensor.New([]float32{1}, []int{1}, w.Device())
			if err != nil {
				return err
			}
			if hf[k], err = ops.Add(w, one); err != nil {
				return err
			}
		}
	}
	return nil
}

// mapCandleFamily copies the canonical tensors into m; a LayerNorm whose
// bias the checkpoint lacks (MPT) keeps its zero bias.
func mapCandleFamily(m *Llama, hf map[string]*tensor.Tensor) error {
	cfg := m.Cfg
	cp := func(dst *tensor.Tensor, name string) error { return copyExactCast(dst, hf, name) }
	lin := func(l *nn.Linear, name string) error {
		if err := cp(l.W, name+".weight"); err != nil {
			return err
		}
		if l.B != nil {
			return cp(l.B, name+".bias")
		}
		return nil
	}
	ln := func(l *nn.LayerNorm, name string) error {
		if err := cp(l.Gamma, name+".weight"); err != nil {
			return err
		}
		if _, ok := hf[name+".bias"]; ok {
			return cp(l.Beta, name+".bias")
		}
		return nil
	}
	norm := func(r *nn.RMSNorm, l *nn.LayerNorm, name string) error {
		if l != nil {
			return ln(l, name)
		}
		return cp(r.Weight, name+".weight")
	}
	// headW stacks StableLM's per-head norm weights (name.norms.H.weight)
	// into dst (1, H, 1, HD).
	headW := func(dst *tensor.Tensor, name string) error {
		H, HD := dst.Dim(1), dst.Dim(3)
		data := make([]float32, 0, H*HD)
		for h := range H {
			k := name + ".norms." + strconv.Itoa(h) + ".weight"
			src, ok := hf[k]
			if !ok {
				return fmt.Errorf("missing tensor %q", k)
			}
			s32, err := ops.Cast(src, dtype.F32)
			if err != nil {
				return err
			}
			if s32, err = s32.Contiguous(); err != nil {
				return err
			}
			if s32.NumElements() != HD {
				return fmt.Errorf("%s: %d values, want %d", k, s32.NumElements(), HD)
			}
			data = append(data, tensor.MustSlice[float32](s32)...)
			delete(hf, k)
		}
		st, err := tensor.New(data, []int{1, H, 1, HD}, device.CPU())
		if err != nil {
			return err
		}
		hf[name+".stacked"] = st
		return cp(dst, name+".stacked")
	}
	if err := cp(m.TokenEmb.Weight, "model.embed_tokens.weight"); err != nil {
		return err
	}
	for i, b := range m.Blocks {
		p := "model.layers." + strconv.Itoa(i) + "."
		if cfg.NoPreNorm {
			if err := cp(b.PostAttnNorm.Weight, p+"post_attention_layernorm.weight"); err != nil {
				return err
			}
			if err := cp(b.PostMLPNorm.Weight, p+"post_feedforward_layernorm.weight"); err != nil {
				return err
			}
		} else {
			if err := norm(b.N1, b.LN1, p+"input_layernorm"); err != nil {
				return err
			}
			if !cfg.ParallelBlock {
				if err := norm(b.N2, b.LN2, p+"post_attention_layernorm"); err != nil {
					return err
				}
			}
		}
		for _, pr := range []struct {
			l    *nn.Linear
			name string
		}{{b.QProj, "self_attn.q_proj"}, {b.KProj, "self_attn.k_proj"}, {b.VProj, "self_attn.v_proj"}, {b.OProj, "self_attn.o_proj"},
			{b.GateProj, "mlp.gate_proj"}, {b.UpProj, "mlp.up_proj"}, {b.DownProj, "mlp.down_proj"}} {
			if pr.l == nil {
				continue
			}
			if err := lin(pr.l, p+pr.name); err != nil {
				return err
			}
		}
		if b.QNorm != nil {
			if err := cp(b.QNorm.Weight, p+"self_attn.q_norm.weight"); err != nil {
				return err
			}
			if err := cp(b.KNorm.Weight, p+"self_attn.k_norm.weight"); err != nil {
				return err
			}
		}
		if b.QHeadW != nil {
			if err := headW(b.QHeadW, p+"self_attn.q_layernorm"); err != nil {
				return err
			}
			if err := headW(b.KHeadW, p+"self_attn.k_layernorm"); err != nil {
				return err
			}
		} else if b.QLN != nil {
			if err := ln(b.QLN, p+"self_attn.q_layernorm"); err != nil {
				return err
			}
			if err := ln(b.KLN, p+"self_attn.k_layernorm"); err != nil {
				return err
			}
		}
	}
	if err := norm(m.FinalNorm, m.FinalLN, "model.norm"); err != nil {
		return err
	}
	if !cfg.TieEmbed {
		return lin(m.LMHead, "lm_head")
	}
	return nil
}

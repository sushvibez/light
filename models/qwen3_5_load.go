package models

import (
	"encoding/json"
	"fmt"
	"os"
	"runtime"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// qwen35HFConfig is the text part of a qwen3_5 / qwen3_5_text config.json.
// Multimodal checkpoints (Qwen3_5ForConditionalGeneration, the published
// Qwen3.5 / 3.8 repos) nest it under text_config.
type qwen35HFConfig struct {
	ModelType            string   `json:"model_type"`
	VocabSize            int      `json:"vocab_size"`
	HiddenSize           int      `json:"hidden_size"`
	IntermediateSize     int      `json:"intermediate_size"`
	NumHiddenLayers      int      `json:"num_hidden_layers"`
	LayerTypes           []string `json:"layer_types"`
	FullAttnInterval     int      `json:"full_attention_interval"`
	NumAttentionHeads    int      `json:"num_attention_heads"`
	NumKeyValueHeads     int      `json:"num_key_value_heads"`
	HeadDim              int      `json:"head_dim"`
	AttnOutputGate       *bool    `json:"attn_output_gate"`
	LinearNumKeyHeads    int      `json:"linear_num_key_heads"`
	LinearNumValueHeads  int      `json:"linear_num_value_heads"`
	LinearKeyHeadDim     int      `json:"linear_key_head_dim"`
	LinearValueHeadDim   int      `json:"linear_value_head_dim"`
	LinearConvKernelDim  int      `json:"linear_conv_kernel_dim"`
	RmsNormEps           float64  `json:"rms_norm_eps"`
	MaxPositionEmbedding int      `json:"max_position_embeddings"`
	TieWordEmbeddings    *bool    `json:"tie_word_embeddings"`
	PartialRotaryFactor  float64  `json:"partial_rotary_factor"`
	RopeTheta            float64  `json:"rope_theta"`
	RopeParameters       *struct {
		RopeTheta           float64 `json:"rope_theta"`
		PartialRotaryFactor float64 `json:"partial_rotary_factor"`
		RopeType            string  `json:"rope_type"`
		MRoPESection        []int   `json:"mrope_section"`
		MRoPEInterleaved    bool    `json:"mrope_interleaved"`
	} `json:"rope_parameters"`
	// qwen3_5_moe: routed experts plus a gated shared expert.
	NumExperts                   int `json:"num_experts"`
	NumExpertsPerTok             int `json:"num_experts_per_tok"`
	MoEIntermediateSize          int `json:"moe_intermediate_size"`
	SharedExpertIntermediateSize int `json:"shared_expert_intermediate_size"`
	qwen4HFConfig
	MTPNumHiddenLayers        int             `json:"mtp_num_hidden_layers"`
	MTPUseDedicatedEmbeddings bool            `json:"mtp_use_dedicated_embeddings"`
	ImageTokenID              int64           `json:"image_token_id"`
	TextConfig                json.RawMessage `json:"text_config"`
	// Fine-grained FP8 checkpoints (Qwen/Qwen3.5-27B-FP8): F8E4M3 weights
	// with a per-block `weight_scale_inv`; MLX checkpoints: affine
	// quantization (see mlxQuant), also under `quantization`. Top level,
	// not in text_config.
	QuantizationConfig json.RawMessage `json:"quantization_config"`
	Quantization       json.RawMessage `json:"quantization"`
}

// fetchQwen35Config reads config.json (descending into text_config) into a
// Qwen35Config.
func fetchQwen35Config(repo string) (Qwen35Config, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return Qwen35Config{}, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return Qwen35Config{}, err
	}
	return parseQwen35Config(raw)
}

// parseQwen35Config reads a qwen3_5 config.json (or its text_config).
func parseQwen35Config(raw []byte) (Qwen35Config, error) {
	var top, hf qwen35HFConfig
	if err := json.Unmarshal(raw, &top); err != nil {
		return Qwen35Config{}, fmt.Errorf("qwen3.5 config: %w", err)
	}
	hf = top
	if len(top.TextConfig) > 0 {
		hf = qwen35HFConfig{}
		if err := json.Unmarshal(top.TextConfig, &hf); err != nil {
			return Qwen35Config{}, fmt.Errorf("qwen3.5 text_config: %w", err)
		}
	}
	tie := false
	switch {
	case hf.TieWordEmbeddings != nil:
		tie = *hf.TieWordEmbeddings
	case top.TieWordEmbeddings != nil:
		tie = *top.TieWordEmbeddings
	}
	theta, partial := hf.RopeTheta, hf.PartialRotaryFactor
	var mropeSection []int
	if rp := hf.RopeParameters; rp != nil {
		if len(rp.MRoPESection) > 0 && !rp.MRoPEInterleaved {
			return Qwen35Config{}, fmt.Errorf("qwen3.5: chunked (non-interleaved) MRoPE not supported")
		}
		mropeSection = rp.MRoPESection
		if rp.RopeType != "" && rp.RopeType != "default" {
			return Qwen35Config{}, fmt.Errorf("qwen3.5: rope_type %q not supported", rp.RopeType)
		}
		if rp.RopeTheta > 0 {
			theta = rp.RopeTheta
		}
		if rp.PartialRotaryFactor > 0 {
			partial = rp.PartialRotaryFactor
		}
	}
	if theta == 0 {
		theta = 10000
	}
	n := hf.NumHiddenLayers
	linear := make([]bool, n)
	switch {
	case len(hf.LayerTypes) == n:
		for i, t := range hf.LayerTypes {
			switch t {
			case "linear_attention":
				linear[i] = true
			case "full_attention", "indexed_attention": // Qwen4's: Qwen4Config says whether it is indexed
			default:
				return Qwen35Config{}, fmt.Errorf("qwen3.5: layer %d type %q not supported", i, t)
			}
		}
	case hf.FullAttnInterval > 0:
		for i := range linear {
			linear[i] = (i+1)%hf.FullAttnInterval != 0
		}
	default:
		// Qwen3_5TextConfig's default: full attention every 4th layer.
		for i := range linear {
			linear[i] = (i+1)%4 != 0
		}
	}
	gate := hf.AttnOutputGate == nil || *hf.AttnOutputGate
	eps := hf.RmsNormEps
	if eps == 0 {
		eps = 1e-6
	}
	conv := hf.LinearConvKernelDim
	if conv == 0 {
		conv = 4
	}
	var fp8Block [2]int
	qraw := top.Quantization
	if len(qraw) == 0 {
		qraw = top.QuantizationConfig
	}
	mlxQ, err := parseMLXQuant(qraw)
	if err != nil {
		return Qwen35Config{}, err
	}
	modelopt, err := parseModelOpt(top.QuantizationConfig)
	if err != nil {
		return Qwen35Config{}, fmt.Errorf("qwen3.5: %w", err)
	}
	fp8Channel := false
	if len(top.QuantizationConfig) > 0 && mlxQ == nil && !modelopt {
		var q struct {
			QuantMethod     string `json:"quant_method"`
			WeightBlockSize []int  `json:"weight_block_size"`
		}
		if err := json.Unmarshal(top.QuantizationConfig, &q); err != nil {
			return Qwen35Config{}, fmt.Errorf("qwen3.5 quantization_config: %w", err)
		}
		if q.QuantMethod == "compressed-tensors" {
			if err := checkCompressedFP8Channel(top.QuantizationConfig); err != nil {
				return Qwen35Config{}, fmt.Errorf("qwen3.5: %w", err)
			}
			fp8Channel = true
		} else if q.QuantMethod != "fp8" || len(q.WeightBlockSize) != 2 {
			return Qwen35Config{}, fmt.Errorf("qwen3.5: quantization %q (block %v) not supported; fp8 with a 2-D weight_block_size, or MLX affine, is", q.QuantMethod, q.WeightBlockSize)
		}
		if !fp8Channel {
			fp8Block = [2]int{q.WeightBlockSize[0], q.WeightBlockSize[1]}
		}
	}
	inter := hf.IntermediateSize
	if hf.NumExperts > 0 {
		inter = hf.SharedExpertIntermediateSize
	}
	q4, err := hf.qwen4(hf.ModelType, n, linear, hf.HiddenSize)
	if err != nil {
		return Qwen35Config{}, err
	}
	return Qwen35Config{
		Qwen4:     q4,
		VocabSize: hf.VocabSize, HiddenSize: hf.HiddenSize, IntermediateSize: inter,
		NumExperts: hf.NumExperts, MoETopK: hf.NumExpertsPerTok, MoEIntermediate: hf.MoEIntermediateSize, mlx: mlxQ,
		NumLayers: n, LinearLayers: linear,
		NumHeads: hf.NumAttentionHeads, NumKVHeads: hf.NumKeyValueHeads, HeadDim: hf.HeadDim,
		PartialRotary: partial, RopeBase: theta, AttnOutputGate: gate,
		LinearKHeads: hf.LinearNumKeyHeads, LinearVHeads: hf.LinearNumValueHeads,
		LinearKDim: hf.LinearKeyHeadDim, LinearVDim: hf.LinearValueHeadDim, ConvKernel: conv,
		RmsEps: eps, MaxPosition: hf.MaxPositionEmbedding, TieEmbed: tie,
		fp8Block: fp8Block, fp8Channel: fp8Channel, nvfp4: modelopt, MRoPESection: mropeSection, ImageTokenID: top.ImageTokenID,
		MTPLayers: hf.MTPNumHiddenLayers, mtpOwnEmbedding: hf.MTPUseDedicatedEmbeddings,
	}, nil
}

// LoadQwen35FromHF loads the text model of a qwen3_5, qwen3_5_moe, qwen4_moe
// or qwen4_exp checkpoint (Hub repo or local directory), e.g.
// `Qwen/Qwen3.5-0.8B` (Qwen4: safetensors in BF16 or FP8, not MLX). The
// vision tower (`model.visual.*`) and the multi-token-prediction head
// (`mtp.*`, see LoadMTP) are not loaded. weightDT is dtype.F32 or dtype.BF16: the
// activation dtype, and the storage dtype of every weight except those of
// a fine-grained FP8 checkpoint (`quant_method: fp8`, e.g.
// Qwen/Qwen3.5-27B-FP8), whose projections stay F8E4M3 with their
// per-block scales (nn.Linear.WBlockScale) and are expanded to weightDT one
// matmul at a time, and those of an MLX affine-quantized checkpoint
// (`language_model.*` tensors, e.g. Edge0/Edge0-35B-A3B-preview), whose
// 4-bit modules stay packed (quant.Int4) and whose other widths and the
// embedding are expanded at load. LIGHT_EXPERT_SLOTS streams the routed
// experts; a LoRA adapter next to the weights (see findLoRA) is applied as
// a side path.
func LoadQwen35FromHF(repo string, dev device.Device, weightDT dtype.DType) (*Qwen35, error) {
	return LoadQwen35FromHFWith(repo, dev, weightDT, Qwen35LoadOptions{})
}

// Qwen35LoadOptions adjusts LoadQwen35FromHFWith.
type Qwen35LoadOptions struct {
	// HostEmbedding keeps a dense token embedding in host memory (the
	// mapped checkpoint table itself when its dtype is kept) under a device
	// model: lookups gather the rows there and ship only them (see
	// nn.Embedding). For callers that use the backbone's hidden states
	// only (Jeveration): a tied LM head shares the host table and cannot
	// run on the device. Saves uploading the table (1.3 GB on Qwen3.5-4B).
	HostEmbedding bool
}

// LoadQwen35FromHFWith is LoadQwen35FromHF with options.
func LoadQwen35FromHFWith(repo string, dev device.Device, weightDT dtype.DType, o Qwen35LoadOptions) (*Qwen35, error) {
	cfg, err := fetchQwen35Config(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	cfg.lazyWeights = true // Linears and the embedding are installed below, at their final dtype
	cfg.ExpertSlots = envExpertSlots()
	paths, err := hub.DownloadModelSafetensors(repo, "main")
	if err != nil {
		return nil, fmt.Errorf("LoadQwen35FromHF: %w", err)
	}
	hf, meta, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("LoadQwen35FromHF: %w", err)
	}
	if cfg.Qwen4 != nil && (cfg.mlx != nil || meta["format"] == "mlx") {
		return nil, fmt.Errorf("LoadQwen35FromHF: %s: MLX checkpoints of Qwen4 are not supported", repo)
	}
	prefix, found := "", false
	// "": a bare Qwen3_5TextModel (a pipeline's text encoder, e.g. IFM/PAN2), no LM head;
	// "language_model.": a bare Qwen3_5Model (MOSS-Image's), also without one.
	for _, p := range []string{"model.language_model.", "language_model.model.", "language_model.", "model.", ""} {
		if _, ok := hf[p+"embed_tokens.weight"]; ok {
			prefix, found = p, true
			break
		}
	}
	if !found {
		return nil, fmt.Errorf("LoadQwen35FromHF: no embed_tokens.weight under model., model.language_model., language_model.model., language_model. or the top level")
	}
	m, err := loadQwen35Tensors(cfg, hf, meta, prefix, dev, o)
	if err != nil {
		return nil, err
	}
	if err := applyQwen35LoRA(m, repo, dev); err != nil {
		return nil, err
	}
	if cfg.Qwen4 != nil {
		if err := qwen4AllRead(hf); err != nil {
			return nil, err
		}
		if device.IsCUDA(dev) {
			m.placeQwen4Ngrams(dev)
		}
	}
	return m, nil
}

// loadQwen35Tensors builds the model of cfg from Hub-layout tensors whose
// names start with prefix (consumed as they are read); prefix "" or
// "language_model." without a head tensor and untied means no LM head.
func loadQwen35Tensors(cfg Qwen35Config, hf map[string]*tensor.Tensor, meta map[string]string, prefix string, dev device.Device, o Qwen35LoadOptions) (*Qwen35, error) {
	m, err := NewQwen35(cfg, dev)
	if err != nil {
		return nil, err
	}
	headMod := "lm_head"
	if prefix == "language_model.model." {
		headMod = "language_model.lm_head"
	}
	_, hasHead := hf[headMod+".weight"]
	headless := (prefix == "" || prefix == "language_model.") && !hasHead && !cfg.TieEmbed
	r := newQwen35Reader(cfg, hf, meta, dev)
	act := r.act
	var emb *tensor.Tensor
	if embMod := prefix + "embed_tokens"; mlxQuantized(hf, embMod) {
		if cfg.mlx == nil {
			return nil, fmt.Errorf("LoadQwen35FromHF: %s is quantized but config.json has no quantization", embMod)
		}
		w, s, b, err := takeMLX(hf, embMod)
		if err != nil {
			return nil, err
		}
		g, bits := cfg.mlx.params(embMod)
		if cfg.TieEmbed {
			// The head reuses the table: it needs it dense.
			if emb, err = mlxDense(w, s, b, g, bits, nn.WeightStorageDType(act, cfg.HiddenSize), dev); err != nil {
				return nil, fmt.Errorf("%s: %w", embMod, err)
			}
		} else {
			// Kept packed on the host; only looked-up rows are expanded.
			tab, err := quant.NewMLXTable(w, s, b, g, bits)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", embMod, err)
			}
			m.TokenEmb = nn.NewEmbeddingPacked(tab, tab.Codes, tab.N, tab.K, act)
		}
	} else {
		embDev := dev
		if o.HostEmbedding {
			embDev = device.CPU()
		}
		dt := nn.WeightStorageDType(act, cfg.HiddenSize)
		src, ok := hf[embMod+".weight"]
		if !ok {
			return nil, fmt.Errorf("LoadQwen35FromHF: missing tensor %q", embMod+".weight")
		}
		delete(hf, embMod+".weight")
		if src.DType() != dt {
			if src, err = ops.Cast(src, dt); err != nil {
				return nil, fmt.Errorf("%s: %w", embMod, err)
			}
		}
		if emb, err = src.To(embDev); err != nil {
			return nil, err
		}
	}
	if emb != nil {
		if m.TokenEmb, err = nn.NewEmbeddingFromWeight(emb); err != nil {
			return nil, err
		}
		m.TokenEmb.WidenF32 = emb.DType() != act
	}
	for i, b := range m.Blocks {
		if err := r.block(b, prefix+"layers."+strconv.Itoa(i)+"."); err != nil {
			return nil, err
		}
	}
	linkQwen35Streams(m)
	if m.Mixer != nil {
		err = r.gatedResidual(m.Mixer, prefix+"hyper_connection_mixer.")
	} else {
		err = r.normPlusOne(&m.FinalNorm.Weight, prefix+"norm.weight")
	}
	if err != nil {
		return nil, err
	}
	if headless {
		m.LMHead = nil // hidden states only (HiddenAfter)
	} else if cfg.TieEmbed {
		if err := m.LMHead.SetWeight(m.TokenEmb.Weight); err != nil {
			return nil, err
		}
	} else if err := r.setLinear(m.LMHead, headMod); err != nil {
		return nil, err
	}
	return m, nil
}

// qwen35Reader installs the tensors of a Hub-layout Qwen3.5 checkpoint (hf,
// consumed as they are read) into a model on dev.
type qwen35Reader struct {
	cfg Qwen35Config
	hf  map[string]*tensor.Tensor
	act dtype.DType
	dev device.Device
	// normsShifted: mlx-lm saves the zero-centred norms with the 1 already
	// added.
	normsShifted bool
}

func newQwen35Reader(cfg Qwen35Config, hf map[string]*tensor.Tensor, meta map[string]string, dev device.Device) *qwen35Reader {
	return &qwen35Reader{cfg: cfg, hf: hf, act: cfg.activationDType(), dev: dev, normsShifted: meta["format"] == "mlx"}
}

// toDev casts an HF tensor to dt and moves it to r.dev, freeing the host copy.
func (r *qwen35Reader) toDev(name string, dt dtype.DType) (*tensor.Tensor, error) {
	src, ok := r.hf[name]
	if !ok {
		return nil, fmt.Errorf("LoadQwen35FromHF: missing tensor %q", name)
	}
	delete(r.hf, name)
	if src.DType() != dt {
		var err error
		if src, err = ops.Cast(src, dt); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
	}
	return src.To(r.dev)
}

// setLinear installs module mod's weight: MLX-quantized (see
// installMLXLinear), block-scaled FP8 as stored when the checkpoint has
// its weight_scale_inv, else at the activation dtype.
func (r *qwen35Reader) setLinear(l *nn.Linear, mod string) error {
	if mlxQuantized(r.hf, mod) {
		if r.cfg.mlx == nil {
			return fmt.Errorf("LoadQwen35FromHF: %s is quantized but config.json has no quantization", mod)
		}
		return installMLXLinear(l, r.hf, mod, r.cfg.mlx, nn.WeightStorageDType(r.act, l.InFeatures()), r.dev)
	}
	name := mod + ".weight"
	if r.cfg.nvfp4 && nvfp4Module(r.hf, mod) {
		// A dense NVFP4 linear: widened once (the 4-bit kernels are the
		// routed experts').
		part, err := takeNVFP4(r.hf, mod)
		if err != nil {
			return err
		}
		w, err := widenNVFP4(part, nn.WeightStorageDType(r.act, l.InFeatures()))
		if err == nil {
			w, err = w.To(r.dev)
		}
		if err == nil {
			err = l.SetWeight(w)
		}
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		return nil
	}
	if sName := name + "_scale"; r.cfg.fp8Channel && r.hf[sName] != nil {
		// compressed-tensors FP8: the codes stay F8E4M3, widened inside the
		// matmul with their per-row (or per-tensor) scale; the checkpoint's
		// dynamic per-token activation scales are not applied (activations
		// stay at the activation dtype).
		src := r.hf[name]
		if src == nil || src.DType() != dtype.F8E4M3 || src.Rank() != 2 {
			return fmt.Errorf("LoadQwen35FromHF: %s has a weight_scale but is not a 2-D F8E4M3 weight", name)
		}
		if src.Dim(1) != l.InFeatures() || src.Dim(0) != l.OutFeatures() {
			return fmt.Errorf("LoadQwen35FromHF: %s is %v, want (%d, %d)", name, src.Shape(), l.OutFeatures(), l.InFeatures())
		}
		sc, err := readFP8Scale(r.hf, name, src.Dim(0), false)
		if err != nil {
			return err
		}
		w, err := r.toDev(name, dtype.F8E4M3)
		if err != nil {
			return err
		}
		if err := l.SetWeight(w); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if err := sc.set(l, r.dev); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		return nil
	}
	if sName := name + "_scale_inv"; r.cfg.fp8Block[0] > 0 && r.hf[sName] != nil {
		if r.hf[name] == nil || r.hf[name].DType() != dtype.F8E4M3 {
			return fmt.Errorf("LoadQwen35FromHF: %s has a block scale but is not F8E4M3", name)
		}
		w, err := r.toDev(name, dtype.F8E4M3)
		if err != nil {
			return err
		}
		sc, err := r.toDev(sName, dtype.F32)
		if err != nil {
			return err
		}
		if err := l.SetWeight(w); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		l.WBlockScale, l.WBlock = sc, r.cfg.fp8Block
		return nil
	}
	w, err := r.toDev(name, nn.WeightStorageDType(r.act, l.InFeatures()))
	if err != nil {
		return err
	}
	if err := l.SetWeight(w); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	return nil
}

// normPlusOne installs a zero-centred RMSNorm: 1 + w, at the activation dtype.
func (r *qwen35Reader) normPlusOne(dst **tensor.Tensor, name string) error {
	src, ok := r.hf[name]
	if !ok {
		return fmt.Errorf("LoadQwen35FromHF: missing tensor %q", name)
	}
	delete(r.hf, name)
	w, err := ops.Cast(src, dtype.F32)
	if err != nil {
		return err
	}
	if !r.normsShifted {
		one, err := tensor.New([]float32{1}, []int{1}, w.Device())
		if err != nil {
			return err
		}
		if w, err = ops.Add(w, one); err != nil {
			return err
		}
	}
	if r.act != dtype.F32 {
		if w, err = ops.Cast(w, r.act); err != nil {
			return err
		}
	}
	if !w.Shape().Equal((*dst).Shape()) {
		return fmt.Errorf("%s: shape %v, model %v", name, w.Shape(), (*dst).Shape())
	}
	if *dst, err = w.To(r.dev); err != nil {
		return err
	}
	return nil
}

// f32 installs an F32 parameter of the linear layers: conv weight (C, 1, K) → (C, K),
// −exp(A_log), dt_bias, gated-norm weight.
func (r *qwen35Reader) f32(dst **tensor.Tensor, name string, fn func(*tensor.Tensor) (*tensor.Tensor, error)) error {
	src, ok := r.hf[name]
	if !ok {
		return fmt.Errorf("LoadQwen35FromHF: missing tensor %q", name)
	}
	delete(r.hf, name)
	w, err := ops.Cast(src, dtype.F32)
	if err != nil {
		return err
	}
	if fn != nil {
		if w, err = fn(w); err != nil {
			return err
		}
	}
	if w.Shape().NumElements() != (*dst).Shape().NumElements() {
		return fmt.Errorf("%s: shape %v, model %v", name, w.Shape(), (*dst).Shape())
	}
	if w, err = w.Reshape((*dst).Shape().Dims()...); err != nil {
		return err
	}
	*dst, err = w.To(r.dev)
	return err
}

// negExp is -exp(x).
func negExp(x *tensor.Tensor) (*tensor.Tensor, error) {
	e, err := ops.Exp(x)
	if err != nil {
		return nil, err
	}
	return ops.Neg(e)
}

// block fills one decoder layer from the tensors under p ("...layers.3.").
func (r *qwen35Reader) block(b *qwen35Block, p string) error {
	if b.q4 != nil {
		if err := r.qwen4Block(b.q4, p); err != nil {
			return err
		}
	} else {
		if err := r.normPlusOne(&b.InNorm.Weight, p+"input_layernorm.weight"); err != nil {
			return err
		}
		if err := r.normPlusOne(&b.PostNorm.Weight, p+"post_attention_layernorm.weight"); err != nil {
			return err
		}
	}
	type pair struct {
		l    *nn.Linear
		name string
	}
	mlp := p + "mlp."
	if b.MoE != nil {
		mlp = p + "mlp.shared_expert."
	}
	pairs := []pair{
		{b.Gate, mlp + "gate_proj"},
		{b.Up, mlp + "up_proj"},
		{b.Down, mlp + "down_proj"},
	}
	if b.MoE != nil {
		pairs = append(pairs, pair{b.MoE.Gate, p + "mlp.gate"}, pair{b.SharedGate, p + "mlp.shared_expert_gate"})
	}
	if b.linear {
		la := p + "linear_attn."
		pairs = append(pairs,
			pair{b.InQKV, la + "in_proj_qkv"}, pair{b.InZ, la + "in_proj_z"},
			pair{b.InB, la + "in_proj_b"}, pair{b.InA, la + "in_proj_a"},
			pair{b.OutProj, la + "out_proj"})
		if err := r.f32(&b.ConvW, la+"conv1d.weight", nil); err != nil {
			return err
		}
		if err := r.f32(&b.NegA, la+"A_log", negExp); err != nil {
			return err
		}
		if err := r.f32(&b.DtBias, la+"dt_bias", nil); err != nil {
			return err
		}
		if err := r.f32(&b.GNorm.Weight, la+"norm.weight", nil); err != nil {
			return err
		}
	} else {
		sa := p + "self_attn."
		pairs = append(pairs,
			pair{b.QProj, sa + "q_proj"}, pair{b.KProj, sa + "k_proj"},
			pair{b.VProj, sa + "v_proj"}, pair{b.OProj, sa + "o_proj"})
		if err := r.normPlusOne(&b.QNorm.Weight, sa+"q_norm.weight"); err != nil {
			return err
		}
		if err := r.normPlusOne(&b.KNorm.Weight, sa+"k_norm.weight"); err != nil {
			return err
		}
	}
	for _, pr := range pairs {
		if err := r.setLinear(pr.l, pr.name); err != nil {
			return err
		}
	}
	if b.MoE != nil {
		if err := loadQwen35Experts(b.MoE, r.hf, p+"mlp.", r.cfg.mlx, r.cfg.fp8Block, r.act, r.dev); err != nil {
			return err
		}
	}
	return nil
}

// loadQwen35Experts fills a routed-expert block under p ("…mlp."): MLX's
// stacked switch_mlp (quantized or not), transformers' fused
// experts.gate_up_proj / down_proj, or per-expert experts.{e}.*_proj;
// streamed when StreamSlots is set.
func loadQwen35Experts(moe *nn.SparseMoE, hf map[string]*tensor.Tensor, p string, q *mlxQuant, fp8Block [2]int, act dtype.DType, dev device.Device) error {
	if mlxQuantized(hf, p+"switch_mlp.gate_proj") {
		if q == nil {
			return fmt.Errorf("LoadQwen35FromHF: %sswitch_mlp is quantized but config.json has no quantization", p)
		}
		return installMLXExperts(moe, hf, p, q, act, dev)
	}
	if _, ok := hf[p+"switch_mlp.gate_proj.weight"]; ok { // unquantized MLX: the fused layout
		gu, err := ops.Concat([]*tensor.Tensor{hf[p+"switch_mlp.gate_proj.weight"], hf[p+"switch_mlp.up_proj.weight"]}, 1)
		if err != nil {
			return fmt.Errorf("%sswitch_mlp: %w", p, err)
		}
		hf[p+"experts.gate_up_proj"], hf[p+"experts.down_proj"] = gu, hf[p+"switch_mlp.down_proj.weight"]
		for _, n := range []string{"gate_proj", "up_proj", "down_proj"} {
			delete(hf, p+"switch_mlp."+n+".weight")
		}
	}
	if nvfp4Module(hf, p+"experts.0.gate_proj") {
		return loadQwen35ExpertsNVFP4(moe, hf, p, dev)
	}
	if _, ok := hf[p+"experts.0.gate_proj.weight_scale_inv"]; ok && fp8Block[0] > 0 {
		return loadQwen35ExpertsF8(moe, hf, p, fp8Block, dev)
	}
	if t := hf[p+"experts.gate_up_proj"]; t != nil && t.DType() == dtype.F8E4M3 {
		return fmt.Errorf("LoadQwen35FromHF: %sexperts.gate_up_proj: fused FP8 experts are not supported", p)
	}
	if moe.StreamSlots > 0 {
		return streamHFMoE(moe, hf, p)
	}
	cast := func(name string) (*tensor.Tensor, error) {
		t, ok := hf[name]
		if !ok {
			return nil, fmt.Errorf("LoadQwen35FromHF: missing tensor %q", name)
		}
		delete(hf, name)
		var err error
		if t.DType() != act {
			if t, err = ops.Cast(t, act); err != nil {
				return nil, err
			}
		}
		return t.To(dev)
	}
	var err error
	if _, ok := hf[p+"experts.gate_up_proj"]; ok {
		if moe.GateUp, err = cast(p + "experts.gate_up_proj"); err != nil {
			return err
		}
		moe.Down, err = cast(p + "experts.down_proj")
		return err
	}
	E := moe.Gate.OutFeatures()
	g, u, d := make([]*tensor.Tensor, E), make([]*tensor.Tensor, E), make([]*tensor.Tensor, E)
	for e := range E {
		pe := p + "experts." + strconv.Itoa(e) + "."
		if g[e], err = cast(pe + "gate_proj.weight"); err != nil {
			return err
		}
		if u[e], err = cast(pe + "up_proj.weight"); err != nil {
			return err
		}
		if d[e], err = cast(pe + "down_proj.weight"); err != nil {
			return err
		}
	}
	return moe.StackExperts(g, u, d)
}

// loadQwen35ExpertsF8 installs the per-expert block-scaled FP8 experts of a
// fine-grained FP8 checkpoint (experts.{e}.*_proj.weight F8E4M3 with their
// weight_scale_inv) as FP8 (nn.SparseMoE.GateUpF8 / DownF8, or an FP8
// ExpertStream when StreamSlots is set): each routed expert runs through
// ops.MatMulF8W, which widens the codes inside the matmul (they used to be
// cast to the activation dtype without their scales). Gate and up rows are
// stacked, codes and scale rows alike (the shapes are block multiples, as
// everywhere FP8 weights are kept).
func loadQwen35ExpertsF8(moe *nn.SparseMoE, hf map[string]*tensor.Tensor, p string, blk [2]int, dev device.Device) error {
	E := moe.Gate.OutFeatures()
	type expert struct{ gw, gs, uw, us, dw, ds *tensor.Tensor }
	exs := make([]expert, E)
	take := func(name string) (*tensor.Tensor, *tensor.Tensor, error) {
		w, s := hf[name+".weight"], hf[name+".weight_scale_inv"]
		if w == nil || s == nil || w.DType() != dtype.F8E4M3 || w.Rank() != 2 {
			return nil, nil, fmt.Errorf("LoadQwen35FromHF: %s: want an F8E4M3 weight with its weight_scale_inv", name)
		}
		delete(hf, name+".weight")
		delete(hf, name+".weight_scale_inv")
		if s.DType() != dtype.F32 {
			var err error
			if s, err = ops.Cast(s, dtype.F32); err != nil {
				return nil, nil, err
			}
		}
		if w.Dim(0)%blk[0] != 0 || w.Dim(1)%blk[1] != 0 || s.Rank() != 2 || s.Dim(0) != w.Dim(0)/blk[0] || s.Dim(1) != w.Dim(1)/blk[1] {
			return nil, nil, fmt.Errorf("LoadQwen35FromHF: %s: weight %v, scale %v for block %v", name, w.Shape(), s.Shape(), blk)
		}
		return w, s, nil
	}
	for e := range E {
		pe := p + "experts." + strconv.Itoa(e) + "."
		var x expert
		var err error
		if x.gw, x.gs, err = take(pe + "gate_proj"); err != nil {
			return err
		}
		if x.uw, x.us, err = take(pe + "up_proj"); err != nil {
			return err
		}
		if x.dw, x.ds, err = take(pe + "down_proj"); err != nil {
			return err
		}
		exs[e] = x
	}
	build := func(e int) (ops.F8Weight, ops.F8Weight, error) {
		x := exs[e]
		gw, err := concatRowsF8(x.gw, x.uw)
		if err != nil {
			return ops.F8Weight{}, ops.F8Weight{}, err
		}
		gs, err := ops.Concat([]*tensor.Tensor{x.gs, x.us}, 0)
		if err != nil {
			return ops.F8Weight{}, ops.F8Weight{}, err
		}
		dw, err := x.dw.Contiguous()
		if err != nil {
			return ops.F8Weight{}, ops.F8Weight{}, err
		}
		return ops.F8Weight{W: gw, Scale: gs, BlockR: blk[0], BlockC: blk[1]},
			ops.F8Weight{W: dw, Scale: x.ds, BlockR: blk[0], BlockC: blk[1]}, nil
	}
	if moe.StreamSlots > 0 {
		s, err := nn.NewExpertStreamF8(moe.StreamSlots, dev, build)
		if err != nil {
			return err
		}
		moe.Stream = s
		return nil
	}
	moe.GateUpF8, moe.DownF8 = make([]ops.F8Weight, E), make([]ops.F8Weight, E)
	for e := range E {
		gu, dn, err := build(e)
		if err != nil {
			return err
		}
		for _, w := range []*ops.F8Weight{&gu, &dn} {
			if w.W, err = w.W.To(dev); err != nil {
				return err
			}
			if w.Scale, err = w.Scale.To(dev); err != nil {
				return err
			}
		}
		moe.GateUpF8[e], moe.DownF8[e] = gu, dn
	}
	return nil
}

// concatRowsF8 stacks the rows of two host F8E4M3 matrices with the same
// width (there is no FP8 concat kernel; the codes are bytes).
func concatRowsF8(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	if a.DType() != dtype.F8E4M3 || b.DType() != dtype.F8E4M3 || a.Rank() != 2 || b.Rank() != 2 || a.Dim(1) != b.Dim(1) ||
		!a.Device().SameAs(device.CPU()) || !b.Device().SameAs(device.CPU()) {
		return nil, fmt.Errorf("concatRowsF8: %v %v, %v %v", a.DType(), a.Shape(), b.DType(), b.Shape())
	}
	buf := make([]byte, 0, a.NumElements()+b.NumElements())
	for _, t := range []*tensor.Tensor{a, b} {
		c, err := t.Contiguous()
		if err != nil {
			return nil, err
		}
		buf = append(buf, c.Storage().CPUBytes()[c.Offset():c.Offset()+c.NumElements()]...)
		runtime.KeepAlive(c) // its bytes may be a file mapping
	}
	return tensor.FromBytes(buf, dtype.F8E4M3, []int{a.Dim(0) + b.Dim(0), a.Dim(1)}, device.CPU())
}

// linkQwen35Streams points each streamed MoE layer at the next one, so a
// decode step prefetches the next layer's predicted experts.
func linkQwen35Streams(m *Qwen35) {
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

// applyQwen35LoRA applies the repo's LoRA adapter, if any (findLoRA), and
// the routed width it was trained for (edge0 runs its 35B-A3B at top-4
// instead of the base model's 8).
func applyQwen35LoRA(m *Qwen35, repo string, dev device.Device) error {
	path, err := findLoRA(repo)
	if err != nil || path == "" {
		return err
	}
	ad, err := loadLoRA(path)
	if err != nil {
		return err
	}
	lin := map[string]*nn.Linear{}
	if !m.Cfg.TieEmbed && m.LMHead != nil {
		lin["lm_head"] = m.LMHead
	}
	for i, b := range m.Blocks {
		p := "layers." + strconv.Itoa(i) + "."
		mlp := p + "mlp."
		if b.MoE != nil {
			mlp = p + "mlp.shared_expert."
			lin[p+"mlp.gate"], lin[p+"mlp.shared_expert_gate"] = b.MoE.Gate, b.SharedGate
		}
		lin[mlp+"gate_proj"], lin[mlp+"up_proj"], lin[mlp+"down_proj"] = b.Gate, b.Up, b.Down
		if b.linear {
			la := p + "linear_attn."
			lin[la+"in_proj_qkv"], lin[la+"in_proj_z"], lin[la+"in_proj_b"], lin[la+"in_proj_a"], lin[la+"out_proj"] =
				b.InQKV, b.InZ, b.InB, b.InA, b.OutProj
		} else {
			sa := p + "self_attn."
			lin[sa+"q_proj"], lin[sa+"k_proj"], lin[sa+"v_proj"], lin[sa+"o_proj"] = b.QProj, b.KProj, b.VProj, b.OProj
		}
	}
	if err := ad.apply(lin, dev); err != nil {
		return fmt.Errorf("%s: %w", ad.Path, err)
	}
	if ad.TopK > 0 {
		for _, b := range m.Blocks {
			if b.MoE != nil {
				b.MoE.TopK = ad.TopK
			}
		}
	}
	return nil
}

// checkCompressedFP8Channel accepts a compressed-tensors quantization_config
// whose every group is float-quantized 8-bit float weights with a scale per
// output channel (or per tensor), static and symmetric, as ACE Music's
// lm-fp8 folder is. Dynamic activation quantization is allowed and not
// applied: the weights are widened inside the matmul.
func checkCompressedFP8Channel(raw []byte) error {
	var q struct {
		Format string `json:"format"`
		Groups map[string]struct {
			Format  string `json:"format"`
			Weights *struct {
				NumBits   int    `json:"num_bits"`
				Type      string `json:"type"`
				Strategy  string `json:"strategy"`
				Symmetric bool   `json:"symmetric"`
				Dynamic   bool   `json:"dynamic"`
			} `json:"weights"`
			Input *struct {
				NumBits int    `json:"num_bits"`
				Type    string `json:"type"`
				Dynamic bool   `json:"dynamic"`
			} `json:"input_activations"`
		} `json:"config_groups"`
	}
	if err := json.Unmarshal(raw, &q); err != nil {
		return fmt.Errorf("compressed-tensors quantization_config: %w", err)
	}
	if len(q.Groups) == 0 {
		return fmt.Errorf("compressed-tensors: no config groups")
	}
	for name, g := range q.Groups {
		format := g.Format
		if format == "" {
			format = q.Format
		}
		w := g.Weights
		if format != "float-quantized" || w == nil || w.NumBits != 8 || w.Type != "float" || !w.Symmetric || w.Dynamic ||
			(w.Strategy != "channel" && w.Strategy != "tensor") {
			return fmt.Errorf("compressed-tensors group %s: only float-quantized static FP8 weights per channel or tensor are supported", name)
		}
		if a := g.Input; a != nil && !(a.NumBits == 8 && a.Type == "float" && a.Dynamic) {
			return fmt.Errorf("compressed-tensors group %s: static or non-FP8 activation quantization is not supported", name)
		}
	}
	return nil
}

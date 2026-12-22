package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// CanaryQwen is NVIDIA's Canary-Qwen 2.5B (nvidia/canary-qwen-2.5b), a
// NeMo SALM (speech-augmented language model): the FastConformer encoder
// of canary-1b-flash, a linear projection into the LLM's embedding space,
// and Qwen3-1.7B with a LoRA on q_proj / v_proj, merged into the base
// weights at load. The prompt is Qwen's chat template around
// "Transcribe the following: <|audioplaceholder|>"; the placeholder token
// is replaced by the projected audio frames and the answer is decoded
// greedily up to <|im_end|>.
type CanaryQwen struct {
	Enc        *Conformer // F32 on the model's device
	Proj       *nn.Linear // encoder width → LLM width, F32
	LM         *Llama
	Mel        audio.NeMoMelConfig
	Filters    [][]float32 // the checkpoint's featurizer.fb when stored, else the slaney filterbank
	AudioTag   string      // "<|audioplaceholder|>"
	LLMRepo    string      // where the LLM config and tokenizer come from
	EOS        []int64
	dev        device.Device
	encParams  int
	projParams int
}

// canaryQwenHFConfig is the SALM config.json of nvidia/canary-qwen-2.5b.
type canaryQwenHFConfig struct {
	AudioLocatorTag string `json:"audio_locator_tag"`
	PretrainedLLM   string `json:"pretrained_llm"`
	PromptFormat    string `json:"prompt_format"`
	Lora            *struct {
		R             int      `json:"r"`
		Alpha         float64  `json:"lora_alpha"`
		TargetModules []string `json:"target_modules"`
		UseRSLoRA     bool     `json:"use_rslora"`
	} `json:"lora"`
	Perception *struct {
		OutputDim int `json:"output_dim"`
		Encoder   struct {
			DModel             int     `json:"d_model"`
			NLayers            int     `json:"n_layers"`
			NHeads             int     `json:"n_heads"`
			FFExpansion        float64 `json:"ff_expansion_factor"`
			ConvKernel         int     `json:"conv_kernel_size"`
			SubFactor          int     `json:"subsampling_factor"`
			SubChannels        int     `json:"subsampling_conv_channels"`
			FeatIn             int     `json:"feat_in"`
			XScaling           *bool   `json:"xscaling"`
			SelfAttentionModel string  `json:"self_attention_model"`
			Subsampling        string  `json:"subsampling"`
			UntieBiases        *bool   `json:"untie_biases"`
		} `json:"encoder"`
		ModalityAdapter struct {
			Target string `json:"_target_"`
		} `json:"modality_adapter"`
		Preprocessor struct {
			Features     int     `json:"features"`
			NFFT         int     `json:"n_fft"`
			WindowSize   float64 `json:"window_size"`
			WindowStride float64 `json:"window_stride"`
			SampleRate   int     `json:"sample_rate"`
			Normalize    string  `json:"normalize"`
			Window       string  `json:"window"`
		} `json:"preprocessor"`
	} `json:"perception"`
}

// IsCanaryQwenConfig reports whether a config.json is a NeMo SALM
// checkpoint (no model_type; a perception block and a pretrained LLM).
func IsCanaryQwenConfig(raw []byte) bool {
	var c struct {
		ModelType     string          `json:"model_type"`
		Perception    json.RawMessage `json:"perception"`
		PretrainedLLM string          `json:"pretrained_llm"`
	}
	return json.Unmarshal(raw, &c) == nil && c.ModelType == "" && len(c.Perception) > 0 && c.PretrainedLLM != ""
}

// SpeechModelType is config.json's model_type for a repo or folder, or
// "canary_qwen" for a NeMo SALM checkpoint (which has none).
func SpeechModelType(repo string) (string, error) {
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return "", err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return "", err
	}
	if IsCanaryQwenConfig(raw) {
		return "canary_qwen", nil
	}
	var c struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return "", fmt.Errorf("config.json: %w", err)
	}
	return c.ModelType, nil
}

func (h canaryQwenHFConfig) conformer() (ConformerConfig, error) {
	if h.Perception == nil {
		return ConformerConfig{}, fmt.Errorf("canary-qwen: config.json has no perception block")
	}
	e := h.Perception.Encoder
	if e.SelfAttentionModel != "" && e.SelfAttentionModel != "rel_pos" {
		return ConformerConfig{}, fmt.Errorf("canary-qwen: self_attention_model %q (only rel_pos)", e.SelfAttentionModel)
	}
	if e.Subsampling != "" && e.Subsampling != "dw_striding" {
		return ConformerConfig{}, fmt.Errorf("canary-qwen: subsampling %q (only dw_striding)", e.Subsampling)
	}
	if e.UntieBiases != nil && !*e.UntieBiases {
		return ConformerConfig{}, fmt.Errorf("canary-qwen: tied pos_bias_u / pos_bias_v are not supported")
	}
	if t := h.Perception.ModalityAdapter.Target; t != "" && !strings.HasSuffix(t, "IdentityConnector") {
		return ConformerConfig{}, fmt.Errorf("canary-qwen: modality adapter %s (only IdentityConnector)", t)
	}
	if p := h.Perception.Preprocessor; (p.Normalize != "" && p.Normalize != "per_feature") || (p.Window != "" && p.Window != "hann") {
		return ConformerConfig{}, fmt.Errorf("canary-qwen: preprocessor normalize %q window %q (per_feature / hann only)", p.Normalize, p.Window)
	}
	ff := e.FFExpansion
	if ff == 0 {
		ff = 4
	}
	c := ConformerConfig{
		NumMelBins: e.FeatIn, Hidden: e.DModel, Layers: e.NLayers, Heads: e.NHeads, FFN: int(math.Round(ff * float64(e.DModel))),
		ConvKernel: e.ConvKernel, SubsamplingFactor: e.SubFactor, SubsamplingChannels: e.SubChannels, SubsamplingKernel: 3,
		Bias: true, ConvBias: true, ScaleInput: e.XScaling == nil || *e.XScaling, // NeMo's xscaling defaults to true
	}
	if c.ConvKernel == 0 {
		c.ConvKernel = 9
	}
	if c.SubsamplingFactor == 0 {
		c.SubsamplingFactor = 8
	}
	if c.SubsamplingChannels == 0 {
		c.SubsamplingChannels = 256
	}
	if c.NumMelBins == 0 {
		c.NumMelBins = h.Perception.Preprocessor.Features
	}
	if c.Hidden == 0 || c.Layers == 0 || c.Heads == 0 || c.NumMelBins == 0 {
		return c, fmt.Errorf("canary-qwen: incomplete perception.encoder %+v", e)
	}
	return c, nil
}

// nemoConformerRenamer maps NeMo ConformerEncoder names onto the
// transformers Parakeet names loadConformer reads.
var nemoConformerRenamer = strings.NewReplacer(
	"pre_encode.conv.", "subsampling.layers.",
	"pre_encode.out.", "subsampling.linear.",
	".self_attn.linear_q.", ".self_attn.q_proj.",
	".self_attn.linear_k.", ".self_attn.k_proj.",
	".self_attn.linear_v.", ".self_attn.v_proj.",
	".self_attn.linear_out.", ".self_attn.o_proj.",
	".self_attn.linear_pos.", ".self_attn.relative_k_proj.",
	".self_attn.pos_bias_u", ".self_attn.bias_u",
	".self_attn.pos_bias_v", ".self_attn.bias_v",
	".conv.batch_norm.", ".conv.norm.",
)

// renameNeMoConformer returns the tensors under src (a NeMo encoder
// prefix) renamed for loadConformer under "encoder.".
func renameNeMoConformer(hf map[string]*tensor.Tensor, src string) map[string]*tensor.Tensor {
	out := map[string]*tensor.Tensor{}
	for k, v := range hf {
		if rest, ok := strings.CutPrefix(k, src); ok {
			out["encoder."+nemoConformerRenamer.Replace(rest)] = v
		}
	}
	return out
}

var loraBaseRe = regexp.MustCompile(`^(.*)\.base_layer\.weight$`)

// mergeLoRA folds PEFT LoRA pairs into their base weights in place:
// "<m>.base_layer.weight" + scale · "<m>.lora_B.default.weight" @
// "<m>.lora_A.default.weight" becomes "<m>.weight" (F32), with scale
// alpha / r (alpha / √r for rsLoRA). It returns the number of merges.
func mergeLoRA(hf map[string]*tensor.Tensor, scale float64) (int, error) {
	n := 0
	for k := range hf {
		m := loraBaseRe.FindStringSubmatch(k)
		if m == nil {
			continue
		}
		base := m[1]
		a, okA := hf[base+".lora_A.default.weight"]
		b, okB := hf[base+".lora_B.default.weight"]
		w := hf[k]
		if !okA || !okB {
			delete(hf, k)
			hf[base+".weight"] = w
			continue
		}
		f32 := func(t *tensor.Tensor) (*tensor.Tensor, error) {
			if t.DType() == dtype.F32 {
				return t, nil
			}
			return ops.Cast(t, dtype.F32)
		}
		wf, err := f32(w)
		if err != nil {
			return n, err
		}
		af, err := f32(a)
		if err != nil {
			return n, err
		}
		bf, err := f32(b)
		if err != nil {
			return n, err
		}
		if bf.Dim(1) != af.Dim(0) || bf.Dim(0) != wf.Dim(0) || af.Dim(1) != wf.Dim(1) {
			return n, fmt.Errorf("lora %s: A %v, B %v do not fit W %v", base, af.Shape(), bf.Shape(), wf.Shape())
		}
		delta, err := autograd.MatMul(bf, af)
		if err != nil {
			return n, err
		}
		if delta, err = ops.Affine(delta, scale, 0); err != nil {
			return n, err
		}
		merged, err := ops.Add(wf, delta)
		if err != nil {
			return n, err
		}
		delete(hf, k)
		delete(hf, base+".lora_A.default.weight")
		delete(hf, base+".lora_B.default.weight")
		hf[base+".weight"] = merged
		n++
	}
	return n, nil
}

// canaryQwenLLMRepo is where the LLM's config.json and tokenizer.json
// come from: a folder's "llm" subfolder when present, else the
// pretrained_llm Hub repo (Qwen/Qwen3-1.7B; small files only).
func canaryQwenLLMRepo(repo string, hc canaryQwenHFConfig) string {
	if isLocalDir(repo) {
		if _, err := os.Stat(filepath.Join(repo, "llm", "config.json")); err == nil {
			return filepath.Join(repo, "llm")
		}
	}
	return hc.PretrainedLLM
}

// LoadCanaryQwen loads nvidia/canary-qwen-2.5b (or a folder with its
// config.json and model.safetensors). The encoder and projection run at
// F32, the LLM at lmDT (BF16 recommended: 3.4 GB).
func LoadCanaryQwen(repo string, dev device.Device, lmDT dtype.DType) (*CanaryQwen, error) {
	var hc canaryQwenHFConfig
	if err := readRepoOrDirJSON(repo, "config.json", &hc); err != nil {
		return nil, err
	}
	ec, err := hc.conformer()
	if err != nil {
		return nil, err
	}
	if hc.PromptFormat != "" && hc.PromptFormat != "qwen" {
		return nil, fmt.Errorf("canary-qwen: prompt_format %q (only qwen)", hc.PromptFormat)
	}
	m := &CanaryQwen{AudioTag: hc.AudioLocatorTag, LLMRepo: canaryQwenLLMRepo(repo, hc), dev: dev}
	if m.AudioTag == "" {
		m.AudioTag = "<|audioplaceholder|>"
	}
	lmCfg, err := fetchLlamaConfig(m.LLMRepo)
	if err != nil {
		return nil, fmt.Errorf("canary-qwen: LLM config from %s: %w", m.LLMRepo, err)
	}
	lmCfg.WeightDType = lmDT
	lmCfg.SkipInit = true
	hf, err := loadRepoSafetensors(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadCanaryQwen: %w", err)
	}

	// Front end: NeMo's featurizer with the checkpoint's stored window and
	// filterbank (NeMo loads both buffers from the state dict).
	m.Mel = audio.ParakeetMelConfig(ec.NumMelBins)
	if p := hc.Perception.Preprocessor; p.NFFT > 0 {
		m.Mel.NFFT = p.NFFT
		if p.WindowSize > 0 && p.SampleRate > 0 {
			m.Mel.WinLength = int(math.Round(p.WindowSize * float64(p.SampleRate)))
			m.Mel.Hop = int(math.Round(p.WindowStride * float64(p.SampleRate)))
		}
	}
	w := &conformerWeights{hf: hf, dev: device.CPU()}
	if w.has("perception.preprocessor.featurizer.window") {
		if m.Mel.Window, err = w.host("perception.preprocessor.featurizer.window", m.Mel.WinLength); err != nil {
			return nil, err
		}
	}
	bins := m.Mel.NFFT/2 + 1
	if w.has("perception.preprocessor.featurizer.fb") {
		fb, err := w.host("perception.preprocessor.featurizer.fb", ec.NumMelBins*bins)
		if err != nil {
			return nil, err
		}
		for r := range ec.NumMelBins {
			m.Filters = append(m.Filters, fb[r*bins:(r+1)*bins])
		}
	} else {
		m.Filters = m.Mel.NeMoFilterBank()
	}

	if m.Enc, err = loadConformer(ec, renameNeMoConformer(hf, "perception.encoder."), "encoder.", dev); err != nil {
		return nil, err
	}
	m.encParams = m.Enc.ParamCount()
	pw := &conformerWeights{hf: hf, dev: dev}
	outDim := hc.Perception.OutputDim
	if outDim == 0 {
		outDim = lmCfg.HiddenSize
	}
	if m.Proj, err = pw.linear("perception.proj", ec.Hidden, outDim, true); err != nil {
		return nil, err
	}
	m.projParams = pw.n
	for k := range hf {
		if strings.HasPrefix(k, "perception.") {
			delete(hf, k)
		}
	}

	// LLM: PEFT-wrapped names (llm.base_model.model.model.*) with the
	// LoRA merged, the embedding kept outside the LLM by SALM.
	llmPrefix := "llm.base_model.model.model."
	if _, ok := hf[llmPrefix+"norm.weight"]; !ok {
		llmPrefix = "llm.model."
	}
	scale := 1.0
	if l := hc.Lora; l != nil && l.R > 0 {
		scale = l.Alpha / float64(l.R)
		if l.UseRSLoRA {
			scale = l.Alpha / math.Sqrt(float64(l.R))
		}
	}
	lmW := map[string]*tensor.Tensor{}
	for k, v := range hf {
		switch {
		case strings.HasPrefix(k, llmPrefix):
			lmW["model."+strings.TrimPrefix(k, llmPrefix)] = v
		case k == "embed_tokens.weight":
			lmW["model.embed_tokens.weight"] = v
		case strings.HasSuffix(k, "lm_head.weight"):
			lmW["lm_head.weight"] = v
		}
	}
	clear(hf)
	merged, err := mergeLoRA(lmW, scale)
	if err != nil {
		return nil, err
	}
	if hc.Lora != nil && merged == 0 {
		return nil, fmt.Errorf("canary-qwen: config has a LoRA but the checkpoint has no lora_A / lora_B pairs")
	}
	if m.LM, err = NewLlama(lmCfg, dev); err != nil {
		return nil, err
	}
	if err := mapHFToLlamaPrefix(m.LM, lmW, "model."); err != nil {
		return nil, err
	}
	const imEnd, endOfText = 151645, 151643
	m.EOS = []int64{imEnd, endOfText}
	if lmCfg.VocabSize < imEnd {
		m.EOS = nil // a tiny test model: the caller sets EOS
	}
	return m, nil
}

// Device returns the device the weights live on.
func (m *CanaryQwen) Device() device.Device { return m.dev }

// ParamCount counts encoder, projection and LLM weights.
func (m *CanaryQwen) ParamCount() int { return m.encParams + m.projParams + m.LM.ParamCount() }

// Encode runs the encoder and projection on (NumMelBins × frames)
// features and returns (frames', LLM width) in the LLM's activation dtype.
func (m *CanaryQwen) Encode(mel []float32, frames int) (*tensor.Tensor, error) {
	enc, err := m.Enc.Encode(mel, frames)
	if err != nil {
		return nil, err
	}
	h, err := m.Proj.Forward(enc)
	if err != nil {
		return nil, err
	}
	if m.LM.Cfg.WeightDType == dtype.BF16 {
		return ops.Cast(h, dtype.BF16)
	}
	return h, nil
}

// CanaryQwenAudioTagID returns the audio tag's id, registering it on tok
// first when missing (the id after the vocabulary, as NeMo's
// add_special_tokens; 151669 for Qwen3). Call it once before tok is
// shared: registering mutates the tokenizer.
func CanaryQwenAudioTagID(tok *tokenizer.BPE, tag string) int32 {
	id := tok.TokenToID(tag)
	if id < 0 {
		id = int32(tok.VocabSize())
		tok.RegisterSpecial(tag, id)
	}
	return id
}

// CanaryQwenPrompt tokenizes NeMo's "qwen" prompt format for one user
// turn: "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n",
// where text holds the audio tag (registered on tok as the id after the
// tokenizer's vocabulary, as NeMo's add_special_tokens does). It returns
// the ids and the tag's id.
func CanaryQwenPrompt(tok *tokenizer.BPE, text, tag string) ([]int64, int64, error) {
	id := CanaryQwenAudioTagID(tok, tag)
	if strings.Count(text, tag) != 1 {
		return nil, 0, fmt.Errorf("canary-qwen: prompt %q must hold %s exactly once", text, tag)
	}
	var ids []int64
	// The formatter tokenizes each turn template and the inference prefix
	// separately.
	for _, s := range []string{"<|im_start|>user\n" + text + "<|im_end|>\n", "<|im_start|>assistant\n"} {
		for _, v := range tok.Encode(s) {
			ids = append(ids, int64(v))
		}
	}
	return ids, int64(id), nil
}

// Generate replaces the single audioTag id in prompt with the audio rows
// (S, D) from Encode, prefills and decodes greedily up to maxTokens ids
// (EOS excluded; eos nil means m.EOS).
func (m *CanaryQwen) Generate(audioEmb *tensor.Tensor, prompt []int64, audioTag int64, maxTokens int, eos []int64) ([]int64, error) {
	if maxTokens <= 0 {
		maxTokens = 512
	}
	if eos == nil {
		eos = m.EOS
	}
	at := -1
	for i, v := range prompt {
		if v == audioTag {
			if at >= 0 {
				return nil, fmt.Errorf("canary-qwen: the prompt holds the audio tag more than once")
			}
			at = i
		}
	}
	if at < 0 {
		return nil, fmt.Errorf("canary-qwen: the prompt has no audio tag %d", audioTag)
	}
	S := audioEmb.Dim(0)
	ids := make([]int64, 0, len(prompt)-1+S)
	ids = append(ids, prompt[:at]...)
	ids = append(ids, make([]int64, S)...) // embedded as token 0, then replaced (as SALM.generate)
	ids = append(ids, prompt[at+1:]...)
	cache := NewKVCache(m.LM.Cfg.NumLayers)
	row, err := prefillWithAudio(m.LM, m.dev, ids, at, audioEmb, cache)
	if err != nil {
		return nil, err
	}
	var out []int64
	for range maxTokens {
		best := int64(argmax(row))
		for _, e := range eos {
			if best == e {
				return out, nil
			}
		}
		out = append(out, best)
		tok, err := tensor.New([]int64{best}, []int{1, 1}, m.dev)
		if err != nil {
			return out, err
		}
		logits, err := m.LM.ForwardWithCache(tok, cache)
		if err != nil {
			return out, err
		}
		if row, err = lastRow(logits); err != nil {
			return out, err
		}
	}
	return out, nil
}

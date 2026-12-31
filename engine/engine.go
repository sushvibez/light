// Package engine turns the models/tokenizer packages into a chat runtime:
// load a checkpoint (HF safetensors or GGUF) once, then stream replies for
// OpenAI-style message lists. It is the backend of the Light Studio desktop
// app and of the OpenAI-compatible HTTP server.
package engine

import (
	"context"
	"errors"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Spec identifies a loadable chat model.
type Spec struct {
	ID     string `json:"id"`     // catalog id shown to users
	Repo   string `json:"repo"`   // HF repo: config + tokenizer (+ weights unless GGUF)
	GGUF   string `json:"gguf"`   // optional GGUF file providing the weights
	DType  string `json:"dtype"`  // "f32" or "bf16" for safetensors weights
	Device string `json:"device"` // "gpu" or "cpu"
	Family string `json:"family"` // chat template family (filled on load)
	// TokenizerPath overrides Repo's tokenizer.json (sidecar next to a GGUF).
	TokenizerPath string `json:"tokenizer_path,omitempty"`
}

// Model is a loaded checkpoint plus everything needed to chat with it.
type Model struct {
	Spec     Spec
	LM       models.CausalLM
	Tok      *tokenizer.BPE
	Template Template
	Dev      device.Device
	eos      map[int64]bool
	bos      int64
	hasBOS   bool
	mu       sync.Mutex // one generation at a time
	LoadTime time.Duration
	// Diffusion is set for block-diffusion LMs (model_type "sdar"): Generate
	// then decodes with models.Llama.GenerateDiffusion instead of the
	// autoregressive loop. SDAR holds its decoding settings.
	Diffusion bool
	SDAR      models.SDAROpts
	// Masked is set for masked-diffusion LMs ("llada" or "Dream"): the
	// whole answer is denoised from a mask canvas; MaskID is its token.
	Masked string
	MaskID int64

	vision       *models.Qwen35Vision // loaded on the first image
	pixtral      *models.Pixtral
	gemma4Vision *models.Gemma4Vision
	llava        *models.Llava
	pali         *models.PaliGemmaVision
	muse         *models.MuseGlimmerVision
	inkling      *models.Inkling2Vision
	omni25       *models.Qwen25Omni // Qwen2.5-Omni's encoders around LM, loaded on the first image or clip
	// modelType is config.json's model_type ("" for GGUF files): it picks
	// the image path of the wrappers whose decoder is a plain Llama.
	modelType string
	// QwenImage, when set, replaces the Qwen3.5 / Qwen3-VL tower's image
	// processor geometry (WeVisOne-VL resizes to 16 to 2025 32x32 tiles
	// with torchvision's bicubic).
	QwenImage *models.Qwen35ImageConfig
	// w16 / store16: the LM keeps 16-bit weights; vision towers load the same way.
	w16     bool
	store16 dtype.DType
	// specOff: the MTP head is missing or unusable here; see specModel.
	specOff bool
}

// GenOpts controls sampling. Temperature 0 is greedy.
type GenOpts struct {
	MaxTokens   int     `json:"max_tokens"`
	Temperature float32 `json:"temperature"`
	TopP        float32 `json:"top_p"`
	TopK        int     `json:"top_k"`
	Seed        uint64  `json:"seed"`
	// IgnoreEOS keeps generating past end-of-sequence tokens, to MaxTokens
	// (speed measurements want a fixed number of tokens).
	IgnoreEOS bool `json:"ignore_eos,omitempty"`
	// NoThink renders the chat template with enable_thinking false: a direct
	// answer from the reasoning models whose templates read it (Qwen3,
	// Nemotron 3, SmolLM3, ...).
	NoThink bool `json:"no_think,omitempty"`
	// Effort is how much to reason: Qwen4's xhigh, high (its default), low
	// or off, or the reasoning_effort variable of the chat templates that
	// read one ("off" there is NoThink).
	Effort string `json:"reasoning_effort,omitempty"`
	// Speculate decodes with the checkpoint's MTP draft head: "off", "auto"
	// (1 to 3 drafts a round by what pays, none when plain decoding is
	// faster) or "1" to "3" drafts. Empty is the Runtime's setting and then
	// the model's default: off for Qwen3.5, on for MiMo, which drafts one
	// token and only for greedy requests. Models without a head and prompts
	// with images decode plainly.
	Speculate string `json:"speculate,omitempty"`
}

// Stats describes one generation.
type Stats struct {
	PromptTokens int     `json:"prompt_tokens"`
	Tokens       int     `json:"tokens"`
	PrefillMS    float64 `json:"prefill_ms"`
	DecodeMS     float64 `json:"decode_ms"`
	TokPerSec    float64 `json:"tok_per_sec"`
	Stop         string  `json:"stop"` // "eos", "length" or "cancel"
	// FirstTokenMS is the time to the first token: the prefill, the decode
	// graph's capture and the first sample. Zero for diffusion LMs.
	FirstTokenMS float64 `json:"first_token_ms,omitempty"`
	TotalMS      float64 `json:"total_ms,omitempty"` // prefill to last token
	IDs          []int32 `json:"-"`                  // the generated tokens
	// Speculative decoding (GenOpts.Speculate): draft tokens the MTP head
	// proposed, how many the main model kept, and whether "auto" gave up on
	// drafting during the reply.
	Drafted   int  `json:"drafted,omitempty"`
	Accepted  int  `json:"accepted,omitempty"`
	DraftsOff bool `json:"drafts_off,omitempty"`
}

var graphFallbackOnce sync.Once

// ErrBusy is returned when a generation is already running on the model.
var ErrBusy = errors.New("engine: model is busy")

// ErrOptions is wrapped by the errors of requests the model's chat format
// cannot express.
var ErrOptions = errors.New("engine: invalid request")

func pickDevice(name string) (device.Device, error) {
	switch strings.ToLower(name) {
	case "", "gpu", "cuda":
		if device.CUDAAvailable() {
			return device.CUDA(0)
		}
		if name == "" {
			return device.CPU(), nil
		}
		return nil, errors.New("engine: CUDA not available in this build")
	case "cpu":
		return device.CPU(), nil
	case "webgpu", "wgpu":
		return device.WebGPU(0) // any GPU through wgpu-native (Intel, AMD, Apple, NVIDIA); F32
	}
	return nil, fmt.Errorf("engine: unknown device %q (gpu, webgpu or cpu)", name)
}

// Load reads the tokenizer and weights for spec. GGUF weights take
// precedence over safetensors when both are given.
func Load(spec Spec) (*Model, error) { return LoadContext(context.Background(), spec) }

// LoadContext is Load with a context. The Hub files the load needs are
// fetched first under ctx (see prefetchSpec), so canceling ctx aborts a
// download in progress (the partial stays behind for a resume); ctx is
// checked again before the weights are read. Reading the weights itself
// (models.LoadChatModelFromHF / LoadChatModelGGUF) is not interruptible.
func LoadContext(ctx context.Context, spec Spec) (*Model, error) {
	if err := prefetchSpec(ctx, spec); err != nil {
		return nil, err
	}
	return loadSpec(ctx, spec)
}

func loadSpec(ctx context.Context, spec Spec) (*Model, error) {
	t0 := time.Now()
	dev, err := pickDevice(spec.Device)
	if err != nil {
		return nil, err
	}
	// "w16" (any device) keeps the matmul weights in the checkpoint's 16-bit
	// dtype under F32 compute (W16A32): F32's answers in half the memory. WebGPU computes in F32 only, so "bf16" / "f16" there mean the same
	// (BF16 / F16 storage).
	var store16 dtype.DType
	w16 := false
	if spec.GGUF == "" {
		switch dt := strings.ToLower(spec.DType); {
		case dt == "w16":
			// The checkpoint's own 16-bit dtype (lossless); F32 checkpoints
			// load at F32.
			store16, w16 = w16StorageDType(spec.Repo)
		case device.IsWebGPU(dev) && dt == "bf16":
			store16, w16 = dtype.BF16, true
		case device.IsWebGPU(dev) && dt == "f16":
			store16, w16 = dtype.F16, true
		case device.IsWebGPU(dev) && dt != "" && dt != "f32" && dt != "q8_0":
			return nil, fmt.Errorf("engine: WebGPU loads dtype f32, bf16 / w16 or f16 (16-bit weight storage) or q8_0, got %q", spec.DType)
		}
	}
	modelType := ""
	if spec.Repo != "" {
		modelType, _ = models.HFModelType(spec.Repo)
	}
	var tok *tokenizer.BPE
	var ggufVocab *tokenizer.GGUFVocab
	tokPath := spec.TokenizerPath
	switch {
	case tokPath == "" && spec.Repo == "" && spec.GGUF != "":
		// No sidecar and no HF repo: the GGUF's own tokenizer.ggml.* metadata.
		tok, ggufVocab, err = tokenizer.LoadGGUF(spec.GGUF)
		if err != nil {
			return nil, fmt.Errorf("engine: GGUF tokenizer: %w", err)
		}
	case tokPath == "" && spec.Repo == "":
		return nil, errors.New("engine: spec needs Repo, TokenizerPath or GGUF for the tokenizer")
	default:
		if isRWKV(modelType) && (tokPath == "" || strings.HasSuffix(tokPath, ".txt")) {
			// The RWKV World vocabulary: greedy longest match, no tokenizer.json.
			if tokPath == "" {
				if tokPath, err = rwkvVocab(ctx, spec.Repo); err != nil {
					return nil, fmt.Errorf("engine: tokenizer: %w", err)
				}
			}
			if tok, err = tokenizer.LoadRWKVWorldFile(tokPath); err != nil {
				return nil, fmt.Errorf("engine: tokenizer: %w", err)
			}
			break
		}
		if tokPath == "" {
			tokPath, err = tokenizerFile(spec.Repo, modelType)
			if err != nil {
				return nil, fmt.Errorf("engine: tokenizer: %w", err)
			}
		}
		if filepath.Base(tokPath) == "tekken.json" { // Mistral's own format (Mistral 5)
			if tok, _, err = tokenizer.LoadTekken(tokPath); err != nil {
				return nil, fmt.Errorf("engine: tokenizer: %w", err)
			}
			break
		}
		tok, err = tokenizer.LoadBPEFile(tokPath) // with its tokenizer_config.json (Llama legacy false)
		if err != nil {
			return nil, fmt.Errorf("engine: tokenizer: %w", err)
		}
	}

	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("engine: load %s: %w", spec.ID, err)
	}
	var lm models.CausalLM
	switch {
	case spec.GGUF != "":
		err = loadWeights(false, 0, func() (err error) { lm, err = models.LoadChatModelGGUF(spec.GGUF, dev); return })
	default:
		wdt := dtype.F32
		if strings.EqualFold(spec.DType, "bf16") && !w16 {
			wdt = dtype.BF16
		}
		if strings.EqualFold(spec.DType, "q8_0") {
			// Q8_0 weights (load-time quantization): load on the host in the
			// checkpoint's 16-bit storage, quantize each matmul weight and
			// move it to the device.
			dt16, ok := w16StorageDType(spec.Repo)
			load := func() error {
				var err error
				lm, err = models.LoadChatModelFromHF(spec.Repo, device.CPU(), dtype.F32)
				return err
			}
			err = loadWeights(ok, dt16, load)
			if err == nil {
				_, err = models.MoveToDeviceQ8(lm, dev)
			}
		} else if w16 {
			// The weights are allocated at 16 bits as the loader builds the
			// model, so no F32 copy of them exists; StoreWeights16 then
			// narrows any a loader built another way.
			err = loadWeights(true, store16, func() error {
				var err error
				lm, err = models.LoadChatModelFromHF(spec.Repo, dev, dtype.F32)
				return err
			})
			if err == nil {
				_, err = models.StoreWeights16(lm, store16)
			}
		} else {
			err = loadWeights(false, 0, func() (err error) { lm, err = models.LoadChatModelFromHF(spec.Repo, dev, wdt); return })
		}
	}
	if err != nil {
		return nil, err
	}

	m := &Model{Spec: spec, LM: lm, Tok: tok, Dev: dev, eos: map[int64]bool{}, w16: w16, store16: store16, modelType: modelType}
	m.Template = TemplateFor(tok)
	if isQwen4(modelType) {
		m.Template = qwen4Template(tok)
		qwen4Reserved(tok, lm.VocabSize())
	} else if modelType == "paligemma" && spec.GGUF == "" {
		m.Template = paligemmaTemplate(tok)
	} else if isRWKV(modelType) {
		m.Template = templates["rwkv"]
		m.Template.Source = "builtin"
	} else if ct := loadChatTemplate(spec, tok); ct != nil {
		m.Template = withJinja(m.Template, ct)
	}
	m.Spec.Family = m.Template.Family
	if spec.Repo != "" {
		if ids, err := models.EOSTokenIDs(spec.Repo); err == nil {
			for _, id := range ids {
				m.eos[id] = true
			}
		}
		if bos, ok := models.BOSTokenID(spec.Repo); ok {
			m.bos, m.hasBOS = bos, true
		}
	}
	if ggufVocab != nil {
		if ggufVocab.EOS >= 0 {
			m.eos[int64(ggufVocab.EOS)] = true
		}
		if ggufVocab.EOT >= 0 { // end of turn (Muse Glimmer's <|eot|>)
			m.eos[int64(ggufVocab.EOT)] = true
		}
		if ggufVocab.AddBOS && ggufVocab.BOS >= 0 {
			m.bos, m.hasBOS = int64(ggufVocab.BOS), true
		}
	}
	stops := m.Template.Stop
	if m.Template.Jinja != nil {
		if eos := m.Template.Jinja.Special["eos_token"]; eos != "" {
			stops = append(stops[:len(stops):len(stops)], eos)
		}
	}
	for _, s := range stops {
		if id := tok.TokenToID(s); id >= 0 {
			m.eos[int64(id)] = true
		}
	}
	switch {
	case m.Template.Encode != nil, m.Template.Source == "jinja" && spec.GGUF == "":
		// transformers tokenizes the rendered chat with
		// add_special_tokens=False: BOS appears only if the template
		// writes bos_token itself.
		m.hasBOS = false
	case m.Template.Source == "jinja":
		// llama.cpp: add_bos still applies to GGUF models, but a BOS the
		// template already wrote is not doubled (Generate checks ids[0]).
	case m.Template.Family == "llama3" || m.Template.Family == "mistral" || m.Template.Family == "gemma" || m.Template.Family == "jais3":
		// Built-in templates that write the BOS token themselves must not
		// get a second.
		m.hasBOS = false
	}
	if isRWKV(modelType) {
		// ChatRWKV feeds the prompt as is (no leading 0) and ends a reply
		// at the blank line before the next turn, or at token 0 (end of
		// text, which a .pth checkpoint has no generation_config.json for).
		m.hasBOS = false
		m.eos[0] = true
		if ids := tok.Encode("\n\n"); len(ids) == 1 {
			m.eos[int64(ids[0])] = true
		}
	}
	if spec.GGUF == "" && spec.Repo != "" {
		mt := modelType
		if mt == "sdar" {
			m.Diffusion = true
			m.SDAR = models.DefaultSDAROpts()
			m.SDAR.EOS = m.SDAR.EOS[:0]
			for id := range m.eos {
				m.SDAR.EOS = append(m.SDAR.EOS, id)
			}
		}
		if mt == "llada" || mt == "Dream" {
			if m.MaskID, err = models.MaskTokenID(spec.Repo); err != nil {
				return nil, err
			}
			m.Diffusion, m.Masked = true, mt
		}
	}
	m.LoadTime = time.Since(t0)
	return m, nil
}

// generateDiffusion is Generate for block-diffusion models: whole blocks
// arrive at once, so streaming happens per finished block.
func (m *Model) generateDiffusion(ctx context.Context, ids []int32, opts GenOpts, onToken func(string), st Stats) (string, Stats, error) {
	llm, ok := m.LM.(*models.Llama)
	if !ok {
		return "", st, errors.New("engine: diffusion decoding needs a models.Llama")
	}
	if m.Masked != "" {
		return m.generateMasked(ctx, llm, ids, opts, onToken, st)
	}
	sd := m.SDAR
	sd.MaxTokens = opts.MaxTokens
	sd.Temperature, sd.TopK, sd.TopP, sd.Seed = opts.Temperature, opts.TopK, opts.TopP, opts.Seed
	if sd.Seed == 0 {
		sd.Seed = rand.Uint64()
	}
	var gen []int32
	var out strings.Builder
	emitted := 0
	flush := func(final bool) {
		text := m.Tok.Decode(gen)
		if !final && strings.HasSuffix(text, "�") {
			text = strings.TrimSuffix(text, "�")
		}
		if len(text) > emitted {
			delta := text[emitted:]
			emitted = len(text)
			out.WriteString(delta)
			if onToken != nil {
				onToken(delta)
			}
		}
	}
	t0 := time.Now()
	st.Stop = "length"
	toks, err := llm.GenerateDiffusion(toI64(ids), sd, func(block []int64) {
		for _, t := range block {
			gen = append(gen, int32(t))
		}
		st.Tokens = len(gen)
		flush(false)
	})
	if err != nil {
		return out.String(), st, err
	}
	if len(toks) < opts.MaxTokens {
		st.Stop = "eos"
	}
	if ctx.Err() != nil {
		st.Stop = "cancel"
	}
	flush(true)
	st.DecodeMS = float64(time.Since(t0).Microseconds()) / 1000
	if st.DecodeMS > 0 {
		st.TokPerSec = float64(st.Tokens) / (st.DecodeMS / 1000)
	}
	return out.String(), st, nil
}

// generateMasked is Generate for masked-diffusion LMs: a canvas of
// MaxTokens masks (LLaDA: rounded up to its 32-token blocks) denoised one
// token per step - LLaDA's low-confidence remasking, Dream's entropy
// ordering - then cut at the first end-of-sequence token. The text arrives
// at the end: tokens are committed out of order.
func (m *Model) generateMasked(ctx context.Context, llm *models.Llama, ids []int32, opts GenOpts, onToken func(string), st Stats) (string, Stats, error) {
	o := models.MaskedDiffusionOpts{MaskID: m.MaskID, GenLength: opts.MaxTokens, Temperature: float64(opts.Temperature),
		TopP: float64(opts.TopP), TopK: opts.TopK}
	seed := opts.Seed
	if seed == 0 {
		seed = rand.Uint64()
	}
	o.Rng = rand.New(rand.NewPCG(seed, seed^0x9E3779B97F4A7C15))
	var cancelled bool
	o.OnStep = func(int, []int64) { cancelled = cancelled || ctx.Err() != nil }
	t0 := time.Now()
	var toks []int64
	var err error
	if m.Masked == "llada" {
		const block = 32
		o.BlockLength = block
		o.GenLength = (o.GenLength + block - 1) / block * block
		o.Steps = o.GenLength
		toks, err = models.LLaDAGenerate(llm, toI64(ids), o)
	} else {
		o.Steps, o.Alg = o.GenLength, "entropy"
		toks, err = models.DreamGenerate(llm, toI64(ids), o)
	}
	if err != nil {
		return "", st, err
	}
	st.Stop = "length"
	var gen []int32
	for _, t := range toks {
		if m.eos[t] {
			st.Stop = "eos"
			break
		}
		gen = append(gen, int32(t))
	}
	if cancelled {
		st.Stop = "cancel"
	}
	text := m.Tok.Decode(gen)
	if onToken != nil && text != "" {
		onToken(text)
	}
	st.Tokens = len(gen)
	st.DecodeMS = float64(time.Since(t0).Microseconds()) / 1000
	if st.DecodeMS > 0 {
		st.TokPerSec = float64(st.Tokens) / (st.DecodeMS / 1000)
	}
	return text, st, nil
}

// Busy reports whether a generation is in flight.
func (m *Model) Busy() bool {
	if m.mu.TryLock() {
		m.mu.Unlock()
		return false
	}
	return true
}

// Prompt renders msgs with the model's chat template.
func (m *Model) Prompt(msgs []Message) string { return m.Template.Render(msgs) }

// Generate streams a reply for msgs. onToken receives decoded text deltas
// (never partial UTF-8). It returns the full reply text. Each call uses a
// fresh KV cache, so requests are independent; cancel via ctx.
func (m *Model) Generate(ctx context.Context, msgs []Message, opts GenOpts, onToken func(string)) (string, Stats, error) {
	if !m.mu.TryLock() {
		return "", Stats{}, ErrBusy
	}
	defer m.mu.Unlock()

	ids, err := m.PromptIDs(msgs, opts)
	if err != nil {
		return "", Stats{}, err
	}
	return m.generate(ctx, ids, msgs, opts, onToken)
}

// PromptIDs are the tokens of the prompt that Generate makes of msgs, images
// as one placeholder each.
func (m *Model) PromptIDs(msgs []Message, opts GenOpts) ([]int32, error) {
	if m.Template.Encode != nil {
		return m.Template.Encode(msgs, opts)
	}
	prompt := ""
	if ct := m.Template.Jinja; ct != nil {
		if opts.Effort != "" && opts.Effort != "off" {
			vars := map[string]any{"reasoning_effort": opts.Effort}
			if opts.NoThink {
				vars["enable_thinking"] = false
			}
			var err error
			if prompt, err = renderJinja(ct, msgs, vars); err != nil {
				return nil, fmt.Errorf("%w: reasoning effort %s: %w", ErrOptions, opts.Effort, err)
			}
		} else if opts.NoThink || opts.Effort == "off" {
			prompt, _ = renderJinja(ct, msgs, map[string]any{"enable_thinking": false})
		}
	}
	if prompt == "" {
		prompt = m.Prompt(msgs)
	}
	ids := m.Tok.Encode(prompt)
	if m.hasBOS && (len(ids) == 0 || int64(ids[0]) != m.bos) {
		ids = append([]int32{int32(m.bos)}, ids...)
	}
	return ids, nil
}

// GenerateTokens is Generate on a prompt already tokenized: ids are used as
// they are, with no chat template and no BOS added.
func (m *Model) GenerateTokens(ctx context.Context, ids []int32, opts GenOpts, onToken func(string)) (string, Stats, error) {
	if !m.mu.TryLock() {
		return "", Stats{}, ErrBusy
	}
	defer m.mu.Unlock()
	for i, id := range ids {
		if id < 0 || int(id) >= m.LM.VocabSize() {
			return "", Stats{}, fmt.Errorf("engine: token %d of the prompt is %d, outside the vocabulary of %d", i, id, m.LM.VocabSize())
		}
	}
	return m.generate(ctx, ids, nil, opts, onToken)
}

// generate runs the prompt ids; msgs is the conversation behind them, for
// its images. m.mu is held.
func (m *Model) generate(ctx context.Context, ids []int32, msgs []Message, opts GenOpts, onToken func(string)) (string, Stats, error) {
	if opts.MaxTokens <= 0 {
		opts.MaxTokens = 512
	}
	drafts, speculate, err := parseSpeculate(opts.Speculate)
	if err != nil {
		return "", Stats{}, err
	}
	var rng *rand.Rand
	if opts.Seed != 0 {
		rng = rand.New(rand.NewPCG(opts.Seed, opts.Seed^0x9E3779B97F4A7C15))
	} else {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	sample := models.SampleOpts{Temperature: opts.Temperature, TopK: opts.TopK, TopP: opts.TopP, Rng: rng}

	if len(ids) == 0 {
		return "", Stats{}, errors.New("engine: empty prompt")
	}
	cache := models.NewKVCache(m.LM.NumLayers())
	defer cache.Reset()
	// forward returns the last position's logits as a (1, V) tensor, on the
	// device for the text path so sampling can stay there (sampleDevice).
	forward := func(tokens []int64) (*tensor.Tensor, error) { return m.stepLast(tokens, cache) }
	prompt := toI64(ids)
	images := hasImages(msgs)
	if images {
		if m.Diffusion {
			return "", Stats{}, errors.New("engine: diffusion LMs do not take images")
		}
		mm, p, err := m.multimodal(msgs, ids, cache)
		if err != nil {
			return "", Stats{}, err
		}
		prompt = p
		forward = func(tokens []int64) (*tensor.Tensor, error) {
			row, err := mm(tokens)
			if err != nil {
				return nil, err
			}
			return tensor.New(row, []int{1, len(row)}, device.CPU())
		}
	}
	maxPos := m.LM.MaxContext()
	if len(prompt)+opts.MaxTokens > maxPos {
		if len(prompt) >= maxPos {
			return "", Stats{}, fmt.Errorf("engine: prompt has %d tokens, model max is %d", len(prompt), maxPos)
		}
		opts.MaxTokens = maxPos - len(prompt)
	}

	var st Stats
	st.PromptTokens = len(prompt)
	if m.Diffusion {
		return m.generateDiffusion(ctx, ids, opts, onToken, st)
	}
	if l, ok := m.LM.(*models.Llama); ok && l.MTP != nil && opts.Temperature == 0 && !images && !opts.IgnoreEOS && opts.Speculate != "off" {
		return m.generateSpec(ctx, l, ids, opts, onToken, st)
	}
	if speculate && !images {
		if lm := m.specModel(); lm != nil {
			return m.generateMTP(ctx, lm, prompt, drafts, opts, sample, onToken, st)
		}
	}

	t0 := time.Now()
	var row *tensor.Tensor
	if images {
		row, err = forward(prompt)
	} else {
		// In chunks when the prompt is long. The cache is sized for the
		// whole run now: the decode graph reserves that length anyway, and
		// growing a long cache would hold two of them.
		if device.IsCUDA(m.Dev) || len(prompt) > 4096 {
			cache.MinCapacity = len(prompt) + opts.MaxTokens
		}
		row, err = models.Prefill(m.LM, prompt, cache, m.Dev)
	}
	if err != nil {
		return "", st, fmt.Errorf("prefill: %w", err)
	}
	// Launches are asynchronous: wait for the prompt's GPU work so PrefillMS
	// is the prefill and not its issue time (and the first decode token does
	// not inherit it).
	if err := m.sync(); err != nil {
		return "", st, fmt.Errorf("prefill: %w", err)
	}
	st.PrefillMS = float64(time.Since(t0).Microseconds()) / 1000
	if !device.IsCPU(m.Dev) {
		runtime.GC() // the prefill's activations and full-sequence logits
	}
	// Decode as a CUDA graph when the model's single-token step captures:
	// one upload and one launch per token. Anything that does not capture
	// (a per-token host round trip, a model without the device-side
	// position path) decodes eagerly, logged once.
	var graph *models.DecodeGraph
	if !images && device.IsCUDA(m.Dev) && os.Getenv("LIGHT_CUDA_GRAPHS") != "0" {
		g, err := models.NewDecodeGraph(m.LM, cache, m.Dev, len(prompt)+opts.MaxTokens)
		if err != nil {
			graphFallbackOnce.Do(func() { log.Printf("engine: decoding eagerly: %v", err) })
		} else {
			graph = g
			defer graph.Close()
			eager := forward
			forward = func(tokens []int64) (*tensor.Tensor, error) {
				if len(tokens) != 1 {
					return eager(tokens)
				}
				return graph.Step(tokens[0])
			}
		}
	}

	var gen []int32
	var out strings.Builder
	flush := m.flusher(&gen, &out, onToken)

	t1 := time.Now()
	st.Stop = "length"
	for step := 0; step < opts.MaxTokens; step++ {
		if ctx.Err() != nil {
			st.Stop = "cancel"
			break
		}
		next, err := m.sampleDevice(row, sample)
		if err != nil {
			return out.String(), st, fmt.Errorf("sample step %d: %w", step, err)
		}
		if step == 0 {
			st.FirstTokenMS = float64(time.Since(t0).Microseconds()) / 1000
		}
		st.TotalMS = float64(time.Since(t0).Microseconds()) / 1000
		if m.eos[int64(next)] && !opts.IgnoreEOS {
			st.Stop = "eos"
			break
		}
		gen = append(gen, int32(next))
		st.Tokens++
		flush(false)
		if step+1 == opts.MaxTokens {
			break
		}
		row, err = forward([]int64{int64(next)})
		if err != nil {
			return out.String(), st, fmt.Errorf("decode step %d: %w", step, err)
		}
		if gcEvery := 8; step%gcEvery == gcEvery-1 && graph == nil || graph != nil && step%64 == 63 {
			runtime.GC() // release device buffers of finished steps (a graph step allocates only the sampler's output)
		}
	}
	flush(true)
	if graph != nil {
		if err := m.sync(); err != nil { // the last step's work, before Close releases its buffers
			return out.String(), st, err
		}
	}
	st.DecodeMS = float64(time.Since(t1).Microseconds()) / 1000
	if st.DecodeMS > 0 {
		st.TokPerSec = float64(st.Tokens) / (st.DecodeMS / 1000)
	}
	st.IDs = gen
	return out.String(), st, nil
}

// flusher returns a function that streams the text of *gen not yet sent
// (to out and onToken), holding back a trailing partial UTF-8 sequence
// unless final.
func (m *Model) flusher(gen *[]int32, out *strings.Builder, onToken func(string)) func(final bool) {
	// The tokens from sent on have not been sent whole. They are decoded with
	// the few before them (from base on), whose text comes off again: a
	// tokenizer that treats the first token of a text specially then does not
	// see one here, and a long reply is not decoded anew at every token.
	base, sent := 0, 0
	emitted := 0 // bytes of the text from base on that were sent
	return func(final bool) {
		text := m.Tok.Decode((*gen)[base:])
		// Hold back a trailing replacement char: the next token may complete
		// the multi-byte sequence.
		whole := !strings.HasSuffix(text, "�")
		if !final && !whole {
			text = strings.TrimSuffix(text, "�")
		}
		if len(text) > emitted {
			delta := text[emitted:]
			emitted = len(text)
			out.WriteString(delta)
			if onToken != nil {
				onToken(delta)
			}
		}
		if n := len(*gen); whole && n-sent >= 8 {
			base, sent = sent, n
			emitted = len(m.Tok.Decode((*gen)[base:]))
		}
	}
}

// generateSpec is greedy decoding through models.SpecGreedy (MTP draft
// head): the same tokens as the plain loop, fewer main-model forwards when
// drafts are accepted. Prefill time is measured to the first token.
func (m *Model) generateSpec(ctx context.Context, l *models.Llama, ids []int32, opts GenOpts, onToken func(string), st Stats) (string, Stats, error) {
	var gen []int32
	var out strings.Builder
	flush := m.flusher(&gen, &out, onToken)
	t0 := time.Now()
	var t1 time.Time
	st.Stop = "length"
	ss, err := models.SpecGreedy(l, toI64(ids), opts.MaxTokens, func(tok int64) bool {
		if t1.IsZero() {
			t1 = time.Now()
			st.PrefillMS = float64(t1.Sub(t0).Microseconds()) / 1000
		}
		if ctx.Err() != nil {
			st.Stop = "cancel"
			return false
		}
		if m.eos[tok] {
			st.Stop = "eos"
			return false
		}
		gen = append(gen, int32(tok))
		st.Tokens++
		flush(false)
		if st.Tokens%8 == 0 {
			runtime.GC() // release device buffers of finished steps
		}
		return true
	})
	st.Drafted, st.Accepted, st.IDs = ss.Drafted, ss.Accepted, gen
	st.FirstTokenMS, st.TotalMS = st.PrefillMS, float64(time.Since(t0).Microseconds())/1000
	flush(true)
	if err != nil {
		return out.String(), st, fmt.Errorf("speculative decode: %w", err)
	}
	if !t1.IsZero() {
		st.DecodeMS = float64(time.Since(t1).Microseconds()) / 1000
	}
	if st.DecodeMS > 0 {
		st.TokPerSec = float64(st.Tokens) / (st.DecodeMS / 1000)
	}
	return out.String(), st, nil
}

// step runs tokens through the model and returns the last-position logits.
func (m *Model) step(tokens []int64, cache *models.KVCache) ([]float32, error) {
	x, err := tensor.New(tokens, []int{1, len(tokens)}, m.Dev)
	if err != nil {
		return nil, err
	}
	logits, err := m.LM.ForwardWithCache(x, cache)
	if err != nil {
		return nil, err
	}
	return m.lastLogits(logits, len(tokens))
}

// lastLogits returns the last position's row of (1, T, V) logits.
func (m *Model) lastLogits(logits *tensor.Tensor, T int) ([]float32, error) {
	cpu, err := logits.To(device.CPU())
	if err != nil {
		return nil, err
	}
	flat := tensor.MustSlice[float32](cpu)
	V := m.LM.VocabSize()
	off := (T - 1) * V
	return flat[off : off+V], nil
}

func toI64(ids []int32) []int64 {
	out := make([]int64, len(ids))
	for i, v := range ids {
		out[i] = int64(v)
	}
	return out
}

// ggufDir is where the catalog looks for GGUF files by default.
// GGUFDir is where the catalog looks for GGUF files: $LIGHT_GGUF_DIR, or
// ~/.cache/light/gguf.
func GGUFDir() string { return ggufDir() }

func ggufDir() string {
	if v := os.Getenv("LIGHT_GGUF_DIR"); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".cache", "light", "gguf")
}

// PickDevice resolves a device name ("gpu", "webgpu", "cpu" or "" for
// CUDA when present, else the CPU) as Load does.
func PickDevice(name string) (device.Device, error) { return pickDevice(name) }

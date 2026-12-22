package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// QwenImage21 is diffusers' QwenImage21Pipeline (Qwen-Image 2.1), text to
// image and editing with condition images, without guidance by default (true_cfg_scale 1; TrueCFG adds it): the Qwen3-VL text
// encoder's last-layer states before its final norm (system prompt
// dropped), the single-stream Qwen-Image 2.1 DiT, flow-matching Euler with
// a dynamic exponential shift and a terminal stretch, and the RGBA
// Qwen-Image 2.1 VAE.
type QwenImage21 struct {
	TextEncoder *models.Llama // Qwen3-VL's text model
	Tok         tokenizer.Tokenizer
	Transformer *models.QwenImage21Transformer
	VAE         *models.QwenImageVAE
	Scheduler   *FlowMatchEuler
	Dev         device.Device

	encDev device.Device
	dir    string
	opts   QwenImage21LoadOptions
	depth  int                // the text encoder's decoder layers
	fixed  []float64          // sample_sigmas: the pipeline's own schedule
	loras  []*models.FluxLoRA // parsed once, applied per transformer load
	// promptMemo is the last prompt's text states (and the negative
	// prompt's under guidance).
	promptMemo
	residency
	teach *teacherForcing // tests: cond["embeds"] for the text states
}

// QwenImage21LoadOptions adjust LoadQwenImage21.
type QwenImage21LoadOptions struct {
	// Loras are adapters applied to the transformer as side paths, in
	// order (models.LoadQwenImage21LoRA reads the layouts on the Hub); a session
	// swaps them with SetLoras.
	Loras         []FluxLoRA
	TokenizerJSON string        // overrides <repo>/processor/tokenizer.json
	Storage16     bool          // BF16 weight storage for the text encoder and transformer
	EncoderDevice device.Device // the text encoder's device (nil: dev)
	Sequential    bool          // load the text encoder and transformer in turn
	// HostCache is Sequential with the models' checkpoint files held in
	// host memory (pinned on CUDA): each per-phase load is one fast upload
	// per tensor (Residency HostCached; ErrHostMemory when they do not fit).
	HostCache bool
	// StreamEncoder keeps the transformer loaded and runs the text encoder
	// layer by layer (StreamedEncoder). When the models load in turn and the
	// encoder does not fit a CUDA device (17 GB at BF16), its layers are
	// streamed for that phase without it.
	StreamEncoder bool
	// KeepFP8 keeps an FP8 transformer (light convert, ComfyUI's scaled FP8)
	// at 8 bits.
	KeepFP8 bool
	// Components replaces component folders ("transformer", "text_encoder");
	// the repo's own weights for them are then not downloaded. The
	// transformer may be a folder (config.json + safetensors, e.g. a
	// fine-tune of the same architecture) or one .safetensors file in
	// diffusers' or ComfyUI's layout.
	Components map[string]string
	// Mixed16 computes the transformer at BF16 on CUDA tensor cores
	// (nn.WithWeightStorage16Mixed: GEMMs with F32 accumulation), as
	// diffusers runs it; needs Storage16. The text encoder stays exact; the
	// CPU and WebGPU paths are unchanged.
	Mixed16 bool
}

// qwenImage21Index is the part of model_index.json the pipeline reads.
type qwenImage21Index struct {
	Class string `json:"_class_name"`
	// SampleSigmas is the schedule a distilled release was trained on
	// (Qwen-Image-2.1-Turbo: 8 steps), without the terminal 0.
	SampleSigmas []float64 `json:"sample_sigmas"`
}

func (x qwenImage21Index) steps() int {
	if n := len(x.SampleSigmas); n > 0 {
		return n
	}
	return 40
}

func (p *QwenImage21) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

// openQwenImage21 reads the pipeline's index, without any weight.
func openQwenImage21(repo string, o QwenImage21LoadOptions) (*QwenImage21, error) {
	dir, err := snapshotExcept(repo, o.Components)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx qwenImage21Index
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	if idx.Class != "QwenImage21Pipeline" {
		return nil, fmt.Errorf("qwen-image 2.1: %s is a %s, not a QwenImage21Pipeline", repo, idx.Class)
	}
	for _, s := range idx.SampleSigmas {
		if s <= 0 || s > 1 {
			return nil, fmt.Errorf("qwen-image 2.1: sample_sigmas %v, want values in (0, 1]", idx.SampleSigmas)
		}
	}
	p := &QwenImage21{dir: dir, opts: o, fixed: idx.SampleSigmas}
	if p.depth, err = models.HFNumLayers(p.sub("text_encoder")); err != nil {
		return nil, fmt.Errorf("qwen-image 2.1 text_encoder: %w", err)
	}
	return p, nil
}

// LoadQwenImage21 loads a QwenImage21Pipeline folder (or Hub repo).
func LoadQwenImage21(repo string, dev device.Device, o QwenImage21LoadOptions) (*QwenImage21, error) {
	p, err := openQwenImage21(repo, o)
	if err != nil {
		return nil, err
	}
	p.Dev, p.encDev = dev, dev
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = filepath.Join(p.sub("processor"), "tokenizer.json")
	}
	if p.Tok, err = tokenizer.Load(tj); err != nil {
		return nil, fmt.Errorf("qwen-image 2.1 tokenizer: %w", err)
	}
	if p.VAE, err = models.LoadQwenImageVAE(p.sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("qwen-image 2.1 vae: %w", err)
	}
	if p.Scheduler, err = LoadFlowMatchEuler(p.sub("scheduler")); err != nil {
		return nil, err
	}
	p.res = residencyOf(o.Sequential, o.HostCache)
	if o.StreamEncoder {
		p.res = StreamedEncoder
	}
	if !p.inTurn() {
		if err := p.loadEncoder(); err != nil {
			return nil, err
		}
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
	}
	if err := p.finishLoad(p.SetResidency); err != nil {
		return nil, err
	}
	return p, nil
}

// qwenImage21EncoderWork is the room left beside a resident text encoder.
const qwenImage21EncoderWork = 1 << 30

func (p *QwenImage21) loadEncoder() error {
	dir := p.sub("text_encoder")
	o := encoderOptions(p.depth, p.res, p.encDev)
	if p.inTurn() && device.IsCUDA(p.encDev) {
		sz, err := pipelineSizes(dir, p.depth, p.sub("transformer"), p.opts.Storage16, p.opts.KeepFP8)
		if err != nil {
			return err
		}
		if o.Stream = sz.Encoder+qwenImage21EncoderWork > deviceFree(); o.Stream && p.Notes != nil {
			fmt.Fprintf(p.Notes, "text encoder: %.1f GB do not fit the device, its layers are streamed\n", float64(sz.Encoder)/1e9)
		}
	}
	if err := store16(p.opts.Storage16, false, func() (err error) {
		p.TextEncoder, err = models.LoadCausalLMFromHFOpts(dir, p.encDev, dtype.F32, o)
		return
	}); err != nil {
		p.TextEncoder = nil
		return fmt.Errorf("qwen-image 2.1 text_encoder: %w", err)
	}
	return nil
}

func (p *QwenImage21) loadTransformer() error {
	if err := store16(p.opts.Storage16, p.opts.Mixed16, func() (err error) {
		if p.Transformer, err = models.LoadQwenImage21TransformerOpts(p.sub("transformer"), p.Dev,
			models.QwenImage21TransformerLoadOptions{KeepFP8: p.opts.KeepFP8}); err != nil {
			return err
		}
		return applyLoadedLoras(p.Transformer, p.opts.Loras, &p.loras, models.LoadQwenImage21LoRA)
	}); err != nil {
		p.Transformer = nil
		return fmt.Errorf("qwen-image 2.1 transformer: %w", err)
	}
	return nil
}

// QwenImage21Options control one generation.
type QwenImage21Options struct {
	Prompt string
	// TrueCFG above 1 is classifier-free guidance (diffusers'
	// true_cfg_scale): a second transformer pass a step on Negative (empty
	// reads as " "), the velocity neg + TrueCFG * (cond - neg). The model
	// itself is meant to run without it (1, the default).
	Negative string
	TrueCFG  float32
	// Images are an edit's condition images, "<image1>", "<image2>", ... to
	// the model: the text encoder sees each, and its latent tokens join the
	// prompt's. Each is resized to about OutputResolution squared pixels.
	Images []image.Image
	// OutputResolution (default 1024) is the side of the square whose area
	// the condition images and the default size have.
	OutputResolution int
	// Width, Height are in pixels, multiples of 32; by default
	// OutputResolution squared, at the last of the Images' shape.
	Width, Height int
	// Steps defaults to 40; a pipeline with sample_sigmas (Turbo) always
	// runs those, and any other count is an error.
	Steps int
	// NoShiftTerminal drops the scheduler's stretch of the last sigma to
	// 0.02 (shift_terminal): few-step LoRAs are distilled on the schedule
	// without it.
	NoShiftTerminal bool
	Seed            uint64
	Latents         *tensor.Tensor // (1, 64, H/16, W/16) initial noise, to match a reference run
	// Img2Img, when its Image is set, starts from that image (RGBA; resized
	// to Width x Height, which default to its size) VAE-encoded and noised
	// to the schedule's strength point (SDEdit, FluxImg2ImgPipeline's
	// recipe); Latents is then the noise.
	Img2Img Img2Img
	// OnStep, when set, sees the latents after each step and the velocity
	// the transformer predicted, as FluxOptions.OnStep.
	OnStep func(step int, x, v *tensor.Tensor)
}

// QwenImage21Result is a generated image and what produced it.
type QwenImage21Result struct {
	Image        *tensor.Tensor // (1, 4, H, W) RGBA in [0, 1], on the CPU
	PromptEmbeds *tensor.Tensor // (1, L, D)
	IDs          []int64        // the full templated prompt, image slots included
	Sigmas       []float32
}

const qwenImage21System = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"

// encode returns the prompt embeddings: the last layer's states before the
// final norm, without the system-prompt tokens.
// With condition images (vis) their placeholders stand in front of the prompt.
func (p *QwenImage21) encode(prompt string, vis *qwen21Vision) (*tensor.Tensor, []int64, error) {
	if prompt == "" {
		prompt = " " // Qwen has no BOS: an empty prompt would leave nothing to read
	}
	if vis != nil {
		prompt = qwen21ImagePrompt(len(vis.grids)) + prompt
	}
	raw := p.Tok.Encode(qwenImage21System + "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n")
	drop := len(p.Tok.Encode(qwenImage21System))
	if drop >= len(raw) {
		return nil, nil, fmt.Errorf("qwen-image 2.1: empty prompt after the system tokens")
	}
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	p.encodes++
	var h *tensor.Tensor
	if vis == nil {
		x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
		if err != nil {
			return nil, nil, err
		}
		hs, err := p.TextEncoder.HiddenStatesPreNorm(x, []int{p.depth})
		if err != nil {
			return nil, nil, err
		}
		h = hs[0]
	} else {
		pad := p.TextEncoder.Cfg.ImageTokenID
		var err error
		if ids, err = vis.expandImagePads(ids, pad); err != nil {
			return nil, nil, err
		}
		pos, _, err := models.Qwen35RopeIndex(ids, pad, vis.grids, vis.merge)
		if err != nil {
			return nil, nil, err
		}
		x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
		if err != nil {
			return nil, nil, err
		}
		if h, err = p.TextEncoder.HiddenStatesQwen3VLPreNorm(x, vis.image, vis.deep, pos, p.depth); err != nil {
			return nil, nil, err
		}
	}
	e, err := h.Narrow(1, drop, len(ids)-drop)
	if err != nil {
		return nil, nil, err
	}
	if e, err = e.Contiguous(); err != nil {
		return nil, nil, err
	}
	e, err = e.To(p.Dev)
	return e, ids, err
}

// conditioning returns the prompt's text states (and the negative prompt's
// under guidance): the last image's when nothing changed, else encoded,
// loading and freeing the text encoder as the residency says.
func (p *QwenImage21) conditioning(o QwenImage21Options, refs *qwen21Refs, pt *phaseTimer) (promptCache, error) {
	cfg := o.TrueCFG > 1
	if p.teach.forced() {
		if len(refs.items) > 0 || cfg {
			return promptCache{}, fmt.Errorf("qwen-image 2.1: forced conditioning is for text to image without guidance")
		}
		e, err := p.teach.need("embeds")
		if err != nil {
			return promptCache{}, err
		}
		return promptCache{embeds: e, ids: make([]int64, e.Dim(1))}, nil // no system tokens to drop
	}
	key := fmt.Sprintf("%q %q %s", o.Prompt, o.Negative, refs.key)
	if c, ok := p.reuse(key, cfg); ok {
		return c, nil
	}
	var vis *qwen21Vision
	var err error
	if len(refs.items) > 0 {
		if vis, err = p.see(refs); err != nil {
			return promptCache{}, err
		}
		releaseMemory() // the tower: 2.3 GB at F32
		pt.mark("vision tower", vis.image)
	}
	if p.TextEncoder == nil {
		if err := p.loadEncoder(); err != nil {
			return promptCache{}, err
		}
		pt.mark("load encoder", nil)
	}
	c := promptCache{key: key}
	if c.embeds, c.ids, err = p.encode(o.Prompt, vis); err != nil {
		return promptCache{}, err
	}
	pt.mark(encodePhase(p.TextEncoder), c.embeds)
	if cfg {
		if c.neg, _, err = p.encode(o.Negative, vis); err != nil {
			return promptCache{}, err
		}
	}
	p.prompt = c
	p.afterEncode(p.TextEncoder, func() { p.TextEncoder = nil }, pt)
	return c, nil
}

// DefaultSteps is the step count Generate uses for Steps 0.
func (p *QwenImage21) DefaultSteps() int { return qwenImage21Index{SampleSigmas: p.fixed}.steps() }

// sigmas is the schedule for an image of tokens latent tokens.
func (p *QwenImage21) sigmas(o QwenImage21Options, tokens int) []float32 {
	s := *p.Scheduler
	if o.NoShiftTerminal {
		s.ShiftTerminal = nil
	}
	if len(p.fixed) > 0 {
		return s.SigmasFrom(p.fixed, tokens)
	}
	return s.Sigmas(o.Steps, tokens)
}

// cfgCombine is classifier-free guidance: neg + scale * (cond - neg).
func cfgCombine(neg, cond *tensor.Tensor, scale float32) (*tensor.Tensor, error) {
	d, err := ops.Sub(cond, neg)
	if err != nil {
		return nil, err
	}
	g, err := tensor.New([]float32{scale}, []int{1}, cond.Device())
	if err != nil {
		return nil, err
	}
	if d, err = ops.Mul(d, g); err != nil {
		return nil, err
	}
	return ops.Add(neg, d)
}

// Generate runs text-to-image.
func (p *QwenImage21) Generate(o QwenImage21Options) (*QwenImage21Result, error) {
	if o.Steps == 0 {
		o.Steps = p.DefaultSteps()
	}
	if n := len(p.fixed); n > 0 && o.Steps != n {
		return nil, fmt.Errorf("qwen-image 2.1: %d steps: this checkpoint always runs the %d of its model_index.json", o.Steps, n)
	}
	unit := p.VAE.Scale()
	if o.Img2Img.Image != nil && o.Width == 0 && o.Height == 0 {
		o.Width, o.Height = defaultSize(o.Img2Img.Image, 2*unit)
	}
	if o.OutputResolution == 0 {
		o.OutputResolution = 1024
	}
	if o.OutputResolution < 256 {
		return nil, fmt.Errorf("qwen-image 2.1: output resolution %d, want at least 256", o.OutputResolution)
	}
	dw, dh := o.OutputResolution, o.OutputResolution
	if n := len(o.Images); n > 0 {
		if o.Img2Img.Image != nil {
			return nil, fmt.Errorf("qwen-image 2.1: condition images and an init image together")
		}
		b := o.Images[n-1].Bounds()
		if b.Empty() {
			return nil, fmt.Errorf("qwen-image 2.1: image %d is empty", n)
		}
		dw, dh = qwen21Size(o.OutputResolution, b.Dx(), b.Dy())
	}
	if o.Width == 0 {
		o.Width = dw
	}
	if o.Height == 0 {
		o.Height = dh
	}
	// One vision-language image slot stands for 2 x 2 latent tokens: the grid is even.
	if o.Width%(2*unit) != 0 || o.Height%(2*unit) != 0 {
		return nil, fmt.Errorf("qwen-image 2.1: width and height must be multiples of %d", 2*unit)
	}
	pt := newPhaseTimer()
	refs, err := newQwen21Refs(o.Images, o.OutputResolution)
	if err != nil {
		return nil, err
	}
	cond, err := p.conditioning(o, refs, pt)
	if err != nil {
		return nil, err
	}
	drop := len(cond.ids) - cond.embeds.Dim(1) // the system tokens
	refTokens, err := p.refTokens(refs, cond.ids, drop)
	if err != nil {
		return nil, err
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	C := p.Transformer.Cfg.InChannels
	h, w := o.Height/unit, o.Width/unit
	lat := o.Latents
	if lat == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		noise := make([]float32, C*h*w)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
		if lat, err = tensor.New(noise, []int{1, C, h, w}, p.Dev); err != nil {
			return nil, err
		}
	}
	if lat.Dim(1) != C || lat.Dim(2) != h || lat.Dim(3) != w {
		return nil, fmt.Errorf("qwen-image 2.1: latents %v, want (1, %d, %d, %d)", lat.Shape(), C, h, w)
	}
	sigmas := p.sigmas(o, h*w)
	first := 0
	if o.Img2Img.Image != nil {
		if !p.VAE.HasEncoder() {
			return nil, fmt.Errorf("qwen-image 2.1: the VAE has no encoder weights; image-to-image needs them")
		}
		if first = startStep(o.Steps, o.Img2Img.Strength); first >= o.Steps {
			return nil, fmt.Errorf("qwen-image 2.1: strength %g leaves no steps", o.Img2Img.Strength)
		}
		z, err := p.imageLatents(o.Img2Img.Image, o.Width, o.Height)
		if err != nil {
			return nil, err
		}
		if lat, err = noised(z, lat, sigmas[first]); err != nil {
			return nil, err
		}
	}
	x, err := lat.Reshape(1, C, h*w)
	if err != nil {
		return nil, err
	}
	if x, err = transposeTokens(x); err != nil {
		return nil, err
	}
	// The images stand in front of either prompt, at the same places.
	prefix, err := p.Transformer.Prefix(cond.embeds, 0, refTokens...)
	if err != nil {
		return nil, err
	}
	var neg *models.QwenImage21Prefix
	if o.TrueCFG > 1 {
		if neg, err = p.Transformer.Prefix(cond.neg, 0, refTokens...); err != nil {
			return nil, err
		}
	}
	pt.mark("prefix", nil)
	for i := first; i < o.Steps; i++ {
		if x, err = p.teach.start(i, x); err != nil {
			return nil, err
		}
		t := (sigmas[i] * 1000) / 1000
		endProfile := stepProfile(i, p.Dev)
		v, err := p.Transformer.Denoise(x, h, w, t, prefix)
		if err != nil {
			return nil, fmt.Errorf("qwen-image 2.1 step %d: %w", i, err)
		}
		if neg != nil {
			nv, err := p.Transformer.Denoise(x, h, w, t, neg)
			if err != nil {
				return nil, fmt.Errorf("qwen-image 2.1 step %d (negative): %w", i, err)
			}
			if v, err = cfgCombine(nv, v, o.TrueCFG); err != nil {
				return nil, err
			}
		}
		dt, _ := tensor.New([]float32{sigmas[i+1] - sigmas[i]}, []int{1}, p.Dev)
		vel := v
		if v, err = ops.Mul(v, dt); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, v); err != nil {
			return nil, err
		}
		if o.OnStep != nil {
			o.OnStep(i, x, vel)
		}
		endProfile()
		pt.mark(fmt.Sprintf("step %d", i), x)
	}
	prefix, neg = nil, nil // before the decode: GBs of keys and values
	if p.inTurn() {
		p.Transformer = nil
		releaseMemory()
	}
	// Unpack, de-normalise with the latents' mean / std, decode.
	z, err := transposeTokens(x)
	if err != nil {
		return nil, err
	}
	if z, err = z.Reshape(1, C, h, w); err != nil {
		return nil, err
	}
	std, err := tensor.New(p.VAE.Cfg.LatentsStd, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	mean, err := tensor.New(p.VAE.Cfg.LatentsMean, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	if z, err = ops.Mul(z, std); err != nil {
		return nil, err
	}
	if z, err = ops.Add(z, mean); err != nil {
		return nil, err
	}
	img, err := decodeVAE(p.VAE.Decode, z, 0, p.offload) // no tiles: a different VAE
	if err != nil {
		return nil, err
	}
	if img, err = toUnitRange(img); err != nil {
		return nil, err
	}
	pt.mark("vae decode", img)
	return &QwenImage21Result{Image: img, PromptEmbeds: cond.embeds, IDs: cond.ids, Sigmas: sigmas}, nil
}

// imageLatents VAE-encodes img (as RGBA: an image without alpha is opaque;
// resized to w x h with Pillow's Lanczos) to normalised latents.
func (p *QwenImage21) imageLatents(img image.Image, w, h int) (*tensor.Tensor, error) {
	rgba, iw, ih := imageRGBA(img)
	return p.encodeRGBA(models.ResizeRGBALanczos(rgba, iw, ih, w, h), w, h)
}

// SetResidency switches how the text encoder and transformer are held
// (Residency); leaving Resident frees them. On an error (ErrHostMemory)
// the residency is unchanged.
func (p *QwenImage21) SetResidency(r Residency) error {
	if r == StreamedEncoder {
		p.setStreamed(func() { p.TextEncoder = nil }, p.drop)
		return nil
	}
	if p.res == StreamedEncoder {
		p.TextEncoder = nil // a streamed encoder; the next one loads as r says
	}
	return p.set(r, p.Dev, p.drop, p.sub("text_encoder"), p.sub("transformer"))
}

// HostCache is ZImage.HostCache.
func (p *QwenImage21) HostCache() (bytes int64, pinned bool) {
	if p.res == StreamedEncoder {
		return streamedHostCache(p.TextEncoder, p.encDev)
	}
	return p.residency.HostCache()
}

// StreamHostErr is why a streamed encoder reads its layers from the mapped
// files instead of a host copy (nil otherwise).
func (p *QwenImage21) StreamHostErr() error { return streamedHostErr(p.res, p.TextEncoder) }

// QwenImage21Footprint estimates the device memory of LoadQwenImage21(repo,
// o) without loading any weight (configs and safetensors headers).
func QwenImage21Footprint(repo string, o QwenImage21LoadOptions) (PipelineSizes, error) {
	p, err := openQwenImage21(repo, o)
	if err != nil {
		return PipelineSizes{}, err
	}
	return pipelineSizes(p.sub("text_encoder"), p.depth, p.sub("transformer"), o.Storage16, o.KeepFP8)
}

// HasLoras reports whether the transformer runs with adapters.
func (p *QwenImage21) HasLoras() bool { return len(p.opts.Loras) > 0 }

func (p *QwenImage21) drop() { p.TextEncoder, p.Transformer = nil, nil }

// offload frees resident models for the decode (Flux2.offload).
func (p *QwenImage21) offload() bool {
	if p.TextEncoder == nil && p.Transformer == nil {
		return false
	}
	p.drop()
	return true
}

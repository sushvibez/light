package diffusion

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// ZImage is diffusers' ZImagePipeline (Z-Image, Z-Image-Turbo): the Qwen3
// text encoder's second-to-last hidden states of the real prompt tokens as
// the caption, the Z-Image S3-DiT, flow-matching Euler (the model predicts
// the negated velocity at time 1 − sigma) with optional classifier-free
// guidance, and the FLUX.1 VAE.
type ZImage struct {
	TextEncoder *models.Llama // Qwen3
	Tok         tokenizer.Tokenizer
	Transformer *models.ZImageTransformer
	VAE         *models.FluxVAE
	Scheduler   *FlowMatchEuler
	Dev         device.Device

	vaeScale int
	encDev   device.Device // the text encoder's device
	inC      int           // the transformer's in_channels
	dir      string
	opts     ZImageLoadOptions
	loras    []*models.FluxLoRA // parsed once, applied per transformer load
	encFull  int                // the text encoder checkpoint's decoder layers
	// promptMemo is the last prompt's caption (and the negative prompt's
	// under guidance): Generate reuses it for the same prompts and length,
	// with no encoder load or run; Notes and Encodes come with it.
	promptMemo
	residency
}

// ZImageLoadOptions adjust LoadZImage.
type ZImageLoadOptions struct {
	// Loras are adapters applied to the transformer as side paths, in
	// order (models.LoadZImageLoRA reads the layouts on the Hub); a session
	// swaps them with SetLoras.
	Loras         []FluxLoRA
	TokenizerJSON string // overrides <repo>/tokenizer/tokenizer.json
	Storage16     bool   // BF16 weight storage for the text encoder and transformer
	// EncoderDevice runs the text encoder elsewhere (nil: dev). It runs
	// once per image, so the CPU frees the GPU for the transformer.
	EncoderDevice device.Device
	// Sequential keeps only the tokenizer, VAE and scheduler resident:
	// Generate loads the text encoder, encodes, frees it, then loads the
	// transformer, denoises and frees it before decoding. Peak memory is the
	// larger model instead of both, at the cost of loading per image.
	Sequential bool
	// HostCache is Sequential with the models' checkpoint files held in
	// host memory (pinned on CUDA): each per-phase load is one fast upload
	// per tensor (Residency HostCached; ErrHostMemory when they do not fit).
	HostCache bool
	// KeepFP8 keeps an FP8 transformer checkpoint (2-D weights F8E4M3, per-
	// tensor weight_scale optional; scripts/verify/make_zimage_fp8_real.py)
	// at 8 bits, widened inside each matmul (BF16 GEMMs on CUDA under
	// Storage16, as the BF16 weights compute there).
	KeepFP8 bool
	// Components overrides a component folder by its model_index name
	// ("transformer", "vae", "text_encoder", "tokenizer", "scheduler");
	// the repo's weights for it are not downloaded.
	Components map[string]string
	// StreamEncoder starts in the StreamedEncoder residency: the
	// transformer resident, the text encoder run layer by layer from host
	// memory (or the mapped files).
	StreamEncoder bool
}

// sub is the folder of component s (Components or the repo's).
func (p *ZImage) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

// LoadZImage loads a ZImagePipeline folder (or Hub repo) onto dev at F32.
func LoadZImage(repo string, dev device.Device, o ZImageLoadOptions) (*ZImage, error) {
	dir, err := snapshotExcept(repo, o.Components)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class string `json:"_class_name"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	if idx.Class != "ZImagePipeline" {
		return nil, fmt.Errorf("z-image: %s is a %s, not a ZImagePipeline", repo, idx.Class)
	}
	p := &ZImage{Dev: dev, encDev: dev, dir: dir, opts: o}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	sub := p.sub
	if p.inC, err = transformerInChannels(sub("transformer")); err != nil {
		return nil, fmt.Errorf("z-image transformer: %w", err)
	}
	if p.encFull, err = models.HFNumLayers(sub("text_encoder")); err != nil {
		return nil, fmt.Errorf("z-image text_encoder: %w", err)
	}
	if p.encFull < 2 {
		return nil, fmt.Errorf("z-image text_encoder: %d decoder layers, want >= 2", p.encFull)
	}
	p.res = residencyOf(o.Sequential, o.HostCache)
	if o.StreamEncoder {
		p.res = StreamedEncoder
	}
	if !p.inTurn() {
		if err = p.loadEncoder(); err != nil {
			return nil, err
		}
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = filepath.Join(sub("tokenizer"), "tokenizer.json")
	}
	if p.Tok, err = tokenizer.Load(tj); err != nil {
		return nil, fmt.Errorf("z-image tokenizer: %w", err)
	}
	if !p.inTurn() {
		if err = p.loadTransformer(); err != nil {
			return nil, err
		}
	}
	if p.VAE, err = models.LoadFluxVAE(sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("z-image vae: %w", err)
	}
	if p.Scheduler, err = LoadFlowMatchEuler(sub("scheduler")); err != nil {
		return nil, err
	}
	raw, err = os.ReadFile(filepath.Join(sub("vae"), "config.json"))
	if err != nil {
		return nil, err
	}
	var vc struct {
		BlockOut []int `json:"block_out_channels"`
	}
	if err := json.Unmarshal(raw, &vc); err != nil {
		return nil, err
	}
	p.vaeScale = 1 << (len(vc.BlockOut) - 1)
	if err := p.finishLoad(p.SetResidency); err != nil {
		return nil, err
	}
	return p, nil
}

func (p *ZImage) load16(f func() error) error {
	if p.opts.Storage16 {
		return nn.WithWeightStorage16(dtype.BF16, f)
	}
	return f()
}

// captionLayer is the hidden state Z-Image conditions on: the output of
// the second-to-last decoder layer (hidden_states[-2], before any final
// norm). The encoder loads only the layers up to it and no LM head.
func (p *ZImage) captionLayer() int { return p.encFull - 1 }

// loadEncoder loads the text encoder's first captionLayer decoder layers,
// streamed in the StreamedEncoder residency.
func (p *ZImage) loadEncoder() (err error) {
	o := encoderOptions(p.captionLayer(), p.res, p.encDev)
	if err = p.load16(func() (err error) {
		p.TextEncoder, err = models.LoadCausalLMFromHFOpts(p.sub("text_encoder"), p.encDev, dtype.F32, o)
		return
	}); err != nil {
		return fmt.Errorf("z-image text_encoder: %w", err)
	}
	return nil
}

// loadTransformer loads the DiT; with 16-bit storage its linears compute
// at BF16 on CUDA (nn.WithWeightStorage16Mixed), as diffusers runs it.
func (p *ZImage) loadTransformer() (err error) {
	load := p.load16
	if p.opts.Storage16 {
		load = func(f func() error) error { return nn.WithWeightStorage16Mixed(dtype.BF16, f) }
	}
	if err = load(func() (err error) {
		if p.Transformer, err = models.LoadZImageTransformerOpts(p.sub("transformer"), p.Dev,
			models.ZImageTransformerLoadOptions{KeepFP8: p.opts.KeepFP8}); err != nil {
			return err
		}
		return applyLoadedLoras(p.Transformer, p.opts.Loras, &p.loras, models.LoadZImageLoRA)
	}); err != nil {
		return fmt.Errorf("z-image transformer: %w", err)
	}
	return nil
}

// ZImageOptions control one generation.
type ZImageOptions struct {
	Prompt         string
	NegativePrompt string
	Width, Height  int     // pixels, default 1024
	Steps          int     // default 8 (Turbo)
	Guidance       float32 // classifier-free guidance; 0 (Turbo) disables it
	MaxSeqLen      int     // prompt tokens kept at most, default 512
	Seed           uint64
	Latents        *tensor.Tensor // (C, H/vae·2, W/vae·2) initial noise, to match a reference run
	// Img2Img, when its Image is set, starts from that image noised to the
	// schedule's strength point (ZImageImg2ImgPipeline); Width / Height then
	// default to the image's. Noise is the (C, h, w) noise (seeded when nil).
	Img2Img Img2Img
	Noise   *tensor.Tensor
	// OnStep, when set, sees the latents (C, h, w) after each step and the
	// model's prediction the step used (the negated velocity, after
	// guidance). step counts from 0, or from the start step for img2img.
	OnStep func(step int, x, v *tensor.Tensor)
	// Last: no image follows this one (a one-shot run), so models still
	// resident after the steps (the streamed encoder's transformer) are
	// freed before a VAE decode that would otherwise tile for memory; the
	// image is then the one loading in turn makes.
	Last bool
}

// ZImageResult is a generated image and what produced it.
type ZImageResult struct {
	Image   *tensor.Tensor // (1, 3, H, W) in [0, 1], on the CPU
	Caption *tensor.Tensor // (L, D) text conditioning
	IDs     []int64
	Sigmas  []float32
}

// qwen3ThinkingPrompt is Qwen3's chat template for one user turn with
// thinking enabled (Z-Image's apply_chat_template(..., enable_thinking=True)).
func qwen3ThinkingPrompt(s string) string {
	return "<|im_start|>user\n" + s + "<|im_end|>\n<|im_start|>assistant\n"
}

// encode returns the caption (L, D): the hidden states after the
// second-to-last layer for the real tokens. Real tokens never attend to
// the padding the pipeline adds, so the unpadded run is exact.
func (p *ZImage) encode(prompt string, maxLen int) (*tensor.Tensor, []int64, error) {
	raw := p.Tok.Encode(qwen3ThinkingPrompt(prompt))
	if len(raw) > maxLen {
		raw = raw[:maxLen]
	}
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	p.encodes++
	hs, err := p.TextEncoder.HiddenStates(x, []int{p.captionLayer()}, 0)
	if err != nil {
		return nil, nil, err
	}
	c, err := hs[0].Reshape(len(ids), hs[0].Dim(2))
	if err != nil {
		return nil, nil, err
	}
	c, err = c.To(p.Dev)
	return c, ids, err
}

// DefaultSteps is the step count Generate uses for Steps 0 (Turbo).
func (p *ZImage) DefaultSteps() int { return 8 }

// Generate runs the pipeline.
func (p *ZImage) Generate(o ZImageOptions) (*ZImageResult, error) {
	if o.Steps == 0 {
		o.Steps = p.DefaultSteps()
	}
	if o.MaxSeqLen == 0 {
		o.MaxSeqLen = 512
	}
	if o.Img2Img.Image != nil && o.Width == 0 && o.Height == 0 {
		o.Width, o.Height = defaultSize(o.Img2Img.Image, p.vaeScale*2)
	}
	if o.Width == 0 {
		o.Width = 1024
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	pt := newPhaseTimer()
	cap, neg, ids, err := p.conditioning(o, pt)
	if err != nil {
		return nil, err
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	C := p.inC
	h := 2 * (o.Height / (p.vaeScale * 2))
	w := 2 * (o.Width / (p.vaeScale * 2))
	sigmas := p.Scheduler.Sigmas(o.Steps, (h/2)*(w/2))
	first := 0
	x := o.Latents
	if x == nil {
		if x = o.Noise; x == nil {
			rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
			noise := make([]float32, C*h*w)
			for i := range noise {
				noise[i] = float32(rng.NormFloat64())
			}
			if x, err = tensor.New(noise, []int{C, h, w}, p.Dev); err != nil {
				return nil, err
			}
		}
		if o.Img2Img.Image != nil {
			z, err := imageLatents(p.VAE, o.Img2Img.Image, w*p.vaeScale, h*p.vaeScale, p.Dev)
			if err != nil {
				return nil, err
			}
			if z, err = z.Reshape(C, h, w); err != nil {
				return nil, err
			}
			first = startStep(o.Steps, o.Img2Img.Strength)
			if first >= o.Steps {
				return nil, fmt.Errorf("z-image: strength %g leaves no steps", o.Img2Img.Strength)
			}
			if x, err = noised(z, x, sigmas[first]); err != nil {
				return nil, err
			}
		}
	}
	if x.Dim(0) != C || x.Dim(1) != h || x.Dim(2) != w {
		return nil, fmt.Errorf("z-image: latents %v, want (%d, %d, %d)", x.Shape(), C, h, w)
	}
	scalar := func(v float32) (*tensor.Tensor, error) { return tensor.New([]float32{v}, []int{1}, p.Dev) }
	for i := first; i < o.Steps; i++ {
		t := sigmas[i] * float32(p.Scheduler.NumTrainTimesteps)
		tm := (1000 - t) / 1000
		endProfile := stepProfile(i, p.Dev)
		v, err := p.Transformer.Forward(x, cap, tm)
		if err != nil {
			return nil, fmt.Errorf("z-image step %d: %w", i, err)
		}
		if neg != nil {
			u, err := p.Transformer.Forward(x, neg, tm)
			if err != nil {
				return nil, fmt.Errorf("z-image step %d (negative): %w", i, err)
			}
			d, err := ops.Sub(v, u)
			if err != nil {
				return nil, err
			}
			g, _ := scalar(o.Guidance)
			if d, err = ops.Mul(d, g); err != nil {
				return nil, err
			}
			if v, err = ops.Add(v, d); err != nil {
				return nil, err
			}
		}
		// The model predicts the negated velocity.
		dt, _ := scalar(sigmas[i] - sigmas[i+1])
		pred := v
		if v, err = ops.Mul(v, dt); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, v); err != nil {
			return nil, err
		}
		if o.OnStep != nil {
			o.OnStep(i, x, pred)
		}
		endProfile()
		pt.mark(fmt.Sprintf("step %d", i), x)
	}
	if p.inTurn() {
		p.Transformer = nil
		releaseMemory()
	}
	pt.mark("free transformer", nil)
	z, err := x.Reshape(1, C, h, w)
	if err != nil {
		return nil, err
	}
	sc, _ := scalar(p.VAE.ScalingFactor)
	if z, err = ops.Div(z, sc); err != nil {
		return nil, err
	}
	sh, _ := scalar(p.VAE.ShiftFactor)
	if z, err = ops.Add(z, sh); err != nil {
		return nil, err
	}
	if o.Last && freeForDecode(z, p.vaeScale, p.offload) {
		pt.mark("free for decode", nil)
	}
	endTrace := spanProfile("vae decode", p.Dev) // LIGHT_PROFILE_GPU=1: its kernels
	img, err := decodeVAE(p.VAE.Decoder.Decode, z, p.vaeScale, p.offload)
	endTrace()
	if err != nil {
		return nil, err
	}
	if img, err = toUnitRange(img); err != nil {
		return nil, err
	}
	pt.mark("vae decode", img)
	return &ZImageResult{Image: img, Caption: cap, IDs: ids, Sigmas: sigmas}, nil
}

// conditioning returns the caption (and the negative prompt's under
// guidance): the last prompt's when the prompts and length are unchanged
// (no encoder load or run), else encoded, loading the text encoder if
// needed and freeing it after when the models load in turn.
func (p *ZImage) conditioning(o ZImageOptions, pt *phaseTimer) (cap, neg *tensor.Tensor, ids []int64, err error) {
	cfg := o.Guidance > 0
	key := fmt.Sprintf("%q %q %d", o.Prompt, o.NegativePrompt, o.MaxSeqLen)
	if c, ok := p.reuse(key, cfg); ok {
		return c.embeds, c.neg, c.ids, nil
	}
	if p.TextEncoder == nil {
		if err := p.loadEncoder(); err != nil {
			return nil, nil, nil, err
		}
		pt.mark("load encoder", nil)
	}
	if cap, ids, err = p.encode(o.Prompt, o.MaxSeqLen); err != nil {
		return nil, nil, nil, err
	}
	pt.mark(encodePhase(p.TextEncoder), cap)
	if cfg {
		if neg, _, err = p.encode(o.NegativePrompt, o.MaxSeqLen); err != nil {
			return nil, nil, nil, err
		}
	}
	p.prompt = promptCache{key: key, embeds: cap, neg: neg, ids: ids}
	p.afterEncode(p.TextEncoder, func() { p.TextEncoder = nil }, pt)
	return cap, neg, ids, nil
}

// SetResidency switches how the text encoder and transformer are held
// (Residency); leaving Resident frees them, StreamedEncoder frees only the
// text encoder (it reloads streamed). On an error (ErrHostMemory) the
// residency is unchanged.
func (p *ZImage) SetResidency(r Residency) error {
	if r == StreamedEncoder {
		p.setStreamed(func() { p.TextEncoder = nil }, p.drop)
		return nil
	}
	if p.res == StreamedEncoder {
		p.TextEncoder = nil // a streamed encoder; the next one loads as r says
	}
	return p.set(r, p.Dev, p.drop, p.sub("text_encoder"), p.sub("transformer"))
}

// HostCache reports the host memory holding weights between images: the
// host cache of both models (HostCached), or a streamed encoder's host copy
// of its layers (StreamedEncoder); 0 without one.
func (p *ZImage) HostCache() (bytes int64, pinned bool) {
	if p.res == StreamedEncoder {
		return streamedHostCache(p.TextEncoder, p.encDev)
	}
	return p.residency.HostCache()
}

// StreamHostErr is why a streamed encoder reads its layers from the mapped
// files instead of a host copy (nil otherwise).
func (p *ZImage) StreamHostErr() error { return streamedHostErr(p.res, p.TextEncoder) }

// ZImageFootprint estimates the device memory of LoadZImage(repo, o)
// without loading any weight (configs and safetensors headers).
func ZImageFootprint(repo string, o ZImageLoadOptions) (PipelineSizes, error) {
	dir, err := snapshotExcept(repo, o.Components)
	if err != nil {
		return PipelineSizes{}, err
	}
	p := &ZImage{dir: dir, opts: o}
	if p.encFull, err = models.HFNumLayers(p.sub("text_encoder")); err != nil {
		return PipelineSizes{}, err
	}
	return pipelineSizes(p.sub("text_encoder"), p.captionLayer(), p.sub("transformer"), o.Storage16, o.KeepFP8)
}

func (p *ZImage) drop() { p.TextEncoder, p.Transformer = nil, nil }

// offload frees resident models for the decode (Flux2.offload).
func (p *ZImage) offload() bool {
	if p.TextEncoder == nil && p.Transformer == nil {
		return false
	}
	p.drop()
	return true
}

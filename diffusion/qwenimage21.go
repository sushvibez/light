package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"math/rand/v2"
	"os"
	"path/filepath"

	"light/device"
	"light/dtype"
	"light/models"
	"light/nn"
	"light/ops"
	"light/tensor"
	"light/tokenizer"
)

// QwenImage21 is diffusers' QwenImage21Pipeline (Qwen-Image 2.1), text to
// image, without guidance by default (true_cfg_scale 1; TrueCFG adds it): the Qwen3-VL text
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
	loras  []*models.FluxLoRA // parsed once, applied per transformer load
	residency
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
	// Components replaces component folders: "transformer" loads the DiT
	// from that folder (config.json + safetensors, e.g. a fine-tune of the
	// same architecture); the repo's own transformer weights are then not
	// downloaded.
	Components map[string]string
	// Mixed16 computes the transformer at BF16 on CUDA tensor cores
	// (nn.WithWeightStorage16Mixed: GEMMs with F32 accumulation), as
	// diffusers runs it; needs Storage16. The text encoder stays exact; the
	// CPU and WebGPU paths are unchanged.
	Mixed16 bool
}

// LoadQwenImage21 loads a QwenImage21Pipeline folder (or Hub repo).
func LoadQwenImage21(repo string, dev device.Device, o QwenImage21LoadOptions) (*QwenImage21, error) {
	dir, err := snapshotExcept(repo, map[string]string{"transformer": o.Components["transformer"]})
	if err != nil {
		return nil, err
	}
	sub := func(s string) string { return filepath.Join(dir, s) }
	raw, err := os.ReadFile(sub("model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class        string    `json:"_class_name"`
		SampleSigmas []float64 `json:"sample_sigmas"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	if idx.Class != "QwenImage21Pipeline" {
		return nil, fmt.Errorf("qwen-image 2.1: %s is a %s, not a QwenImage21Pipeline", repo, idx.Class)
	}
	if len(idx.SampleSigmas) > 0 {
		return nil, fmt.Errorf("qwen-image 2.1: pipeline sample_sigmas are not supported")
	}
	p := &QwenImage21{Dev: dev, encDev: dev, dir: dir, opts: o}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = sub("processor/tokenizer.json")
	}
	if p.Tok, err = tokenizer.Load(tj); err != nil {
		return nil, fmt.Errorf("qwen-image 2.1 tokenizer: %w", err)
	}
	if p.VAE, err = models.LoadQwenImageVAE(sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("qwen-image 2.1 vae: %w", err)
	}
	if p.Scheduler, err = LoadFlowMatchEuler(sub("scheduler")); err != nil {
		return nil, err
	}
	p.res = residencyOf(o.Sequential, o.HostCache)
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

func (p *QwenImage21) load16(f func() error) error {
	if p.opts.Storage16 {
		return nn.WithWeightStorage16(dtype.BF16, f)
	}
	return f()
}

func (p *QwenImage21) loadEncoder() error {
	return p.load16(func() (err error) {
		if p.TextEncoder, err = models.LoadCausalLMFromHF(filepath.Join(p.dir, "text_encoder"), p.encDev, dtype.F32); err != nil {
			return fmt.Errorf("qwen-image 2.1 text_encoder: %w", err)
		}
		return nil
	})
}

func (p *QwenImage21) loadTransformer() error {
	load := p.load16
	if p.opts.Storage16 && p.opts.Mixed16 {
		load = func(f func() error) error { return nn.WithWeightStorage16Mixed(dtype.BF16, f) }
	}
	return load(func() (err error) {
		tdir := filepath.Join(p.dir, "transformer")
		if c := p.opts.Components["transformer"]; c != "" {
			tdir = c
		}
		if p.Transformer, err = models.LoadQwenImage21Transformer(tdir, p.Dev); err != nil {
			return fmt.Errorf("qwen-image 2.1 transformer: %w", err)
		}
		return applyLoadedLoras(p.Transformer, p.opts.Loras, &p.loras, models.LoadQwenImage21LoRA)
	})
}

// QwenImage21Options control one generation.
type QwenImage21Options struct {
	Prompt string
	// TrueCFG above 1 is classifier-free guidance (diffusers'
	// true_cfg_scale): a second transformer pass a step on Negative (empty
	// reads as " "), the velocity neg + TrueCFG * (cond - neg). The model
	// itself is meant to run without it (1, the default).
	Negative      string
	TrueCFG       float32
	Width, Height int // pixels, default 1024 (multiples of 32)
	Steps         int // default 40
	Seed          uint64
	Latents       *tensor.Tensor // (1, 64, H/16, W/16) initial noise, to match a reference run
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
	IDs          []int64        // the full templated prompt
	Sigmas       []float32
}

const qwenImage21System = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"

// encode returns the prompt embeddings: the last layer's states before the
// final norm, without the system-prompt tokens.
func (p *QwenImage21) encode(prompt string) (*tensor.Tensor, []int64, error) {
	if prompt == "" {
		prompt = " " // Qwen has no BOS: an empty prompt would leave nothing to read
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
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	hs, err := p.TextEncoder.HiddenStatesPreNorm(x, []int{len(p.TextEncoder.Blocks)})
	if err != nil {
		return nil, nil, err
	}
	e, err := hs[0].Narrow(1, drop, len(ids)-drop)
	if err != nil {
		return nil, nil, err
	}
	if e, err = e.Contiguous(); err != nil {
		return nil, nil, err
	}
	e, err = e.To(p.Dev)
	return e, ids, err
}

// DefaultSteps is the step count Generate uses for Steps 0.
func (p *QwenImage21) DefaultSteps() int { return 40 }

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
	unit := p.VAE.Scale()
	if o.Img2Img.Image != nil && o.Width == 0 && o.Height == 0 {
		o.Width, o.Height = defaultSize(o.Img2Img.Image, 2*unit)
	}
	if o.Width == 0 {
		o.Width = 1024
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	// One vision-language image slot stands for 2 x 2 latent tokens: the grid is even.
	if o.Width%(2*unit) != 0 || o.Height%(2*unit) != 0 {
		return nil, fmt.Errorf("qwen-image 2.1: width and height must be multiples of %d", 2*unit)
	}
	if p.TextEncoder == nil {
		if err := p.loadEncoder(); err != nil {
			return nil, err
		}
	}
	embeds, ids, err := p.encode(o.Prompt)
	if err != nil {
		return nil, err
	}
	var negEmbeds *tensor.Tensor
	if o.TrueCFG > 1 {
		if negEmbeds, _, err = p.encode(o.Negative); err != nil {
			return nil, err
		}
	}
	if p.inTurn() {
		p.TextEncoder = nil
		releaseMemory()
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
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
	sigmas := p.Scheduler.Sigmas(o.Steps, h*w)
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
	for i := first; i < o.Steps; i++ {
		t := (sigmas[i] * 1000) / 1000
		v, err := p.Transformer.Forward(models.QwenImage21Inputs{Image: x, Text: embeds, TextLen: embeds.Dim(1),
			H: h, W: w, Timestep: t})
		if err != nil {
			return nil, fmt.Errorf("qwen-image 2.1 step %d: %w", i, err)
		}
		if negEmbeds != nil {
			nv, err := p.Transformer.Forward(models.QwenImage21Inputs{Image: x, Text: negEmbeds, TextLen: negEmbeds.Dim(1),
				H: h, W: w, Timestep: t})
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
	}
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
	return &QwenImage21Result{Image: img, PromptEmbeds: embeds, IDs: ids, Sigmas: sigmas}, nil
}

// imageLatents VAE-encodes img (as RGBA: an image without alpha is opaque;
// resized to w x h when its size differs, Pillow bicubic where diffusers
// uses Lanczos) to normalised latents (z − mean) / std, (1, C, h/s, w/s).
func (p *QwenImage21) imageLatents(img image.Image, w, h int) (*tensor.Tensor, error) {
	b := img.Bounds()
	iw, ih := b.Dx(), b.Dy()
	rgba := make([]uint8, iw*ih*4)
	for y := range ih {
		for x := range iw {
			c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			copy(rgba[(y*iw+x)*4:], []uint8{c.R, c.G, c.B, c.A})
		}
	}
	nc := p.VAE.Cfg.InChannels
	if nc != 3 && nc != 4 {
		return nil, fmt.Errorf("qwen-image 2.1: VAE in_channels %d not supported", nc)
	}
	px := make([]float32, nc*h*w)
	for c := range nc {
		plane := make([]uint8, iw*ih*3) // resize one channel at a time through the RGB resizer
		for i := range iw * ih {
			plane[i*3] = rgba[i*4+c]
		}
		if iw != w || ih != h {
			plane = models.ResizeRGB(plane, iw, ih, w, h)
		}
		for i := range h * w {
			px[c*h*w+i] = float32(plane[i*3])/255*2 - 1
		}
	}
	x, err := tensor.New(px, []int{1, nc, h, w}, p.Dev)
	if err != nil {
		return nil, err
	}
	z, err := p.VAE.EncodeMean(x)
	if err != nil {
		return nil, err
	}
	C := z.Dim(1)
	mean, err := tensor.New(p.VAE.Cfg.LatentsMean, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	std, err := tensor.New(p.VAE.Cfg.LatentsStd, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	if z, err = ops.Sub(z, mean); err != nil {
		return nil, err
	}
	return ops.Div(z, std)
}

// SetResidency switches how the text encoder and transformer are held
// (Residency); leaving Resident frees them. On an error (ErrHostMemory)
// the residency is unchanged.
func (p *QwenImage21) SetResidency(r Residency) error {
	return p.set(r, p.Dev, p.drop, filepath.Join(p.dir, "text_encoder"), filepath.Join(p.dir, "transformer"))
}

func (p *QwenImage21) drop() { p.TextEncoder, p.Transformer = nil, nil }

// offload frees resident models for the decode (Flux2.offload).
func (p *QwenImage21) offload() bool {
	if p.TextEncoder == nil && p.Transformer == nil {
		return false
	}
	p.drop()
	return true
}

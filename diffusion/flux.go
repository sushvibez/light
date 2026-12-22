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
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Flux is diffusers' FluxPipeline: CLIP-L pooled and T5 text embeddings,
// the Flux transformer stepped by flow-matching Euler over packed 2 × 2
// latent patches, and the 16-channel VAE.
type Flux struct {
	CLIP        *models.CLIPText
	CLIPTok     *tokenizer.CLIPTokenizer
	T5          *models.T5Encoder
	T5Tok       tokenizer.Tokenizer
	Transformer *models.FluxTransformer
	VAE         *models.FluxVAE
	Scheduler   *FlowMatchEuler
	Dev         device.Device

	vaeScale int // 2^(len(block_out_channels) − 1): pixels per latent
	dir      string
	opts     FluxLoadOptions
	cfg      models.FluxConfig // the transformer's, known before it loads
	encDev   device.Device
	loras    []*models.FluxLoRA // parsed once, applied per transformer load
	pair     *models.FluxPairLoRA
	residency
}

func fluxTransformerConfig(path string) (models.FluxConfig, error) {
	return models.FluxConfigAt(path) // a diffusers folder or a single-file checkpoint
}

// FluxLoadOptions adjust LoadFluxOpts.
type FluxLoadOptions struct {
	// Storage16 keeps the text encoders' and transformer's matmul weights
	// in BF16 (F32 compute, exact for BF16 checkpoints): FLUX.1's 12B
	// transformer then takes 24 GB instead of 48, T5-XXL 9.5 instead of 19.
	Storage16 bool
	// Sequential keeps only the tokenizers, VAE and scheduler resident:
	// Generate loads CLIP and T5, encodes, frees them, then loads the
	// transformer, denoises and frees it before decoding. Peak memory is
	// the largest model instead of the sum, at the cost of loading per image.
	Sequential bool
	// HostCache is Sequential with the models' checkpoint files held in
	// host memory (pinned on CUDA): each per-phase load is one fast upload
	// per tensor (Residency HostCached; ErrHostMemory when they do not fit).
	HostCache bool
	// StreamBlocks keeps the transformer's blocks on the host and uploads
	// each right before it runs (models.FluxTransformerLoadOptions.Stream):
	// the 12B transformer then fits a 16 GB device, reading its checkpoint
	// once per step.
	StreamBlocks bool
	// KeepFP8 keeps an FP8 transformer checkpoint's weights at 8 bits
	// (models.FluxTransformerLoadOptions.KeepFP8).
	KeepFP8 bool
	// StreamSlots is how many streamed blocks stay on the device (default 2).
	StreamSlots int
	// Mixed16 makes the transformer compute at BF16 on CUDA tensor cores
	// (nn.WithWeightStorage16Mixed: GEMMs with F32 accumulation, BF16
	// flash attention), as diffusers runs it; needs Storage16. The text
	// encoders stay exact.
	Mixed16 bool
	// Components overrides where a component folder comes from, by its
	// model_index name ("transformer", "vae", "text_encoder",
	// "text_encoder_2", "scheduler", "tokenizer", "tokenizer_2"): a local
	// diffusers-layout folder for that part, so a pipeline can be composed
	// from separately chosen parts. Others come from the repo.
	Components map[string]string
	// Loras are adapters applied to the transformer, in order.
	Loras []FluxLoRA
	// PairLoRA is an OmniTry LoRA file (a person and a garment adapter) for
	// FluxOptions.Garment runs; not with Loras.
	PairLoRA string
	// EncoderDevice runs CLIP and T5 elsewhere (nil: dev); they run once
	// per image, so the CPU can free the GPU for the transformer.
	EncoderDevice device.Device
}

// FluxLoRA is a LoRA file for the transformer at a strength (1 = as
// trained; a file's alpha folds in, a file without one scales by Scale).
type FluxLoRA struct {
	Path  string
	Scale float32
}

// LoadFlux loads a FluxPipeline folder (or Hub repo) onto dev at F32.
func LoadFlux(repo string, dev device.Device) (*Flux, error) {
	return LoadFluxOpts(repo, dev, FluxLoadOptions{})
}

func (p *Flux) load16(f func() error) error {
	if p.opts.Storage16 {
		return nn.WithWeightStorage16(dtype.BF16, f)
	}
	return f()
}

// sub is the folder of component s (FluxLoadOptions.Components or the repo's).
func (p *Flux) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

func (p *Flux) loadEncoders() error {
	return p.load16(func() (err error) {
		sub := p.sub
		if p.CLIP, err = models.LoadCLIPTextFromDir(sub("text_encoder"), p.encDev); err != nil {
			return fmt.Errorf("flux text_encoder: %w", err)
		}
		if p.T5, err = models.LoadT5EncoderFromHF(sub("text_encoder_2"), p.encDev, dtype.F32); err != nil {
			return fmt.Errorf("flux text_encoder_2: %w", err)
		}
		return nil
	})
}

func (p *Flux) loadTransformer() error {
	load := p.load16
	if p.opts.Storage16 && p.opts.Mixed16 {
		load = func(f func() error) error { return nn.WithWeightStorage16Mixed(dtype.BF16, f) }
	}
	return load(func() (err error) {
		o := models.FluxTransformerLoadOptions{Stream: p.opts.StreamBlocks, KeepFP8: p.opts.KeepFP8, Slots: p.opts.StreamSlots}
		if p.Transformer, err = models.LoadFluxTransformerOpts(p.sub("transformer"), p.Dev, o); err != nil {
			return fmt.Errorf("flux transformer: %w", err)
		}
		for i, l := range p.opts.Loras {
			if len(p.loras) <= i {
				ad, err := models.LoadFluxLoRA(l.Path)
				if err != nil {
					return fmt.Errorf("flux lora %s: %w", filepath.Base(l.Path), err)
				}
				p.loras = append(p.loras, ad)
			}
			if err := p.Transformer.ApplyLoRA(p.loras[i], l.Scale); err != nil {
				return fmt.Errorf("flux lora %s: %w", filepath.Base(l.Path), err)
			}
		}
		if p.opts.PairLoRA != "" {
			if p.pair == nil {
				if p.pair, err = models.LoadFluxPairLoRA(p.opts.PairLoRA); err != nil {
					return fmt.Errorf("omnitry lora %s: %w", filepath.Base(p.opts.PairLoRA), err)
				}
			}
			if err := p.Transformer.SetPairLoRA(p.pair); err != nil {
				return fmt.Errorf("omnitry lora %s: %w", filepath.Base(p.opts.PairLoRA), err)
			}
		}
		return nil
	})
}

// LoadFluxOpts is LoadFlux with options.
func LoadFluxOpts(repo string, dev device.Device, o FluxLoadOptions) (*Flux, error) {
	dir, err := snapshotExcept(repo, o.Components)
	if err != nil {
		return nil, err
	}
	p := &Flux{Dev: dev, dir: dir, opts: o, encDev: dev}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	sub := p.sub
	p.res = residencyOf(o.Sequential, o.HostCache)
	if !p.inTurn() {
		if err = p.loadEncoders(); err != nil {
			return nil, err
		}
	}
	vocab, err := os.Open(filepath.Join(sub("tokenizer"), "vocab.json"))
	if err != nil {
		return nil, err
	}
	defer vocab.Close()
	merges, err := os.Open(filepath.Join(sub("tokenizer"), "merges.txt"))
	if err != nil {
		return nil, err
	}
	defer merges.Close()
	if p.CLIPTok, err = tokenizer.LoadCLIPTokenizer(vocab, merges); err != nil {
		return nil, fmt.Errorf("flux tokenizer: %w", err)
	}
	if p.T5Tok, err = tokenizer.Load(filepath.Join(sub("tokenizer_2"), "tokenizer.json")); err != nil {
		return nil, fmt.Errorf("flux tokenizer_2: %w", err)
	}
	if p.cfg, err = fluxTransformerConfig(sub("transformer")); err != nil {
		return nil, err
	}
	if !p.inTurn() {
		if err = p.loadTransformer(); err != nil {
			return nil, err
		}
	}
	if p.VAE, err = models.LoadFluxVAE(sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("flux vae: %w", err)
	}
	if p.Scheduler, err = LoadFlowMatchEuler(sub("scheduler")); err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(sub("vae"), "config.json"))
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

// FluxOptions control one generation.
type FluxOptions struct {
	Prompt        string
	Width, Height int     // pixels (rounded down to a multiple of 2·vaeScale)
	Steps         int     // default 4 (schnell), 28 (dev), 50 (Fill)
	Guidance      float32 // distilled guidance (models with guidance_embeds); default 3.5 (Fill: 30)
	MaxSeqLen     int     // T5 tokens, default 512 (schnell uses 256)
	Seed          uint64  // initial noise (Light's generator, not torch's)
	// Latents, when set, is the initial packed noise (1, S_img, C·4) instead
	// of the seeded draw (used to match a reference run).
	Latents *tensor.Tensor
	// Img2Img, when its Image is set, starts from that image noised to the
	// schedule's strength point (FluxImg2ImgPipeline). Noise is then the
	// unpacked (1, C, h, w) noise (seeded when nil).
	Img2Img Img2Img
	Noise   *tensor.Tensor
	// Mask, with Img2Img.Image, is FLUX.1 Fill's inpainting mask
	// (FluxFillPipeline; white = repaint): the transformer also sees the
	// masked image's packed latents and the pixel-shuffled mask. Fill
	// checkpoints (in_channels > 2 · out_channels) need it; Strength 1
	// starts from pure noise.
	Mask image.Image
	// Controls are FLUX.1 ControlNets with their control images
	// (FluxControlNetPipeline; several are summed, as
	// FluxMultiControlNetModel).
	Controls []FluxControl
	// TrueCFG above 1 runs FluxPipeline's true classifier-free guidance: a
	// second transformer pass per step on NegativePrompt (which may be
	// empty), v = neg + TrueCFG · (pos − neg); twice the transformer cost.
	TrueCFG        float32
	NegativePrompt string
	// IPAdapter, with IPImage, is a FLUX.1 IP-Adapter (XLabs-AI/flux-ip-
	// adapter, models.LoadIPAdapter) at IPScale (0 means 1): the image's
	// CLIP tokens join every double block (FluxPipeline.load_ip_adapter).
	// Under TrueCFG the negative pass gets a black image's tokens, as
	// diffusers does without a negative_ip_adapter_image.
	IPAdapter *models.IPAdapter
	IPImage   image.Image
	IPScale   float32
	// Garment runs OmniTry (FluxLoadOptions.PairLoRA, a Fill checkpoint):
	// Img2Img.Image is the person, Garment the garment already on a white
	// canvas of the output size (OmniTryCanvas), the mask all black; both
	// rows are denoised from noise, the garment's from GarmentNoise
	// (unpacked, seeded after the person's when nil), and the person's is
	// the result.
	Garment      image.Image
	GarmentNoise *tensor.Tensor
	// OnStep, when set, sees the packed latents after each step and the
	// velocity the transformer predicted (for comparisons against a
	// reference run).
	OnStep func(step int, x, v *tensor.Tensor)
}

// FluxControl is a FluxControlNetModel (LoadFluxControlNet) with its
// control image (an edge / depth map, preprocessed by the caller; resized to
// the output size when it differs) and conditioning scale (0 means 1).
type FluxControl struct {
	Net   *models.FluxTransformer
	Image image.Image
	Scale float32
}

// LoadFluxControlNet loads a FluxControlNetModel folder or Hub repo (e.g.
// InstantX/FLUX.1-dev-Controlnet-Canny); storage16 keeps its matmul weights
// in BF16.
func LoadFluxControlNet(repo string, dev device.Device, storage16 bool) (*models.FluxTransformer, error) {
	dir, err := Snapshot(repo)
	if err != nil {
		return nil, err
	}
	var m *models.FluxTransformer
	load := func() (err error) {
		m, err = models.LoadFluxTransformerOpts(dir, dev, models.FluxTransformerLoadOptions{ControlNet: true})
		return
	}
	if storage16 {
		err = nn.WithWeightStorage16(dtype.BF16, load)
	} else {
		err = load()
	}
	return m, err
}

// FluxResult is a generated image and what produced it.
type FluxResult struct {
	Image        *tensor.Tensor // (1, 3, H, W) in [0, 1], on the CPU
	PromptEmbeds *tensor.Tensor // T5 states (1, MaxSeqLen, D)
	Pooled       *tensor.Tensor // CLIP pooled (1, D)
	Sigmas       []float32
}

// t5IDs tokenizes like T5TokenizerFast(padding="max_length",
// truncation=True): content, </s>, then <pad> up to n.
func (p *Flux) t5IDs(text string, n int) ([]int64, error) {
	eos, pad := p.T5Tok.TokenToID("</s>"), p.T5Tok.TokenToID("<pad>")
	if eos < 0 || pad < 0 {
		return nil, fmt.Errorf("flux: T5 tokenizer lacks </s> / <pad>")
	}
	ids := p.T5Tok.Encode(text)
	if len(ids) > n-1 {
		ids = ids[:n-1]
	}
	out := make([]int64, n)
	for i := range out {
		switch {
		case i < len(ids):
			out[i] = int64(ids[i])
		case i == len(ids):
			out[i] = int64(eos)
		default:
			out[i] = int64(pad)
		}
	}
	return out, nil
}

func (p *Flux) scalar(v float32) (*tensor.Tensor, error) {
	return tensor.New([]float32{v}, []int{1}, p.Dev)
}

// DefaultSteps is the step count Generate uses for Steps 0: 4 for the
// timestep-distilled schnell; for the guidance-distilled checkpoints
// (guidance_embeds: dev and its derivatives) diffusers' defaults, 28, and
// 50 for Fill. At 4 steps dev returns a blur.
func (p *Flux) DefaultSteps() int {
	if !p.cfg.GuidanceEmbeds {
		return 4
	}
	if p.cfg.OutChannels != 0 && p.cfg.InChannels > p.cfg.OutChannels {
		return 50
	}
	return 28
}

// Generate runs the pipeline.
func (p *Flux) Generate(o FluxOptions) (*FluxResult, error) {
	if o.Steps == 0 {
		o.Steps = p.DefaultSteps()
	}
	if o.Guidance == 0 {
		o.Guidance = 3.5
		if p.cfg.OutChannels != 0 && p.cfg.InChannels > p.cfg.OutChannels {
			o.Guidance = 30 // FluxFillPipeline's default
		}
	}
	if o.MaxSeqLen == 0 {
		o.MaxSeqLen = 512
	}
	if o.Width == 0 {
		o.Width = 1024
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	// Text: CLIP pooled + T5 states.
	if p.CLIP == nil || p.T5 == nil {
		if err := p.loadEncoders(); err != nil {
			return nil, err
		}
	}
	trueCFG := o.TrueCFG > 1
	if trueCFG && (len(o.Controls) > 0 || o.Mask != nil) {
		return nil, fmt.Errorf("flux: true CFG (-true-cfg) is for FluxPipeline / FluxImg2ImgPipeline runs, not with ControlNets or Fill")
	}
	pooled, embeds, err := p.encodePrompt(o.Prompt, o.MaxSeqLen)
	if err != nil {
		return nil, err
	}
	var negPooled, negEmbeds *tensor.Tensor
	if trueCFG {
		if negPooled, negEmbeds, err = p.encodePrompt(o.NegativePrompt, o.MaxSeqLen); err != nil {
			return nil, err
		}
	}
	if p.inTurn() {
		p.CLIP, p.T5 = nil, nil
		releaseMemory()
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
	}
	// IP-Adapter: the image's tokens (and a black image's for the negative
	// pass), the adapter attached for this call.
	var ipPos, ipNeg *tensor.Tensor
	if o.IPAdapter != nil {
		if o.IPImage == nil {
			return nil, fmt.Errorf("flux: an IP-Adapter needs an image prompt")
		}
		sc := o.IPScale
		if sc == 0 {
			sc = 1
		}
		if err := p.Transformer.SetIPAdapter(o.IPAdapter, sc); err != nil {
			return nil, err
		}
		defer p.Transformer.SetIPAdapter(nil, 0)
		if ipPos, err = ipTokens(o.IPAdapter, o.IPImage, p.Dev); err != nil {
			return nil, err
		}
		if trueCFG {
			if ipNeg, err = ipTokens(o.IPAdapter, image.NewGray(image.Rect(0, 0, o.Width, o.Height)), p.Dev); err != nil {
				return nil, err
			}
		}
	}

	// Latents: (1, C, h, w) noise packed into (1, h/2·w/2, 4C) 2 × 2 patches.
	cfg := p.cfg
	outC := cfg.OutChannels
	if outC == 0 {
		outC = cfg.InChannels
	}
	C := outC / 4
	fill := cfg.InChannels > outC
	tryOn := o.Garment != nil
	if tryOn {
		if !fill || p.opts.PairLoRA == "" {
			return nil, fmt.Errorf("flux: a try-on needs a FLUX.1 Fill checkpoint and an OmniTry LoRA")
		}
		if o.Img2Img.Image == nil || len(o.Controls) > 0 || o.IPAdapter != nil {
			return nil, fmt.Errorf("flux: a try-on needs the person's picture, and no ControlNet or IP-Adapter")
		}
		if o.Mask == nil {
			o.Mask = image.NewGray(image.Rect(0, 0, 1, 1)) // all black: nothing masked
		}
	}
	if fill && (o.Mask == nil || o.Img2Img.Image == nil) {
		return nil, fmt.Errorf("flux: a Fill transformer (%d input channels) needs an image and a mask", cfg.InChannels)
	}
	if fill && o.Img2Img.Strength == 0 {
		o.Img2Img.Strength = 1 // FluxFillPipeline's default
	}
	if !fill && o.Mask != nil {
		return nil, fmt.Errorf("flux: -mask needs a FLUX.1 Fill checkpoint")
	}
	h := 2 * (o.Height / (p.vaeScale * 2))
	w := 2 * (o.Width / (p.vaeScale * 2))
	S := (h / 2) * (w / 2)
	sigmas := p.Scheduler.Sigmas(o.Steps, S)
	first := 0
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	x := o.Latents
	if x == nil {
		n := o.Noise
		if n == nil {
			noise := make([]float32, C*h*w)
			for i := range noise {
				noise[i] = float32(rng.NormFloat64())
			}
			if n, err = tensor.New(noise, []int{1, C, h, w}, p.Dev); err != nil {
				return nil, err
			}
		}
		if o.Img2Img.Image != nil {
			z, err := imageLatents(p.VAE, o.Img2Img.Image, w*p.vaeScale, h*p.vaeScale, p.Dev)
			if err != nil {
				return nil, err
			}
			first = startStep(o.Steps, o.Img2Img.Strength)
			if first >= o.Steps {
				return nil, fmt.Errorf("flux: strength %g leaves no steps", o.Img2Img.Strength)
			}
			if n, err = noised(z, n, sigmas[first]); err != nil {
				return nil, err
			}
		}
		if n, err = n.Reshape(1, C, h/2, 2, w/2, 2); err != nil {
			return nil, err
		}
		if n, err = n.Permute(0, 2, 4, 1, 3, 5); err != nil {
			return nil, err
		}
		if n, err = n.Contiguous(); err != nil {
			return nil, err
		}
		if x, err = n.Reshape(1, S, 4*C); err != nil {
			return nil, err
		}
	}
	if x.Dim(1) != S || x.Dim(2) != 4*C {
		return nil, fmt.Errorf("flux: latents %v, want (1, %d, %d)", x.Shape(), S, 4*C)
	}
	var fillCond *tensor.Tensor // Fill: packed masked-image latents ⊕ packed mask
	if fill {
		if fillCond, err = p.fillCondition(o.Img2Img.Image, o.Mask, w*p.vaeScale, h*p.vaeScale, C, cfg.InChannels-outC); err != nil {
			return nil, err
		}
	}
	// OmniTry's garment row: its noise and its condition.
	var gx, gCond *tensor.Tensor
	if tryOn {
		n := o.GarmentNoise
		if n == nil {
			noise := make([]float32, C*h*w)
			for i := range noise {
				noise[i] = float32(rng.NormFloat64())
			}
			if n, err = tensor.New(noise, []int{1, C, h, w}, p.Dev); err != nil {
				return nil, err
			}
		}
		if gx, err = packLatents(n); err != nil {
			return nil, err
		}
		if gx.Dim(1) != S || gx.Dim(2) != 4*C {
			return nil, fmt.Errorf("flux: garment noise %v, want (1, %d, %d, %d)", n.Shape(), C, h, w)
		}
		if gCond, err = p.fillCondition(o.Garment, o.Mask, w*p.vaeScale, h*p.vaeScale, C, cfg.InChannels-outC); err != nil {
			return nil, err
		}
	}
	imgIDs := make([]float32, S*3)
	for r := range h / 2 {
		for c := range w / 2 {
			i := (r*(w/2) + c) * 3
			imgIDs[i+1], imgIDs[i+2] = float32(r), float32(c)
		}
	}
	txtIDs := make([]float32, o.MaxSeqLen*3)

	var guidance []float32
	if cfg.GuidanceEmbeds {
		guidance = []float32{o.Guidance}
	}
	// ControlNets: the control images VAE-encoded, normalised and packed.
	ctlLat := make([]*tensor.Tensor, len(o.Controls))
	for k, c := range o.Controls {
		if c.Net == nil || c.Image == nil {
			return nil, fmt.Errorf("flux: a ControlNet needs its net and its image")
		}
		z, err := imageLatents(p.VAE, c.Image, w*p.vaeScale, h*p.vaeScale, p.Dev)
		if err != nil {
			return nil, fmt.Errorf("flux controlnet image: %w", err)
		}
		if ctlLat[k], err = packLatents(z); err != nil {
			return nil, err
		}
	}
	for i := first; i < o.Steps; i++ {
		t := sigmas[i] * float32(p.Scheduler.NumTrainTimesteps) // scheduler timesteps
		in := x
		if fillCond != nil {
			if in, err = ops.Concat([]*tensor.Tensor{x, fillCond}, 2); err != nil {
				return nil, err
			}
		}
		var cd, cs []*tensor.Tensor
		for k, c := range o.Controls {
			var g []float32
			if c.Net.Cfg.GuidanceEmbeds {
				g = []float32{o.Guidance}
			}
			sc := c.Scale
			if sc == 0 {
				sc = 1
			}
			d, s, err := c.Net.ControlNetForward(models.FluxInputs{Image: x, Text: embeds, Pooled: pooled,
				Timestep: []float32{t / 1000}, Guidance: g, ImgIDs: imgIDs, TxtIDs: txtIDs, Control: ctlLat[k]}, sc)
			if err != nil {
				return nil, fmt.Errorf("flux controlnet step %d: %w", i, err)
			}
			if cd, err = sumResiduals(cd, d); err != nil {
				return nil, err
			}
			if cs, err = sumResiduals(cs, s); err != nil {
				return nil, err
			}
		}
		var v *tensor.Tensor
		if tryOn {
			gin, err := ops.Concat([]*tensor.Tensor{gx, gCond}, 2)
			if err != nil {
				return nil, err
			}
			pv, gv, err := p.Transformer.ForwardPair(
				models.FluxInputs{Image: in, Text: embeds, Pooled: pooled, Timestep: []float32{t / 1000}, Guidance: guidance, ImgIDs: imgIDs, TxtIDs: txtIDs},
				models.FluxInputs{Image: gin, Text: embeds, Pooled: pooled, Timestep: []float32{t / 1000}, Guidance: guidance, ImgIDs: imgIDs, TxtIDs: txtIDs})
			if err != nil {
				return nil, fmt.Errorf("flux step %d: %w", i, err)
			}
			dt, err := p.scalar(sigmas[i+1] - sigmas[i])
			if err != nil {
				return nil, err
			}
			if gv, err = ops.Mul(gv, dt); err != nil {
				return nil, err
			}
			if gx, err = ops.Add(gx, gv); err != nil {
				return nil, err
			}
			v = pv
		} else if v, err = p.Transformer.Forward(models.FluxInputs{
			Image: in, Text: embeds, Pooled: pooled,
			Timestep: []float32{t / 1000}, Guidance: guidance,
			ImgIDs: imgIDs, TxtIDs: txtIDs, ControlDouble: cd, ControlSingle: cs, IPTokens: ipPos,
		}); err != nil {
			return nil, fmt.Errorf("flux step %d: %w", i, err)
		}
		if trueCFG {
			neg, err := p.Transformer.Forward(models.FluxInputs{
				Image: in, Text: negEmbeds, Pooled: negPooled,
				Timestep: []float32{t / 1000}, Guidance: guidance,
				ImgIDs: imgIDs, TxtIDs: txtIDs, IPTokens: ipNeg,
			})
			if err != nil {
				return nil, fmt.Errorf("flux step %d (negative): %w", i, err)
			}
			d, err := ops.Sub(v, neg)
			if err != nil {
				return nil, err
			}
			if v, err = axpy(neg, o.TrueCFG, d); err != nil {
				return nil, err
			}
		}
		dt, err := p.scalar(sigmas[i+1] - sigmas[i])
		if err != nil {
			return nil, err
		}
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

	// Unpack to (1, C, h, w), undo the latent normalisation, decode.
	u, err := x.Reshape(1, h/2, w/2, C, 2, 2)
	if err != nil {
		return nil, err
	}
	if u, err = u.Permute(0, 3, 1, 4, 2, 5); err != nil {
		return nil, err
	}
	if u, err = u.Contiguous(); err != nil {
		return nil, err
	}
	if u, err = u.Reshape(1, C, h, w); err != nil {
		return nil, err
	}
	sc, err := p.scalar(p.VAE.ScalingFactor)
	if err != nil {
		return nil, err
	}
	if u, err = ops.Div(u, sc); err != nil {
		return nil, err
	}
	sh, err := p.scalar(p.VAE.ShiftFactor)
	if err != nil {
		return nil, err
	}
	if u, err = ops.Add(u, sh); err != nil {
		return nil, err
	}
	img, err := decodeVAE(p.VAE.Decoder.Decode, u, p.vaeScale, p.offload)
	if err != nil {
		return nil, err
	}
	// [-1, 1] → [0, 1], on the host (the image is read there anyway).
	cpu := device.CPU()
	if img, err = img.To(cpu); err != nil {
		return nil, err
	}
	half, err := tensor.New([]float32{0.5}, []int{1}, cpu)
	if err != nil {
		return nil, err
	}
	two, err := tensor.New([]float32{2}, []int{1}, cpu)
	if err != nil {
		return nil, err
	}
	if img, err = ops.Div(img, two); err != nil {
		return nil, err
	}
	if img, err = ops.Add(img, half); err != nil {
		return nil, err
	}
	if img, err = ops.Clamp(img, 0, 1); err != nil {
		return nil, err
	}
	return &FluxResult{Image: img, PromptEmbeds: embeds, Pooled: pooled, Sigmas: sigmas}, nil
}

// encodePrompt is FluxPipeline.encode_prompt: CLIP pooled (1, D) and T5
// states (1, maxLen, D) on p.Dev.
func (p *Flux) encodePrompt(prompt string, maxLen int) (pooled, embeds *tensor.Tensor, err error) {
	cids := p.CLIPTok.Encode(prompt, p.CLIP.Cfg.MaxPosition)
	c64 := make([]int64, len(cids))
	for i, v := range cids {
		c64[i] = int64(v)
	}
	ct, err := tensor.New(c64, []int{1, len(c64)}, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	ch, err := p.CLIP.Forward(ct)
	if err != nil {
		return nil, nil, err
	}
	if pooled, err = models.PooledCLIP(ch, [][]int32{cids}); err != nil {
		return nil, nil, err
	}
	if pooled, err = pooled.To(p.Dev); err != nil {
		return nil, nil, err
	}
	tids, err := p.t5IDs(prompt, maxLen)
	if err != nil {
		return nil, nil, err
	}
	tt, err := tensor.New(tids, []int{1, len(tids)}, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	if embeds, err = p.T5.Forward(tt); err != nil {
		return nil, nil, err
	}
	embeds, err = embeds.To(p.Dev)
	return pooled, embeds, err
}

// ipTokens is an IP-Adapter's tokens for img on dev.
func ipTokens(a *models.IPAdapter, img image.Image, dev device.Device) (*tensor.Tensor, error) {
	t, err := a.EncodeTokens(img)
	if err != nil {
		return nil, fmt.Errorf("ip-adapter image: %w", err)
	}
	return t.To(dev)
}

// fillCondition is FluxFillPipeline's extra transformer input: the masked
// image (init · (1 − mask)) VAE-encoded, normalised and packed (1, S, 4C),
// then the binarised mask pixel-shuffled to (1, s², h, w) per latent pixel
// and packed (1, S, 4s²), concatenated on the last dim (want channels).
func (p *Flux) fillCondition(img, mask image.Image, W, H, C, want int) (*tensor.Tensor, error) {
	s := p.vaeScale
	if want != 4*C+4*s*s {
		return nil, fmt.Errorf("flux fill: the transformer takes %d extra channels, want %d (latents %d, mask %d)", want, 4*C+4*s*s, 4*C, 4*s*s)
	}
	m := models.InpaintMask(mask, W, H)
	px := pixelsAt(img, W, H)
	for i := range px {
		px[i] *= 1 - m[i%(W*H)]
	}
	if p.VAE.Encoder == nil {
		return nil, fmt.Errorf("flux fill: the VAE has no encoder weights")
	}
	x, err := tensor.New(px, []int{1, 3, H, W}, p.Dev)
	if err != nil {
		return nil, err
	}
	z, err := p.VAE.Encoder.Mode(x)
	if err != nil {
		return nil, err
	}
	sh, _ := p.scalar(p.VAE.ShiftFactor)
	sc, _ := p.scalar(p.VAE.ScalingFactor)
	if z, err = ops.Sub(z, sh); err != nil {
		return nil, err
	}
	if z, err = ops.Mul(z, sc); err != nil {
		return nil, err
	}
	h, w := H/s, W/s
	// (1, h, s, w, s) → (1, s, s, h, w): each latent pixel's s x s mask block as channels.
	mc := make([]float32, s*s*h*w)
	for i := range s {
		for j := range s {
			for y := range h {
				for xx := range w {
					mc[((i*s+j)*h+y)*w+xx] = m[(y*s+i)*W+xx*s+j]
				}
			}
		}
	}
	mt, err := tensor.New(mc, []int{1, s * s, h, w}, p.Dev)
	if err != nil {
		return nil, err
	}
	zp, err := packLatents(z)
	if err != nil {
		return nil, err
	}
	mp, err := packLatents(mt)
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{zp, mp}, 2)
}

// packLatents is _pack_latents: (1, C, h, w) → (1, h/2 · w/2, 4C) in 2 x 2
// patches.
func packLatents(z *tensor.Tensor) (*tensor.Tensor, error) {
	C, h, w := z.Dim(1), z.Dim(2), z.Dim(3)
	z, err := z.Reshape(1, C, h/2, 2, w/2, 2)
	if err != nil {
		return nil, err
	}
	if z, err = z.Permute(0, 2, 4, 1, 3, 5); err != nil {
		return nil, err
	}
	if z, err = z.Contiguous(); err != nil {
		return nil, err
	}
	return z.Reshape(1, (h/2)*(w/2), 4*C)
}

// sumResiduals adds b into a element-wise (a nil: b), as
// FluxMultiControlNetModel sums its nets' residuals.
func sumResiduals(a, b []*tensor.Tensor) ([]*tensor.Tensor, error) {
	if a == nil {
		return b, nil
	}
	if len(a) != len(b) {
		return nil, fmt.Errorf("flux: ControlNets with %d and %d residuals", len(a), len(b))
	}
	out := make([]*tensor.Tensor, len(a))
	for i := range a {
		var err error
		if out[i], err = ops.Add(a[i], b[i]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// SetResidency switches how the text encoders and transformer are held
// (Residency); leaving Resident frees them. On an error (ErrHostMemory)
// the residency is unchanged.
func (p *Flux) SetResidency(r Residency) error {
	return p.set(r, p.Dev, p.drop, p.sub("text_encoder"), p.sub("text_encoder_2"), p.sub("transformer"))
}

func (p *Flux) drop() { p.CLIP, p.T5, p.Transformer = nil, nil, nil }

// offload frees resident models for the decode (Flux2.offload).
func (p *Flux) offload() bool {
	if p.CLIP == nil && p.T5 == nil && p.Transformer == nil {
		return false
	}
	p.drop()
	return true
}

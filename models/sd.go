package models

import (
	"fmt"
	"image"
	"time"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// StableDiffusion bundles the four pieces of an SD 1.x text-to-image
// pipeline: CLIP text encoder, UNet noise predictor, VAE decoder, and the
// diffusion scheduler. The tokenizer lives outside (caller supplies it) so
// users can swap CLIP variants without rebuilding the model.
type StableDiffusion struct {
	TextEncoder *CLIPText
	UNet        *SDUNet
	VAE         *VAEDecoder
	Encoder     *VAEEncoder // nil when the VAE checkpoint has no encoder (image-to-image needs it)
	Tokenizer   *tokenizer.CLIPTokenizer
	Scheduler   *DDIMScheduler
	// ScalingFactor is the VAE config's scaling_factor (0: the options').
	ScalingFactor float32
	// LatentScale is pixels per latent (2^(VAE levels − 1); 0 means 8).
	LatentScale int
	// Sampler is the pipeline's scheduler_config.json: a few-step one
	// (SD-Turbo's trailing Euler, LCM) replaces DDIM; its prediction_type
	// (v_prediction for SD 2.x 768) applies to every sampler.
	Sampler SDSamplerConfig
	// Pad is the tokenizer's pad id when PadSet (SD 2.x pads with "!");
	// otherwise prompts pad with the end token.
	Pad    int32
	PadSet bool
	// loras are the live LoRAs attached (AttachLoRA).
	loras []*SDLoRA
	tiny  *TinyVAE // replaces VAE and Encoder (SetTinyVAE)
}

// SDGenerateOpts controls a single text-to-image run.
type SDGenerateOpts struct {
	Prompt        string
	Negative      string  // empty → ""
	Width         int     // pixels; must be a multiple of 8 (latent factor); 0 with InitImage: the image's
	Height        int     // pixels; multiple of 8
	NumInference  int     // sampler steps; 50 typical
	GuidanceScale float32 // CFG scale; 7.5 typical
	Seed          uint64  // 0 → nondeterministic, unless SeedZero
	// SeedZero makes Seed 0 a seed like any other (a deterministic run).
	SeedZero      bool
	ScalingFactor float32 // SD 1.x = 0.18215; a loaded pipeline uses its VAE config's

	// InitImage turns the run into image-to-image (diffusers'
	// StableDiffusionImg2ImgPipeline): the image (resized to Width x Height
	// when they differ) is VAE-encoded (the mean), noised to the timestep
	// int(Strength · NumInference) steps from the end, and only those steps
	// run. Strength 1 ignores the image.
	InitImage image.Image
	Strength  float32
	// Mask turns the run into inpainting (StableDiffusionInpaintPipeline /
	// StableDiffusionXLInpaintPipeline) of InitImage: white (>= 0.5 after
	// grayscale) is repainted. An inpainting UNet (9 input channels) sees
	// the latent mask and the masked image's latents; a plain UNet gets the
	// known region pasted back after each step. Strength 1 starts from pure
	// noise (the inpainting pipelines' default; SDXL's is 0.9999).
	Mask image.Image
	// Controls are ControlNets with their conditioning images
	// (StableDiffusionControlNetPipeline; several are summed, as
	// MultiControlNetModel).
	Controls []SDControl
	// Noise, when set, is the (1, 4, H/8, W/8) F32 initial noise instead of
	// the seeded one (to match a reference run).
	Noise *tensor.Tensor
	// Sampler overrides the pipeline's sampler (nil: its few-step
	// scheduler config, else DDIM); see SDSamplerConfig.With.
	Sampler *SDSamplerConfig
	// StepNoise, when set, is the per-step noise of an ancestral / LCM
	// sampler in the order the steps draw it (to match a reference run);
	// otherwise it is drawn from Seed.
	StepNoise []*tensor.Tensor
	// conds is the prompts' conditioning when the caller has it already
	// (Restyler: encoded once for many frames).
	conds *[2]sdCond
	// graphs replays the UNet's and the VAE's passes (Restyler).
	graphs *sdGraphs
	// SeparateCFG runs classifier-free guidance as two batch-1 UNet
	// forwards (half the activation memory) instead of one batch-2 forward.
	SeparateCFG bool
	// IPAdapter, with IPImage, adds an image prompt (LoadIPAdapter) at
	// IPScale (0 means 1; diffusers' set_ip_adapter_scale).
	IPAdapter *IPAdapter
	IPImage   image.Image
	IPScale   float32

	// OnPhase fires at coarse pipeline phases ("tokenize", "encode prompt",
	// "init noise", "diffuse", "vae decode") so callers can log progress
	// without scraping stdout. May be nil.
	OnPhase func(phase string)

	// OnStep fires after each diffusion step. `step` is 0-indexed; `total`
	// is opts.NumInference; `t` is the absolute scheduler timestep used;
	// `elapsed` is wall time spent on this step. May be nil.
	OnStep func(step, total, t int, elapsed time.Duration)
}

// DefaultSDGenerateOpts returns the canonical SD 1.5 inference defaults.
func DefaultSDGenerateOpts(prompt string) SDGenerateOpts {
	return SDGenerateOpts{
		Prompt:        prompt,
		Negative:      "",
		Width:         512,
		Height:        512,
		NumInference:  50,
		GuidanceScale: 7.5,
		Seed:          0,
		ScalingFactor: 0.18215,
	}
}

// Generate runs text-to-image, image-to-image (InitImage), inpainting
// (InitImage + Mask) and ControlNet (Controls). Returns an (H, W, 3) F32
// image in [0, 1]. Caller is responsible for converting to PNG / JPEG.
func (s *StableDiffusion) Generate(opts SDGenerateOpts, dev device.Device) (*tensor.Tensor, error) {
	f := s.LatentScale
	if f == 0 {
		f = 8
	}
	scale := s.ScalingFactor
	if scale == 0 {
		scale = opts.ScalingFactor
	}
	if opts.InitImage != nil && opts.Width == 0 && opts.Height == 0 {
		b := opts.InitImage.Bounds()
		opts.Width, opts.Height = b.Dx()/f*f, b.Dy()/f*f
	}
	if opts.Width%f != 0 || opts.Height%f != 0 || opts.Width == 0 || opts.Height == 0 {
		return nil, fmt.Errorf("SD.Generate: width/height must be multiples of %d (got %dx%d)", f, opts.Width, opts.Height)
	}
	sched, vpred, err := sdPickSampler(opts, s.Sampler, &s.Scheduler)
	if err != nil {
		return nil, err
	}
	unetDT := s.UNet.ConvIn.Weight.DType()
	phase := func(name string) {
		if opts.OnPhase != nil {
			opts.OnPhase(name)
		}
	}

	// 1-2. Tokenize and encode cond + uncond through CLIP (F32), cast once
	// to the UNet's dtype.
	phase("tokenize")
	phase("encode prompt")
	var conds [2]sdCond
	for i, p := range []string{opts.Negative, opts.Prompt} {
		if opts.conds != nil {
			conds = *opts.conds
			break
		}
		ctx, err := s.EncodePrompt(p, dev)
		if err != nil {
			return nil, err
		}
		if conds[i].Ctx, err = castNil(ctx, unetDT); err != nil {
			return nil, err
		}
	}

	// 3. Initial latents (noise, or the init image noised) and the editing inputs.
	phase("init noise")
	if opts.InitImage != nil {
		phase("encode image")
	}
	e, err := sdPrepare(opts, s.UNet, sdEncoder(s.tiny, s.Encoder), sched, scale, f, dev)
	if err != nil {
		return nil, err
	}
	detach, err := ipConds(opts, s.UNet, &conds, unetDT)
	if err != nil {
		return nil, err
	}
	defer detach()

	// 4. Diffusion loop.
	phase("diffuse")
	loop := e.loop
	loop.unet, loop.sched, loop.uncond, loop.cond = s.UNet, sched, conds[0], conds[1]
	loop.graphs, loop.loras = opts.graphs, s.loras
	loop.vpred, loop.stepNoise = vpred, sdStepNoise(opts, e.latent.Shape().Dims(), dev)
	loop.guidance, loop.first, loop.onStep, loop.separate = opts.GuidanceScale, e.first, opts.OnStep, opts.SeparateCFG
	latent, err := loop.run(e.latent, dev)
	if err != nil {
		return nil, err
	}

	// 5. Decode through VAE (1, 3, H, W) in [-1, 1] roughly.
	phase("vae decode")
	decoded, err := sdDecode(opts.graphs, s.tiny, s.VAE, latent, scale)
	if err != nil {
		return nil, fmt.Errorf("vae decode: %w", err)
	}
	return sdImageFromDecoded(decoded)
}

// EncodePrompt is the (1, 77, D) text encoder context of a prompt.
func (s *StableDiffusion) EncodePrompt(prompt string, dev device.Device) (*tensor.Tensor, error) {
	n := s.TextEncoder.Cfg.MaxPosition
	ids := s.Tokenizer.Encode(prompt, n)
	if s.PadSet {
		ids = s.Tokenizer.EncodeWithPad(prompt, n, s.Pad)
	}
	tok, err := tokensToI64Tensor(ids, dev)
	if err != nil {
		return nil, err
	}
	ctx, err := s.TextEncoder.Forward(tok)
	if err != nil {
		return nil, fmt.Errorf("text-encode: %w", err)
	}
	return ctx, nil
}

// sdImageFromDecoded clamps a VAE output (1, 3, H, W) in [-1, 1] to an
// (H, W, 3) F32 image in [0, 1] on the CPU.
func sdImageFromDecoded(decoded *tensor.Tensor) (*tensor.Tensor, error) {
	var err error
	// VAE may produce BF16; cast to F32 for the CPU pixel-pack loop below.
	if decoded.DType() != dtype.F32 {
		if decoded, err = ops.Cast(decoded, dtype.F32); err != nil {
			return nil, err
		}
	}
	// Clamp to [-1, 1] then rescale to [0, 1] and reshape (B, C, H, W) → (H, W, C).
	cpu, err := decoded.To(device.CPU())
	if err != nil {
		return nil, err
	}
	flat := tensor.MustSlice[float32](cpu)
	C, H, W := decoded.Dim(1), decoded.Dim(2), decoded.Dim(3)
	if C != 3 {
		return nil, fmt.Errorf("SD.Generate: VAE returned %d channels, expected 3", C)
	}
	out := make([]float32, H*W*3)
	overRows(W, H, func(y0, y1 int) {
		for c := range 3 {
			src := flat[c*H*W : (c+1)*H*W]
			for i := y0 * W; i < y1*W; i++ {
				v := (src[i] + 1) * 0.5
				if v < 0 {
					v = 0
				}
				if v > 1 {
					v = 1
				}
				out[i*3+c] = v
			}
		}
	})
	return tensor.New(out, []int{H, W, 3}, device.CPU())
}

// tokensToI64Tensor takes (T,) int32 and returns a (1, T) I64 tensor on dev.
func tokensToI64Tensor(ids []int32, dev device.Device) (*tensor.Tensor, error) {
	tokens := make([]int64, len(ids))
	for i, v := range ids {
		tokens[i] = int64(v)
	}
	return tensor.New(tokens, []int{1, len(ids)}, dev)
}

// concatBatch concatenates two same-shape rank-N tensors along batch dim 0.
// Used to stack CFG uncond + cond pairs.
func concatBatch(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	if a.Rank() != b.Rank() {
		return nil, fmt.Errorf("concatBatch: rank mismatch")
	}
	for i := 1; i < a.Rank(); i++ {
		if a.Dim(i) != b.Dim(i) {
			return nil, fmt.Errorf("concatBatch: dim %d mismatch (%d vs %d)", i, a.Dim(i), b.Dim(i))
		}
	}
	return ops.Concat([]*tensor.Tensor{a, b}, 0)
}

// cfgGuide blends `eps_uncond + scale * (eps_cond - eps_uncond)`.
func cfgGuide(epsUncond, epsCond *tensor.Tensor, scale float32) (*tensor.Tensor, error) {
	// guided = eps_uncond * (1 - scale) + eps_cond * scale.
	// Fold to two scalar muls + one add.
	uncondScale, err := tensor.New([]float32{1 - scale}, []int{1}, epsUncond.Device())
	if err != nil {
		return nil, err
	}
	condScale, err := tensor.New([]float32{scale}, []int{1}, epsCond.Device())
	if err != nil {
		return nil, err
	}
	a, err := autograd.Mul(epsUncond, uncondScale)
	if err != nil {
		return nil, err
	}
	b, err := autograd.Mul(epsCond, condScale)
	if err != nil {
		return nil, err
	}
	return autograd.Add(a, b)
}

// silence unused-imports placeholder.
var _ = dtype.F32

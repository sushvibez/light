package models

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// SDXL base: stabilityai/stable-diffusion-xl-base-1.0 through the same
// primitives as SD 1.5 (CLIP, UNet2DConditionModel, VAE, DDIM), with
//   - a three-level UNet (320 / 640 / 1280) whose transformer depth is
//     1 / 2 / 10 per level, 64-wide heads, linear projections and a
//     "text_time" addition embedding (pooled text ⊕ six embedded size /
//     crop ids),
//   - two text encoders: CLIP-L and OpenCLIP bigG, whose penultimate hidden
//     states concatenate into the 2048-wide cross-attention context, bigG's
//     projected pooled output feeding the addition embedding,
//   - the SDXL VAE (scaling factor 0.13025), run in F32 (its fp16 weights
//     overflow; diffusers' force_upcast).

const (
	SDXLRepo          = "stabilityai/stable-diffusion-xl-base-1.0"
	SDXLScalingFactor = 0.13025
	sdxlAddTimeDim    = 256 // addition_time_embed_dim
	sdxlNumTimeIDs    = 6   // original size (2), crop (2), target size (2)
)

// SDUNetSDXL returns the SDXL base UNet config
// (stabilityai/stable-diffusion-xl-base-1.0/unet/config.json).
func SDUNetSDXL() SDUNetConfig {
	return SDUNetConfig{
		InChannels: 4, OutChannels: 4,
		BlockOutChannels:  []int{320, 640, 1280},
		LayersPerBlock:    2,
		HeadDim:           64,
		CrossAttentionDim: 2048,
		TimeEmbDim:        1280,
		NormGroups:        32,
		CrossAttn:         []bool{false, true, true},
		TransformerDepth:  []int{1, 2, 10},
		AddEmbedDim:       1280 + sdxlNumTimeIDs*sdxlAddTimeDim, // 2816
	}
}

// StableDiffusionXL is the SDXL base text-to-image pipeline.
type StableDiffusionXL struct {
	TextEncoder1 *CLIPText // CLIP-L
	TextEncoder2 *CLIPText // OpenCLIP bigG, with projection
	Tokenizer1   *tokenizer.CLIPTokenizer
	Tokenizer2   *tokenizer.CLIPTokenizer
	UNet         *SDUNet
	VAE          *VAEDecoder
	Encoder      *VAEEncoder // nil when the VAE checkpoint has no encoder
	Scheduler    *DDIMScheduler
	// Pad2 is tokenizer_2's pad id ("!", 0, for SDXL base).
	Pad2 int32
	// ScalingFactor is the VAE config's scaling_factor (0: the options').
	ScalingFactor float32
	// LatentScale is pixels per latent (0 means 8).
	LatentScale int
	// ForceZeros is force_zeros_for_empty_prompt: an empty negative prompt
	// is all-zero conditioning, not the encoded "".
	ForceZeros bool
	// Sampler is the pipeline's scheduler_config.json (see
	// StableDiffusion.Sampler).
	Sampler SDSamplerConfig
	// loras are the live LoRAs attached (AttachLoRA).
	loras []*SDLoRA
	tiny  *TinyVAE // replaces VAE and Encoder (SetTinyVAE)
}

// DefaultSDXLGenerateOpts returns SDXL's canonical defaults: 1024², 30 DDIM
// steps, guidance 5.
func DefaultSDXLGenerateOpts(prompt string) SDGenerateOpts {
	o := DefaultSDGenerateOpts(prompt)
	o.Width, o.Height = 1024, 1024
	o.NumInference = 30
	o.GuidanceScale = 5
	o.ScalingFactor = SDXLScalingFactor
	return o
}

// SDXLCondition is what one prompt contributes to a UNet forward: the
// (1, 77, 2048) cross-attention context and the (1, 2816) addition
// embedding (bigG pooled ⊕ time ids).
type SDXLCondition struct {
	Ctx    *tensor.Tensor
	AddEmb *tensor.Tensor
}

// Encode runs a prompt through both text encoders and builds the UNet
// conditioning for an image of the given size (SDXL's size / crop
// conditioning: original and target size = the output, crop (0, 0)).
func (s *StableDiffusionXL) Encode(prompt string, width, height int, dev device.Device) (*SDXLCondition, error) {
	ids1 := s.Tokenizer1.Encode(prompt, s.TextEncoder1.Cfg.MaxPosition)
	ids2 := s.Tokenizer2.EncodeWithPad(prompt, s.TextEncoder2.Cfg.MaxPosition, s.Pad2)
	t1, err := tokensToI64Tensor(ids1, dev)
	if err != nil {
		return nil, err
	}
	t2, err := tokensToI64Tensor(ids2, dev)
	if err != nil {
		return nil, err
	}
	h1, _, err := s.TextEncoder1.ForwardPenultimate(t1)
	if err != nil {
		return nil, fmt.Errorf("text encoder 1: %w", err)
	}
	h2, pooled, err := s.TextEncoder2.ForwardPenultimate(t2)
	if err != nil {
		return nil, fmt.Errorf("text encoder 2: %w", err)
	}
	ctx, err := ops.Concat([]*tensor.Tensor{h1, h2}, 2) // (1, 77, 768 + 1280)
	if err != nil {
		return nil, err
	}
	addEmb, err := sdxlAddEmbedding(pooled, height, width, 0, 0, height, width, s.UNet.Cfg.AddTimeDim, dev)
	if err != nil {
		return nil, err
	}
	return &SDXLCondition{Ctx: ctx, AddEmb: addEmb}, nil
}

// SDXLAddEmbedding is pooled (B, 1280) ⊕ the six time ids (original h / w,
// crop top / left, target h / w), each sinusoidally embedded to 256 dims
// (flip_sin_to_cos, no shift: cos first) → (B, 2816).
func SDXLAddEmbedding(pooled *tensor.Tensor, origH, origW, cropTop, cropLeft, targetH, targetW int, dev device.Device) (*tensor.Tensor, error) {
	return sdxlAddEmbedding(pooled, origH, origW, cropTop, cropLeft, targetH, targetW, sdxlAddTimeDim, dev)
}

// sdxlAddEmbedding is SDXLAddEmbedding with addition_time_embed_dim dim
// (0 = 256).
func sdxlAddEmbedding(pooled *tensor.Tensor, origH, origW, cropTop, cropLeft, targetH, targetW, dim int, dev device.Device) (*tensor.Tensor, error) {
	if dim == 0 {
		dim = sdxlAddTimeDim
	}
	ids := []float32{float32(origH), float32(origW), float32(cropTop), float32(cropLeft), float32(targetH), float32(targetW)}
	te, err := TimestepEmbedding(ids, dim, 10000, dev) // (6, dim)
	if err != nil {
		return nil, err
	}
	flat, err := te.Reshape(1, sdxlNumTimeIDs*dim)
	if err != nil {
		return nil, err
	}
	B := pooled.Dim(0)
	if B > 1 {
		parts := make([]*tensor.Tensor, B)
		for i := range parts {
			parts[i] = flat
		}
		if flat, err = ops.Concat(parts, 0); err != nil {
			return nil, err
		}
	}
	if flat.DType() != pooled.DType() {
		if flat, err = ops.Cast(flat, pooled.DType()); err != nil {
			return nil, err
		}
	}
	return ops.Concat([]*tensor.Tensor{pooled, flat}, 1)
}

// Generate runs text-to-image, image-to-image (InitImage:
// StableDiffusionXLImg2ImgPipeline), inpainting (InitImage + Mask:
// StableDiffusionXLInpaintPipeline) and ControlNet (Controls:
// StableDiffusionXLControlNetPipeline), with SDXL's size conditioning for
// the output size (original = target, crop (0, 0)). Returns an (H, W, 3)
// F32 image in [0, 1].
func (s *StableDiffusionXL) Generate(opts SDGenerateOpts, dev device.Device) (*tensor.Tensor, error) {
	f := s.LatentScale
	if f == 0 {
		f = 8
	}
	scale := s.ScalingFactor
	if scale == 0 {
		scale = opts.ScalingFactor
	}
	if scale == 0 {
		scale = SDXLScalingFactor
	}
	if opts.InitImage != nil && opts.Width == 0 && opts.Height == 0 {
		b := opts.InitImage.Bounds()
		opts.Width, opts.Height = b.Dx()/f*f, b.Dy()/f*f
	}
	if opts.Width%f != 0 || opts.Height%f != 0 || opts.Width == 0 || opts.Height == 0 {
		return nil, fmt.Errorf("SDXL.Generate: width/height must be multiples of %d (got %dx%d)", f, opts.Width, opts.Height)
	}
	unetDT := s.UNet.ConvIn.Weight.DType()
	phase := func(name string) {
		if opts.OnPhase != nil {
			opts.OnPhase(name)
		}
	}
	phase("encode prompt")
	conds, err := s.encodeConds(opts, unetDT, dev)
	if err != nil {
		return nil, err
	}
	opts.graphs.collect()

	phase("init noise")
	sched, vpred, err := sdPickSampler(opts, s.Sampler, &s.Scheduler)
	if err != nil {
		return nil, err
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

	phase("vae decode")
	opts.graphs.collect()
	decoded, err := sdDecode(opts.graphs, s.tiny, s.VAE, latent, scale)
	if err != nil {
		return nil, err
	}
	return sdImageFromDecoded(decoded)
}

// encodeConds is the (uncond, cond) conditioning of opts' prompts at the UNet's
// dtype (opts.conds when the caller already has it).
func (s *StableDiffusionXL) encodeConds(opts SDGenerateOpts, unetDT dtype.DType, dev device.Device) (conds [2]sdCond, err error) {
	if opts.conds != nil {
		return *opts.conds, nil
	}
	cond, err := s.Encode(opts.Prompt, opts.Width, opts.Height, dev)
	if err != nil {
		return conds, err
	}
	var uncond *SDXLCondition
	if opts.Negative == "" && s.ForceZeros {
		uncond = &SDXLCondition{}
		if uncond.Ctx, err = tensor.New(make([]float32, cond.Ctx.NumElements()), cond.Ctx.Shape().Dims(), dev); err != nil {
			return conds, err
		}
		// Zero pooled text, the same time ids.
		td := s.UNet.Cfg.AddTimeDim
		if td == 0 {
			td = sdxlAddTimeDim
		}
		pooledW := s.UNet.Cfg.AddEmbedDim - sdxlNumTimeIDs*td
		zp, err := tensor.New(make([]float32, pooledW), []int{1, pooledW}, dev)
		if err != nil {
			return conds, err
		}
		if uncond.AddEmb, err = sdxlAddEmbedding(zp, opts.Height, opts.Width, 0, 0, opts.Height, opts.Width, s.UNet.Cfg.AddTimeDim, dev); err != nil {
			return conds, err
		}
	} else if uncond, err = s.Encode(opts.Negative, opts.Width, opts.Height, dev); err != nil {
		return conds, err
	}
	for i, c := range []*SDXLCondition{uncond, cond} {
		if conds[i].Ctx, err = castNil(c.Ctx, unetDT); err != nil {
			return conds, err
		}
		if conds[i].AddEmb, err = castNil(c.AddEmb, unetDT); err != nil {
			return conds, err
		}
	}
	return conds, nil
}

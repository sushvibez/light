package models

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"path/filepath"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// IDMVTON is yisol/IDM-VTON's virtual try-on (CC BY-NC-SA 4.0: weights and
// code non-commercial) on SDXL:
//   - the try-on UNet is an SDXL inpainting UNet with 13 input channels:
//     the noisy latents, the mask, the masked person's latents and the
//     latents of a DensePose map of the person;
//   - a garment UNet (UNet-encoder: SDXL without the addition embedding)
//     runs on the garment's latents (not noised) at each step's timestep
//     with the prompt "a photo of <description>"; each of its transformer
//     blocks' normalised self-attention input is appended to the keys and
//     values of the matching try-on block's self-attention (the
//     unconditional half sees zero garment features);
//   - IP-Adapter Plus garment features: CLIP ViT-H's penultimate hidden
//     states of the garment through a Resampler (16 tokens) as extra
//     cross-attention tokens on every try-on cross-attention, scale 1 (the
//     unconditional tokens are those of a zero image);
//   - DDPM (zero terminal SNR, leading spacing), classifier-free guidance 2
//     with the negative prompt of IDM-VTON's demo.
//
// The VAE encodings take the posterior mean (IDM-VTON samples).
type IDMVTON struct {
	SDXL    *StableDiffusionXL // text encoders, tokenizers and VAE; SDXL.UNet is the try-on UNet
	UNet    *SDUNet            // try-on UNet
	Garment *SDUNet            // garment UNet
	Vision  *ImageText         // CLIPVisionModelWithProjection (image_encoder)
	Proc    ImageProcessorConfig
	Proj    *ipResampler
	// The UNets' transformer blocks in execution order, paired, and their
	// reference attention (Leffa's sdRefAttn: the garment UNet records each
	// block's norm1 output, the try-on UNet appends feats[i] to block i's
	// self-attention keys and values; its cross-attention stays on).
	tryon, garm []*basicTransformerBlock
	gen, rec    *sdRefAttn
	dev         device.Device
}

// IDMVTONLoadOptions name the parts. Repo holds unet/ (the try-on UNet:
// IDM-VTON ships it as a 12 GB F32 diffusion_pytorch_model.bin),
// unet_encoder/, image_encoder/; Base the text encoders, tokenizers and VAE
// (default Repo, whose own are SDXL base's and madebyollin's fp16-fix VAE).
type IDMVTONLoadOptions struct {
	Repo  string
	Base  string
	DType dtype.DType // the UNets' weights (default F32; BF16 halves them)
}

const (
	IDMVTONRepo = "yisol/IDM-VTON"
	// IDMVTONNegative is the demo's negative prompt.
	IDMVTONNegative = "monochrome, lowres, bad anatomy, worst quality, low quality"
)

// LoadIDMVTON loads the try-on and garment UNets, the CLIP image encoder,
// the Resampler and the SDXL text encoders and VAE.
func LoadIDMVTON(o IDMVTONLoadOptions, dev device.Device) (*IDMVTON, error) {
	if o.Repo == "" {
		o.Repo = IDMVTONRepo
	}
	if o.Base == "" {
		o.Base = o.Repo
	}
	if o.DType == 0 {
		o.DType = dtype.F32
	}
	tok1, err := loadCLIPTokenizerDir(o.Base, "tokenizer")
	if err != nil {
		return nil, err
	}
	tok2, err := loadCLIPTokenizerDir(o.Base, "tokenizer_2")
	if err != nil {
		return nil, err
	}
	te1, err := loadCLIPTextVariant(o.Base, "text_encoder", "fp16", CLIPTextSDXL1(), dev)
	if err != nil {
		return nil, fmt.Errorf("idm-vton text encoder 1: %w", err)
	}
	te2, err := loadCLIPTextVariant(o.Base, "text_encoder_2", "fp16", CLIPTextSDXL2(), dev)
	if err != nil {
		return nil, fmt.Errorf("idm-vton text encoder 2: %w", err)
	}
	vae, enc, vs, err := loadSDVAERepo(o.Base, "fp16", SDXLScalingFactor, dtype.F32, dev)
	if err != nil {
		return nil, fmt.Errorf("idm-vton vae: %w", err)
	}
	if enc == nil {
		return nil, fmt.Errorf("idm-vton vae: %s has no encoder", o.Base)
	}
	m := &IDMVTON{dev: dev, Proc: DefaultImageProcessor("clip")} // the demo's CLIPImageProcessor()
	w, cfg, err := idmUNetWeights(o.Repo, "unet", dev)
	if err != nil {
		return nil, fmt.Errorf("idm-vton unet: %w", err)
	}
	if cfg.InChannels != 13 {
		return nil, fmt.Errorf("idm-vton: the try-on UNet takes %d channels, want 13", cfg.InChannels)
	}
	cfg.WeightDType = o.DType
	if m.UNet, err = loadSDUNetWeights(cfg, w, dev); err != nil {
		return nil, fmt.Errorf("idm-vton unet: %w", err)
	}
	// What loadSDUNetWeights left: the Resampler and to_k_ip / to_v_ip.
	if m.Proj, err = loadIPResampler(w, "encoder_hid_proj.", 64, dev); err != nil {
		return nil, fmt.Errorf("idm-vton: %w", err)
	}
	var names []string
	m.tryon, names = sdExecBlocks(m.UNet)
	m.UNet.ip = &sdIPState{scale: 1}
	m.gen = &sdRefAttn{feats: make([]*tensor.Tensor, len(m.tryon))}
	for i, b := range m.tryon {
		var kv [2]*nn.Linear
		for j, s := range []string{"to_k_ip", "to_v_ip"} {
			name := names[i] + ".attn2.processor." + s + ".weight"
			src, ok := w[name]
			if !ok {
				return nil, fmt.Errorf("idm-vton unet: missing %s", name)
			}
			l, err := nn.NewLinearEmpty(src.Dim(1), src.Dim(0), false, o.DType, dev)
			if err != nil {
				return nil, err
			}
			if err := copyExactCast(l.W, w, name); err != nil {
				return nil, err
			}
			kv[j] = l
		}
		b.ip = &sdIPBlock{K: kv[0], V: kv[1], state: m.UNet.ip}
		b.ref, b.refIdx = m.gen, i
	}
	w = nil
	gw, gcfg, err := idmUNetWeights(o.Repo, "unet_encoder", dev)
	if err != nil {
		return nil, fmt.Errorf("idm-vton garment unet: %w", err)
	}
	gcfg.WeightDType = o.DType
	if m.Garment, err = loadSDUNetWeights(gcfg, gw, dev); err != nil {
		return nil, fmt.Errorf("idm-vton garment unet: %w", err)
	}
	m.garm, _ = sdExecBlocks(m.Garment)
	if len(m.garm) != len(m.tryon) {
		return nil, fmt.Errorf("idm-vton: %d garment transformer blocks for %d try-on blocks", len(m.garm), len(m.tryon))
	}
	m.rec = &sdRefAttn{record: true, feats: make([]*tensor.Tensor, len(m.garm))}
	for i, b := range m.garm {
		if b.Attn1.QProj.OutFeatures() != m.tryon[i].Attn1.QProj.OutFeatures() {
			return nil, fmt.Errorf("idm-vton: garment block %d is %d wide, the try-on block %d", i, b.Attn1.QProj.OutFeatures(), m.tryon[i].Attn1.QProj.OutFeatures())
		}
		b.ref, b.refIdx = m.rec, i
	}
	cp, err := hub.Download(o.Repo, "main", "image_encoder/config.json")
	if err != nil {
		return nil, fmt.Errorf("idm-vton image encoder: %w", err)
	}
	if _, err := hub.Download(o.Repo, "main", "image_encoder/model.safetensors"); err != nil {
		return nil, fmt.Errorf("idm-vton image encoder: %w", err)
	}
	if m.Vision, err = LoadImageText(filepath.Dir(cp), dev); err != nil {
		return nil, fmt.Errorf("idm-vton image encoder: %w", err)
	}
	if m.Vision.Vision == nil || m.Vision.Vision.Cfg.HiddenSize != m.Proj.ProjIn.InFeatures() {
		return nil, fmt.Errorf("idm-vton: the image encoder does not fit the Resampler (%d wide)", m.Proj.ProjIn.InFeatures())
	}
	m.SDXL = &StableDiffusionXL{TextEncoder1: te1, TextEncoder2: te2, Tokenizer1: tok1, Tokenizer2: tok2,
		Pad2: clipPadID(o.Base, "tokenizer_2", tok2, 0), UNet: m.UNet, VAE: vae, Encoder: enc,
		ScalingFactor: vs.scale, LatentScale: vs.factor, ForceZeros: sdForceZeros(o.Repo)}
	return m, nil
}

// idmUNetWeights reads a UNet2DConditionModel folder: its config and its
// weights (safetensors, or IDM-VTON's diffusion_pytorch_model.bin).
func idmUNetWeights(repo, sub string, dev device.Device) (map[string]*tensor.Tensor, SDUNetConfig, error) {
	var j sdUNetJSON
	if err := readRepoJSON(repo, sub+"/config.json", &j); err != nil {
		return nil, SDUNetConfig{}, err
	}
	// The try-on UNet's encoder_hid_proj is the Resampler (ip_image_proj),
	// which LoadIDMVTON reads itself.
	if j.EncoderHidProj != nil && *j.EncoderHidProj == "ip_image_proj" {
		j.EncoderHidProj = nil
	}
	cfg, err := j.config()
	if err != nil {
		return nil, cfg, err
	}
	w, err := loadComponentSafetensorsVariant(repo, sub, "", dev)
	if err == nil {
		return w, cfg, nil
	}
	p, err2 := hub.Download(repo, "main", sub+"/diffusion_pytorch_model.bin")
	if err2 != nil {
		return nil, cfg, fmt.Errorf("%w; %s/diffusion_pytorch_model.bin: %w", err, sub, err2)
	}
	w, err = pth.Load(p, "", device.CPU())
	return w, cfg, err
}

// sdExecBlocks lists a UNet's transformer blocks in the order a forward
// runs them (down blocks, mid block, up blocks) and their diffusers names.
func sdExecBlocks(m *SDUNet) ([]*basicTransformerBlock, []string) {
	var bs []*basicTransformerBlock
	var names []string
	add := func(prefix string, ts []*transformer2DModel) {
		for j, t := range ts {
			for k, b := range t.Blocks {
				bs = append(bs, b)
				names = append(names, prefix+"attentions."+strconv.Itoa(j)+".transformer_blocks."+strconv.Itoa(k))
			}
		}
	}
	for i, d := range m.DownBlocks {
		if d.CA != nil {
			add("down_blocks."+strconv.Itoa(i)+".", d.CA.Attns)
		}
	}
	if m.Mid != nil && m.Mid.Attn != nil {
		add("mid_block.", []*transformer2DModel{m.Mid.Attn})
	}
	for i, u := range m.UpBlocks {
		if u.CA != nil {
			add("up_blocks."+strconv.Itoa(i)+".", u.CA.Attns)
		}
	}
	return bs, names
}

// ipResampler is IP-Adapter Plus's Resampler (a Perceiver): learnt queries
// attend to the image features and themselves, depth times, then a
// projection to the cross-attention width and a LayerNorm.
type ipResampler struct {
	Latents           *tensor.Tensor // (1, queries, dim)
	ProjIn, ProjOut   *nn.Linear
	NormOutW, NormOut *tensor.Tensor // weight, bias
	Layers            []ipPerceiverLayer
	heads             int
}

type ipPerceiverLayer struct {
	N1W, N1B, N2W, N2B, FFNW, FFNB *tensor.Tensor
	Q, KV, Out, FF1, FF2           *nn.Linear
}

// idmF32 is w[name] as F32 on dev.
func idmF32(w map[string]*tensor.Tensor, name string, dev device.Device) (*tensor.Tensor, error) {
	t, ok := w[name]
	if !ok {
		return nil, fmt.Errorf("missing %s", name)
	}
	var err error
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
	}
	return t.To(dev)
}

// idmLinear is the F32 Linear w[name.weight] (and .bias when present).
func idmLinear(w map[string]*tensor.Tensor, name string, dev device.Device) (*nn.Linear, error) {
	wt, err := idmF32(w, name+".weight", dev)
	if err != nil {
		return nil, err
	}
	l, err := nn.NewLinearTied(wt, false, dev)
	if err != nil {
		return nil, err
	}
	if _, ok := w[name+".bias"]; ok {
		if l.B, err = idmF32(w, name+".bias", dev); err != nil {
			return nil, err
		}
	}
	return l, nil
}

// loadIPResampler reads a Resampler under prefix (latents, proj_in,
// layers.<i>.0 PerceiverAttention, layers.<i>.1 FeedForward, proj_out,
// norm_out); headDim is its dim_head (64 in IP-Adapter Plus).
func loadIPResampler(w map[string]*tensor.Tensor, prefix string, headDim int, dev device.Device) (*ipResampler, error) {
	r := &ipResampler{}
	var err error
	if r.Latents, err = idmF32(w, prefix+"latents", dev); err != nil {
		return nil, fmt.Errorf("resampler: %w", err)
	}
	if r.ProjIn, err = idmLinear(w, prefix+"proj_in", dev); err != nil {
		return nil, fmt.Errorf("resampler: %w", err)
	}
	if r.ProjOut, err = idmLinear(w, prefix+"proj_out", dev); err != nil {
		return nil, fmt.Errorf("resampler: %w", err)
	}
	if r.NormOutW, err = idmF32(w, prefix+"norm_out.weight", dev); err != nil {
		return nil, fmt.Errorf("resampler: %w", err)
	}
	if r.NormOut, err = idmF32(w, prefix+"norm_out.bias", dev); err != nil {
		return nil, fmt.Errorf("resampler: %w", err)
	}
	for i := 0; ; i++ {
		p := prefix + "layers." + strconv.Itoa(i) + "."
		if _, ok := w[p+"0.to_q.weight"]; !ok {
			break
		}
		var l ipPerceiverLayer
		for _, t := range []struct {
			dst  **tensor.Tensor
			name string
		}{{&l.N1W, "0.norm1.weight"}, {&l.N1B, "0.norm1.bias"}, {&l.N2W, "0.norm2.weight"}, {&l.N2B, "0.norm2.bias"},
			{&l.FFNW, "1.0.weight"}, {&l.FFNB, "1.0.bias"}} {
			if *t.dst, err = idmF32(w, p+t.name, dev); err != nil {
				return nil, fmt.Errorf("resampler: %w", err)
			}
		}
		for _, t := range []struct {
			dst  **nn.Linear
			name string
		}{{&l.Q, "0.to_q"}, {&l.KV, "0.to_kv"}, {&l.Out, "0.to_out"}, {&l.FF1, "1.1"}, {&l.FF2, "1.3"}} {
			if *t.dst, err = idmLinear(w, p+t.name, dev); err != nil {
				return nil, fmt.Errorf("resampler: %w", err)
			}
		}
		r.Layers = append(r.Layers, l)
	}
	if len(r.Layers) == 0 {
		return nil, fmt.Errorf("resampler: no %slayers", prefix)
	}
	inner := r.Layers[0].Q.OutFeatures()
	if inner%headDim != 0 {
		return nil, fmt.Errorf("resampler: inner width %d is not a multiple of %d-wide heads", inner, headDim)
	}
	r.heads = inner / headDim
	return r, nil
}

// Tokens is the number of image tokens the Resampler makes.
func (r *ipResampler) Tokens() int { return r.Latents.Dim(1) }

// forward maps image features (B, N, embed) to (B, queries, out).
func (r *ipResampler) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	B := x.Dim(0)
	lat, err := sdRepeatBatch(r.Latents, B)
	if err != nil {
		return nil, err
	}
	if x, err = r.ProjIn.Forward(x); err != nil {
		return nil, err
	}
	nq, n := lat.Dim(1), x.Dim(1)
	for _, l := range r.Layers {
		xn, err := ops.LayerNorm(x, l.N1W, l.N1B, 1e-5)
		if err != nil {
			return nil, err
		}
		ln, err := ops.LayerNorm(lat, l.N2W, l.N2B, 1e-5)
		if err != nil {
			return nil, err
		}
		q, err := l.Q.Forward(ln)
		if err != nil {
			return nil, err
		}
		kvIn, err := ops.Concat([]*tensor.Tensor{xn, ln}, 1)
		if err != nil {
			return nil, err
		}
		kv, err := l.KV.Forward(kvIn)
		if err != nil {
			return nil, err
		}
		C := q.Dim(2)
		D := C / r.heads
		part := func(t *tensor.Tensor, off, rows int) (*tensor.Tensor, error) {
			p, err := t.Narrow(2, off, C)
			if err != nil {
				return nil, err
			}
			if p, err = p.Contiguous(); err != nil {
				return nil, err
			}
			return p.Reshape(B, rows, r.heads, D)
		}
		k, err := part(kv, 0, n+nq)
		if err != nil {
			return nil, err
		}
		v, err := part(kv, C, n+nq)
		if err != nil {
			return nil, err
		}
		if q, err = q.Reshape(B, nq, r.heads, D); err != nil {
			return nil, err
		}
		o, err := sdpa(q, k, v)
		if err != nil {
			return nil, err
		}
		if o, err = l.Out.Forward(o); err != nil {
			return nil, err
		}
		if lat, err = ops.Add(o, lat); err != nil {
			return nil, err
		}
		f, err := ops.LayerNorm(lat, l.FFNW, l.FFNB, 1e-5)
		if err != nil {
			return nil, err
		}
		if f, err = l.FF1.Forward(f); err != nil {
			return nil, err
		}
		if f, err = ops.GeluErf(f); err != nil {
			return nil, err
		}
		if f, err = l.FF2.Forward(f); err != nil {
			return nil, err
		}
		if lat, err = ops.Add(f, lat); err != nil {
			return nil, err
		}
	}
	if lat, err = r.ProjOut.Forward(lat); err != nil {
		return nil, err
	}
	return ops.LayerNorm(lat, r.NormOutW, r.NormOut, 1e-5)
}

// idmDDPM is diffusers' DDPMScheduler as IDM-VTON configures it:
// scaled-linear betas rescaled to zero terminal SNR, "leading" timesteps
// with steps_offset 1, epsilon prediction, "fixed_small" variance.
type idmDDPM struct {
	ac        []float64 // alphas_cumprod
	Timesteps []int
	ratio     int
}

func newIDMDDPM(steps int) *idmDDPM {
	const train = 1000
	betas := make([]float64, train)
	sb0, sb1 := math.Sqrt(0.00085), math.Sqrt(0.012)
	for i := range betas {
		s := sb0 + (sb1-sb0)*float64(i)/float64(train-1)
		betas[i] = s * s
	}
	// rescale_zero_terminal_snr
	sq := make([]float64, train)
	cum := 1.0
	for i, b := range betas {
		cum *= 1 - b
		sq[i] = math.Sqrt(cum)
	}
	s0, sT := sq[0], sq[train-1]
	ab := make([]float64, train)
	for i := range sq {
		v := (sq[i] - sT) * s0 / (s0 - sT)
		ab[i] = v * v
	}
	ac := make([]float64, train)
	cum = 1
	for i := range ab {
		a := ab[0]
		if i > 0 {
			a = ab[i] / ab[i-1]
		}
		cum *= a
		ac[i] = cum
	}
	ratio := train / steps
	ts := make([]int, steps)
	for i := range ts {
		ts[i] = (steps-1-i)*ratio + 1
	}
	return &idmDDPM{ac: ac, Timesteps: ts, ratio: ratio}
}

// step is DDPMScheduler.step: x_{t-1} from x_t, the noise prediction and the
// variance noise z (shaped as x).
func (s *idmDDPM) step(i int, x, eps, z *tensor.Tensor) (*tensor.Tensor, error) {
	t := s.Timesteps[i]
	at, ap := s.ac[t], 1.0
	if p := t - s.ratio; p >= 0 {
		ap = s.ac[p]
	}
	bt, bp := 1-at, 1-ap
	curA := at / ap
	curB := 1 - curA
	c0 := math.Sqrt(ap) * curB / bt // pred_original_sample coefficient
	cs := math.Sqrt(curA) * bp / bt // current sample coefficient
	next, err := ddimAxBy(x, eps, float32(c0/math.Sqrt(at)+cs), float32(-c0*math.Sqrt(bt)/math.Sqrt(at)))
	if err != nil || t == 0 {
		return next, err
	}
	sigma := math.Sqrt(math.Max(bp/bt*curB, 1e-20))
	return ddimAxBy(next, z, 1, float32(sigma))
}

// IDMVTONOptions control one try-on.
type IDMVTONOptions struct {
	Person, Garment image.Image
	// Pose is the person's DensePose map (detectron2's dp_segm rendering,
	// as IDM-VTON's demo makes it), at the person's framing.
	Pose image.Image
	// Mask marks the person's pixels to repaint (true), row-major at the
	// person image's size.
	Mask []bool
	// Description is the garment's ("a short sleeve round neck t-shirt"):
	// the prompts are "model is wearing <d>" and "a photo of <d>".
	Description   string
	Negative      string // default IDMVTONNegative
	Width, Height int    // default 768 x 1024, multiples of the VAE's factor
	Steps         int    // default 30
	Guidance      float32
	Seed          uint64
	// Init and Noises replace the random starting latents (1, 4, h, w) and
	// the per-step DDPM variance noise, to match a reference run.
	Init   *tensor.Tensor
	Noises [][]float32
	OnStep func(step, n int)
	// OnLatents receives the latents after each step (on the device), for
	// a comparison with a reference run.
	OnLatents func(step int, x *tensor.Tensor)
	// OnEps receives the first step's guided noise prediction, OnFeatures
	// the first step's garment features (execution order, batch 1).
	OnEps      func(*tensor.Tensor)
	OnFeatures func([]*tensor.Tensor)
}

// IDMVTONResult is the try-on image and the conditioning it was made from.
type IDMVTONResult struct {
	Image                                   *tensor.Tensor // (H, W, 3) in [0, 1], F32 on the CPU
	MaskedLatent, PoseLatent, GarmentLatent *tensor.Tensor // (1, 4, h, w)
	ImageHidden                             *tensor.Tensor // (2, N, D): CLIP's penultimate states, zero image then garment
	IPTokens                                *tensor.Tensor // (2, tokens, ctx): the Resampler's, unconditional first
}

// idmResized is img at W x H (stretched with PIL's bicubic, as the demo
// resizes its inputs to 768 x 1024); img itself at that size.
func idmResized(img image.Image, W, H int) image.Image {
	b := img.Bounds()
	if b.Dx() == W && b.Dy() == H {
		return img
	}
	rgb, _, _ := rgbBytes(img)
	rgb = ResizeRGB(rgb, b.Dx(), b.Dy(), W, H)
	out := image.NewRGBA(image.Rect(0, 0, W, H))
	for i := range W * H {
		copy(out.Pix[4*i:4*i+3], rgb[3*i:3*i+3])
		out.Pix[4*i+3] = 255
	}
	return out
}

// idmPixels is an image at W x H in [-1, 1], (3, H, W).
func idmPixels(img image.Image, W, H int) []float32 {
	rgb, _, _ := rgbBytes(idmResized(img, W, H))
	out := make([]float32, 3*W*H)
	for i := range W * H {
		for c := range 3 {
			out[c*W*H+i] = float32(rgb[3*i+c])/127.5 - 1
		}
	}
	return out
}

// Generate runs one try-on.
func (m *IDMVTON) Generate(o IDMVTONOptions) (*IDMVTONResult, error) {
	if o.Width == 0 {
		o.Width = 768
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	if o.Steps == 0 {
		o.Steps = 30
	}
	if o.Guidance == 0 {
		o.Guidance = 2
	}
	if o.Negative == "" {
		o.Negative = IDMVTONNegative
	}
	if o.Pose == nil {
		return nil, fmt.Errorf("idm-vton: no DensePose map of the person")
	}
	sd, dev := m.SDXL, m.dev
	f := sd.LatentScale
	W, H := o.Width, o.Height
	if W%f != 0 || H%f != 0 {
		return nil, fmt.Errorf("idm-vton: %d x %d is not a multiple of %d", W, H, f)
	}
	pb := o.Person.Bounds()
	if len(o.Mask) != pb.Dx()*pb.Dy() {
		return nil, fmt.Errorf("idm-vton: a mask of %d values for a %d x %d person", len(o.Mask), pb.Dx(), pb.Dy())
	}
	h, w := H/f, W/f
	// The mask as mask_processor makes it: a grey image resized like the
	// person, binarised at 0.5.
	mk := make([]uint8, 3*len(o.Mask))
	for i, v := range o.Mask {
		if v {
			mk[3*i], mk[3*i+1], mk[3*i+2] = 255, 255, 255
		}
	}
	if pb.Dx() != W || pb.Dy() != H {
		mk = ResizeRGB(mk, pb.Dx(), pb.Dy(), W, H)
	}
	inMask := func(i int) bool { return float32(mk[3*i])/255 >= 0.5 }
	person := idmPixels(o.Person, W, H)
	for i := range W * H {
		if inMask(i) {
			for c := range 3 {
				person[c*W*H+i] = 0
			}
		}
	}
	enc := func(px []float32) (*tensor.Tensor, error) {
		x, err := tensor.New(px, []int{1, 3, H, W}, dev)
		if err != nil {
			return nil, err
		}
		mean, err := sd.Encoder.Mode(x)
		if err != nil {
			return nil, err
		}
		return scaleTensor(mean, sd.ScalingFactor)
	}
	res := &IDMVTONResult{}
	var err error
	if res.MaskedLatent, err = enc(person); err != nil {
		return nil, err
	}
	if res.PoseLatent, err = enc(idmPixels(o.Pose, W, H)); err != nil {
		return nil, err
	}
	if res.GarmentLatent, err = enc(idmPixels(o.Garment, W, H)); err != nil {
		return nil, err
	}
	ml := make([]float32, h*w) // F.interpolate(mask, (h, w)): nearest
	for y := range h {
		for x := range w {
			if inMask((y*H/h)*W + x*W/w) {
				ml[y*w+x] = 1
			}
		}
	}
	mlat, err := tensor.New(ml, []int{1, 1, h, w}, dev)
	if err != nil {
		return nil, err
	}
	extra, err := ops.Concat([]*tensor.Tensor{mlat, res.MaskedLatent, res.PoseLatent}, 1)
	if err != nil {
		return nil, err
	}
	if extra, err = sdRepeatBatch(extra, 2); err != nil {
		return nil, err
	}

	// Prompts: "model is wearing <d>" with the negative, and the garment
	// UNet's "a photo of <d>".
	cond, err := sd.Encode("model is wearing "+o.Description, W, H, dev)
	if err != nil {
		return nil, err
	}
	uncond, err := sd.Encode(o.Negative, W, H, dev)
	if err != nil {
		return nil, err
	}
	cloth, err := sd.Encode("a photo of "+o.Description, W, H, dev)
	if err != nil {
		return nil, err
	}
	udt := m.UNet.ConvIn.Weight.DType()
	ctx, err := ops.Concat([]*tensor.Tensor{uncond.Ctx, cond.Ctx}, 0)
	if err != nil {
		return nil, err
	}
	add, err := ops.Concat([]*tensor.Tensor{uncond.AddEmb, cond.AddEmb}, 0)
	if err != nil {
		return nil, err
	}
	if ctx, err = castNil(ctx, udt); err != nil {
		return nil, err
	}
	if add, err = castNil(add, udt); err != nil {
		return nil, err
	}
	gctx, err := castNil(cloth.Ctx, m.Garment.ConvIn.Weight.DType())
	if err != nil {
		return nil, err
	}

	// IP-Adapter Plus: CLIP's penultimate states of a zero image and of the
	// garment, through the Resampler.
	px, err := PreprocessImage(idmResized(o.Garment, W, H), m.Proc)
	if err != nil {
		return nil, err
	}
	pt, err := tensor.New(append(make([]float32, len(px.Pixels)), px.Pixels...), []int{2, 3, px.H, px.W}, dev)
	if err != nil {
		return nil, err
	}
	vo, err := m.Vision.Vision.Forward(pt, true)
	if err != nil {
		return nil, err
	}
	if len(vo.Hidden) < 2 {
		return nil, fmt.Errorf("idm-vton: the image encoder has no penultimate layer")
	}
	res.ImageHidden = vo.Hidden[len(vo.Hidden)-2]
	if res.IPTokens, err = m.Proj.forward(res.ImageHidden); err != nil {
		return nil, err
	}
	ipTok, err := castNil(res.IPTokens, udt)
	if err != nil {
		return nil, err
	}

	shape := []int{1, 4, h, w}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	normal := func() []float32 {
		v := make([]float32, 4*h*w)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	lat := o.Init
	if lat == nil {
		if lat, err = tensor.New(normal(), shape, dev); err != nil {
			return nil, err
		}
	}
	garment, err := castNil(res.GarmentLatent, m.Garment.ConvIn.Weight.DType())
	if err != nil {
		return nil, err
	}
	sched := newIDMDDPM(o.Steps)
	defer func() {
		clear(m.gen.feats)
		clear(m.rec.feats)
		m.UNet.ip.tokens = nil
	}()
	for step, t := range sched.Timesteps {
		temb, err := TimestepEmbedding([]float32{float32(t)}, m.UNet.Cfg.BlockOutChannels[0], 10000, dev)
		if err != nil {
			return nil, err
		}
		// The garment UNet at this timestep; its blocks' normalised inputs.
		gte, err := castNil(temb, m.Garment.ConvIn.Weight.DType())
		if err != nil {
			return nil, err
		}
		if _, err := m.Garment.ForwardAug(garment, gte, gctx, nil); err != nil {
			return nil, fmt.Errorf("idm-vton garment unet, step %d: %w", step, err)
		}
		feats := make([]*tensor.Tensor, len(m.garm))
		for i, f := range m.rec.feats {
			if f == nil {
				return nil, fmt.Errorf("idm-vton: garment block %d did not run", i)
			}
			feats[i] = f
			m.rec.feats[i] = nil
			if f, err = castNil(f, udt); err != nil {
				return nil, err
			}
			z, err := tensor.Zeros(f.DType(), f.Shape().Dims(), dev)
			if err != nil {
				return nil, err
			}
			if m.gen.feats[i], err = ops.Concat([]*tensor.Tensor{z, f}, 0); err != nil {
				return nil, err
			}
		}
		if step == 0 && o.OnFeatures != nil {
			o.OnFeatures(feats)
		}
		x2, err := ops.Concat([]*tensor.Tensor{lat, lat}, 0)
		if err != nil {
			return nil, err
		}
		in, err := ops.Concat([]*tensor.Tensor{x2, extra}, 1)
		if err != nil {
			return nil, err
		}
		if in, err = castNil(in, udt); err != nil {
			return nil, err
		}
		if temb, err = castNil(temb, udt); err != nil {
			return nil, err
		}
		m.UNet.ip.tokens = ipTok
		e2, err := m.UNet.ForwardAug(in, temb, ctx, add)
		m.UNet.ip.tokens = nil
		if err != nil {
			return nil, fmt.Errorf("idm-vton step %d: %w", step, err)
		}
		if e2, err = castNil(e2, dtype.F32); err != nil {
			return nil, err
		}
		u, err := e2.Narrow(0, 0, 1)
		if err != nil {
			return nil, err
		}
		c, err := e2.Narrow(0, 1, 1)
		if err != nil {
			return nil, err
		}
		if u, err = u.Contiguous(); err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		eps, err := cfgGuide(u, c, o.Guidance)
		if err != nil {
			return nil, err
		}
		if step == 0 && o.OnEps != nil {
			o.OnEps(eps)
		}
		v := normal()
		if step < len(o.Noises) {
			v = o.Noises[step]
		}
		z, err := tensor.New(v, shape, dev)
		if err != nil {
			return nil, err
		}
		if lat, err = sched.step(step, lat, eps, z); err != nil {
			return nil, err
		}
		if o.OnLatents != nil {
			o.OnLatents(step, lat)
		}
		if o.OnStep != nil {
			o.OnStep(step, o.Steps)
		}
	}
	dec, err := sd.VAE.DecodeWithScaling(lat, sd.ScalingFactor)
	if err != nil {
		return nil, err
	}
	if res.Image, err = sdImageFromDecoded(dec); err != nil {
		return nil, err
	}
	return res, nil
}

package models

import (
	"fmt"
	"image"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// OOTD is OOTDiffusion (levihsu/OOTDiffusion, CC BY-NC-SA 4.0: research
// only), virtual try-on with two SD 1.5 UNets. The outfitting UNet runs
// once on the garment's VAE latents (timestep 0) and hands each
// transformer block's input to the matching block of the denoising (vton)
// UNet, whose self-attention attends over its own tokens and the
// garment's (outfitting fusion: the concatenated tokens are normalised,
// attended and the first half kept). The vton UNet's 8 input channels are
// the noisy latents and the masked person's latents. Its text context is
// the CLIP text encoder's [BOS] state with the garment's CLIP image
// embedding (hd, half body: [BOS, image]; dc, full body: [BOS, category,
// EOS, image]). Classifier-free guidance drops the garment latents
// (outfitting dropout: zeros), not the prompt; UniPC with Karras sigmas;
// after every step the unmasked latents are reset to the person's, noised
// to the next sigma.
type OOTD struct {
	Garm, Vton *SDUNet
	Decoder    *VAEDecoder
	Encoder    *VAEEncoder
	Text       *CLIPText
	Tok        *tokenizer.CLIPTokenizer
	Image      *ImageText
	Proc       ImageProcessorConfig
	Model      string  // "hd" or "dc"
	Scale      float32 // the VAE's scaling_factor
	factor     int
	garmState  *ootdState
	vtonState  *ootdState
	dev        device.Device
}

const (
	OOTDRepo         = "levihsu/OOTDiffusion"
	OOTDImageEncoder = "openai/clip-vit-large-patch14"
)

// OOTDLoadOptions name the parts. Repo holds OOTDiffusion's
// checkpoints/ootd/ folder (vae, text_encoder, tokenizer and
// ootd_<model>/checkpoint-36000/unet_garm, unet_vton).
type OOTDLoadOptions struct {
	Repo         string // default levihsu/OOTDiffusion (a repo or a folder with its layout)
	Model        string // hd (default: half body, VITON-HD) or dc (full body, Dress Code)
	UNets        string // a folder with unet_garm/ and unet_vton/ instead of Repo's
	ImageEncoder string // a CLIP(VisionModelWithProjection) repo or folder; default openai/clip-vit-large-patch14
	DType        dtype.DType
}

// ootdState is one UNet's outfitting features: the outfitting UNet
// records every transformer block's input (capture), the vton UNet's
// blocks take them in the same order.
type ootdState struct {
	capture bool
	feats   []*tensor.Tensor
	next    int
}

// ootdHook is a transformer block's link to its UNet's state; n caches
// norm1 of the block's garment features src (the same every step).
type ootdHook struct {
	st     *ootdState
	kv     sdFused
	src, n *tensor.Tensor
}

// selfAttend is the block's self-attention on h = norm1(x): capturing x,
// or with the keys and values of [h, norm1(garment features)].
func (o *ootdHook) selfAttend(b *basicTransformerBlock, x, h *tensor.Tensor) (*tensor.Tensor, error) {
	s := o.st
	if s.capture {
		s.feats = append(s.feats, x)
		return b.attend(b.Attn1, h, nil, &b.qkv)
	}
	if s.next >= len(s.feats) {
		return nil, fmt.Errorf("ootd: %d outfitting features for more transformer blocks", len(s.feats))
	}
	g := s.feats[s.next]
	s.next++
	if o.src != g {
		n, err := b.N1.Forward(g)
		if err != nil {
			return nil, err
		}
		o.src, o.n = g, n
	}
	kv, err := ops.Concat([]*tensor.Tensor{h, o.n}, 1)
	if err != nil {
		return nil, err
	}
	return b.attend(b.Attn1, h, kv, &o.kv)
}

func (m *SDUNet) ootdAttach() *ootdState {
	st := &ootdState{}
	for _, b := range m.crossBlocks() {
		b.ootd = &ootdHook{st: st}
	}
	return st
}

// ootdFile fetches the first of files that repo (a Hub repo or a folder)
// has.
func ootdFile(repo string, files ...string) (string, error) {
	var first error
	for _, f := range files {
		p, err := hub.Download(repo, "main", f)
		if err == nil {
			return p, nil
		}
		if first == nil {
			first = err
		}
	}
	return "", first
}

// ootdWeights reads a component's safetensors, or its PyTorch .bin
// (OOTDiffusion ships the VAE and text encoder as .bin only).
func ootdWeights(repo, sub, st, bin string) (map[string]*tensor.Tensor, error) {
	p, err := ootdFile(repo, sub+"/"+st, sub+"/"+bin)
	if err != nil {
		return nil, err
	}
	if filepath.Ext(p) == ".bin" {
		return pth.Load(p, "", device.CPU())
	}
	f, err := os.Open(p)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	w, _, err := safetensors.Load(f, device.CPU())
	return w, err
}

// LoadOOTD loads both UNets, the VAE, the text encoder and tokenizer and
// the CLIP image encoder.
func LoadOOTD(o OOTDLoadOptions, dev device.Device) (*OOTD, error) {
	if o.Repo == "" {
		o.Repo = OOTDRepo
	}
	if o.Model == "" {
		o.Model = "hd"
	}
	if o.Model != "hd" && o.Model != "dc" {
		return nil, fmt.Errorf("ootd: model %q: hd or dc", o.Model)
	}
	if o.ImageEncoder == "" {
		o.ImageEncoder = OOTDImageEncoder
	}
	if o.DType == 0 {
		o.DType = dtype.F32
	}
	const base = "checkpoints/ootd/"
	urepo, usub := o.Repo, base+"ootd_"+o.Model+"/checkpoint-36000/"
	if o.UNets != "" {
		urepo, usub = o.UNets, ""
	}
	garm, err := loadSDUNetRepo(urepo, usub+"unet_garm", "", SDUNetSD15(), o.DType, dev)
	if err != nil {
		return nil, fmt.Errorf("ootd outfitting unet: %w", err)
	}
	vton, err := loadSDUNetRepo(urepo, usub+"unet_vton", "", SDUNetSD15(), o.DType, dev)
	if err != nil {
		return nil, fmt.Errorf("ootd vton unet: %w", err)
	}
	if garm.Cfg.InChannels != 4 || vton.Cfg.InChannels != 8 {
		return nil, fmt.Errorf("ootd: UNets take %d and %d channels, want 4 (outfitting) and 8 (vton)", garm.Cfg.InChannels, vton.Cfg.InChannels)
	}
	if len(garm.crossBlocks()) != len(vton.crossBlocks()) {
		return nil, fmt.Errorf("ootd: %d outfitting and %d vton transformer blocks", len(garm.crossBlocks()), len(vton.crossBlocks()))
	}
	vcfg, quant, scale, err := sdVAEConfigAt(o.Repo, base+"vae/config.json", 0.18215)
	if err != nil {
		return nil, fmt.Errorf("ootd vae: %w", err)
	}
	vw, err := ootdWeights(o.Repo, base+"vae", "diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin")
	if err != nil {
		return nil, fmt.Errorf("ootd vae: %w", err)
	}
	dec, err := loadVAEDecoder(vw, vcfg, o.DType, dev)
	if err != nil {
		return nil, fmt.Errorf("ootd vae: %w", err)
	}
	enc, err := loadVAEEncoder(vw, vcfg, quant, dtype.F32, dev)
	if err != nil {
		return nil, fmt.Errorf("ootd vae: %w", err)
	}
	tcfg, err := clipTextConfigFromRepo(o.Repo, base+"text_encoder", CLIPTextSD15())
	if err != nil {
		return nil, fmt.Errorf("ootd text encoder: %w", err)
	}
	te, err := NewCLIPText(tcfg, true, dev)
	if err != nil {
		return nil, err
	}
	tw, err := ootdWeights(o.Repo, base+"text_encoder", "model.safetensors", "pytorch_model.bin")
	if err != nil {
		return nil, fmt.Errorf("ootd text encoder: %w", err)
	}
	if err := loadCLIPTextWeights(te, tw); err != nil {
		return nil, fmt.Errorf("ootd text encoder: %w", err)
	}
	tok, err := loadCLIPTokenizerDir(o.Repo, base+"tokenizer")
	if err != nil {
		return nil, fmt.Errorf("ootd tokenizer: %w", err)
	}
	cdir := o.ImageEncoder
	if st, err := os.Stat(cdir); err != nil || !st.IsDir() {
		p, err := ootdFile(cdir, "config.json")
		if err != nil {
			return nil, fmt.Errorf("ootd image encoder: %w", err)
		}
		for _, f := range []string{"preprocessor_config.json", "model.safetensors"} {
			if _, err := ootdFile(cdir, f); err != nil {
				return nil, fmt.Errorf("ootd image encoder: %w", err)
			}
		}
		cdir = filepath.Dir(p)
	}
	it, err := LoadImageText(cdir, dev)
	if err != nil {
		return nil, fmt.Errorf("ootd image encoder: %w", err)
	}
	if it.Vision == nil || it.Vision.Proj == nil {
		return nil, fmt.Errorf("ootd: %s has no projected CLIP vision tower", o.ImageEncoder)
	}
	proc, err := LoadImageProcessor(cdir, "clip")
	if err != nil {
		return nil, err
	}
	m := &OOTD{Garm: garm, Vton: vton, Decoder: dec, Encoder: enc, Text: te, Tok: tok, Image: it, Proc: proc,
		Model: o.Model, Scale: scale, factor: 1 << (len(vcfg.BlockOut) - 1), dev: dev}
	m.garmState = garm.ootdAttach()
	m.garmState.capture = true
	m.vtonState = vton.ootdAttach()
	return m, nil
}

// OOTDCategories are the dc model's garment categories (run_ootd.py's
// category_dict).
var OOTDCategories = []string{"upperbody", "lowerbody", "dress"}

// OOTDOptions control one try-on.
type OOTDOptions struct {
	Person, Garment image.Image
	// Mask marks the person's pixels to repaint (true), row-major at the
	// person image's size (OOTDiffusion makes it from OpenPose arms and a
	// human parser: get_mask_location).
	Mask          []bool
	Category      string // dc: upperbody (default), lowerbody or dress
	Width, Height int    // default 768 x 1024, multiples of the VAE's factor
	Steps         int    // default 20
	Guidance      float32
	Seed          uint64
	// Init replaces the random starting latents (1, 4, h, w).
	Init   *tensor.Tensor
	OnStep func(step, n int)
	// Probes for tests: the prompt embeddings, the outfitting features,
	// the first raw vton output (both halves) and the latents after each
	// step's blend.
	OnPrompt   func(*tensor.Tensor)
	OnFeatures func([]*tensor.Tensor)
	OnVton     func(*tensor.Tensor)
	OnLatents  func(step int, lat *tensor.Tensor)
}

// ootdFit is the person (or mask) cropped to the target's aspect ratio
// about its centre and resized to tw x th; the garment is fitted on white
// (catvtonPad). run_ootd.py stretches both to 768 x 1024; at that aspect
// ratio both are the same. resize maps (rgb, w, h) to (tw, th).
func ootdCrop(rgb []uint8, w, h, tw, th int, resize func([]uint8, int, int, int, int) []uint8) []uint8 {
	nw, nh := w, h
	if w*th < tw*h {
		nh = w * th / tw
	} else {
		nw = h * tw / th
	}
	x0, y0 := (w-nw)/2, (h-nh)/2
	crop := make([]uint8, 3*nw*nh)
	for y := range nh {
		copy(crop[3*y*nw:3*(y+1)*nw], rgb[3*((y0+y)*w+x0):3*((y0+y)*w+x0+nw)])
	}
	if nw == tw && nh == th {
		return crop
	}
	return resize(crop, nw, nh, tw, th)
}

// resizeNearestRGB is PIL's NEAREST resize: source pixel floor((x + 0.5) ·
// w / tw).
func resizeNearestRGB(src []uint8, w, h, tw, th int) []uint8 {
	out := make([]uint8, 3*tw*th)
	for y := range th {
		sy := min(h-1, int((float64(y)+0.5)*float64(h)/float64(th)))
		for x := range tw {
			sx := min(w-1, int((float64(x)+0.5)*float64(w)/float64(tw)))
			copy(out[3*(y*tw+x):3*(y*tw+x)+3], src[3*(sy*w+sx):3*(sy*w+sx)+3])
		}
	}
	return out
}

// Prompt is the vton UNet's context (1, T, D): the text encoder's states
// with the garment's CLIP image embedding (hd: position 1 replaced; dc:
// appended after [BOS, category, EOS]).
func (c *OOTD) Prompt(garment []uint8, w, h int, category string) (*tensor.Tensor, error) {
	px, err := PreprocessRGB(garment, w, h, c.Proc)
	if err != nil {
		return nil, err
	}
	pt, err := tensor.New(px.Pixels, []int{1, 3, px.H, px.W}, c.dev)
	if err != nil {
		return nil, err
	}
	img, err := c.Image.ImageEmbeds(pt)
	if err != nil {
		return nil, err
	}
	if img, err = img.Reshape(1, 1, img.Dim(1)); err != nil {
		return nil, err
	}
	var ids []int32
	if c.Model == "hd" {
		ids = c.Tok.Encode("", 2) // tokenize_captions([""], 2)
	} else {
		if category == "" {
			category = OOTDCategories[0]
		}
		ids = c.Tok.Encode(category, 3)
	}
	i64 := make([]int64, len(ids))
	for i, v := range ids {
		i64[i] = int64(v)
	}
	tt, err := tensor.New(i64, []int{1, len(ids)}, c.dev)
	if err != nil {
		return nil, err
	}
	hs, err := c.Text.Forward(tt)
	if err != nil {
		return nil, err
	}
	if c.Model == "hd" {
		if hs, err = hs.Narrow(1, 0, 1); err != nil {
			return nil, err
		}
	}
	if img.DType() != hs.DType() {
		if img, err = ops.Cast(img, hs.DType()); err != nil {
			return nil, err
		}
	}
	return ops.Concat([]*tensor.Tensor{hs, img}, 1)
}

// Generate runs one try-on and returns the image (H, W, 3) in [0, 1], F32
// on the CPU.
func (c *OOTD) Generate(o OOTDOptions) (*tensor.Tensor, error) {
	if o.Width == 0 {
		o.Width = 768
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	if o.Steps == 0 {
		o.Steps = 20
	}
	if o.Guidance == 0 {
		o.Guidance = 2
	}
	f := c.factor
	if o.Width%f != 0 || o.Height%f != 0 {
		return nil, fmt.Errorf("ootd: %d x %d is not a multiple of %d", o.Width, o.Height, f)
	}
	pb := o.Person.Bounds()
	if len(o.Mask) != pb.Dx()*pb.Dy() {
		return nil, fmt.Errorf("ootd: a mask of %d values for a %d x %d person", len(o.Mask), pb.Dx(), pb.Dy())
	}
	W, H := o.Width, o.Height
	pr, _, _ := rgbBytes(o.Person)
	person := ootdCrop(pr, pb.Dx(), pb.Dy(), W, H, ResizeRGB)
	mk := make([]uint8, 3*len(o.Mask))
	for i, v := range o.Mask {
		if v {
			mk[3*i], mk[3*i+1], mk[3*i+2] = 255, 255, 255
		}
	}
	maskPix := ootdCrop(mk, pb.Dx(), pb.Dy(), W, H, resizeNearestRGB)
	gb := o.Garment.Bounds()
	gr, _, _ := rgbBytes(o.Garment)
	garment := gr
	if gb.Dx() != W || gb.Dy() != H {
		garment = catvtonPad(gr, gb.Dx(), gb.Dy(), W, H)
	}
	inMask := func(i int) bool { return maskPix[3*i] >= 127 }

	prompt, err := c.Prompt(garment, W, H, o.Category)
	if err != nil {
		return nil, err
	}
	if o.OnPrompt != nil {
		o.OnPrompt(prompt)
	}
	udt := c.Vton.ConvIn.Weight.DType()
	ctx, err := ops.Concat([]*tensor.Tensor{prompt, prompt}, 0)
	if err != nil {
		return nil, err
	}
	if ctx, err = castNil(ctx, udt); err != nil {
		return nil, err
	}

	px := func(rgb []uint8, grey bool) []float32 { // VaeImageProcessor.preprocess; the masked person's grey is 127
		out := make([]float32, 3*W*H)
		for i := range W * H {
			for ch := range 3 {
				v := rgb[3*i+ch]
				if grey && inMask(i) {
					v = 127
				}
				out[ch*W*H+i] = float32(v)/127.5 - 1
			}
		}
		return out
	}
	enc := func(v []float32) (*tensor.Tensor, error) { // latent_dist.mode(), unscaled
		x, err := tensor.New(v, []int{1, 3, H, W}, c.dev)
		if err != nil {
			return nil, err
		}
		m, err := c.Encoder.Mode(x)
		if err != nil {
			return nil, err
		}
		return castNil(m, dtype.F32)
	}
	garmLat, err := enc(px(garment, false))
	if err != nil {
		return nil, err
	}
	vtonLat, err := enc(px(person, true))
	if err != nil {
		return nil, err
	}
	oriLat, err := enc(px(person, false))
	if err != nil {
		return nil, err
	}
	if oriLat, err = scaleTensor(oriLat, c.Scale); err != nil {
		return nil, err
	}
	h, w := H/f, W/f
	ml := make([]float32, h*w) // F.interpolate nearest: source pixel floor(y · H / h)
	for y := range h {
		for x := range w {
			if inMask((y*H/h)*W + x*W/w) {
				ml[y*w+x] = 1
			}
		}
	}
	m4, inv := make([]float32, 4*h*w), make([]float32, 4*h*w) // the mask and 1 − mask on the 4 latent channels
	for ch := range 4 {
		for i, v := range ml {
			m4[ch*h*w+i], inv[ch*h*w+i] = v, 1-v
		}
	}
	mlat, err := tensor.New(m4, []int{1, 4, h, w}, c.dev)
	if err != nil {
		return nil, err
	}
	mkeep, err := tensor.New(inv, []int{1, 4, h, w}, c.dev)
	if err != nil {
		return nil, err
	}

	// The outfitting UNet, once: the garment and (outfitting dropout) zeros.
	zero, err := tensor.Zeros(dtype.F32, []int{1, 4, h, w}, c.dev)
	if err != nil {
		return nil, err
	}
	g2, err := ops.Concat([]*tensor.Tensor{garmLat, zero}, 0)
	if err != nil {
		return nil, err
	}
	if g2, err = castNil(g2, c.Garm.ConvIn.Weight.DType()); err != nil {
		return nil, err
	}
	t0, err := TimestepEmbedding([]float32{0, 0}, c.Garm.Cfg.BlockOutChannels[0], 10000, c.dev)
	if err != nil {
		return nil, err
	}
	if t0, err = castNil(t0, c.Garm.ConvIn.Weight.DType()); err != nil {
		return nil, err
	}
	gctx, err := castNil(ctx, c.Garm.ConvIn.Weight.DType())
	if err != nil {
		return nil, err
	}
	gs := c.garmState
	gs.feats = nil
	if _, err := c.Garm.Forward(g2, t0, gctx); err != nil {
		return nil, fmt.Errorf("ootd outfitting unet: %w", err)
	}
	feats := gs.feats
	gs.feats = nil
	if o.OnFeatures != nil {
		o.OnFeatures(feats)
	}
	vs := c.vtonState
	vs.feats = feats
	defer func() { // keep no garment tensors between runs
		vs.feats = nil
		for _, b := range c.Vton.crossBlocks() {
			b.ootd.src, b.ootd.n = nil, nil
		}
	}()

	v2, err := ops.Concat([]*tensor.Tensor{vtonLat, vtonLat}, 0)
	if err != nil {
		return nil, err
	}
	sched, err := newOOTDUniPC(o.Steps)
	if err != nil {
		return nil, err
	}
	shape := []int{1, 4, h, w}
	lat := o.Init
	if lat == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		v := make([]float32, 4*h*w)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		if lat, err = tensor.New(v, shape, c.dev); err != nil {
			return nil, err
		}
	}
	noise := lat
	for step, t := range sched.Timesteps {
		temb, err := TimestepEmbedding([]float32{float32(t), float32(t)}, c.Vton.Cfg.BlockOutChannels[0], 10000, c.dev)
		if err != nil {
			return nil, err
		}
		x2, err := ops.Concat([]*tensor.Tensor{lat, lat}, 0)
		if err != nil {
			return nil, err
		}
		in, err := ops.Concat([]*tensor.Tensor{x2, v2}, 1)
		if err != nil {
			return nil, err
		}
		if in, err = castNil(in, udt); err != nil {
			return nil, err
		}
		if temb, err = castNil(temb, udt); err != nil {
			return nil, err
		}
		vs.next = 0
		e2, err := c.Vton.Forward(in, temb, ctx)
		if err != nil {
			return nil, fmt.Errorf("ootd step %d: %w", step, err)
		}
		if vs.next != len(feats) {
			return nil, fmt.Errorf("ootd: the vton UNet used %d of %d outfitting features", vs.next, len(feats))
		}
		if e2, err = castNil(e2, dtype.F32); err != nil {
			return nil, err
		}
		if step == 0 && o.OnVton != nil {
			o.OnVton(e2)
		}
		cond, err := e2.Narrow(0, 0, 1)
		if err != nil {
			return nil, err
		}
		uncond, err := e2.Narrow(0, 1, 1)
		if err != nil {
			return nil, err
		}
		eps, err := cfgGuide(uncond, cond, o.Guidance) // text + s · (text_image − text)
		if err != nil {
			return nil, err
		}
		if lat, err = sched.Step(eps, lat); err != nil {
			return nil, err
		}
		keep := oriLat
		if step < len(sched.Timesteps)-1 {
			if keep, err = sched.AddNoise(oriLat, noise, step+1); err != nil {
				return nil, err
			}
		}
		if lat, err = ootdBlend(keep, mkeep, lat, mlat); err != nil {
			return nil, err
		}
		if o.OnLatents != nil {
			o.OnLatents(step, lat)
		}
		if o.OnStep != nil {
			o.OnStep(step, o.Steps)
		}
	}
	if lat, err = castNil(lat, c.Decoder.ConvIn.Weight.DType()); err != nil {
		return nil, err
	}
	dec, err := c.Decoder.DecodeWithScaling(lat, c.Scale)
	if err != nil {
		return nil, err
	}
	return sdImageFromDecoded(dec)
}

// ootdBlend is (1 − mask)·keep + mask·lat.
func ootdBlend(keep, mkeep, lat, mask *tensor.Tensor) (*tensor.Tensor, error) {
	a, err := ops.Mul(keep, mkeep)
	if err != nil {
		return nil, err
	}
	b, err := ops.Mul(lat, mask)
	if err != nil {
		return nil, err
	}
	return ops.Add(a, b)
}

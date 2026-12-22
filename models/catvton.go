package models

import (
	"fmt"
	"image"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// CatVTON is zhengchong/CatVTON's try-on (CC BY-NC-SA 4.0): an SD 1.5
// inpainting UNet with its text cross-attention skipped and CatVTON's
// self-attention (attn1) weights. The person (clothes masked out) and the
// garment are VAE-encoded and stacked along the height; the UNet's nine
// input channels are the noisy latents, the mask (zeros over the garment
// half) and that stack. Classifier-free guidance on the garment (the
// unconditional pass sees a zero garment latent); DDIM, eta 1 by default.
type CatVTON struct {
	UNet    *SDUNet
	Decoder *VAEDecoder
	Encoder *VAEEncoder
	Scale   float32 // the VAE's scaling_factor
	factor  int     // pixels per latent
	dev     device.Device
}

// CatVTONLoadOptions name the parts. The defaults are CatVTON's: the SD 1.5
// inpainting UNet (CatVTON names booksforcharlie/stable-diffusion-inpainting,
// a copy of runwayml's with .bin weights only; the same UNet's FP16
// safetensors from stable-diffusion-v1-5/stable-diffusion-inpainting),
// stabilityai/sd-vae-ft-mse, and zhengchong/CatVTON's mix-48k-1024
// attention.
type CatVTONLoadOptions struct {
	Base      string // repo or folder with unet/ (an SD 1.5 inpainting UNet, 9 input channels)
	Attention string // repo or folder holding <Version>/attention/model.safetensors
	Version   string // mix-48k-1024 (default), vitonhd-16k-512 or dresscode-16k-512
	VAE       string // repo or folder of the AutoencoderKL
	VAESub    string // its sub folder ("" : the root)
	DType     dtype.DType
}

const (
	CatVTONBase      = "stable-diffusion-v1-5/stable-diffusion-inpainting"
	CatVTONAttention = "zhengchong/CatVTON"
	CatVTONVAE       = "stabilityai/sd-vae-ft-mse"
)

// LoadCatVTON loads the UNet with CatVTON's attention, and the VAE.
func LoadCatVTON(o CatVTONLoadOptions, dev device.Device) (*CatVTON, error) {
	if o.Base == "" {
		o.Base = CatVTONBase
	}
	if o.Attention == "" {
		o.Attention = CatVTONAttention
	}
	if o.Version == "" {
		o.Version = "mix-48k-1024"
	}
	if o.VAE == "" {
		o.VAE = CatVTONVAE
	}
	if o.DType == 0 {
		o.DType = dtype.F32
	}
	unet, err := loadSDUNetRepo(o.Base, "unet", "fp16", SDUNetSD15(), o.DType, dev) // plain files when there is no fp16 variant
	if err != nil {
		return nil, fmt.Errorf("catvton unet: %w", err)
	}
	if unet.Cfg.InChannels != 9 {
		return nil, fmt.Errorf("catvton: %s's UNet takes %d channels, want an inpainting UNet's 9", o.Base, unet.Cfg.InChannels)
	}
	path, err := catvtonFile(o.Attention, o.Version+"/attention/model.safetensors")
	if err != nil {
		return nil, fmt.Errorf("catvton attention: %w", err)
	}
	if err := unet.loadCatVTONAttention(path); err != nil {
		return nil, err
	}
	dec, enc, info, err := loadSDVAEAt(o.VAE, o.VAESub, "", 0.18215, o.DType, dev)
	if err != nil {
		return nil, fmt.Errorf("catvton vae: %w", err)
	}
	if enc == nil {
		return nil, fmt.Errorf("catvton vae: %s has no encoder", o.VAE)
	}
	return &CatVTON{UNet: unet, Decoder: dec, Encoder: enc, Scale: info.scale, factor: info.factor, dev: dev}, nil
}

func catvtonFile(repo, file string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		p := filepath.Join(repo, filepath.FromSlash(file))
		if _, err := os.Stat(p); err != nil {
			return "", err
		}
		return p, nil
	}
	return hub.Download(repo, "main", file)
}

// loadCatVTONAttention replaces every transformer block's self-attention
// with CatVTON's: its checkpoint is the ModuleList of the UNet's modules
// whose names hold "attn1" (each Attention and its children), so the keys'
// indices, sorted, are the blocks in diffusers' order. Cross-attention is
// switched off.
func (m *SDUNet) loadCatVTONAttention(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w, _, err := safetensors.Load(f, device.CPU())
	if err != nil {
		return err
	}
	seen := map[int]bool{}
	for k := range w {
		n, _, ok := strings.Cut(k, ".")
		i, err := strconv.Atoi(n)
		if !ok || err != nil {
			return fmt.Errorf("catvton attention: unexpected key %s", k)
		}
		seen[i] = true
	}
	idx := make([]int, 0, len(seen))
	for i := range seen {
		idx = append(idx, i)
	}
	sort.Ints(idx)
	blocks := m.crossBlocks()
	if len(idx) != len(blocks) {
		return fmt.Errorf("catvton attention: %d attention layers for a UNet with %d transformer blocks", len(idx), len(blocks))
	}
	for k, b := range blocks {
		if err := loadCrossAttention(b.Attn1, w, strconv.Itoa(idx[k])+"."); err != nil {
			return fmt.Errorf("catvton attention: %w", err)
		}
		b.noCross = true
	}
	return nil
}

// CatVTONOptions control one try-on.
type CatVTONOptions struct {
	Person, Garment image.Image
	// Mask marks the person's pixels to repaint (true), row-major at the
	// person image's size.
	Mask []bool
	// CropMask, if set, replaces Mask: the mask already on the person's
	// crop at Width x Height (as CatVTON's AutoMasker makes it).
	CropMask      []bool
	Width, Height int // default 768 x 1024, multiples of 8
	Steps         int // default 50
	Guidance      float32
	Eta           float64 // DDIM eta (default 1; a negative value is 0)
	Seed          uint64
	// Init and Noises replace the random starting latents (1, 4, 2h, w)
	// and the per-step DDIM noise, to match a reference run.
	Init   *tensor.Tensor
	Noises [][]float32
	OnStep func(step, n int)
	// OnLatents receives the latents after each step (on the device), for
	// a comparison with a reference run.
	OnLatents func(step int, x *tensor.Tensor)
	// OnEps receives the first step's guided noise prediction.
	OnEps func(*tensor.Tensor)
}

// CatVTONResult is the try-on image and its inputs' latents.
type CatVTONResult struct {
	Image                 *tensor.Tensor // (H, W, 3) in [0, 1], F32 on the CPU
	MaskedLatent, Garment *tensor.Tensor // (1, 4, h, w)
}

// Generate runs one try-on.
func (c *CatVTON) Generate(o CatVTONOptions) (*CatVTONResult, error) {
	if o.Width == 0 {
		o.Width = 768
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	if o.Steps == 0 {
		o.Steps = 50
	}
	if o.Guidance == 0 {
		o.Guidance = 2.5
	}
	switch {
	case o.Eta == 0:
		o.Eta = 1
	case o.Eta < 0:
		o.Eta = 0
	}
	f := c.factor
	if o.Width%f != 0 || o.Height%f != 0 {
		return nil, fmt.Errorf("catvton: %d x %d is not a multiple of %d", o.Width, o.Height, f)
	}
	pb := o.Person.Bounds()
	W, H := o.Width, o.Height
	if o.CropMask != nil && len(o.CropMask) != W*H {
		return nil, fmt.Errorf("catvton: a crop mask of %d values for %d x %d", len(o.CropMask), W, H)
	}
	if o.CropMask == nil && len(o.Mask) != pb.Dx()*pb.Dy() {
		return nil, fmt.Errorf("catvton: a mask of %d values for a %d x %d person", len(o.Mask), pb.Dx(), pb.Dy())
	}
	pr, _, _ := rgbBytes(o.Person)
	person := catvtonCrop(pr, pb.Dx(), pb.Dy(), W, H)
	var maskPix []uint8
	if o.CropMask != nil {
		maskPix = make([]uint8, 3*W*H)
		for i, v := range o.CropMask {
			if v {
				maskPix[3*i] = 255
			}
		}
	} else {
		mk := make([]uint8, 3*len(o.Mask))
		for i, v := range o.Mask {
			if v {
				mk[3*i], mk[3*i+1], mk[3*i+2] = 255, 255, 255
			}
		}
		maskPix = catvtonCrop(mk, pb.Dx(), pb.Dy(), W, H)
	}
	gb := o.Garment.Bounds()
	gr, _, _ := rgbBytes(o.Garment)
	garment := catvtonPad(gr, gb.Dx(), gb.Dy(), W, H)

	// prepare_image / prepare_mask_image; the person with the mask's
	// pixels zeroed.
	px := func(rgb []uint8, keep func(i int) bool) []float32 {
		out := make([]float32, 3*W*H)
		for i := range W * H {
			for ch := range 3 {
				v := float32(rgb[3*i+ch])/127.5 - 1
				if keep != nil && !keep(i) {
					v = 0
				}
				out[ch*W*H+i] = v
			}
		}
		return out
	}
	inMask := func(i int) bool { return float32(maskPix[3*i])/255 >= 0.5 }
	enc := func(v []float32) (*tensor.Tensor, error) {
		x, err := tensor.New(v, []int{1, 3, H, W}, c.dev)
		if err != nil {
			return nil, err
		}
		m, err := c.Encoder.Mode(x)
		if err != nil {
			return nil, err
		}
		return scaleTensor(m, c.Scale)
	}
	masked, err := enc(px(person, func(i int) bool { return !inMask(i) }))
	if err != nil {
		return nil, err
	}
	cond, err := enc(px(garment, nil))
	if err != nil {
		return nil, err
	}
	h, w := H/f, W/f
	ml := make([]float32, 2*h*w) // nearest-neighbour mask, then zeros under the garment
	for y := range h {
		for x := range w {
			if inMask((y*H/h)*W + x*W/w) {
				ml[y*w+x] = 1
			}
		}
	}
	mlat, err := tensor.New(ml, []int{1, 1, 2 * h, w}, c.dev)
	if err != nil {
		return nil, err
	}
	zero, err := tensor.Zeros(dtype.F32, []int{1, 4, h, w}, c.dev)
	if err != nil {
		return nil, err
	}
	condCat, err := ops.Concat([]*tensor.Tensor{masked, cond}, 2)
	if err != nil {
		return nil, err
	}
	uncondCat, err := ops.Concat([]*tensor.Tensor{masked, zero}, 2)
	if err != nil {
		return nil, err
	}
	// (2, 5, 2h, w): the mask and the stack, unconditional first.
	extra := func(cat *tensor.Tensor) (*tensor.Tensor, error) { return ops.Concat([]*tensor.Tensor{mlat, cat}, 1) }
	eu, err := extra(uncondCat)
	if err != nil {
		return nil, err
	}
	ec, err := extra(condCat)
	if err != nil {
		return nil, err
	}
	both, err := ops.Concat([]*tensor.Tensor{eu, ec}, 0)
	if err != nil {
		return nil, err
	}
	shape := []int{1, 4, 2 * h, w}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	normal := func() []float32 {
		v := make([]float32, 4*2*h*w)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	lat := o.Init
	if lat == nil {
		if lat, err = tensor.New(normal(), shape, c.dev); err != nil {
			return nil, err
		}
	}
	sched := NewDDIMScheduler(o.Steps)
	udt := c.UNet.ConvIn.Weight.DType()
	for step, t := range sched.Timesteps {
		temb, err := TimestepEmbedding([]float32{float32(t)}, c.UNet.Cfg.BlockOutChannels[0], 10000, c.dev)
		if err != nil {
			return nil, err
		}
		x2, err := ops.Concat([]*tensor.Tensor{lat, lat}, 0)
		if err != nil {
			return nil, err
		}
		in, err := ops.Concat([]*tensor.Tensor{x2, both}, 1)
		if err != nil {
			return nil, err
		}
		if in, err = castNil(in, udt); err != nil {
			return nil, err
		}
		if temb, err = castNil(temb, udt); err != nil {
			return nil, err
		}
		e2, err := c.UNet.Forward(in, temb, nil)
		if err != nil {
			return nil, fmt.Errorf("catvton step %d: %w", step, err)
		}
		if e2, err = castNil(e2, dtype.F32); err != nil {
			return nil, err
		}
		u, err := e2.Narrow(0, 0, 1)
		if err != nil {
			return nil, err
		}
		cd, err := e2.Narrow(0, 1, 1)
		if err != nil {
			return nil, err
		}
		eps, err := cfgGuide(u, cd, o.Guidance)
		if err != nil {
			return nil, err
		}
		if step == 0 && o.OnEps != nil {
			o.OnEps(eps)
		}
		var z *tensor.Tensor
		if o.Eta > 0 {
			v := normal()
			if step < len(o.Noises) {
				v = o.Noises[step]
			}
			if z, err = tensor.New(v, shape, c.dev); err != nil {
				return nil, err
			}
		}
		if lat, err = sched.StepEta(step, lat, eps, o.Eta, z); err != nil {
			return nil, err
		}
		if o.OnLatents != nil {
			o.OnLatents(step, lat)
		}
		if o.OnStep != nil {
			o.OnStep(step, o.Steps)
		}
	}
	top, err := lat.Narrow(2, 0, h)
	if err != nil {
		return nil, err
	}
	if top, err = top.Contiguous(); err != nil {
		return nil, err
	}
	if top, err = castNil(top, c.Decoder.ConvIn.Weight.DType()); err != nil {
		return nil, err
	}
	dec, err := c.Decoder.DecodeWithScaling(top, c.Scale)
	if err != nil {
		return nil, err
	}
	img, err := sdImageFromDecoded(dec)
	if err != nil {
		return nil, err
	}
	return &CatVTONResult{Image: img, MaskedLatent: masked, Garment: cond}, nil
}

func scaleTensor(x *tensor.Tensor, s float32) (*tensor.Tensor, error) {
	k, err := tensor.New([]float32{s}, []int{1}, x.Device())
	if err != nil {
		return nil, err
	}
	if x.DType() != dtype.F32 {
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			return nil, err
		}
	}
	return ops.Mul(x, k)
}

// CatVTONCropBox is the part of a w x h picture that resize_and_crop keeps
// for tw x th: the centred box of the target's aspect ratio, [x0, x1) x
// [y0, y1).
func CatVTONCropBox(w, h, tw, th int) (x0, y0, x1, y1 int) {
	nw, nh := w, h
	if w*th < tw*h { // w / h < tw / th
		nh = w * th / tw
	} else {
		nw = h * tw / th
	}
	return (w - nw) / 2, (h - nh) / 2, (w + nw) / 2, (h + nh) / 2
}

// catvtonCrop is CatVTON's resize_and_crop: a centred crop to the target's
// aspect ratio, then a Lanczos resize to tw x th.
func catvtonCrop(rgb []uint8, w, h, tw, th int) []uint8 {
	x0, y0, x1, y1 := CatVTONCropBox(w, h, tw, th)
	cw, ch := x1-x0, y1-y0
	crop := make([]uint8, 3*cw*ch)
	for y := range ch {
		copy(crop[3*y*cw:3*(y+1)*cw], rgb[3*((y0+y)*w+x0):3*((y0+y)*w+x1)])
	}
	if cw == tw && ch == th {
		return crop
	}
	return ResizeRGBLanczos(crop, cw, ch, tw, th)
}

// catvtonPad is CatVTON's resize_and_padding: a Lanczos resize to fit tw x
// th, centred on white.
func catvtonPad(rgb []uint8, w, h, tw, th int) []uint8 {
	nw, nh := tw, h*tw/w
	if w*th < tw*h {
		nw, nh = w*th/h, th
	}
	r := rgb
	if nw != w || nh != h {
		r = ResizeRGBLanczos(rgb, w, h, nw, nh)
	}
	out := make([]uint8, 3*tw*th)
	for i := range out {
		out[i] = 255
	}
	x0, y0 := (tw-nw)/2, (th-nh)/2
	for y := range nh {
		copy(out[3*((y0+y)*tw+x0):3*((y0+y)*tw+x0+nw)], r[3*y*nw:3*(y+1)*nw])
	}
	return out
}

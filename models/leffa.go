package models

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// Leffa is franciszzj/Leffa's virtual try-on (code and weights MIT; trained
// on VITON-HD or DressCode, research datasets): two SD 1.5 inpainting UNets
// without text. The reference UNet (4 input channels) runs on the garment's
// latent; every transformer block's norm1 output is handed to the same
// block of the generative UNet (12 input channels: noisy latent, mask,
// masked person latent, DensePose pixels), whose self-attention keys and
// values are its own tokens followed by the reference's. Both UNets skip
// their cross-attention (each block adds norm2(x), as CatVTON). Classifier-
// free guidance on the garment (unconditional: a zero garment latent), then
// diffusers' rescale_noise_cfg with guidance_rescale = the guidance scale,
// as Leffa's pipeline calls it; DDPM sampling.
type Leffa struct {
	UNet, Ref *SDUNet
	Decoder   *VAEDecoder
	Encoder   *VAEEncoder
	Scale     float32 // the VAE's scaling_factor
	factor    int     // pixels per latent
	gen, rec  *sdRefAttn
	dev       device.Device
}

const (
	LeffaRepo = "franciszzj/Leffa"
	// LeffaSD is the folder of LeffaRepo holding the UNet, VAE and
	// scheduler configs (the weights are all in the .pth).
	LeffaSD = "stable-diffusion-inpainting"
)

// LeffaLoadOptions name the checkpoint.
type LeffaLoadOptions struct {
	Repo    string // franciszzj/Leffa (default) or a folder with its layout
	Weights string // virtual_tryon.pth (VITON-HD, default: tops) or virtual_tryon_dc.pth (DressCode)
	DType   dtype.DType
}

// sdRefAttn is Leffa's reference attention (IDM-VTON's too), shared by one
// UNet's transformer blocks: the reference UNet records each block's norm1
// output (record), the generative UNet appends the recorded features of the
// same block to its self-attention's keys and values.
type sdRefAttn struct {
	record bool
	feats  []*tensor.Tensor
}

func (r *sdRefAttn) attend(b *basicTransformerBlock, h *tensor.Tensor) (*tensor.Tensor, error) {
	if b.refIdx >= len(r.feats) {
		return nil, fmt.Errorf("reference attention: transformer block %d of %d", b.refIdx, len(r.feats))
	}
	if r.record {
		r.feats[b.refIdx] = h
		return b.attend(b.Attn1, h, nil, &b.qkv)
	}
	f := r.feats[b.refIdx]
	if f == nil {
		return nil, fmt.Errorf("reference attention: no features for block %d", b.refIdx)
	}
	if f.Dim(0) != h.Dim(0) || f.Dim(2) != h.Dim(2) {
		return nil, fmt.Errorf("reference attention: features %v for hidden states %v", f.Shape(), h.Shape())
	}
	kv, err := ops.Concat([]*tensor.Tensor{h, f}, 1)
	if err != nil {
		return nil, err
	}
	return b.attend(b.Attn1, h, kv, &b.refKV)
}

// forwardBlocks is the UNet's transformer blocks in the order its forward
// pass runs them (down, mid, up), Leffa's reference feature order.
func (m *SDUNet) forwardBlocks() []*basicTransformerBlock {
	var out []*basicTransformerBlock
	add := func(ts []*transformer2DModel) {
		for _, t := range ts {
			out = append(out, t.Blocks...)
		}
	}
	for _, d := range m.DownBlocks {
		if d.CA != nil {
			add(d.CA.Attns)
		}
	}
	if m.Mid != nil && m.Mid.Attn != nil {
		add([]*transformer2DModel{m.Mid.Attn})
	}
	for _, u := range m.UpBlocks {
		if u.CA != nil {
			add(u.CA.Attns)
		}
	}
	return out
}

// setRefAttn switches the UNet's cross-attention off and its self-attention
// to r.
func (m *SDUNet) setRefAttn(r *sdRefAttn) {
	blocks := m.forwardBlocks()
	r.feats = make([]*tensor.Tensor, len(blocks))
	for i, b := range blocks {
		b.noCross, b.ref, b.refIdx = true, r, i
	}
}

func leffaFile(repo, file string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		p := filepath.Join(repo, filepath.FromSlash(file))
		if _, err := os.Stat(p); err != nil {
			return "", err
		}
		return p, nil
	}
	return hub.Download(repo, "main", file)
}

// LoadLeffa loads both UNets and the VAE from Leffa's .pth (LeffaModel's
// state dict: unet., unet_encoder., vae.) and the configs beside it.
func LoadLeffa(o LeffaLoadOptions, dev device.Device) (*Leffa, error) {
	if o.Repo == "" {
		o.Repo = LeffaRepo
	}
	if o.Weights == "" {
		o.Weights = "virtual_tryon.pth"
	}
	if o.DType == 0 {
		o.DType = dtype.F32
	}
	ucfg, _, err := sdUNetConfigFromRepo(o.Repo, LeffaSD+"/unet", SDUNetSD15())
	if err != nil {
		return nil, fmt.Errorf("leffa unet config: %w", err)
	}
	vcfg, quant, scale, err := sdVAEConfigAt(o.Repo, LeffaSD+"/vae/config.json", 0.18215)
	if err != nil {
		return nil, fmt.Errorf("leffa vae config: %w", err)
	}
	path, err := leffaFile(o.Repo, o.Weights)
	if err != nil {
		return nil, fmt.Errorf("leffa weights: %w", err)
	}
	f, err := pth.Open(path, "")
	if err != nil {
		return nil, fmt.Errorf("leffa weights: %w", err)
	}
	defer f.Close()
	part := func(prefix string) (map[string]*tensor.Tensor, error) {
		w := map[string]*tensor.Tensor{}
		for _, n := range f.Names() {
			if !strings.HasPrefix(n, prefix) {
				continue
			}
			t, err := f.Get(n, device.CPU())
			if err != nil {
				return nil, err
			}
			w[strings.TrimPrefix(n, prefix)] = t
		}
		if len(w) == 0 {
			return nil, fmt.Errorf("leffa: %s holds no %s tensors", o.Weights, prefix)
		}
		return w, nil
	}
	unet := func(prefix string) (*SDUNet, error) {
		w, err := part(prefix)
		if err != nil {
			return nil, err
		}
		ci, ok := w["conv_in.weight"]
		if !ok {
			return nil, fmt.Errorf("leffa: no %sconv_in.weight", prefix)
		}
		cfg := ucfg
		cfg.InChannels = ci.Dim(1)
		if co, ok := w["conv_out.weight"]; ok {
			cfg.OutChannels = co.Dim(0)
		}
		cfg.WeightDType = o.DType
		m, err := loadSDUNetWeights(cfg, w, dev)
		if err != nil {
			return nil, fmt.Errorf("leffa %s: %w", strings.TrimSuffix(prefix, "."), err)
		}
		return m, nil
	}
	l := &Leffa{Scale: scale, factor: 1 << (len(vcfg.BlockOut) - 1), dev: dev,
		gen: &sdRefAttn{}, rec: &sdRefAttn{record: true}}
	if l.Ref, err = unet("unet_encoder."); err != nil {
		return nil, err
	}
	if l.UNet, err = unet("unet."); err != nil {
		return nil, err
	}
	lat := vcfg.LatentChannels
	if l.Ref.Cfg.InChannels != lat || l.UNet.Cfg.InChannels != 2*lat+4 {
		return nil, fmt.Errorf("leffa: UNets take %d and %d channels, want %d and %d", l.Ref.Cfg.InChannels, l.UNet.Cfg.InChannels, lat, 2*lat+4)
	}
	l.Ref.setRefAttn(l.rec)
	l.UNet.setRefAttn(l.gen)
	if len(l.rec.feats) != len(l.gen.feats) {
		return nil, fmt.Errorf("leffa: %d reference blocks for %d generative ones", len(l.rec.feats), len(l.gen.feats))
	}
	w, err := part("vae.")
	if err != nil {
		return nil, err
	}
	if l.Decoder, err = loadVAEDecoder(w, vcfg, o.DType, dev); err != nil {
		return nil, fmt.Errorf("leffa vae: %w", err)
	}
	// The encoder runs twice per try-on: F32 (as CatVTON's).
	if l.Encoder, err = loadVAEEncoder(w, vcfg, quant, dtype.F32, dev); err != nil {
		return nil, fmt.Errorf("leffa vae: %w", err)
	}
	return l, nil
}

// LeffaOptions control one try-on.
type LeffaOptions struct {
	Person, Garment image.Image
	// Mask marks the person's pixels to repaint (true), row-major at the
	// person image's size.
	Mask []bool
	// DensePose is DensePose's part segmentation of the person (the
	// fine-segmentation visualisation Leffa's demo makes for VITON-HD), at
	// the person's size or at Width x Height made from the person fitted
	// there; nil is a black image (no body found).
	DensePose     image.Image
	Width, Height int // default 768 x 1024, multiples of the VAE's factor
	Steps         int // default 50
	Guidance      float32
	// RefOnce runs the reference UNet once, at the middle timestep
	// (Leffa's ref_acceleration), instead of at every step.
	RefOnce bool
	Seed    uint64
	// Init and Noises replace the random starting latents (1, 4, h, w)
	// and the per-step DDPM noise, to match a reference run.
	Init   *tensor.Tensor
	Noises [][]float32
	OnStep func(step, n int)
	// OnLatents receives the latents after each step (on the device), for
	// a comparison with a reference run.
	OnLatents func(step int, x *tensor.Tensor)
	// OnEps receives the first step's guided (and rescaled) noise
	// prediction.
	OnEps func(*tensor.Tensor)
}

// LeffaResult is the try-on image and its inputs' latents.
type LeffaResult struct {
	Image                 *tensor.Tensor // (H, W, 3) in [0, 1], F32 on the CPU
	MaskedLatent, Garment *tensor.Tensor // (1, 4, h, w)
}

// leffaFit is Leffa's resize_and_center: a resize to fit tw x th keeping
// the aspect ratio, centred on pad (bicubic; nearest when near is set, for
// masks and part maps).
func leffaFit(rgb []uint8, w, h, tw, th int, pad uint8, near bool) []uint8 {
	s := math.Min(float64(th)/float64(h), float64(tw)/float64(w))
	nw, nh := int(float64(w)*s), int(float64(h)*s)
	nw, nh = max(1, min(nw, tw)), max(1, min(nh, th))
	r := rgb
	switch {
	case nw == w && nh == h:
	case near:
		r = make([]uint8, 3*nw*nh)
		for y := range nh {
			for x := range nw {
				copy(r[3*(y*nw+x):3*(y*nw+x)+3], rgb[3*((y*h/nh)*w+x*w/nw):])
			}
		}
	default:
		r = ResizeRGB(rgb, w, h, nw, nh)
	}
	out := make([]uint8, 3*tw*th)
	for i := range out {
		out[i] = pad
	}
	x0, y0 := (tw-nw)/2, (th-nh)/2
	for y := range nh {
		copy(out[3*((y0+y)*tw+x0):3*((y0+y)*tw+x0+nw)], r[3*y*nw:3*(y+1)*nw])
	}
	return out
}

// Generate runs one try-on.
func (l *Leffa) Generate(o LeffaOptions) (*LeffaResult, error) {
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
	f := l.factor
	if o.Width%f != 0 || o.Height%f != 0 {
		return nil, fmt.Errorf("leffa: %d x %d is not a multiple of %d", o.Width, o.Height, f)
	}
	pb := o.Person.Bounds()
	pw, ph := pb.Dx(), pb.Dy()
	if len(o.Mask) != pw*ph {
		return nil, fmt.Errorf("leffa: a mask of %d values for a %d x %d person", len(o.Mask), pw, ph)
	}
	W, H := o.Width, o.Height
	pr, _, _ := rgbBytes(o.Person)
	person := leffaFit(pr, pw, ph, W, H, 255, false)
	mk := make([]uint8, 3*len(o.Mask))
	for i, v := range o.Mask {
		if v {
			mk[3*i], mk[3*i+1], mk[3*i+2] = 255, 255, 255
		}
	}
	maskPix := leffaFit(mk, pw, ph, W, H, 0, true)
	dp := make([]uint8, 3*W*H)
	if o.DensePose != nil {
		db := o.DensePose.Bounds()
		d, _, _ := rgbBytes(o.DensePose)
		switch {
		case db.Dx() == pw && db.Dy() == ph:
			dp = leffaFit(d, pw, ph, W, H, 0, true)
		case db.Dx() == W && db.Dy() == H: // made from the person already fitted, as Leffa's demo does
			dp = d
		default:
			return nil, fmt.Errorf("leffa: DensePose map %d x %d for a %d x %d person (or the %d x %d output)", db.Dx(), db.Dy(), pw, ph, W, H)
		}
	}
	gb := o.Garment.Bounds()
	gr, _, _ := rgbBytes(o.Garment)
	garment := leffaFit(gr, gb.Dx(), gb.Dy(), W, H, 255, false)

	inMask := func(i int) bool { return float32(maskPix[3*i])/255 >= 0.5 }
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
	enc := func(v []float32) (*tensor.Tensor, error) {
		x, err := tensor.New(v, []int{1, 3, H, W}, l.dev)
		if err != nil {
			return nil, err
		}
		m, err := l.Encoder.Mode(x)
		if err != nil {
			return nil, err
		}
		return scaleTensor(m, l.Scale)
	}
	masked, err := enc(px(person, func(i int) bool { return !inMask(i) }))
	if err != nil {
		return nil, err
	}
	ref, err := enc(px(garment, nil))
	if err != nil {
		return nil, err
	}
	h, w := H/f, W/f
	// The mask and the DensePose pixels, nearest-neighbour at the latents'
	// size (F.interpolate's floor(i · in / out)).
	dpx := px(dp, nil)
	cond := make([]float32, 4*h*w)
	for y := range h {
		for x := range w {
			i := (y*H/h)*W + x*W/w
			if inMask(i) {
				cond[y*w+x] = 1
			}
			for ch := range 3 {
				cond[(1+ch)*h*w+y*w+x] = dpx[ch*W*H+i]
			}
		}
	}
	mlat, err := tensor.New(cond[:h*w], []int{1, 1, h, w}, l.dev)
	if err != nil {
		return nil, err
	}
	dlat, err := tensor.New(cond[h*w:], []int{1, 3, h, w}, l.dev)
	if err != nil {
		return nil, err
	}
	one, err := ops.Concat([]*tensor.Tensor{mlat, masked, dlat}, 1)
	if err != nil {
		return nil, err
	}
	extra, err := ops.Concat([]*tensor.Tensor{one, one}, 0) // (2, 8, h, w)
	if err != nil {
		return nil, err
	}
	zero, err := tensor.Zeros(dtype.F32, []int{1, ref.Dim(1), h, w}, l.dev)
	if err != nil {
		return nil, err
	}
	refIn, err := ops.Concat([]*tensor.Tensor{zero, ref}, 0) // unconditional first
	if err != nil {
		return nil, err
	}
	udt := l.UNet.ConvIn.Weight.DType()
	if refIn, err = castNil(refIn, l.Ref.ConvIn.Weight.DType()); err != nil {
		return nil, err
	}
	temb := func(t int) (*tensor.Tensor, error) {
		e, err := TimestepEmbedding([]float32{float32(t)}, l.UNet.Cfg.BlockOutChannels[0], 10000, l.dev)
		if err != nil {
			return nil, err
		}
		return castNil(e, udt)
	}
	runRef := func(t int) error {
		e, err := temb(t)
		if err != nil {
			return err
		}
		if _, err := l.Ref.Forward(refIn, e, nil); err != nil {
			return fmt.Errorf("leffa reference unet: %w", err)
		}
		copy(l.gen.feats, l.rec.feats)
		return nil
	}
	defer func() { clear(l.gen.feats); clear(l.rec.feats) }()

	shape := []int{1, ref.Dim(1), h, w}
	n := shape[1] * h * w
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	normal := func() []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	lat := o.Init
	if lat == nil {
		if lat, err = tensor.New(normal(), shape, l.dev); err != nil {
			return nil, err
		}
	}
	sched := NewDDIMScheduler(o.Steps) // the same leading timesteps and ᾱ table as DDPMScheduler's
	if o.RefOnce {
		if err := runRef(sched.Timesteps[o.Steps/2]); err != nil {
			return nil, err
		}
	}
	for step, t := range sched.Timesteps {
		if !o.RefOnce {
			if err := runRef(t); err != nil {
				return nil, err
			}
		}
		e, err := temb(t)
		if err != nil {
			return nil, err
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
		e2, err := l.UNet.Forward(in, e, nil)
		if err != nil {
			return nil, fmt.Errorf("leffa step %d: %w", step, err)
		}
		if e2, err = castNil(e2, dtype.F32); err != nil {
			return nil, err
		}
		cpu, err := e2.To(device.CPU())
		if err != nil {
			return nil, err
		}
		both := tensor.MustSlice[float32](cpu)
		eps := leffaGuide(both[:n], both[n:], o.Guidance)
		if step == 0 && o.OnEps != nil {
			et, err := tensor.New(eps, shape, device.CPU())
			if err != nil {
				return nil, err
			}
			o.OnEps(et)
		}
		z := normal()
		if step < len(o.Noises) {
			z = o.Noises[step]
		}
		if len(z) != n {
			return nil, fmt.Errorf("leffa: step %d noise of %d values, want %d", step, len(z), n)
		}
		lc, err := lat.To(device.CPU())
		if err != nil {
			return nil, err
		}
		prev := -1 // DDPMScheduler.previous_timestep: the next timestep, -1 after the last
		if step+1 < len(sched.Timesteps) {
			prev = sched.Timesteps[step+1]
		}
		next := leffaDDPMStep(sched.AlphasCumprod, t, prev, tensor.MustSlice[float32](lc), eps, z)
		if lat, err = tensor.New(next, shape, l.dev); err != nil {
			return nil, err
		}
		if o.OnLatents != nil {
			o.OnLatents(step, lat)
		}
		if o.OnStep != nil {
			o.OnStep(step, o.Steps)
		}
	}
	if lat, err = castNil(lat, l.Decoder.ConvIn.Weight.DType()); err != nil {
		return nil, err
	}
	dec, err := l.Decoder.DecodeWithScaling(lat, l.Scale)
	if err != nil {
		return nil, err
	}
	img, err := sdImageFromDecoded(dec)
	if err != nil {
		return nil, err
	}
	return &LeffaResult{Image: img, MaskedLatent: masked, Garment: ref}, nil
}

// leffaGuide is u + g·(c − u) followed by rescale_noise_cfg(·, c,
// guidance_rescale = g): g·(x·std(c)/std(x)) + (1 − g)·x, with torch's
// unbiased standard deviations over the whole (batch 1) prediction.
func leffaGuide(u, c []float32, g float32) []float32 {
	x := make([]float32, len(u))
	for i := range u {
		x[i] = u[i] + g*(c[i]-u[i])
	}
	if g <= 0 {
		return x
	}
	std := func(v []float32) float64 {
		var s float64
		for _, a := range v {
			s += float64(a)
		}
		m := s / float64(len(v))
		var q float64
		for _, a := range v {
			q += (float64(a) - m) * (float64(a) - m)
		}
		return math.Sqrt(q / float64(len(v)-1))
	}
	r := std(c) / std(x)
	gg := float64(g)
	for i, a := range x {
		x[i] = float32(gg*float64(a)*r + (1-gg)*float64(a))
	}
	return x
}

// leffaDDPMStep is diffusers' DDPMScheduler.step (epsilon prediction, no
// clipping, fixed_small variance) from timestep t to prev (ᾱ = 1 below 0),
// z the step's standard normal noise.
func leffaDDPMStep(ac []float64, t, prev int, x, eps, z []float32) []float32 {
	at := ac[t]
	ap := 1.0
	if prev >= 0 {
		ap = ac[prev]
	}
	bt := 1 - at
	curA := at / ap
	curB := 1 - curA
	cx0 := math.Sqrt(ap) * curB / bt
	cxt := math.Sqrt(curA) * (1 - ap) / bt
	sigma := 0.0
	if t > 0 {
		sigma = math.Sqrt(math.Max((1-ap)/(1-at)*curB, 1e-20))
	}
	out := make([]float32, len(x))
	for i := range x {
		x0 := (float64(x[i]) - math.Sqrt(bt)*float64(eps[i])) / math.Sqrt(at)
		out[i] = float32(cx0*x0 + cxt*float64(x[i]) + sigma*float64(z[i]))
	}
	return out
}

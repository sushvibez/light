package models

import (
	"fmt"
	"image"
	"image/color"
	"math"
	"math/rand/v2"
	"os"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The Stable Diffusion family's shared denoising: text-to-image,
// image-to-image (StableDiffusionImg2ImgPipeline), inpainting
// (StableDiffusionInpaintPipeline: a 9-channel inpainting UNet, or a
// 4-channel one with the known region pasted back after each step) and
// ControlNet (StableDiffusionControlNetPipeline), for SD 1.x and SDXL.

// SDControl is one ControlNet with its conditioning image (an edge map,
// a depth map, ... — preprocessing is the caller's).
type SDControl struct {
	Net   *SDControlNet
	Image image.Image // resized to the output size when it differs; RGB in [0, 1]
	Scale float32     // controlnet_conditioning_scale; 0 means 1
}

// sdCond is what one prompt contributes to a UNet forward: the context,
// for SDXL the addition embedding, with an IP-Adapter its image tokens.
type sdCond struct{ Ctx, AddEmb, IP *tensor.Tensor }

type sdControlIn struct {
	net   *SDControlNet
	image *tensor.Tensor // (1, 3, H, W) in [0, 1] at the net's dtype
	scale float32
}

// sdLoop is one denoising run.
type sdLoop struct {
	unet  *SDUNet
	sched sdSampler
	// vpred: the UNet predicts v (prediction_type v_prediction), converted
	// to ε for the sampler.
	vpred bool
	// stepNoise is step i's fresh noise for ancestral / LCM samplers.
	stepNoise    func(i int) (*tensor.Tensor, error)
	uncond, cond sdCond
	guidance     float32
	first        int
	mask         *tensor.Tensor // (1, 1, h, w) latent mask, 1 = repaint
	maskedLat    *tensor.Tensor // 9-channel UNet: the masked image's latents
	blend        bool           // 4-channel UNet: paste the known region back
	imageLat     *tensor.Tensor // the init image's latents (blending)
	noise        *tensor.Tensor // the initial noise (blending)
	controls     []sdControlIn
	onStep       func(step, total, t int, elapsed time.Duration)
	graphs       *sdGraphs // nil: every step eager
	loras        []*SDLoRA // the UNet's live ones
	unetDT       dtype.DType
	// separate runs CFG as two batch-1 forwards (SDGenerateOpts.SeparateCFG,
	// or LIGHT_SD_CFG=separate) instead of one batch-2 forward.
	separate bool
	both     sdCond // uncond ⊕ cond along the batch (batched CFG)
}

// sdRepeatBatch is t (1, ...) repeated to batch b (t itself when b is 1).
func sdRepeatBatch(t *tensor.Tensor, b int) (*tensor.Tensor, error) {
	if t == nil || b == 1 || t.Dim(0) == b {
		return t, nil
	}
	ts := make([]*tensor.Tensor, b)
	for i := range ts {
		ts[i] = t
	}
	return ops.Concat(ts, 0)
}

// batchCond is uncond ⊕ cond along the batch dimension.
func batchCond(u, c sdCond) (sdCond, error) {
	var b sdCond
	var err error
	if b.Ctx, err = ops.Concat([]*tensor.Tensor{u.Ctx, c.Ctx}, 0); err != nil {
		return b, err
	}
	if u.AddEmb != nil {
		if b.AddEmb, err = ops.Concat([]*tensor.Tensor{u.AddEmb, c.AddEmb}, 0); err != nil {
			return b, err
		}
	}
	if u.IP != nil {
		if b.IP, err = ops.Concat([]*tensor.Tensor{u.IP, c.IP}, 0); err != nil {
			return b, err
		}
	}
	return b, nil
}

func castNil(t *tensor.Tensor, dt dtype.DType) (*tensor.Tensor, error) {
	if t == nil || t.DType() == dt {
		return t, nil
	}
	return ops.Cast(t, dt)
}

// predictEager is one noise prediction.
func (r *sdLoop) predictEager(xin, temb *tensor.Tensor, c sdCond) (*tensor.Tensor, error) {
	var down []*tensor.Tensor
	var mid *tensor.Tensor
	for _, ctl := range r.controls {
		dt := ctl.net.DType()
		x, err := castNil(xin, dt)
		if err != nil {
			return nil, err
		}
		te, err := castNil(temb, dt)
		if err != nil {
			return nil, err
		}
		ctx, err := castNil(c.Ctx, dt)
		if err != nil {
			return nil, err
		}
		add, err := castNil(c.AddEmb, dt)
		if err != nil {
			return nil, err
		}
		d, m, err := ctl.net.Forward(x, te, ctx, add, ctl.image, ctl.scale)
		if err != nil {
			return nil, err
		}
		// MultiControlNetModel sums the nets' residuals.
		for i := range d {
			if d[i], err = castNil(d[i], r.unetDT); err != nil {
				return nil, err
			}
			if down != nil {
				if d[i], err = ops.Add(down[i], d[i]); err != nil {
					return nil, err
				}
			}
		}
		if m, err = castNil(m, r.unetDT); err != nil {
			return nil, err
		}
		if mid != nil {
			if m, err = ops.Add(mid, m); err != nil {
				return nil, err
			}
		}
		down, mid = d, m
	}
	uin := xin
	if r.maskedLat != nil {
		var err error
		mask, err := sdRepeatBatch(r.mask, xin.Dim(0))
		if err != nil {
			return nil, err
		}
		masked, err := sdRepeatBatch(r.maskedLat, xin.Dim(0))
		if err != nil {
			return nil, err
		}
		if uin, err = ops.Concat([]*tensor.Tensor{xin, mask, masked}, 1); err != nil {
			return nil, err
		}
	}
	uin, err := castNil(uin, r.unetDT)
	if err != nil {
		return nil, err
	}
	te, err := castNil(temb, r.unetDT)
	if err != nil {
		return nil, err
	}
	if r.unet.ip != nil {
		r.unet.ip.tokens = c.IP
		defer func() { r.unet.ip.tokens = nil }()
	}
	eps, err := r.unet.ForwardControl(uin, te, c.Ctx, c.AddEmb, down, mid)
	if err != nil {
		return nil, err
	}
	return castNil(eps, dtype.F32)
}

// run denoises latent from step first to the end and returns the result.
func (r *sdLoop) run(latent *tensor.Tensor, dev device.Device) (*tensor.Tensor, error) {
	r.unetDT = r.unet.ConvIn.Weight.DType()
	n := r.sched.steps()
	batched := r.guidance > 1 && !r.separate && os.Getenv("LIGHT_SD_CFG") != "separate"
	if batched {
		var err error
		if r.both, err = batchCond(r.uncond, r.cond); err != nil {
			return nil, err
		}
	}
	for step := r.first; step < n; step++ {
		start := time.Now()
		traced := sdStepTrace(step, r.first, dev)
		t := r.sched.timestep(step)
		temb, err := TimestepEmbedding([]float32{float32(t)}, r.unet.Cfg.BlockOutChannels[0], 10000, dev)
		if err != nil {
			return nil, err
		}
		xin, err := r.sched.scaleInput(latent, step)
		if err != nil {
			return nil, err
		}
		var eps *tensor.Tensor
		if batched {
			// One batch-2 forward (uncond, cond), as diffusers runs CFG.
			x2, err := sdRepeatBatch(xin, 2)
			if err != nil {
				return nil, err
			}
			e2, err := r.predict(x2, temb, r.both)
			if err != nil {
				return nil, fmt.Errorf("unet step %d: %w", step, err)
			}
			u, err := e2.Narrow(0, 0, 1)
			if err != nil {
				return nil, err
			}
			c, err := e2.Narrow(0, 1, 1)
			if err != nil {
				return nil, err
			}
			if eps, err = cfgGuide(u, c, r.guidance); err != nil {
				return nil, err
			}
		} else if eps, err = r.predict(xin, temb, r.cond); err != nil {
			return nil, fmt.Errorf("unet step %d: %w", step, err)
		}
		if r.guidance > 1 && !batched {
			// Uncond and cond as two batch-1 forwards (half the attention
			// memory of one batch-2 forward).
			r.graphs.collect()
			u, err := r.predict(xin, temb, r.uncond)
			if err != nil {
				return nil, fmt.Errorf("unet step %d (uncond): %w", step, err)
			}
			if eps, err = cfgGuide(u, eps, r.guidance); err != nil {
				return nil, err
			}
		}
		if r.vpred {
			if eps, err = sdVToEps(eps, xin, r.sched.alphaCumprod(step)); err != nil {
				return nil, err
			}
		}
		var z *tensor.Tensor
		if r.sched.needsNoise(step) {
			if r.stepNoise == nil {
				return nil, fmt.Errorf("step %d: the sampler needs noise", step)
			}
			if z, err = r.stepNoise(step); err != nil {
				return nil, err
			}
		}
		if latent, err = r.sched.update(step, latent, eps, z); err != nil {
			return nil, err
		}
		if r.blend {
			// (1 − m) · known + m · latent, known noised to the next timestep.
			known := r.imageLat
			if step < n-1 {
				if known, err = r.sched.addNoise(r.imageLat, r.noise, step+1); err != nil {
					return nil, err
				}
			}
			if latent, err = sdBlend(known, latent, r.mask); err != nil {
				return nil, err
			}
		}
		r.graphs.collect()
		traced()
		if r.onStep != nil {
			r.onStep(step, n, int(t), time.Since(start))
		}
	}
	return latent, nil
}

// sdBlend is (1 − m) · a + m · b with m (1, 1, h, w) broadcast over
// channels (F32, on the host: the latents are small).
func sdBlend(a, b, m *tensor.Tensor) (*tensor.Tensor, error) {
	cpu := device.CPU()
	ac, err := a.To(cpu)
	if err != nil {
		return nil, err
	}
	bc, err := b.To(cpu)
	if err != nil {
		return nil, err
	}
	mc, err := m.To(cpu)
	if err != nil {
		return nil, err
	}
	as, bs, ms := tensor.MustSlice[float32](ac), tensor.MustSlice[float32](bc), tensor.MustSlice[float32](mc)
	hw := len(ms)
	out := make([]float32, len(as))
	for i := range out {
		k := ms[i%hw]
		out[i] = (1-k)*as[i] + k*bs[i]
	}
	return tensor.New(out, b.Shape().Dims(), b.Device())
}

// sdNoise is the seeded (1, C, h, w) N(0, 1) draw (Box-Muller), or
// opts.Noise.
func sdNoise(opts SDGenerateOpts, C, h, w int, dev device.Device) (*tensor.Tensor, error) {
	if opts.Noise != nil {
		if opts.Noise.Dim(1) != C || opts.Noise.Dim(2) != h || opts.Noise.Dim(3) != w {
			return nil, fmt.Errorf("SD: noise %v, want (1, %d, %d, %d)", opts.Noise.Shape(), C, h, w)
		}
		return opts.Noise.To(dev)
	}
	seed := opts.Seed
	if seed == 0 && !opts.SeedZero {
		seed = rand.Uint64()
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x9E3779B97F4A7C15))
	noise := make([]float32, C*h*w)
	for i := range noise {
		u1, u2 := rng.Float64(), rng.Float64()
		if u1 < 1e-30 {
			u1 = 1e-30
		}
		noise[i] = float32(math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2))
	}
	return tensor.New(noise, []int{1, C, h, w}, dev)
}

// sdPixels is img at (w, h) (resized when its size differs: Pillow
// bicubic, diffusers Lanczos) as (3, h, w) values in [lo, lo + span].
func sdPixels(img image.Image, w, h int, lo, span float32) []float32 {
	rgb, iw, ih := ImageRGB(img)
	if iw != w || ih != h {
		rgb = ResizeRGB(rgb, iw, ih, w, h)
	}
	px := make([]float32, 3*h*w)
	overRows(w, h, func(y0, y1 int) {
		for c := range 3 {
			dst := px[c*h*w : (c+1)*h*w]
			for i := y0 * w; i < y1*w; i++ {
				dst[i] = float32(rgb[i*3+c])/255*span + lo
			}
		}
	})
	return px
}

// sdMask is diffusers' mask preprocessing (mask_processor: grayscale as
// Pillow's "L", resized to (w, h) when it differs, / 255, binarised at
// 0.5): h·w values, 1 = repaint.
func sdMask(mask image.Image, w, h int) []float32 {
	b := mask.Bounds()
	iw, ih := b.Dx(), b.Dy()
	g := make([]uint8, iw*ih*3)
	for y := range ih {
		for x := range iw {
			c := color.RGBAModel.Convert(mask.At(b.Min.X+x, b.Min.Y+y)).(color.RGBA)
			r, gg, bb := uint32(c.R), uint32(c.G), uint32(c.B)
			if c.A != 0 && c.A != 255 { // un-premultiply, as Pillow sees the RGB of an RGBA image
				r, gg, bb = r*255/uint32(c.A), gg*255/uint32(c.A), bb*255/uint32(c.A)
			}
			// Pillow's L: (R·19595 + G·38470 + B·7471 + 0x8000) >> 16.
			g[(y*iw+x)*3] = uint8((r*19595 + gg*38470 + bb*7471 + 0x8000) >> 16)
		}
	}
	if iw != w || ih != h {
		g = ResizeRGB(g, iw, ih, w, h)
	}
	m := make([]float32, w*h)
	for i := range m {
		if float32(g[i*3])/255 >= 0.5 {
			m[i] = 1
		}
	}
	return m
}

// InpaintMask is diffusers' inpainting mask preprocessing (see sdMask):
// w·h values, 1 = repaint.
func InpaintMask(mask image.Image, w, h int) []float32 { return sdMask(mask, w, h) }

// sdLatentMask is torch's nearest interpolation of the (h, w) pixel mask to
// (h/f, w/f): every f-th pixel. (1, 1, h/f, w/f).
func sdLatentMask(m []float32, w, h, f int, dev device.Device) (*tensor.Tensor, error) {
	lw, lh := w/f, h/f
	out := make([]float32, lw*lh)
	for y := range lh {
		for x := range lw {
			out[y*lw+x] = m[y*f*w+x*f]
		}
	}
	return tensor.New(out, []int{1, 1, lh, lw}, dev)
}

// encodeImage is the encoder's mean of x (1, 3, h, w) in [-1, 1] times the
// scaling factor, (1, C, h/f, w/f) at F32.
func (enc *VAEEncoder) encodeImage(x *tensor.Tensor, scale float32) (*tensor.Tensor, error) {
	x, err := castNil(x, enc.ConvIn.Weight.DType())
	if err != nil {
		return nil, err
	}
	z, err := enc.Mode(x)
	if err != nil {
		return nil, err
	}
	if z, err = castNil(z, dtype.F32); err != nil {
		return nil, err
	}
	return ops.Affine(z, float64(scale), 0)
}

// sdEdit is the image-conditioned part of a run.
type sdEdit struct {
	first  int
	latent *tensor.Tensor
	loop   sdLoop // mask, maskedLat, blend, imageLat, noise, controls filled
}

// sdPrepare builds the initial latents and the editing inputs for opts
// (sizes already resolved): pure noise (text-to-image, or inpainting at
// strength 1), or the init image's latents noised to the strength point.
func sdPrepare(opts SDGenerateOpts, unet *SDUNet, enc sdImageEncoder, sched sdSampler, scale float32, f int, dev device.Device) (*sdEdit, error) {
	W, H := opts.Width, opts.Height
	h, w := H/f, W/f
	C := unet.Cfg.OutChannels
	noise, err := sdNoise(opts, C, h, w, dev)
	if err != nil {
		return nil, err
	}
	e := &sdEdit{latent: noise}
	inpaintUNet := unet.Cfg.InChannels == 2*C+1
	if inpaintUNet && opts.Mask == nil {
		return nil, fmt.Errorf("SD: this is an inpainting UNet (%d input channels): it needs a mask and an init image", unet.Cfg.InChannels)
	}
	if !inpaintUNet && unet.Cfg.InChannels != C {
		return nil, fmt.Errorf("SD: UNet with %d input channels not supported", unet.Cfg.InChannels)
	}
	if opts.Mask != nil && opts.InitImage == nil {
		return nil, fmt.Errorf("SD: inpainting needs the init image")
	}
	n := opts.NumInference
	for _, c := range opts.Controls {
		if c.Net == nil || c.Image == nil {
			return nil, fmt.Errorf("SD: a ControlNet needs its net and its image")
		}
		img, err := tensor.New(sdPixels(c.Image, W, H, 0, 1), []int{1, 3, H, W}, dev)
		if err != nil {
			return nil, err
		}
		if img, err = castNil(img, c.Net.DType()); err != nil {
			return nil, err
		}
		s := c.Scale
		if s == 0 {
			s = 1
		}
		e.loop.controls = append(e.loop.controls, sdControlIn{net: c.Net, image: img, scale: s})
	}
	if opts.InitImage == nil {
		if s := sched.initSigma(); s != 1 {
			if e.latent, err = sdLinComb(dev, noise.Shape().Dims(), sdTerm{noise, s}); err != nil {
				return nil, err
			}
		}
		return e, nil
	}
	if enc == nil {
		return nil, fmt.Errorf("SD: image-to-image / inpainting needs the VAE encoder weights")
	}
	// get_timesteps: init_timestep = min(int(n · strength), n).
	e.first = max(n-min(int(float64(n)*float64(opts.Strength)), n), 0)
	if e.first >= n {
		return nil, fmt.Errorf("SD: strength %g leaves no steps", opts.Strength)
	}
	px := sdPixels(opts.InitImage, W, H, -1, 2)
	encode := func(px []float32) (*tensor.Tensor, error) {
		x, err := tensor.New(px, []int{1, 3, H, W}, dev)
		if err != nil {
			return nil, err
		}
		return opts.graphs.run("encode", sdState(enc.Parameters(), scale), func(in []*tensor.Tensor) (*tensor.Tensor, error) {
			return enc.encodeImage(in[0], scale)
		}, x)
	}
	noisedImage := func() error {
		x0, err := encode(px)
		if err != nil {
			return err
		}
		// add_noise at the first step's timestep (DDIM / LCM: sqrt(ᾱ_t) · x0
		// + sqrt(1 − ᾱ_t) · noise; Euler: x0 + σ_t · noise).
		e.loop.imageLat = x0
		e.latent, err = sched.addNoise(x0, noise, e.first)
		return err
	}
	if opts.Mask == nil {
		return e, noisedImage()
	}
	m := sdMask(opts.Mask, W, H)
	if e.loop.mask, err = sdLatentMask(m, W, H, f, dev); err != nil {
		return nil, err
	}
	e.loop.noise = noise
	// Strength 1 starts from pure noise (the image latents are then only
	// needed to paste back with a 4-channel UNet).
	if opts.Strength < 1 || !inpaintUNet {
		latent := e.latent
		if err := noisedImage(); err != nil {
			return nil, err
		}
		if opts.Strength >= 1 {
			e.latent = latent
		}
	}
	if s := sched.initSigma(); opts.Strength >= 1 && s != 1 {
		if e.latent, err = sdLinComb(dev, noise.Shape().Dims(), sdTerm{noise, s}); err != nil {
			return nil, err
		}
	}
	if !inpaintUNet {
		e.loop.blend = true
		return e, nil
	}
	// The masked image: the init image where the mask is < 0.5, 0 elsewhere.
	mp := make([]float32, len(px))
	for i := range px {
		if m[i%(W*H)] < 0.5 {
			mp[i] = px[i]
		}
	}
	if e.loop.maskedLat, err = encode(mp); err != nil {
		return nil, err
	}
	return e, nil
}

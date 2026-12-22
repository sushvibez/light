package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// SteppeH3 is TensorForger's Steppe-H3-Video latent upscaler: a small
// window transformer that turns MiniMax-H3 video latents (the sampler's
// normalised latents, 24 channels, 2 + 5n frames) into latents at twice the
// resolution, twice the frame rate, or both, ready for H3's own VAE.
// It samples a rectified flow on a per-channel normalised residual over the
// source aligned to the target grid (time interpolation by H3 latent time
// centres, bilinear 2x).
type SteppeH3 struct {
	Cfg SteppeH3Config
	// Guided models (the 4-step multistep student) take a distilled
	// guidance input; flow models (the base) use classifier-free guidance.
	Guided bool

	dev     device.Device
	condEps float64
	bf16    bool

	sigProj, hffProj, guidProj [2]*nn.Linear
	nullHFF                    *tensor.Tensor
	modeEmb                    []float32
	phase                      []float32

	inConv conv2dLayer
	src    steppeSource
	blocks []*steppeBlock
	outMod *nn.Linear
	out    *nn.Linear

	resMean, resStd []float32

	onesD, zerosD, onesC *tensor.Tensor
	ropeS                [2]*tensor.Tensor
	ropeST               map[int][2]*tensor.Tensor
}

// SteppeH3Config is the file's model_config.
type SteppeH3Config struct {
	Width               int `json:"width"`
	Depth               int `json:"depth"`
	HeadDim             int `json:"head_dim"`
	MLPRatio            int `json:"mlp_ratio"`
	ConditionDim        int `json:"condition_dim"`
	SourceEncoderBlocks int `json:"source_encoder_blocks"`
	SpatiotemporalEvery int `json:"spatiotemporal_every"`
}

const (
	steppeChannels  = 24
	steppeWindow    = 8
	steppeChunk     = 17
	steppePerChunk  = 5
	steppeTokenDrop = 3
	steppeFreqDim   = 256
	steppeRopeBase  = 100.0
	steppeLNEps     = 1e-6
)

type steppeResBlock struct {
	n1w, n1b, n2w, n2b *tensor.Tensor
	c1, c2             conv2dLayer
}

type steppeSource struct {
	in         conv2dLayer
	blocks     []steppeResBlock
	upNW, upNB *tensor.Tensor
	up         conv2dLayer
	tcorr, out conv2dLayer
}

type steppeAttn struct {
	qkv, out *nn.Linear
	qn, kn   *tensor.Tensor
}

type steppeBlock struct {
	shift, nsub int
	mod         *nn.Linear
	attn        steppeAttn
	st          *steppeAttn
	tIn, tOut   *nn.Linear
	tW          [3]*tensor.Tensor
	ffIn, ffOut *nn.Linear
	// ffK are the depthwise 3x3 convolution's taps, one (hidden) vector
	// per offset (dy, dx) in row order; ffB its bias.
	ffK [9]*tensor.Tensor
	ffB *tensor.Tensor
}

// LoadSteppeH3 loads a Steppe-H3-Video .safetensors file (weights at F32).
func LoadSteppeH3(path string, dev device.Device) (*SteppeH3, error) {
	hf, meta, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		return nil, err
	}
	raw, kind := meta["model_config"], meta["architecture"]
	if s, ok := meta["steppe.model_config"]; ok {
		raw = s
		kind = meta["steppe.kind"]
		if ls := meta["steppe.latent_space"]; ls != "h3_video" {
			return nil, fmt.Errorf("steppe: %s is for latent space %q, not h3_video", path, ls)
		}
	} else if meta["vae"] != "h3_video" {
		return nil, fmt.Errorf("steppe: %s is not a Steppe H3 video model (vae %q)", path, meta["vae"])
	}
	if raw == "" {
		return nil, fmt.Errorf("steppe: %s has no model_config", path)
	}
	cfg := SteppeH3Config{HeadDim: 64, MLPRatio: 4, ConditionDim: 512, SourceEncoderBlocks: 2, SpatiotemporalEvery: 4}
	if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
		return nil, fmt.Errorf("steppe model_config: %w", err)
	}
	if cfg.Width%cfg.HeadDim != 0 || cfg.HeadDim%2 != 0 {
		return nil, fmt.Errorf("steppe: width %d, head_dim %d", cfg.Width, cfg.HeadDim)
	}
	_, guided := hf["conditioning.guidance_projection.0.weight"]
	switch kind {
	case "H3VideoMultistepStudentTransformer", "multistep_student":
		if !guided {
			return nil, fmt.Errorf("steppe: multistep model without a guidance projection")
		}
	case "H3VideoUpscalerTransformer", "flow":
		if guided {
			return nil, fmt.Errorf("steppe: flow model with a guidance projection")
		}
	default:
		return nil, fmt.Errorf("steppe: unsupported model kind %q", kind)
	}
	m := &SteppeH3{Cfg: cfg, Guided: guided, dev: dev, ropeST: map[int][2]*tensor.Tensor{}}
	// torch's rms_norm with eps None uses the machine epsilon of the
	// condition's dtype, which is the checkpoint's.
	switch hf["input_conv.weight"].DType() {
	case dtype.BF16:
		m.condEps = 0.0078125
	case dtype.F16:
		m.condEps = 0.0009765625
	default:
		m.condEps = 1.1920928955078125e-07
	}
	l := &idolLoader{hf: hf, dev: dev}
	for i, p := range []string{"sigma", "hff", "guidance"} {
		if p == "guidance" && !guided {
			continue
		}
		pr := [2]*nn.Linear{l.linear("conditioning." + p + "_projection.0"), l.linear("conditioning." + p + "_projection.2")}
		switch i {
		case 0:
			m.sigProj = pr
		case 1:
			m.hffProj = pr
		case 2:
			m.guidProj = pr
		}
	}
	m.nullHFF = l.param("conditioning.null_hff")
	m.modeEmb = l.host("conditioning.mode_embedding.weight")
	m.phase = l.host("phase_embedding.weight")
	m.inConv = l.conv2d("input_conv", 1, 1)
	se := "source_encoder."
	m.src.in = l.conv2d(se+"input_conv", 1, 1)
	for i := range cfg.SourceEncoderBlocks {
		p := fmt.Sprintf("%sblocks.%d.", se, i)
		m.src.blocks = append(m.src.blocks, steppeResBlock{
			n1w: l.param(p + "norm_first.weight"), n1b: l.param(p + "norm_first.bias"), c1: l.conv2d(p+"conv_first", 1, 1),
			n2w: l.param(p + "norm_second.weight"), n2b: l.param(p + "norm_second.bias"), c2: l.conv2d(p+"conv_second", 1, 1)})
	}
	m.src.upNW, m.src.upNB = l.param(se+"upsample_norm.weight"), l.param(se+"upsample_norm.bias")
	m.src.up = l.conv2d(se+"upsample", 1, 1)
	m.src.tcorr = l.conv2d(se+"temporal_correction", 1, 0)
	m.src.out = l.conv2d(se+"output", 1, 0)
	every := cfg.SpatiotemporalEvery
	for i := range cfg.Depth {
		p := fmt.Sprintf("blocks.%d.", i)
		b := &steppeBlock{nsub: 3,
			mod:  l.linear(p + "modulation.1"),
			attn: steppeAttn{qkv: l.linear(p + "qkv"), out: l.linear(p + "attention_output"), qn: l.param(p + "query_norm.weight"), kn: l.param(p + "key_norm.weight")},
			tIn:  l.linear(p + "temporal.input"), tOut: l.linear(p + "temporal.output"),
			ffIn: l.linear(p + "feed_forward_input"), ffOut: l.linear(p + "feed_forward_output"),
			ffB: l.param(p + "feed_forward_conv.bias")}
		if kw := l.host(p + "feed_forward_conv.weight"); l.err == nil {
			hid := cfg.MLPRatio * cfg.Width
			if len(kw) != hid*9 {
				return nil, fmt.Errorf("steppe: %sfeed_forward_conv.weight has %d values", p, len(kw))
			}
			for k := range 9 {
				v := make([]float32, hid)
				for c := range hid {
					v[c] = kw[c*9+k]
				}
				if b.ffK[k], err = tensor.New(v, []int{hid}, dev); err != nil {
					return nil, err
				}
			}
		}
		if i%2 == 1 {
			b.shift = steppeWindow / 2
		}
		if every > 0 && i%every == every-1 {
			b.nsub = 4
			q := p + "spatiotemporal."
			b.st = &steppeAttn{qkv: l.linear(q + "qkv"), out: l.linear(q + "output"), qn: l.param(q + "query_norm.weight"), kn: l.param(q + "key_norm.weight")}
		}
		tw := l.host(p + "temporal.weight")
		if l.err == nil {
			if len(tw) != 3*cfg.Width {
				return nil, fmt.Errorf("steppe: %stemporal.weight has %d values", p, len(tw))
			}
			for k := range 3 {
				if b.tW[k], err = tensor.New(append([]float32(nil), tw[k*cfg.Width:(k+1)*cfg.Width]...), []int{cfg.Width}, dev); err != nil {
					return nil, err
				}
			}
		}
		m.blocks = append(m.blocks, b)
	}
	m.outMod = l.linear("output_modulation.1")
	m.out = l.linear("output")
	m.resMean, m.resStd = l.host("residual_mean"), l.host("residual_std")
	if l.err != nil {
		return nil, fmt.Errorf("steppe: %w", l.err)
	}
	if len(m.resMean) != 3*steppeChannels || len(m.resStd) != 3*steppeChannels || len(m.modeEmb) != 3*cfg.ConditionDim || len(m.phase) != steppePerChunk*cfg.Width {
		return nil, fmt.Errorf("steppe: unexpected residual statistics or embedding sizes")
	}
	if m.onesD, err = tensor.Ones(dtype.F32, []int{cfg.Width}, dev); err != nil {
		return nil, err
	}
	if m.zerosD, err = tensor.Zeros(dtype.F32, []int{cfg.Width}, dev); err != nil {
		return nil, err
	}
	if m.onesC, err = tensor.Ones(dtype.F32, []int{cfg.ConditionDim}, dev); err != nil {
		return nil, err
	}
	grid := steppeWindowGrid()
	if m.ropeS, err = steppeRope(grid, cfg.HeadDim, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// Use16 runs the network's linear layers as BF16 GEMMs with F32
// accumulation (their F32 activations rounded to BF16 on the way in) and
// its window attention in BF16 on CUDA, as Steppe's own code runs by
// default; the residual stream, norms and convolutions stay F32. Half the
// weight memory, and on CUDA the tensor cores.
func (m *SteppeH3) Use16() error {
	ls := []*nn.Linear{m.outMod, m.out}
	for _, b := range m.blocks {
		ls = append(ls, b.mod, b.attn.qkv, b.attn.out, b.tIn, b.tOut, b.ffIn, b.ffOut)
		if b.st != nil {
			ls = append(ls, b.st.qkv, b.st.out)
		}
	}
	for _, l := range ls {
		if l.W.DType() == dtype.BF16 {
			continue
		}
		w, err := ops.Cast(l.W, dtype.BF16)
		if err != nil {
			return err
		}
		l.W, l.Mixed16 = w, true
	}
	m.bf16 = true
	return nil
}

// SteppeH3Options are the sampling settings; zero values pick the model's
// recommended ones (multistep: 4 steps, shift 1; flow: 30 steps, shift 2).
type SteppeH3Options struct {
	Spatial, Temporal bool
	Steps             int
	Shift             float64
	// HFF is the target high-frequency feature in [0, 1]; negative selects
	// the learned null embedding (the default the models were tuned for).
	HFF float64
	// NegativeHFF is the negative branch of flow models' guidance;
	// negative = null.
	NegativeHFF float64
	// Guidance: distilled guidance input of multistep models, or the
	// classifier-free scale of flow models (1 = off).
	Guidance float64
	// NoiseScale defaults to 1 with spatial upscaling, else 0.8.
	NoiseScale float64
	Seed       int64
	// Noise, when set, is the unit noise (1, 24, T, H, W) at the padded
	// target size, before NoiseScale.
	Noise *tensor.Tensor
}

// SteppeH3Target is the target (frames, height, width) for a source size.
func SteppeH3Target(frames, height, width int, spatial, temporal bool) (int, int, int, error) {
	if !spatial && !temporal {
		return 0, 0, 0, fmt.Errorf("steppe: enable spatial and/or temporal upscaling")
	}
	if frames != 1 && (frames-2)%steppePerChunk != 0 {
		return 0, 0, 0, fmt.Errorf("steppe: H3 video expects 2 + 5n source latent frames, got %d", frames)
	}
	if temporal && frames < 7 {
		return 0, 0, 0, fmt.Errorf("steppe: frame-rate upscaling needs at least 7 source latents (22 frames), got %d", frames)
	}
	s := 1
	if spatial {
		s = 2
	}
	if temporal {
		frames = 2*frames - 2
	}
	return frames, height * s, width * s, nil
}

// Upscale upscales normalised H3 video latents (1, 24, T, h, w).
func (m *SteppeH3) Upscale(source *tensor.Tensor, opt SteppeH3Options) (*tensor.Tensor, error) {
	if source.Rank() != 5 || source.Dim(0) != 1 || source.Dim(1) != steppeChannels {
		return nil, fmt.Errorf("steppe: want latents (1, 24, T, H, W), got %v", source.Shape())
	}
	Ts, h, w := source.Dim(2), source.Dim(3), source.Dim(4)
	Tt, Ht, Wt, err := SteppeH3Target(Ts, h, w, opt.Spatial, opt.Temporal)
	if err != nil {
		return nil, err
	}
	if opt.Steps <= 0 {
		opt.Steps = 30
		if m.Guided {
			opt.Steps = 4
		}
	}
	if opt.Shift == 0 {
		opt.Shift = 2
		if m.Guided {
			opt.Shift = 1
		}
	}
	if opt.Guidance == 0 {
		opt.Guidance = 1
	}
	if opt.NoiseScale == 0 {
		opt.NoiseScale = 0.8
		if opt.Spatial {
			opt.NoiseScale = 1
		}
	}
	o := &iop{}
	src := o.do(func() (*tensor.Tensor, error) { return source.To(m.dev) })
	if o.err == nil && src.DType() != dtype.F32 {
		src = o.do(func() (*tensor.Tensor, error) { return ops.Cast(src, dtype.F32) })
	}
	// Frames first: (T, 24, h, w), replicate-padded (bottom, right) so the
	// target grid is a multiple of the window.
	src = o.reshape(o.perm(src, 0, 2, 1, 3, 4), Ts, steppeChannels, h, w)
	mult := steppeWindow
	if opt.Spatial {
		mult = steppeWindow / 2
	}
	ph, pw := (mult-h%mult)%mult, (mult-w%mult)%mult
	if ph > 0 || pw > 0 {
		src = o.do(func() (*tensor.Tensor, error) { return ops.ReplicationPad2d(src, 0, pw, 0, ph) })
	}
	if o.err != nil {
		return nil, o.err
	}
	PT, PH, PW, _ := SteppeH3Target(Ts, h+ph, w+pw, opt.Spatial, opt.Temporal)
	noise := opt.Noise
	if noise == nil {
		v := make([]float32, steppeChannels*PT*PH*PW)
		rng := rand.New(rand.NewSource(opt.Seed))
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		if noise, err = tensor.New(v, []int{1, steppeChannels, PT, PH, PW}, device.CPU()); err != nil {
			return nil, err
		}
	}
	if noise.Rank() != 5 || noise.Dim(1) != steppeChannels || noise.Dim(2) != PT || noise.Dim(3) != PH || noise.Dim(4) != PW {
		return nil, fmt.Errorf("steppe: noise %v, want (1, 24, %d, %d, %d)", noise.Shape(), PT, PH, PW)
	}
	x := o.do(func() (*tensor.Tensor, error) { return noise.To(m.dev) })
	if o.err == nil && x.DType() != dtype.F32 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Cast(x, dtype.F32) })
	}
	x = o.affine(o.reshape(o.perm(x, 0, 2, 1, 3, 4), PT, steppeChannels, PH, PW), float64(float32(opt.NoiseScale)), 0)
	if o.err != nil {
		return nil, o.err
	}
	mode := steppeMode(opt.Spatial, opt.Temporal)
	pos, err := m.condition(o, opt.HFF, opt.Guidance, mode)
	if err != nil {
		return nil, err
	}
	var neg *steppeCond
	cfg := !m.Guided && opt.Guidance != 1
	if cfg {
		if neg, err = m.condition(o, opt.NegativeHFF, 1, mode); err != nil {
			return nil, err
		}
	}
	sig := make([]float32, opt.Steps+1)
	for i := range sig {
		s := float32(1 - float64(i)/float64(opt.Steps))
		if i == opt.Steps {
			s = 0
		}
		sig[i] = float32(opt.Shift) * s / (1 + (float32(opt.Shift)-1)*s)
	}
	for i := 0; i < opt.Steps; i++ {
		done := sdStepTrace(i, 0, m.dev) // LIGHT_PROFILE_GPU: the second step's kernels
		v := m.velocity(o, x, src, pos, sig[i], mode)
		if o.err == nil {
			done()
		}
		if cfg {
			nv := m.velocity(o, x, src, neg, sig[i], mode)
			v = o.add(nv, o.affine(o.sub(v, nv), float64(float32(opt.Guidance)), 0))
		}
		x = o.add(x, o.affine(v, float64(sig[i+1]-sig[i]), 0))
		if o.err != nil {
			return nil, o.err
		}
	}
	// from_residual: aligned source + mean + std · residual.
	al := m.alignSource(o, src, PT, PH, PW)
	mean, err := tensor.New(append([]float32(nil), m.resMean[mode*steppeChannels:(mode+1)*steppeChannels]...), []int{1, steppeChannels, 1, 1}, m.dev)
	if err != nil {
		return nil, err
	}
	std, err := tensor.New(append([]float32(nil), m.resStd[mode*steppeChannels:(mode+1)*steppeChannels]...), []int{1, steppeChannels, 1, 1}, m.dev)
	if err != nil {
		return nil, err
	}
	y := o.add(o.add(al, mean), o.mul(std, x))
	y = o.narrow(o.narrow(o.narrow(y, 0, 0, Tt), 2, 0, Ht), 3, 0, Wt)
	y = o.reshape(o.perm(y, 1, 0, 2, 3), 1, steppeChannels, Tt, Ht, Wt)
	return y, o.err
}

// Velocity is one network pass on (1, 24, T, H, W) noisy residuals at
// sigma, for testing.
func (m *SteppeH3) Velocity(noisy, source *tensor.Tensor, sigma, hff, guidance float64) (*tensor.Tensor, error) {
	o := &iop{}
	T, H, W := noisy.Dim(2), noisy.Dim(3), noisy.Dim(4)
	Ts, h, w := source.Dim(2), source.Dim(3), source.Dim(4)
	mode := steppeMode(H != h, T != Ts)
	c, err := m.condition(o, hff, guidance, mode)
	if err != nil {
		return nil, err
	}
	x := o.reshape(o.perm(noisy, 0, 2, 1, 3, 4), T, steppeChannels, H, W)
	s := o.reshape(o.perm(source, 0, 2, 1, 3, 4), Ts, steppeChannels, h, w)
	v := m.velocity(o, x, s, c, float32(sigma), mode)
	return o.reshape(o.perm(v, 1, 0, 2, 3), 1, steppeChannels, T, H, W), o.err
}

func steppeMode(spatial, temporal bool) int {
	switch {
	case spatial && temporal:
		return 0
	case spatial:
		return 1
	}
	return 2
}

// steppeCond is the conditioning without the sigma term, which changes
// every step.
type steppeCond struct{ rest *tensor.Tensor }

func steppeSinus(v float32, scale float64) []float32 {
	half := steppeFreqDim / 2
	out := make([]float32, steppeFreqDim)
	for i := range half {
		f := float32(math.Exp(-math.Log(10000) * float64(float32(i)/float32(half))))
		a := v * float32(scale) * f
		out[i], out[half+i] = float32(math.Sin(float64(a))), float32(math.Cos(float64(a)))
	}
	return out
}

func (m *SteppeH3) mlp(o *iop, p [2]*nn.Linear, e []float32) *tensor.Tensor {
	x := o.do(func() (*tensor.Tensor, error) { return tensor.New(e, []int{1, steppeFreqDim}, m.dev) })
	return o.lin(p[1], o.un(ops.SiLU, o.lin(p[0], x)))
}

func (m *SteppeH3) condition(o *iop, hff, guidance float64, mode int) (*steppeCond, error) {
	Cd := m.Cfg.ConditionDim
	var h *tensor.Tensor
	if hff >= 0 {
		h = m.mlp(o, m.hffProj, steppeSinus(float32(hff), 1000))
	} else {
		h = o.reshape(m.nullHFF, 1, Cd)
	}
	me := o.do(func() (*tensor.Tensor, error) {
		return tensor.New(append([]float32(nil), m.modeEmb[mode*Cd:(mode+1)*Cd]...), []int{1, Cd}, m.dev)
	})
	r := o.add(h, me)
	if m.Guided {
		r = o.add(r, m.mlp(o, m.guidProj, steppeSinus(float32(guidance)-1, 500)))
	}
	return &steppeCond{rest: r}, o.err
}

func (m *SteppeH3) condAt(o *iop, c *steppeCond, sigma float32) *tensor.Tensor {
	x := o.add(m.mlp(o, m.sigProj, steppeSinus(sigma, 1000)), c.rest)
	return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, m.onesC, m.condEps) })
}

// steppeTimeCenters is latent_time_centers.
func steppeTimeCenters(pixelFrames int, step float64) []float64 {
	chunks := (pixelFrames + steppeChunk - 1) / steppeChunk
	var c []float64
	for ch := range chunks {
		start := ch * steppeChunk
		groups := [][]int{{start}}
		for g := range 4 {
			var fr []int
			for f := start + 1 + 4*g; f < start+5+4*g; f++ {
				fr = append(fr, f)
			}
			groups = append(groups, fr)
		}
		for _, fr := range groups {
			s := 0
			for _, f := range fr {
				s += min(f, pixelFrames-1)
			}
			c = append(c, float64(s)/float64(len(fr))*step)
		}
	}
	return c[:len(c)-steppeTokenDrop]
}

func steppePixelFrames(latents int) int { return 5 + steppeChunk*((latents-2)/steppePerChunk) }

// steppeTimeInterp is temporal_interpolation.
func steppeTimeInterp(src, dst int) (first, second []int, weights []float32) {
	st := steppeTimeCenters(steppePixelFrames(src), 2)
	dt := steppeTimeCenters(steppePixelFrames(dst), 1)
	for _, t := range dt {
		sec := len(st) - 1
		for i, s := range st {
			if s >= t {
				sec = i
				break
			}
		}
		fst := sec
		if st[sec] > t {
			fst = max(0, sec-1)
		}
		span := st[sec] - st[fst]
		wgt := 0.0
		if span != 0 {
			wgt = (t - st[fst]) / span
		}
		first, second = append(first, fst), append(second, sec)
		weights = append(weights, float32(min(max(wgt, 0), 1)))
	}
	return
}

func (m *SteppeH3) idx(o *iop, v []int) *tensor.Tensor {
	iv := make([]int64, len(v))
	for i, x := range v {
		iv[i] = int64(x)
	}
	return o.do(func() (*tensor.Tensor, error) { return tensor.New(iv, []int{len(iv)}, m.dev) })
}

// pairs selects frames first and second of x (T, ...) along dim 0.
func (m *SteppeH3) pairs(o *iop, x *tensor.Tensor, first, second []int) (a, b *tensor.Tensor) {
	a = o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(x, m.idx(o, first)) })
	b = o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(x, m.idx(o, second)) })
	return
}

func (m *SteppeH3) lerp(o *iop, a, b *tensor.Tensor, w []float32) *tensor.Tensor {
	inv := make([]float32, len(w))
	for i := range w {
		inv[i] = 1 - w[i]
	}
	wt := o.do(func() (*tensor.Tensor, error) {
		return tensor.New(append([]float32(nil), w...), []int{len(w), 1, 1, 1}, m.dev)
	})
	it := o.do(func() (*tensor.Tensor, error) { return tensor.New(inv, []int{len(w), 1, 1, 1}, m.dev) })
	return o.add(o.mul(a, it), o.mul(b, wt))
}

// alignSource is align_source on frames-first latents (Ts, 24, h, w).
func (m *SteppeH3) alignSource(o *iop, src *tensor.Tensor, T, H, W int) *tensor.Tensor {
	x := src
	if T != src.Dim(0) {
		f, s, w := steppeTimeInterp(src.Dim(0), T)
		a, b := m.pairs(o, src, f, s)
		x = m.lerp(o, a, b, w)
	}
	if o.err != nil || (x.Dim(2) == H && x.Dim(3) == W) {
		return x
	}
	return o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(x, H, W, false) })
}

func (m *SteppeH3) gn(o *iop, x, w, b *tensor.Tensor) *tensor.Tensor {
	g := min(32, x.Dim(1))
	for x.Dim(1)%g != 0 {
		g--
	}
	return o.do(func() (*tensor.Tensor, error) { return ops.GroupNorm(x, w, b, g, steppeLNEps) })
}

// sourceFeatures is SourceEncoder.forward on (Ts, 24, h, w), giving
// (T, D, H, W).
func (m *SteppeH3) sourceFeatures(o *iop, src *tensor.Tensor, T, H, W int) *tensor.Tensor {
	f := m.src.in.forward(o, src)
	for _, b := range m.src.blocks {
		h := b.c1.forward(o, o.un(ops.SiLU, m.gn(o, f, b.n1w, b.n1b)))
		f = o.add(f, b.c2.forward(o, o.un(ops.SiLU, m.gn(o, h, b.n2w, b.n2b))))
	}
	if o.err != nil {
		return nil
	}
	if H != src.Dim(2) || W != src.Dim(3) {
		u := m.src.up.forward(o, o.un(ops.SiLU, m.gn(o, f, m.src.upNW, m.src.upNB)))
		f = o.do(func() (*tensor.Tensor, error) { return ops.PixelShuffle(u, 2) })
	}
	if T == src.Dim(0) {
		return m.src.out.forward(o, f)
	}
	fi, se, w := steppeTimeInterp(src.Dim(0), T)
	a, b := m.pairs(o, f, fi, se)
	in := m.lerp(o, a, b, w)
	corr := m.src.tcorr.forward(o, o.cat(1, a, b))
	return m.src.out.forward(o, o.add(in, corr))
}

func (m *SteppeH3) velocity(o *iop, x, src *tensor.Tensor, c *steppeCond, sigma float32, mode int) *tensor.Tensor {
	T, H, W := x.Dim(0), x.Dim(2), x.Dim(3)
	D := m.Cfg.Width
	if H%steppeWindow != 0 || W%steppeWindow != 0 {
		o.err = fmt.Errorf("steppe: target grid %dx%d is not a multiple of %d", H, W, steppeWindow)
		return nil
	}
	cond := m.condAt(o, c, sigma)
	feat := m.inConv.forward(o, o.cat(1, x, m.alignSource(o, src, T, H, W)))
	feat = o.add(feat, m.sourceFeatures(o, src, T, H, W))
	t := o.reshape(o.perm(feat, 0, 2, 3, 1), T, H, W, D)
	ph := make([]float32, T*D)
	for f := range T {
		copy(ph[f*D:], m.phase[(f%steppePerChunk)*D:(f%steppePerChunk+1)*D])
	}
	pt := o.do(func() (*tensor.Tensor, error) { return tensor.New(ph, []int{T, 1, 1, D}, m.dev) })
	t = o.add(t, pt)
	var rst [2]*tensor.Tensor
	for _, b := range m.blocks {
		if b.st != nil && rst[0] == nil {
			if rst, o.err = m.ropeFrames(T); o.err != nil {
				return nil
			}
		}
		t = m.block(o, b, t, cond, rst)
	}
	om := o.lin(m.outMod, o.un(ops.SiLU, cond))
	sh := o.reshape(o.narrow(om, 1, 0, D), 1, 1, 1, D)
	sc := o.affine(o.reshape(o.narrow(om, 1, D, D), 1, 1, 1, D), 1, 1)
	v := o.lin(m.out, o.add(o.mul(o.ln(t, m.onesD, m.zerosD, steppeLNEps), sc), sh))
	return o.reshape(o.perm(v, 0, 3, 1, 2), T, steppeChannels, H, W)
}

func (m *SteppeH3) block(o *iop, b *steppeBlock, x, cond *tensor.Tensor, rst [2]*tensor.Tensor) *tensor.Tensor {
	D := m.Cfg.Width
	mv := o.lin(b.mod, o.un(ops.SiLU, cond))
	mods := make([]*tensor.Tensor, 3*b.nsub)
	for i := range mods {
		mods[i] = o.reshape(o.narrow(mv, 1, i*D, D), 1, 1, 1, D)
		if i%3 == 1 {
			mods[i] = o.affine(mods[i], 1, 1)
		}
	}
	if o.err != nil {
		return nil
	}
	t := x
	if b.shift > 0 {
		t = o.do(func() (*tensor.Tensor, error) { return ops.Roll(t, -b.shift, 1) })
		t = o.do(func() (*tensor.Tensor, error) { return ops.Roll(t, -b.shift, 2) })
	}
	modn := func(t, sh, sc *tensor.Tensor) *tensor.Tensor {
		return o.add(o.mul(o.ln(t, m.onesD, m.zerosD, steppeLNEps), sc), sh)
	}
	T, H, W := t.Dim(0), t.Dim(1), t.Dim(2)
	R, C := H/steppeWindow, W/steppeWindow
	// Spatial 8x8 window attention.
	n := modn(t, mods[0], mods[1])
	win := o.reshape(o.perm(o.reshape(n, T, R, steppeWindow, C, steppeWindow, D), 0, 1, 3, 2, 4, 5), T*R*C, steppeWindow*steppeWindow, D)
	a := m.attend(o, &b.attn, win, m.ropeS)
	a = o.reshape(o.perm(o.reshape(a, T, R, C, steppeWindow, steppeWindow, D), 0, 1, 3, 2, 4, 5), T, H, W, D)
	t = o.add(t, o.mul(mods[2], a))
	// Gated temporal convolution over (-1, 0, 1) frames.
	p := o.lin(b.tIn, modn(t, mods[3], mods[4]))
	g, v := o.narrow(p, 3, 0, D), o.reshape(o.narrow(p, 3, D, D), T, H, W, D)
	mix := o.mul(v, b.tW[1])
	if T > 1 && o.err == nil {
		z, err := tensor.Zeros(dtype.F32, []int{1, H, W, D}, m.dev)
		if err != nil {
			o.err = err
			return nil
		}
		prev := o.cat(0, z, o.narrow(v, 0, 0, T-1))
		next := o.cat(0, o.narrow(v, 0, 1, T-1), z)
		mix = o.add(o.add(mix, o.mul(prev, b.tW[0])), o.mul(next, b.tW[2]))
	}
	mix = o.mul(mix, o.un(ops.SiLU, o.reshape(g, T, H, W, D)))
	t = o.add(t, o.mul(mods[5], o.lin(b.tOut, mix)))
	// Full window attention over all frames.
	if b.st != nil {
		n := modn(t, mods[9], mods[10])
		L := T * steppeWindow * steppeWindow
		win := o.reshape(o.perm(o.reshape(n, T, R, steppeWindow, C, steppeWindow, D), 1, 3, 0, 2, 4, 5), R*C, L, D)
		a := m.attend(o, b.st, win, rst)
		a = o.reshape(o.perm(o.reshape(a, R, C, T, steppeWindow, steppeWindow, D), 2, 0, 3, 1, 4, 5), T, H, W, D)
		t = o.add(t, o.mul(mods[11], a))
	}
	if b.shift > 0 {
		t = o.do(func() (*tensor.Tensor, error) { return ops.Roll(t, b.shift, 1) })
		t = o.do(func() (*tensor.Tensor, error) { return ops.Roll(t, b.shift, 2) })
	}
	// Feed-forward with a depthwise 3x3 convolution.
	hid := m.Cfg.MLPRatio * D
	h := o.reshape(o.lin(b.ffIn, modn(t, mods[6], mods[7])), T, H, W, hid)
	// The depthwise 3x3 convolution (zero padding) as nine shifted
	// multiply-adds in this channels-last layout.
	hp := o.do(func() (*tensor.Tensor, error) { return ops.Pad(h, 1, 1, 1) })
	hp = o.do(func() (*tensor.Tensor, error) { return ops.Pad(hp, 2, 1, 1) })
	var acc *tensor.Tensor
	for k := range 9 {
		tap := o.mul(o.narrow(o.narrow(hp, 1, k/3, H), 2, k%3, W), b.ffK[k])
		if acc == nil {
			acc = tap
		} else {
			acc = o.add(acc, tap)
		}
	}
	h = o.un(ops.Gelu, o.add(acc, b.ffB))
	return o.add(t, o.mul(mods[8], o.lin(b.ffOut, h)))
}

// attend is window attention on (N, L, D) with QK RMS norm and axial RoPE.
func (m *SteppeH3) attend(o *iop, a *steppeAttn, x *tensor.Tensor, rope [2]*tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	N, L, D := x.Dim(0), x.Dim(1), x.Dim(2)
	hd := m.Cfg.HeadDim
	nh := D / hd
	qkv := o.reshape(o.lin(a.qkv, x), N, L, 3, nh, hd)
	part := func(i int, w *tensor.Tensor) *tensor.Tensor {
		y := o.reshape(o.narrow(qkv, 2, i, 1), N, L, nh, hd)
		if w != nil {
			y = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(y, w, 1e-6) })
			sw := o.do(func() (*tensor.Tensor, error) { return ops.Flip(o.reshape(y, N, L, nh, hd/2, 2), -1) })
			y = o.add(o.mul(y, rope[0]), o.mul(o.reshape(sw, N, L, nh, hd), rope[1]))
		}
		return o.reshape(o.perm(y, 0, 2, 1, 3), N, nh, L, hd)
	}
	q, k, v := part(0, a.qn), part(1, a.kn), part(2, nil)
	var y *tensor.Tensor
	if m.bf16 && o.err == nil && device.IsCUDA(q.Device()) {
		c := func(t *tensor.Tensor) *tensor.Tensor {
			return o.do(func() (*tensor.Tensor, error) { return ops.Cast(t, dtype.BF16) })
		}
		qb, kb, vb := c(q), c(k), c(v)
		if o.err == nil && ops.FlashAttentionBF16OK(qb, kb, vb) {
			y = o.do(func() (*tensor.Tensor, error) { return ops.FlashAttentionBF16(qb, kb, vb, false) })
			y = o.do(func() (*tensor.Tensor, error) { return ops.Cast(y, dtype.F32) })
		}
	}
	if y == nil {
		y = o.do(func() (*tensor.Tensor, error) { return ops.FlashAttention(q, k, v, false) })
	}
	y = o.reshape(o.perm(y, 0, 2, 1, 3), N, L, D)
	return o.lin(a.out, y)
}

func steppeWindowGrid() [][]float64 {
	var g [][]float64
	for y := range steppeWindow {
		for x := range steppeWindow {
			g = append(g, []float64{float64(y), float64(x)})
		}
	}
	return g
}

func (m *SteppeH3) ropeFrames(T int) ([2]*tensor.Tensor, error) {
	if r, ok := m.ropeST[T]; ok {
		return r, nil
	}
	grid := steppeWindowGrid()
	var c [][]float64
	for t := range T {
		for _, g := range grid {
			c = append(c, []float64{float64(t), g[0], g[1]})
		}
	}
	r, err := steppeRope(c, m.Cfg.HeadDim, m.dev)
	if err == nil {
		m.ropeST[T] = r
	}
	return r, err
}

// steppeRope is axial_rope_tables as interleaved cos and signed sin
// tables (L, 1, head_dim): pair j rotates by coords[axis]·base^(−i/n).
func steppeRope(coords [][]float64, hd int, dev device.Device) ([2]*tensor.Tensor, error) {
	pairs := hd / 2
	axes := len(coords[0])
	per := pairs / axes
	freq := make([]float32, per)
	for i := range per {
		freq[i] = float32(math.Pow(steppeRopeBase, float64(-float32(i)/float32(per))))
	}
	L := len(coords)
	cs, sn := make([]float32, L*hd), make([]float32, L*hd)
	for l, co := range coords {
		for j := range pairs {
			var a float32
			if j < axes*per {
				a = float32(co[j/per]) * freq[j%per]
			}
			c, s := float32(math.Cos(float64(a))), float32(math.Sin(float64(a)))
			cs[l*hd+2*j], cs[l*hd+2*j+1] = c, c
			sn[l*hd+2*j], sn[l*hd+2*j+1] = -s, s
		}
	}
	var out [2]*tensor.Tensor
	var err error
	if out[0], err = tensor.New(cs, []int{L, 1, hd}, dev); err != nil {
		return out, err
	}
	out[1], err = tensor.New(sn, []int{L, 1, hd}, dev)
	return out, err
}

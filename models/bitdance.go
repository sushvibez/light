package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// BitDance (shallowdream204/BitDance-14B-64x, -16x): a Qwen3-14B decoder
// over binary image tokens. Each image token is 32 bits (±1) of a binary
// autoencoder's latent (16x downsampling); the decoder predicts a ps x ps
// patch of tokens per step (64 or 16 "parallel" tokens), each of which a
// diffusion head (a 6-block transformer over the step's tokens, AdaLN on
// the decoder's state) samples by Euler-Maruyama in the continuous space,
// and the sign of its output is the token. The tokens go back into the
// decoder through a two-layer projector plus a 2-D sine position.

// BitDanceAEConfig is ae_config.json.
type BitDanceAEConfig struct {
	GANDecoder bool `json:"gan_decoder"`
	DD         struct {
		ZChannels    int   `json:"z_channels"`
		InChannels   int   `json:"in_channels"`
		OutCh        int   `json:"out_ch"`
		Ch           int   `json:"ch"`
		ChMult       []int `json:"ch_mult"`
		NumResBlocks int   `json:"num_res_blocks"`
	} `json:"ddconfig"`
}

// Patch is the autoencoder's downsampling factor.
func (c BitDanceAEConfig) Patch() int { return 1 << (len(c.DD.ChMult) - 1) }

// BitDanceHeadConfig is vision_head_config.json.
type BitDanceHeadConfig struct {
	ChTarget    int  `json:"ch_target"`
	ChCond      int  `json:"ch_cond"`
	ChLatent    int  `json:"ch_latent"`
	DepthLatent int  `json:"depth_latent"`
	DepthAdaLN  int  `json:"depth_adanln"`
	ParallelNum int  `json:"parallel_num"`
	UseSwiGLU   bool `json:"use_swiglu"`
}

// bitdanceJSON reads a JSON file of repo (a Hub repo or a folder).
func bitdanceJSON(repo, name string, v any) error {
	p, err := hub.Download(repo, "main", name)
	if err != nil {
		return err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, v); err != nil {
		return fmt.Errorf("bitdance %s: %w", name, err)
	}
	return nil
}

// bdWeights is a checkpoint file's tensors (host memory, mapped) and the
// storage types on the target device: matrices at wdt, vectors at F32.
type bdWeights struct {
	hf   map[string]*tensor.Tensor
	file string
	tag  string // the model named in errors ("" is bitdance)
	dev  device.Device
	wdt  dtype.DType
}

func loadBDWeights(repo, file string, dev device.Device, wdt dtype.DType) (*bdWeights, error) {
	p, err := hub.Download(repo, "main", file)
	if err != nil {
		return nil, err
	}
	hf, _, err := safetensors.LoadFiles([]string{p}, device.CPU())
	if err != nil {
		return nil, err
	}
	return &bdWeights{hf: hf, file: file, dev: dev, wdt: wdt}, nil
}

func (w *bdWeights) get(name string) (*tensor.Tensor, error) {
	t, ok := w.hf[name]
	if !ok {
		tag := w.tag
		if tag == "" {
			tag = "bitdance"
		}
		return nil, fmt.Errorf("%s %s: no tensor %q", tag, w.file, name)
	}
	return t, nil
}

// up casts t to dt and moves it to the device.
func (w *bdWeights) up(t *tensor.Tensor, dt dtype.DType) (*tensor.Tensor, error) {
	var err error
	if t.DType() != dt {
		if t, err = ops.Cast(t, dt); err != nil {
			return nil, err
		}
	}
	if t, err = t.Contiguous(); err != nil {
		return nil, err
	}
	return t.To(w.dev)
}

func (w *bdWeights) vec(name string) (*tensor.Tensor, error) {
	t, err := w.get(name)
	if err != nil {
		return nil, err
	}
	return w.up(t, dtype.F32)
}

// rows narrows the first axis of t (host).
func bdRows(t *tensor.Tensor, start, n int) (*tensor.Tensor, error) {
	r, err := t.Narrow(0, start, n)
	if err != nil {
		return nil, err
	}
	return r.Contiguous()
}

// linear builds name.weight / name.bias, rows [start, start+n) of them
// when n > 0.
func (w *bdWeights) linear(name string, start, n int) (*nn.Linear, error) {
	wt, err := w.get(name + ".weight")
	if err != nil {
		return nil, err
	}
	if n > 0 {
		if wt, err = bdRows(wt, start, n); err != nil {
			return nil, err
		}
	}
	l, err := nn.NewLinearPlaceholder(wt.Dim(1), wt.Dim(0), false, w.dev)
	if err != nil {
		return nil, err
	}
	if wt, err = w.up(wt, w.wdt); err != nil {
		return nil, err
	}
	if err := l.SetWeight(wt); err != nil {
		return nil, fmt.Errorf("bitdance %s: %w", name, err)
	}
	if b, ok := w.hf[name+".bias"]; ok {
		if n > 0 {
			if b, err = bdRows(b, start, n); err != nil {
				return nil, err
			}
		}
		if l.B, err = w.up(b, w.biasDT()); err != nil {
			return nil, err
		}
	}
	return l, nil
}

// biasDT: the head and the projector run F32 activations (16-bit weights
// are widened inside the matmul, whose output is F32), so their biases are
// F32 at any weight type.
func (w *bdWeights) biasDT() dtype.DType { return dtype.F32 }

// conv builds a convolution (stride, padding) from name.weight / .bias.
func (w *bdWeights) conv(name string, stride, pad int) (*nn.Conv2d, error) {
	wt, err := w.get(name + ".weight")
	if err != nil {
		return nil, err
	}
	return w.convFrom(wt, w.hf[name+".bias"], stride, pad)
}

func (w *bdWeights) convFrom(wt, b *tensor.Tensor, stride, pad int) (*nn.Conv2d, error) {
	c, err := nn.NewConv2dUninit(wt.Dim(1), wt.Dim(0), wt.Dim(2), wt.Dim(3), [2]int{stride, stride}, [2]int{pad, pad}, false, w.wdt, device.CPU())
	if err != nil {
		return nil, err
	}
	if c.Weight, err = w.up(wt, w.wdt); err != nil {
		return nil, err
	}
	if b != nil {
		if c.Bias, err = w.up(b, dtype.F32); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// --- binary autoencoder decoder ---------------------------------------------

// bdResBlock is the autoencoder's ResBlock: GroupNorm(32), swish, 3x3 conv
// (no bias), twice, plus the input (a 1x1 conv when the width changes).
type bdResBlock struct {
	n1g, n1b, n2g, n2b *tensor.Tensor
	c1, c2, short      *nn.Conv2d
}

func (w *bdWeights) resBlock(p string) (*bdResBlock, error) {
	r := &bdResBlock{}
	var err error
	for _, x := range []struct {
		dst  **tensor.Tensor
		name string
	}{{&r.n1g, "norm1.weight"}, {&r.n1b, "norm1.bias"}, {&r.n2g, "norm2.weight"}, {&r.n2b, "norm2.bias"}} {
		if *x.dst, err = w.vec(p + x.name); err != nil {
			return nil, err
		}
	}
	if r.c1, err = w.conv(p+"conv1", 1, 1); err != nil {
		return nil, err
	}
	if r.c2, err = w.conv(p+"conv2", 1, 1); err != nil {
		return nil, err
	}
	if _, ok := w.hf[p+"nin_shortcut.weight"]; ok {
		if r.short, err = w.conv(p+"nin_shortcut", 1, 0); err != nil {
			return nil, err
		}
	} else if _, ok := w.hf[p+"conv_shortcut.weight"]; ok {
		if r.short, err = w.conv(p+"conv_shortcut", 1, 1); err != nil {
			return nil, err
		}
	}
	return r, nil
}

func bdGNSwish(x, g, b *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := ops.GroupNorm(x, g, b, 32, 1e-6)
	if err != nil {
		return nil, err
	}
	return ops.SiLU(h)
}

func (r *bdResBlock) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := bdGNSwish(x, r.n1g, r.n1b)
	if err != nil {
		return nil, err
	}
	if h, err = r.c1.Forward(h); err != nil {
		return nil, err
	}
	if h, err = bdGNSwish(h, r.n2g, r.n2b); err != nil {
		return nil, err
	}
	if h, err = r.c2.Forward(h); err != nil {
		return nil, err
	}
	res := x
	if r.short != nil {
		if res, err = r.short.Forward(x); err != nil {
			return nil, err
		}
	}
	return ops.Add(h, res)
}

// bdAdaGN is AdaptiveGroupNorm: GroupNorm(32) without affine, scaled by
// gamma(std of the latent per channel) and shifted by beta(its mean). The
// two small linears run on the host.
type bdAdaGN struct {
	gamma, beta [2][]float32 // weight (C, Z) and bias (C,)
	c, z        int
}

func (w *bdWeights) adaGN(p string) (*bdAdaGN, error) {
	a := &bdAdaGN{}
	for i, n := range []string{"gamma", "beta"} {
		for j, s := range []string{".weight", ".bias"} {
			t, err := w.get(p + n + s)
			if err != nil {
				return nil, err
			}
			if t, err = ops.Cast(t, dtype.F32); err != nil {
				return nil, err
			}
			if t, err = t.Contiguous(); err != nil {
				return nil, err
			}
			v := append([]float32(nil), tensor.MustSlice[float32](t)...)
			if i == 0 {
				a.gamma[j] = v
			} else {
				a.beta[j] = v
			}
			if j == 0 {
				a.c, a.z = t.Dim(0), t.Dim(1)
			}
		}
	}
	return a, nil
}

// affine returns the (C,) scale and shift for one latent's per-channel std
// and mean (Z each).
func (a *bdAdaGN) affine(std, mean []float32) (scale, shift []float32) {
	lin := func(p [2][]float32, x []float32) []float32 {
		out := make([]float32, a.c)
		for o := range a.c {
			s := float64(p[1][o])
			row := p[0][o*a.z : (o+1)*a.z]
			for i, v := range x {
				s += float64(row[i]) * float64(v)
			}
			out[o] = float32(s)
		}
		return out
	}
	return lin(a.gamma, std), lin(a.beta, mean)
}

type bdUpLevel struct {
	blocks []*bdResBlock
	up     *nn.Conv2d // 3x3 to 4C, then depth-to-space (rows reordered for PixelShuffle); nil at level 0
}

// BitDanceDecoder is the autoencoder's decoder: (1, Z, h, w) bits to a
// (1, 3, h·p, w·p) image in about [-1, 1].
type BitDanceDecoder struct {
	Cfg      BitDanceAEConfig
	convIn   *nn.Conv2d
	mid      []*bdResBlock
	levels   []bdUpLevel // by level, 0 the finest
	adaptive []*bdAdaGN  // by level
	normG    *tensor.Tensor
	normB    *tensor.Tensor
	convOut  *nn.Conv2d
	dev      device.Device
}

// LoadBitDanceDecoder reads ae_config.json and the decoder half of
// ae.safetensors from repo, with convolution weights at wdt.
func LoadBitDanceDecoder(repo string, dev device.Device, wdt dtype.DType) (*BitDanceDecoder, error) {
	d := &BitDanceDecoder{dev: dev}
	if err := bitdanceJSON(repo, "ae_config.json", &d.Cfg); err != nil {
		return nil, err
	}
	if d.Cfg.GANDecoder {
		return nil, fmt.Errorf("bitdance: the GAN decoder (gan_decoder true) is not supported")
	}
	w, err := loadBDWeights(repo, "ae.safetensors", dev, wdt)
	if err != nil {
		return nil, err
	}
	dd := d.Cfg.DD
	if d.convIn, err = w.conv("decoder.conv_in", 1, 1); err != nil {
		return nil, err
	}
	for i := range dd.NumResBlocks {
		r, err := w.resBlock(fmt.Sprintf("decoder.mid_block.%d.", i))
		if err != nil {
			return nil, err
		}
		d.mid = append(d.mid, r)
	}
	n := len(dd.ChMult)
	d.levels = make([]bdUpLevel, n)
	d.adaptive = make([]*bdAdaGN, n)
	for l := range n {
		p := fmt.Sprintf("decoder.up.%d.", l)
		for i := range dd.NumResBlocks {
			r, err := w.resBlock(fmt.Sprintf("%sblock.%d.", p, i))
			if err != nil {
				return nil, err
			}
			d.levels[l].blocks = append(d.levels[l].blocks, r)
		}
		if l > 0 {
			if d.levels[l].up, err = w.depthToSpaceConv(p + "upsample.conv1"); err != nil {
				return nil, err
			}
		}
		if d.adaptive[l], err = w.adaGN(fmt.Sprintf("decoder.adaptive.%d.", l)); err != nil {
			return nil, err
		}
	}
	if d.normG, err = w.vec("decoder.norm_out.weight"); err != nil {
		return nil, err
	}
	if d.normB, err = w.vec("decoder.norm_out.bias"); err != nil {
		return nil, err
	}
	if d.convOut, err = w.conv("decoder.conv_out", 1, 1); err != nil {
		return nil, err
	}
	return d, nil
}

// depthToSpaceConv loads the upsampler's convolution with its output
// channels reordered from depth_to_space's (i, j, c) to PixelShuffle's
// (c, i, j), so ops.PixelShuffle does the rest.
func (w *bdWeights) depthToSpaceConv(name string) (*nn.Conv2d, error) {
	wt, err := w.get(name + ".weight")
	if err != nil {
		return nil, err
	}
	b, err := w.get(name + ".bias")
	if err != nil {
		return nil, err
	}
	perm := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		dims := t.Shape().Dims()
		c := dims[0] / 4
		rest := 1
		for _, v := range dims[1:] {
			rest *= v
		}
		x, err := t.Reshape(4, c, rest)
		if err != nil {
			return nil, err
		}
		if x, err = x.Transpose(0, 1); err != nil {
			return nil, err
		}
		if x, err = x.Contiguous(); err != nil {
			return nil, err
		}
		return x.Reshape(dims...)
	}
	if wt, err = perm(wt); err != nil {
		return nil, err
	}
	if b, err = perm(b); err != nil {
		return nil, err
	}
	return w.convFrom(wt, b, 1, 1)
}

// Decode turns bits z (1, Z, h, w), F32 on any device, into the image (1,
// 3, h·p, w·p), F32 on the decoder's device.
func (d *BitDanceDecoder) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	if z.Rank() != 4 || z.Dim(0) != 1 || z.Dim(1) != d.Cfg.DD.ZChannels {
		return nil, fmt.Errorf("bitdance decoder: want (1, %d, h, w), got %v", d.Cfg.DD.ZChannels, z.Shape())
	}
	// The style statistics: per channel the std (torch's unbiased var, plus
	// eps, then the root) and mean over the positions.
	zc, err := z.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if zc, err = zc.Contiguous(); err != nil {
		return nil, err
	}
	zv := tensor.MustSlice[float32](zc)
	Z, hw := z.Dim(1), z.Dim(2)*z.Dim(3)
	std, mean := make([]float32, Z), make([]float32, Z)
	for c := range Z {
		row := zv[c*hw : (c+1)*hw]
		var s float64
		for _, v := range row {
			s += float64(v)
		}
		m := s / float64(hw)
		var ss float64
		for _, v := range row {
			ss += (float64(v) - m) * (float64(v) - m)
		}
		std[c] = float32(math.Sqrt(ss/float64(hw-1) + 1e-6))
		mean[c] = float32(m)
	}
	x, err := z.To(d.dev)
	if err != nil {
		return nil, err
	}
	if x, err = d.convIn.Forward(x); err != nil {
		return nil, err
	}
	for _, r := range d.mid {
		if x, err = r.forward(x); err != nil {
			return nil, err
		}
	}
	for l := len(d.levels) - 1; l >= 0; l-- {
		// One latent: GroupNorm's affine is the adaptive scale and shift.
		sc, sh := d.adaptive[l].affine(std, mean)
		g, err := tensor.New(sc, []int{len(sc)}, d.dev)
		if err != nil {
			return nil, err
		}
		b, err := tensor.New(sh, []int{len(sh)}, d.dev)
		if err != nil {
			return nil, err
		}
		if x, err = ops.GroupNorm(x, g, b, 32, 1e-6); err != nil {
			return nil, err
		}
		for _, r := range d.levels[l].blocks {
			if x, err = r.forward(x); err != nil {
				return nil, err
			}
		}
		if up := d.levels[l].up; up != nil {
			if x, err = up.Forward(x); err != nil {
				return nil, err
			}
			if x, err = ops.PixelShuffle(x, 2); err != nil {
				return nil, err
			}
		}
	}
	if x, err = bdGNSwish(x, d.normG, d.normB); err != nil {
		return nil, err
	}
	return d.convOut.Forward(x)
}

// --- diffusion head -----------------------------------------------------------

type bdHeadBlock struct {
	n1g, n1b, n2g, n2b *tensor.Tensor
	q, k, v, o         *nn.Linear
	w1a, w1b, w2       *nn.Linear // SwiGLU: w2(silu(w1a x) · w1b x)
	m1, m2             *nn.Linear // the plain MLP (use_swiglu false)
}

// BitDanceHead is the diffusion head (DiffHead's TransEncoder): it maps a
// noisy bit vector per parallel token, the time and the decoder's state to
// the predicted clean vector in (-1, 1).
type BitDanceHead struct {
	Cfg         BitDanceHeadConfig
	inProj      *nn.Linear
	t1, t2      *nn.Linear
	condEmbed   *nn.Linear
	blocks      []bdHeadBlock
	ada         [][6]*nn.Linear // per AdaLN block: scale1, shift1, gate1, scale2, shift2, gate2
	finalAda    [2]*nn.Linear   // scale, shift
	finalLinear *nn.Linear
	ones, zeros *tensor.Tensor // the final norm (no affine)
	heads       int
	dev         device.Device
}

// LoadBitDanceHead reads vision_head_config.json and vision_head.safetensors.
func LoadBitDanceHead(repo string, dev device.Device, wdt dtype.DType) (*BitDanceHead, error) {
	h := &BitDanceHead{dev: dev}
	if err := bitdanceJSON(repo, "vision_head_config.json", &h.Cfg); err != nil {
		return nil, err
	}
	c := h.Cfg
	if c.DepthAdaLN < 1 || c.DepthLatent%max(1, c.DepthLatent/c.DepthAdaLN) != 0 || c.ChLatent%128 != 0 {
		return nil, fmt.Errorf("bitdance head: unsupported config %+v", c)
	}
	h.heads = c.ChLatent / 128
	w, err := loadBDWeights(repo, "vision_head.safetensors", dev, wdt)
	if err != nil {
		return nil, err
	}
	p := "net."
	if h.inProj, err = w.linear(p+"input_proj", 0, 0); err != nil {
		return nil, err
	}
	if h.t1, err = w.linear(p+"time_embed.mlp.0", 0, 0); err != nil {
		return nil, err
	}
	if h.t2, err = w.linear(p+"time_embed.mlp.2", 0, 0); err != nil {
		return nil, err
	}
	if h.condEmbed, err = w.linear(p+"cond_embed", 0, 0); err != nil {
		return nil, err
	}
	C := c.ChLatent
	for i := range c.DepthLatent {
		bp := fmt.Sprintf("%sres_blocks.%d.", p, i)
		var b bdHeadBlock
		for _, x := range []struct {
			dst  **tensor.Tensor
			name string
		}{{&b.n1g, "norm1.weight"}, {&b.n1b, "norm1.bias"}, {&b.n2g, "norm2.weight"}, {&b.n2b, "norm2.bias"}} {
			if *x.dst, err = w.vec(bp + x.name); err != nil {
				return nil, err
			}
		}
		for j, dst := range []**nn.Linear{&b.q, &b.k, &b.v} {
			if *dst, err = w.linear(bp+"attn.wqkv", j*C, C); err != nil {
				return nil, err
			}
		}
		if b.o, err = w.linear(bp+"attn.wo", 0, 0); err != nil {
			return nil, err
		}
		if c.UseSwiGLU {
			hid := C * 3 / 2
			if b.w1a, err = w.linear(bp+"w1", 0, hid); err != nil {
				return nil, err
			}
			if b.w1b, err = w.linear(bp+"w1", hid, hid); err != nil {
				return nil, err
			}
			if b.w2, err = w.linear(bp+"w2", 0, 0); err != nil {
				return nil, err
			}
		} else {
			if b.m1, err = w.linear(bp+"mlp.0", 0, 0); err != nil {
				return nil, err
			}
			if b.m2, err = w.linear(bp+"mlp.2", 0, 0); err != nil {
				return nil, err
			}
		}
		h.blocks = append(h.blocks, b)
	}
	for i := range c.DepthAdaLN {
		var a [6]*nn.Linear
		for j := range a {
			if a[j], err = w.linear(fmt.Sprintf("%sada_ln_blocks.%d", p, i), j*C, C); err != nil {
				return nil, err
			}
		}
		h.ada = append(h.ada, a)
	}
	for j := range h.finalAda {
		if h.finalAda[j], err = w.linear(p+"final_layer.ada_ln_modulation", j*C, C); err != nil {
			return nil, err
		}
	}
	if h.finalLinear, err = w.linear(p+"final_layer.linear", 0, 0); err != nil {
		return nil, err
	}
	if h.ones, err = tensor.Ones(dtype.F32, []int{C}, dev); err != nil {
		return nil, err
	}
	if h.zeros, err = tensor.Zeros(dtype.F32, []int{C}, dev); err != nil {
		return nil, err
	}
	return h, nil
}

// bdTimestep is timestep_embedding(t, dim) in torch's float32 steps:
// [cos(1000 t f), sin(1000 t f)], f = exp(-ln(10⁴) i / (dim/2)).
func bdTimestep(ts []float32, dim int) []float32 {
	half := dim / 2
	out := make([]float32, len(ts)*dim)
	lnp := float32(-math.Log(10000))
	for b, t := range ts {
		tt := float32(1000) * t
		for i := range half {
			f := float32(math.Exp(float64(lnp * float32(i) / float32(half))))
			a := float64(tt * f)
			out[b*dim+i] = float32(math.Cos(a))
			out[b*dim+half+i] = float32(math.Sin(a))
		}
	}
	return out
}

// bdModulate is norm(x)·(1 + scale) + shift.
func bdModulate(x, g, b, scale, shift *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := ops.LayerNorm(x, g, b, 1e-6)
	if err != nil {
		return nil, err
	}
	s, err := ops.Affine(scale, 1, 1)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Mul(h, s); err != nil {
		return nil, err
	}
	return ops.Add(h, shift)
}

func bdLinears(x *tensor.Tensor, ls []*nn.Linear) ([]*tensor.Tensor, error) {
	out := make([]*tensor.Tensor, len(ls))
	for i, l := range ls {
		var err error
		if out[i], err = l.Forward(x); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Forward is the head's network: x (N, P, ChTarget) noisy vectors, ts (N)
// times in [0, 1], c (N, P, ChCond) conditions, all F32 on the head's
// device. Returns the predicted clean vectors (N, P, ChTarget).
func (h *BitDanceHead) Forward(x *tensor.Tensor, ts []float32, c *tensor.Tensor) (*tensor.Tensor, error) {
	N, P := x.Dim(0), x.Dim(1)
	C := h.Cfg.ChLatent
	tf, err := tensor.New(bdTimestep(ts, 256), []int{N, 1, 256}, h.dev)
	if err != nil {
		return nil, err
	}
	te, err := h.t1.Forward(tf)
	if err != nil {
		return nil, err
	}
	if te, err = ops.SiLU(te); err != nil {
		return nil, err
	}
	if te, err = h.t2.Forward(te); err != nil {
		return nil, err
	}
	ce, err := h.condEmbed.Forward(c)
	if err != nil {
		return nil, err
	}
	y, err := ops.Add(ce, te)
	if err != nil {
		return nil, err
	}
	if y, err = ops.SiLU(y); err != nil {
		return nil, err
	}
	if x, err = h.inProj.Forward(x); err != nil {
		return nil, err
	}
	freq := max(1, h.Cfg.DepthLatent/h.Cfg.DepthAdaLN)
	var mod []*tensor.Tensor
	for i, b := range h.blocks {
		if i%freq == 0 {
			if mod, err = bdLinears(y, h.ada[i/freq][:]); err != nil {
				return nil, err
			}
		}
		a, err := bdModulate(x, b.n1g, b.n1b, mod[0], mod[1])
		if err != nil {
			return nil, err
		}
		qkv, err := bdLinears(a, []*nn.Linear{b.q, b.k, b.v})
		if err != nil {
			return nil, err
		}
		for j := range qkv {
			if qkv[j], err = headsForward(qkv[j], N, P, h.heads, 128); err != nil {
				return nil, err
			}
		}
		att, err := nn.SDPA(qkv[0], qkv[1], qkv[2], nil) // (N, H, P, 128)
		if err != nil {
			return nil, err
		}
		if att, err = att.Transpose(1, 2); err != nil {
			return nil, err
		}
		if att, err = att.Contiguous(); err != nil {
			return nil, err
		}
		if att, err = att.Reshape(N, P, C); err != nil {
			return nil, err
		}
		if att, err = b.o.Forward(att); err != nil {
			return nil, err
		}
		if att, err = ops.Mul(att, mod[2]); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, att); err != nil {
			return nil, err
		}
		if a, err = bdModulate(x, b.n2g, b.n2b, mod[3], mod[4]); err != nil {
			return nil, err
		}
		var m *tensor.Tensor
		if b.w1a != nil {
			gu, err := bdLinears(a, []*nn.Linear{b.w1a, b.w1b})
			if err != nil {
				return nil, err
			}
			if gu[0], err = ops.SiLU(gu[0]); err != nil {
				return nil, err
			}
			if m, err = ops.Mul(gu[0], gu[1]); err != nil {
				return nil, err
			}
			if m, err = b.w2.Forward(m); err != nil {
				return nil, err
			}
		} else {
			if m, err = b.m1.Forward(a); err != nil {
				return nil, err
			}
			if m, err = ops.SiLU(m); err != nil {
				return nil, err
			}
			if m, err = b.m2.Forward(m); err != nil {
				return nil, err
			}
		}
		if m, err = ops.Mul(m, mod[5]); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, m); err != nil {
			return nil, err
		}
	}
	fm, err := bdLinears(y, h.finalAda[:])
	if err != nil {
		return nil, err
	}
	if x, err = bdModulate(x, h.ones, h.zeros, fm[0], fm[1]); err != nil {
		return nil, err
	}
	if x, err = h.finalLinear.Forward(x); err != nil {
		return nil, err
	}
	if x, err = ops.Sigmoid(x); err != nil {
		return nil, err
	}
	return ops.Affine(x, 2, -1)
}

// BitDanceSampleSteps is the release's default number of head steps.
const BitDanceSampleSteps = 50

// bdLinspace is torch.linspace(start, end, steps) in float32.
func bdLinspace(start, end float32, steps int) []float32 {
	out := make([]float32, steps)
	if steps == 1 {
		out[0] = start
		return out
	}
	step := (end - start) / float32(steps-1)
	half := steps / 2
	for i := range steps {
		if i < half {
			out[i] = start + step*float32(i)
		} else {
			out[i] = end - step*float32(steps-i-1)
		}
	}
	return out
}

// Sample is DiffHead.sample (euler_maruyama, time shift 1): from noise,
// steps Euler-Maruyama steps on t in [0, 0.95], then one Euler step to 1.
// c is (G·B, P, ChCond) on the head's device, the conditional rows first
// and, with guidance above 1 (G = 2), the unconditional ones; noise(n)
// returns the next n standard normals (the release draws them with
// torch.randn: B·P·ChTarget at the start and at each step). Returns the B
// sampled vectors (B, P, ChTarget) on the host.
func (h *BitDanceHead) Sample(c *tensor.Tensor, guidance float32, steps int, noise func(n int) []float32) ([]float32, error) {
	G := 1
	if guidance > 1 {
		G = 2
	}
	if c.Dim(0)%G != 0 {
		return nil, fmt.Errorf("bitdance head: %d condition rows for guidance %g", c.Dim(0), guidance)
	}
	B, P, Z := c.Dim(0)/G, c.Dim(1), h.Cfg.ChTarget
	n := B * P * Z
	x := append([]float32(nil), noise(n)...)
	const last = 0.05
	ts := bdLinspace(0, float32(1-last), steps+1) // time shift 1: (1/1) / ((1/1) + (1/t - 1)) is t up to rounding
	for i, t := range ts {
		ts[i] = 1 / (1 + (1/t - 1))
	}
	dts := make([]float32, steps)
	for i := range dts {
		dts[i] = ts[i+1] - ts[i]
	}
	// velocity runs the head at time t on x (both halves) and returns the
	// guided velocity (output − x) / max(1 − t, 0.05).
	velocity := func(t float32) ([]float32, error) {
		comb := make([]float32, 0, G*n)
		for range G {
			comb = append(comb, x...)
		}
		xt, err := tensor.New(comb, []int{G * B, P, Z}, h.dev)
		if err != nil {
			return nil, err
		}
		tb := make([]float32, G*B)
		for i := range tb {
			tb[i] = t
		}
		out, err := h.Forward(xt, tb, c)
		if err != nil {
			return nil, err
		}
		if out, err = out.To(device.CPU()); err != nil {
			return nil, err
		}
		if out, err = out.Contiguous(); err != nil {
			return nil, err
		}
		o := tensor.MustSlice[float32](out)
		den := 1 - t
		if den < 0.05 {
			den = 0.05
		}
		v := make([]float32, G*n)
		for i := range v {
			v[i] = (o[i] - comb[i]) / den
		}
		if G == 2 {
			for i := range n {
				v[i] = v[n+i] + guidance*(v[i]-v[n+i])
			}
		}
		return v[:n], nil
	}
	t := float32(0)
	for i := range steps {
		v, err := velocity(t)
		if err != nil {
			return nil, err
		}
		dt := dts[i]
		sigma := 1 - t
		variance := sigma*sigma - (t*-1)*sigma
		ns := float32(math.Sqrt(float64(2 * (1 - t) * dt)))
		e := noise(n)
		for j := range x {
			score := (t*v[j] - x[j]) / variance
			drift := v[j] + (1-t)*score
			x[j] = x[j] + drift*dt + ns*e[j]
		}
		t += dt
	}
	v, err := velocity(float32(1 - last))
	if err != nil {
		return nil, err
	}
	for j := range x {
		x[j] = x[j] + v[j]*float32(last)
	}
	return x, nil
}

// --- decoder and projector ----------------------------------------------------

// BitDanceAR is the Qwen3 decoder with the projector that embeds image
// tokens and the 2-D sine position table.
type BitDanceAR struct {
	LM       *Llama
	fc1, fc2 *nn.Linear // projector: ChTarget → D → D, GELU (tanh) between
	act      dtype.DType
	dev      device.Device
}

// LoadBitDanceAR loads the decoder (no LM head) and the projector.
func LoadBitDanceAR(repo string, dev device.Device, wdt dtype.DType) (*BitDanceAR, error) {
	lm, err := LoadCausalLMFromHFOpts(repo, dev, wdt, CausalLMOptions{Layers: 1 << 20})
	if err != nil {
		return nil, fmt.Errorf("bitdance: %w", err)
	}
	if !lm.Cfg.QKNorm {
		return nil, fmt.Errorf("bitdance: %s is not a Qwen3 checkpoint", repo)
	}
	m := &BitDanceAR{LM: lm, act: wdt, dev: dev}
	w, err := loadBDWeights(repo, "projector.safetensors", dev, wdt)
	if err != nil {
		return nil, err
	}
	if m.fc1, err = w.linear("fc1", 0, 0); err != nil {
		return nil, err
	}
	if m.fc2, err = w.linear("fc2", 0, 0); err != nil {
		return nil, err
	}
	return m, nil
}

// bdPos1D is _get_1d_sincos_pos_embed(dim, n) in float32: row p is
// [sin(p·ω), cos(p·ω)], ω_i = 1 / 10000^(i / (dim/2)).
func bdPos1D(dim, n int) []float32 {
	q := dim / 2
	omega := make([]float32, q)
	for i := range omega {
		e := float32(i) / float32(q)
		omega[i] = 1 / float32(math.Pow(10000, float64(e)))
	}
	out := make([]float32, n*dim)
	for p := range n {
		for i, w := range omega {
			a := float64(float32(p) * w)
			out[p*dim+i] = float32(math.Sin(a))
			out[p*dim+q+i] = float32(math.Cos(a))
		}
	}
	return out
}

// Pos2D is get_2d_embed(h, w, ps): for each latent position in patch-major
// order ((h/ps, w/ps) patches, ps x ps inside each, row-major) the column's
// embedding then the row's, (h·w, D) F32 on the host.
func (m *BitDanceAR) Pos2D(h, w, ps int) ([]float32, error) {
	D := m.LM.Cfg.HiddenSize
	half := D / 2
	if h <= 0 || w <= 0 || h%ps != 0 || w%ps != 0 {
		return nil, fmt.Errorf("bitdance: a %d x %d token grid does not split into %d x %d patches", h, w, ps, ps)
	}
	pos1d := bdPos1D(half, max(h, w))
	out := make([]float32, 0, h*w*D)
	for ph := 0; ph < h/ps; ph++ {
		for pw := 0; pw < w/ps; pw++ {
			for i := range ps {
				for j := range ps {
					r, c := ph*ps+i, pw*ps+j
					out = append(out, pos1d[c*half:(c+1)*half]...)
					out = append(out, pos1d[r*half:(r+1)*half]...)
				}
			}
		}
	}
	return out, nil
}

// Embed looks ids up as (1, T, D) in the decoder's activation type.
func (m *BitDanceAR) Embed(ids []int64) (*tensor.Tensor, error) {
	x, err := tensor.New(ids, []int{1, len(ids)}, m.LM.TokenEmb.Weight.Device())
	if err != nil {
		return nil, err
	}
	h, err := m.LM.Embed(x)
	if err != nil {
		return nil, err
	}
	if h, err = h.To(m.dev); err != nil {
		return nil, err
	}
	if h.DType() != m.act {
		return ops.Cast(h, m.act)
	}
	return h, nil
}

// Project embeds bits (1, P, ChTarget) F32 on the host plus the positions
// pos (P·D, F32) as decoder input (1, P, D).
func (m *BitDanceAR) Project(bits []float32, P int, pos []float32) (*tensor.Tensor, error) {
	D := m.LM.Cfg.HiddenSize
	x, err := tensor.New(bits, []int{1, P, len(bits) / P}, m.dev)
	if err != nil {
		return nil, err
	}
	if x, err = m.fc1.Forward(x); err != nil {
		return nil, err
	}
	if x, err = ops.Gelu(x); err != nil {
		return nil, err
	}
	if x, err = m.fc2.Forward(x); err != nil {
		return nil, err
	}
	pt, err := tensor.New(pos, []int{1, P, D}, m.dev)
	if err != nil {
		return nil, err
	}
	if x.DType() != dtype.F32 {
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			return nil, err
		}
	}
	if x, err = ops.Add(x, pt); err != nil {
		return nil, err
	}
	if m.act != dtype.F32 {
		return ops.Cast(x, m.act)
	}
	return x, nil
}

// Run feeds h (1, T, D) through the decoder against cache and appends its
// keys and values: causally when causal, else every new token sees every
// cached and new token (the release's all-true block mask). Returns the
// final-normed states (1, T, D) as F32.
func (m *BitDanceAR) Run(h *tensor.Tensor, cache *KVCache, causal bool) (*tensor.Tensor, error) {
	lm := m.LM
	B, T := h.Dim(0), h.Dim(1)
	block := 1 // block length 1: each token sees itself and those before it
	if !causal {
		block = 1 << 30 // one block longer than any sequence: no mask
	}
	lm.diffBlock, lm.diffStore = block, true
	defer func() { lm.diffBlock, lm.diffStore = 0, false }()
	prior := cache.Len
	var err error
	for i, blk := range lm.Blocks {
		if h, err = lm.runBlock(blk, h, B, T, prior, m.dev, cache, i); err != nil {
			return nil, err
		}
	}
	if h, err = lm.FinalNorm.Forward(h); err != nil {
		return nil, err
	}
	if err := cache.advance(T); err != nil {
		return nil, err
	}
	if h.DType() != dtype.F32 {
		return ops.Cast(h, dtype.F32)
	}
	return h, nil
}

// BitDanceNoise returns torch.randn's stream on the CPU after
// torch.manual_seed(seed) (seeds below 2³², request sizes multiples of 16):
// the release's draws when it runs on the CPU. On CUDA it draws from the
// GPU generator instead, which this does not reproduce.
func BitDanceNoise(seed uint64) func(n int) []float32 {
	g := newTorchRandn(uint32(seed))
	return func(n int) []float32 {
		out := make([]float32, (n+15)/16*16)
		g.fill(out)
		return out[:n]
	}
}

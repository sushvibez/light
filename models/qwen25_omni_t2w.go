package models

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen25OmniDiTConfig is token2wav's dit_config.
type Qwen25OmniDiTConfig struct {
	Hidden, Layers, Heads, HeadDim, FFMult int
	EmbDim                                 int // codec embedding width
	BlockSize                              int // attention block (mel frames)
	LookAhead, LookBackward                []int
	Repeats                                int // mel frames per codec token
	NumEmbeds                              int
	MelDim                                 int
	EncEmbDim                              int // speaker vector width (192)
	EncDim                                 int // ECAPA output width (128)
	EncChannels, EncKernels, EncDilations  []int
	EncAttnChannels, EncRes2NetScale       int
	EncSEChannels                          int
	RopeTheta                              float64
}

// ecapaConv is a Conv1d with "same" reflect padding, on the host.
type ecapaConv struct {
	w, b            []float32 // (out, in, k), (out)
	out, in, k, dil int
	relu, pad       bool
}

func (c *ecapaConv) apply(x []float32, T int) []float32 {
	y := make([]float32, c.out*T)
	left := 0
	if c.pad {
		left = c.dil * (c.k - 1) / 2
	}
	refl := func(i int) int {
		for i < 0 || i >= T {
			if i < 0 {
				i = -i
			}
			if i >= T {
				i = 2*(T-1) - i
			}
		}
		return i
	}
	src := make([]int, c.k*T)
	for t := range T {
		for j := range c.k {
			src[t*c.k+j] = refl(t - left + j*c.dil)
		}
	}
	for o := range c.out {
		row := y[o*T : (o+1)*T]
		for t := range row {
			row[t] = c.b[o]
		}
		for i := range c.in {
			xi := x[i*T : (i+1)*T]
			w := c.w[(o*c.in+i)*c.k : (o*c.in+i+1)*c.k]
			for t := range row {
				s := row[t]
				for j, wj := range w {
					s += wj * xi[src[t*c.k+j]]
				}
				row[t] = s
			}
		}
		if c.relu {
			for t, v := range row {
				row[t] = max(v, 0)
			}
		}
	}
	return y
}

type ecapaSERes struct {
	tdnn1, tdnn2 *ecapaConv
	res          []*ecapaConv
	se1, se2     *ecapaConv
	scale        int
}

// qwen25OmniECAPA is the DiT's ECAPA-TDNN speaker encoder (reference mel →
// EncDim), run on the host once per utterance.
type qwen25OmniECAPA struct {
	first          *ecapaConv
	blocks         []*ecapaSERes
	mfa            *ecapaConv
	aspTDNN, asp   *ecapaConv
	fc             *ecapaConv
	melDim, encDim int
}

func (b *ecapaSERes) forward(x []float32, T int) []float32 {
	h := b.tdnn1.apply(x, T)
	C := b.tdnn1.out
	per := C / b.scale
	out := make([]float32, C*T)
	var prev []float32
	for i := range b.scale {
		part := h[i*per*T : (i+1)*per*T]
		var o []float32
		switch i {
		case 0:
			o = part
		case 1:
			o = b.res[0].apply(part, T)
		default:
			in := make([]float32, len(part))
			for j := range in {
				in[j] = part[j] + prev[j]
			}
			o = b.res[i-1].apply(in, T)
		}
		copy(out[i*per*T:], o)
		prev = o
	}
	h = b.tdnn2.apply(out, T)
	// squeeze-excitation over the time mean
	s := make([]float32, C)
	for c := range C {
		var sum float32
		for _, v := range h[c*T : (c+1)*T] {
			sum += v
		}
		s[c] = sum / float32(T)
	}
	g := b.se2.apply(b.se1.apply(s, 1), 1)
	for c := range C {
		gv := float32(1 / (1 + math.Exp(-float64(g[c]))))
		for t := range T {
			h[c*T+t] = h[c*T+t]*gv + x[c*T+t]
		}
	}
	return h
}

// stats is the weighted mean and std (clamped at 1e-12 before the root) of
// every channel of x (C, T) under weights w (C, T).
func ecapaStats(x, w []float32, C, T int) (mean, std []float32) {
	mean, std = make([]float32, C), make([]float32, C)
	for c := range C {
		var m float32
		for t := range T {
			m += w[c*T+t] * x[c*T+t]
		}
		var v float32
		for t := range T {
			d := x[c*T+t] - m
			v += w[c*T+t] * d * d
		}
		mean[c], std[c] = m, float32(math.Sqrt(float64(max(v, 1e-12))))
	}
	return
}

// forward embeds a reference mel (T, melDim) row-major.
func (e *qwen25OmniECAPA) forward(mel []float32, T int) []float32 {
	x := make([]float32, e.melDim*T) // (mel, T)
	for t := range T {
		for c := range e.melDim {
			x[c*T+t] = mel[t*e.melDim+c]
		}
	}
	x = e.first.apply(x, T)
	var cat []float32
	for _, b := range e.blocks {
		x = b.forward(x, T)
		cat = append(cat, x...)
	}
	x = e.mfa.apply(cat, T)
	C := e.mfa.out
	uni := make([]float32, C*T)
	for i := range uni {
		uni[i] = 1 / float32(T)
	}
	mean, std := ecapaStats(x, uni, C, T)
	att := make([]float32, 3*C*T)
	copy(att, x)
	for c := range C {
		for t := range T {
			att[(C+c)*T+t] = mean[c]
			att[(2*C+c)*T+t] = std[c]
		}
	}
	a := e.aspTDNN.apply(att, T)
	for i, v := range a {
		a[i] = float32(math.Tanh(float64(v)))
	}
	a = e.asp.apply(a, T)
	for c := range C { // softmax over time
		row := a[c*T : (c+1)*T]
		mx := float32(math.Inf(-1))
		for _, v := range row {
			mx = max(mx, v)
		}
		var s float64
		for t, v := range row {
			ev := math.Exp(float64(v - mx))
			row[t] = float32(ev)
			s += ev
		}
		for t := range row {
			row[t] = float32(float64(row[t]) / s)
		}
	}
	mean, std = ecapaStats(x, a, C, T)
	return e.fc.apply(append(mean, std...), 1)
}

type qwen25OmniDiTBlock struct {
	Mod        *nn.Linear // H → 6H: shift, scale, gate (attention), shift, scale, gate (MLP)
	Q, K, V, O *nn.Linear // head 0 of Q and K de-interleaved at load
	FF1, FF2   *nn.Linear
	back, ahd  int
}

// Qwen25OmniDiT is Qwen2_5OmniToken2WavDiTModel: a flow-matching DiT from
// codec tokens (each Repeats mel frames), a speaker vector and an ECAPA
// embedding of a reference mel to MelDim mel frames, with block-local
// attention (some layers see one block back or ahead) and RoPE on the
// first head only. Sampled by RK4 with classifier-free guidance. F32.
type Qwen25OmniDiT struct {
	Cfg              Qwen25OmniDiTConfig
	TimeFC1, TimeFC2 *nn.Linear
	CodecEmb         *nn.Embedding
	InProj           *nn.Linear
	Spk              *qwen25OmniECAPA
	Blocks           []*qwen25OmniDiTBlock
	NormOut          *nn.Linear // H → 2H: scale, shift
	ProjOut          *nn.Linear

	ones, zeros *tensor.Tensor
	dev         device.Device
}

func newQwen25OmniDiT(cfg Qwen25OmniDiTConfig, dev device.Device) (*Qwen25OmniDiT, error) {
	H := cfg.Hidden
	if cfg.Heads <= 0 || cfg.HeadDim%2 != 0 || cfg.BlockSize <= 0 || cfg.Repeats <= 0 {
		return nil, fmt.Errorf("qwen2.5-omni dit: bad config %+v", cfg)
	}
	var err error
	lin := func(in, out int) *nn.Linear {
		if err != nil {
			return nil
		}
		var l *nn.Linear
		l, err = nn.NewLinearUninit(in, out, true, dtype.F32, dev)
		return l
	}
	inner := cfg.Heads * cfg.HeadDim
	d := &Qwen25OmniDiT{Cfg: cfg, dev: dev, TimeFC1: lin(256, H), TimeFC2: lin(H, H),
		InProj: lin(cfg.MelDim+cfg.EncDim+cfg.EmbDim+cfg.EncEmbDim, H), NormOut: lin(H, 2*H), ProjOut: lin(H, cfg.MelDim)}
	for i := range cfg.Layers {
		b := &qwen25OmniDiTBlock{Mod: lin(H, 6*H), Q: lin(H, inner), K: lin(H, inner), V: lin(H, inner), O: lin(inner, H),
			FF1: lin(H, H*cfg.FFMult), FF2: lin(H*cfg.FFMult, H)}
		for _, l := range cfg.LookAhead {
			if l == i {
				b.ahd = 1
			}
		}
		for _, l := range cfg.LookBackward {
			if l == i {
				b.back = 1
			}
		}
		d.Blocks = append(d.Blocks, b)
	}
	if err != nil {
		return nil, err
	}
	if d.CodecEmb, err = nn.NewEmbeddingUninit(cfg.NumEmbeds+1, cfg.EmbDim, dtype.F32, dev); err != nil {
		return nil, err
	}
	ones := make([]float32, H)
	for i := range ones {
		ones[i] = 1
	}
	if d.ones, err = tensor.New(ones, []int{H}, dev); err != nil {
		return nil, err
	}
	if d.zeros, err = tensor.Zeros(dtype.F32, []int{H}, dev); err != nil {
		return nil, err
	}
	return d, nil
}

// ditCond is what stays fixed over the ODE: the conditioning features
// (2, L, EncDim+EmbDim+EncEmbDim) for the guided and unguided halves, the
// first head's RoPE tables and the attention masks.
type ditCond struct {
	rest     *tensor.Tensor
	cos, sin *tensor.Tensor            // (Heads, L, HeadDim): identity beyond head 0
	masks    map[[2]int]*tensor.Tensor // (back, ahead) → additive (L, L)
}

func (d *Qwen25OmniDiT) prepare(codes []int64, cond, refMel []float32, refT int) (*ditCond, error) {
	cfg := d.Cfg
	L := len(codes) * cfg.Repeats
	spk := d.Spk.forward(refMel, refT)
	spk0 := d.Spk.forward(make([]float32, len(refMel)), refT)
	if len(cond) != cfg.EncEmbDim || len(spk) != cfg.EncDim {
		return nil, fmt.Errorf("qwen2.5-omni dit: speaker vector %d (want %d), encoder %d (want %d)", len(cond), cfg.EncEmbDim, len(spk), cfg.EncDim)
	}
	// Speaker parts on the host: (2, L, EncDim) and (2, L, EncEmbDim).
	enc := make([]float32, 2*L*cfg.EncDim)
	vec := make([]float32, 2*L*cfg.EncEmbDim)
	for t := range L {
		copy(enc[t*cfg.EncDim:], spk)
		copy(enc[(L+t)*cfg.EncDim:], spk0)
		copy(vec[t*cfg.EncEmbDim:], cond)
	}
	ids := make([]int64, 2*L) // the unguided half embeds code 0
	for i, c := range codes {
		if c < 0 || int(c) > cfg.NumEmbeds {
			return nil, fmt.Errorf("qwen2.5-omni dit: code %d outside the %d-entry codebook", c, cfg.NumEmbeds+1)
		}
		for r := range cfg.Repeats {
			ids[i*cfg.Repeats+r] = c
		}
	}
	tok, err := tensor.New(ids, []int{2, L}, d.dev)
	if err != nil {
		return nil, err
	}
	ce, err := d.CodecEmb.Forward(tok)
	if err != nil {
		return nil, err
	}
	et, err := tensor.New(enc, []int{2, L, cfg.EncDim}, d.dev)
	if err != nil {
		return nil, err
	}
	vt, err := tensor.New(vec, []int{2, L, cfg.EncEmbDim}, d.dev)
	if err != nil {
		return nil, err
	}
	c := &ditCond{masks: map[[2]int]*tensor.Tensor{}}
	if c.rest, err = ops.Concat([]*tensor.Tensor{et, ce, vt}, 2); err != nil {
		return nil, err
	}
	Dh, Hh := cfg.HeadDim, cfg.Heads
	cs, sn := make([]float32, Hh*L*Dh), make([]float32, Hh*L*Dh)
	for i := range cs {
		cs[i] = 1
	}
	for t := range L {
		for j := range Dh {
			inv := 1 / math.Pow(cfg.RopeTheta, float64(2*(j%(Dh/2)))/float64(Dh))
			a := float64(float32(float64(t) * float64(float32(inv))))
			cs[t*Dh+j], sn[t*Dh+j] = float32(math.Cos(a)), float32(math.Sin(a))
		}
	}
	if c.cos, err = tensor.New(cs, []int{Hh, L, Dh}, d.dev); err != nil {
		return nil, err
	}
	if c.sin, err = tensor.New(sn, []int{Hh, L, Dh}, d.dev); err != nil {
		return nil, err
	}
	for _, b := range d.Blocks {
		k := [2]int{b.back, b.ahd}
		if c.masks[k] != nil {
			continue
		}
		m := make([]float32, L*L)
		for i := range L {
			for j := range L {
				diff := j/cfg.BlockSize - i/cfg.BlockSize
				if diff < -b.back || diff > b.ahd {
					m[i*L+j] = -1e30
				}
			}
		}
		if c.masks[k], err = tensor.New(m, []int{L, L}, d.dev); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// modulated is LayerNorm(x) (no affine, eps 1e-6) · (1 + scale) + shift.
func (d *Qwen25OmniDiT) modulated(x, shift, scale *tensor.Tensor) (*tensor.Tensor, error) {
	n, err := ops.LayerNorm(x, d.ones, d.zeros, 1e-6)
	if err != nil {
		return nil, err
	}
	s1, err := ops.Affine(scale, 1, 1)
	if err != nil {
		return nil, err
	}
	if n, err = ops.Mul(n, s1); err != nil {
		return nil, err
	}
	return ops.Add(n, shift)
}

// chunks splits a (1, n·H) modulation into n (1, 1, H) pieces.
func ditChunks(m *tensor.Tensor, n, H int) ([]*tensor.Tensor, error) {
	out := make([]*tensor.Tensor, n)
	for i := range n {
		c, err := m.Narrow(1, i*H, H)
		if err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		if out[i], err = c.Reshape(1, 1, H); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Forward is the DiT on x (2, L, MelDim) at flow time t: the guided and
// unguided predictions (2, L, MelDim).
func (d *Qwen25OmniDiT) Forward(x *tensor.Tensor, t float32, c *ditCond) (*tensor.Tensor, error) {
	cfg := d.Cfg
	H, B, L := cfg.Hidden, x.Dim(0), x.Dim(1)
	half := 128
	freq := make([]float32, 256)
	for i := range half {
		e := float32(math.Exp(float64(float32(i)) * -(math.Log(10000) / float64(half-1))))
		a := float64(1000 * t * e)
		freq[i], freq[half+i] = float32(math.Sin(a)), float32(math.Cos(a))
	}
	te, err := tensor.New(freq, []int{1, 256}, d.dev)
	if err != nil {
		return nil, err
	}
	if te, err = d.TimeFC1.Forward(te); err != nil {
		return nil, err
	}
	if te, err = ops.SiLU(te); err != nil {
		return nil, err
	}
	if te, err = d.TimeFC2.Forward(te); err != nil {
		return nil, err
	}
	st, err := ops.SiLU(te)
	if err != nil {
		return nil, err
	}
	h, err := ops.Concat([]*tensor.Tensor{x, c.rest}, 2)
	if err != nil {
		return nil, err
	}
	if h, err = d.InProj.Forward(h); err != nil {
		return nil, err
	}
	Hh, Dh := cfg.Heads, cfg.HeadDim
	for _, b := range d.Blocks {
		mod, err := b.Mod.Forward(st)
		if err != nil {
			return nil, err
		}
		ch, err := ditChunks(mod, 6, H)
		if err != nil {
			return nil, err
		}
		n, err := d.modulated(h, ch[0], ch[1])
		if err != nil {
			return nil, err
		}
		var qkv [3]*tensor.Tensor
		for i, p := range []*nn.Linear{b.Q, b.K, b.V} {
			y, err := p.Forward(n)
			if err != nil {
				return nil, err
			}
			if qkv[i], err = headsForward(y, B, L, Hh, Dh); err != nil {
				return nil, err
			}
		}
		for i := range 2 {
			if qkv[i], err = rotateHalfLast(qkv[i], c.cos, c.sin); err != nil {
				return nil, err
			}
		}
		a, err := nn.SDPA(qkv[0], qkv[1], qkv[2], c.masks[[2]int{b.back, b.ahd}])
		if err != nil {
			return nil, err
		}
		if a, err = autograd.Permute(a, 0, 2, 1, 3); err != nil {
			return nil, err
		}
		if a, err = autograd.Contiguous(a); err != nil {
			return nil, err
		}
		if a, err = autograd.Reshape(a, B, L, Hh*Dh); err != nil {
			return nil, err
		}
		if a, err = b.O.Forward(a); err != nil {
			return nil, err
		}
		if a, err = ops.Mul(a, ch[2]); err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, a); err != nil {
			return nil, err
		}
		if n, err = d.modulated(h, ch[3], ch[4]); err != nil {
			return nil, err
		}
		if n, err = b.FF1.Forward(n); err != nil {
			return nil, err
		}
		if n, err = ops.Gelu(n); err != nil {
			return nil, err
		}
		if n, err = b.FF2.Forward(n); err != nil {
			return nil, err
		}
		if n, err = ops.Mul(n, ch[5]); err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, n); err != nil {
			return nil, err
		}
	}
	mod, err := d.NormOut.Forward(st)
	if err != nil {
		return nil, err
	}
	ch, err := ditChunks(mod, 2, H)
	if err != nil {
		return nil, err
	}
	if h, err = d.modulated(h, ch[1], ch[0]); err != nil {
		return nil, err
	}
	return d.ProjOut.Forward(h)
}

// Qwen25OmniT2WOpts are token2wav's sampling settings.
type Qwen25OmniT2WOpts struct {
	Steps    int            // 0: 10 ODE time points
	Guidance float64        // classifier-free guidance scale; 0 means 0.5 unless NoGuidance
	Sway     float64        // sway coefficient; 0 means -1 unless NoSway
	Noise    *tensor.Tensor // (1, L, MelDim) start; nil: from Seed
	Seed     uint64

	NoGuidance, NoSway bool
}

// Sample integrates the flow from noise to a mel (1, MelDim, L) for codes,
// L = len(codes)·Repeats, with RK4 on the swayed time grid.
func (d *Qwen25OmniDiT) Sample(codes []int64, cond, refMel []float32, refT int, o Qwen25OmniT2WOpts) (*tensor.Tensor, error) {
	cfg := d.Cfg
	steps := o.Steps
	if steps <= 0 {
		steps = 10
	}
	guide := o.Guidance
	if guide == 0 && !o.NoGuidance {
		guide = 0.5
	}
	sway := o.Sway
	if sway == 0 && !o.NoSway {
		sway = -1
	}
	L := len(codes) * cfg.Repeats
	if L == 0 {
		return nil, fmt.Errorf("qwen2.5-omni dit: no codes")
	}
	c, err := d.prepare(codes, cond, refMel, refT)
	if err != nil {
		return nil, err
	}
	x := o.Noise
	if x == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		v := make([]float32, L*cfg.MelDim)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		if x, err = tensor.New(v, []int{1, L, cfg.MelDim}, d.dev); err != nil {
			return nil, err
		}
	} else if x.Dim(1) != L || x.Dim(2) != cfg.MelDim {
		return nil, fmt.Errorf("qwen2.5-omni dit: noise %v, want (1, %d, %d)", x.Shape(), L, cfg.MelDim)
	} else if x, err = x.To(d.dev); err != nil {
		return nil, err
	}
	f := func(t float32, x *tensor.Tensor) (*tensor.Tensor, error) {
		xx, err := ops.Concat([]*tensor.Tensor{x, x}, 0)
		if err != nil {
			return nil, err
		}
		out, err := d.Forward(xx, t, c)
		if err != nil {
			return nil, err
		}
		g, err := out.Narrow(0, 0, 1)
		if err != nil {
			return nil, err
		}
		if g, err = g.Contiguous(); err != nil {
			return nil, err
		}
		n, err := out.Narrow(0, 1, 1)
		if err != nil {
			return nil, err
		}
		if n, err = n.Contiguous(); err != nil {
			return nil, err
		}
		diff, err := ops.Sub(g, n)
		if err != nil {
			return nil, err
		}
		if diff, err = ops.Affine(diff, guide, 0); err != nil {
			return nil, err
		}
		return ops.Add(g, diff)
	}
	ts := make([]float32, steps)
	for i := range ts {
		v := float32(0)
		if steps > 1 {
			v = float32(float64(i) / float64(steps-1))
		}
		ts[i] = v + float32(sway)*(float32(math.Cos(math.Pi/2*float64(v)))-1+v)
	}
	axpy := func(x *tensor.Tensor, terms ...any) (*tensor.Tensor, error) { // x + Σ coef·k
		acc := x
		for i := 0; i < len(terms); i += 2 {
			k := terms[i].(*tensor.Tensor)
			s, err := ops.Affine(k, terms[i+1].(float64), 0)
			if err != nil {
				return nil, err
			}
			if acc, err = ops.Add(acc, s); err != nil {
				return nil, err
			}
		}
		return acc, nil
	}
	for i := 0; i+1 < len(ts); i++ {
		t0, t1 := ts[i], ts[i+1]
		dt := t1 - t0
		h := float64(dt)
		k1, err := f(t0, x)
		if err != nil {
			return nil, err
		}
		x2, err := axpy(x, k1, h/3)
		if err != nil {
			return nil, err
		}
		k2, err := f(t0+dt*float32(1.0/3), x2)
		if err != nil {
			return nil, err
		}
		x3, err := axpy(x, k2, h, k1, -h/3)
		if err != nil {
			return nil, err
		}
		k3, err := f(t0+dt*float32(2.0/3), x3)
		if err != nil {
			return nil, err
		}
		x4, err := axpy(x, k1, h, k2, -h, k3, h)
		if err != nil {
			return nil, err
		}
		k4, err := f(t1, x4)
		if err != nil {
			return nil, err
		}
		if x, err = axpy(x, k1, h/8, k2, 3*h/8, k3, 3*h/8, k4, h/8); err != nil {
			return nil, err
		}
	}
	if x, err = autograd.Permute(x, 0, 2, 1); err != nil {
		return nil, err
	}
	return autograd.Contiguous(x)
}

// Qwen25OmniToken2Wav is the DiT plus the BigVGAN vocoder (24 kHz).
type Qwen25OmniToken2Wav struct {
	DiT        *Qwen25OmniDiT
	Vocoder    *MiniMaxH3AudioVAE
	SampleRate int
}

// qwen25OmniVocoderInput is process_mel_spectrogram: the DiT's natural-log
// amplitude mel to dB (floor -115 dB, minus 20) scaled into [-1, 1].
func qwen25OmniVocoderInput(mel []float32) []float32 {
	minLevel := math.Exp(-115.0 / 20 * math.Log(10))
	out := make([]float32, len(mel))
	for i, v := range mel {
		amp := max(math.Exp(float64(v)), minLevel)
		db := 20*math.Log10(amp) - 20
		out[i] = float32(min(max(2*((db+115)/115)-1, -1), 1))
	}
	return out
}

// Vocode turns a DiT mel (1, MelDim, L) into the waveform samples.
func (w *Qwen25OmniToken2Wav) Vocode(mel *tensor.Tensor) ([]float32, error) {
	cpu, err := mel.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if cpu, err = cpu.Contiguous(); err != nil {
		return nil, err
	}
	z, err := tensor.New(qwen25OmniVocoderInput(tensor.MustSlice[float32](cpu)), mel.Shape().Dims(), w.DiT.dev)
	if err != nil {
		return nil, err
	}
	y, err := w.Vocoder.Decode(z)
	if err != nil {
		return nil, err
	}
	if y, err = y.To(device.CPU()); err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](y)...), nil
}

// Speak renders codec tokens with a speaker: the DiT mel, then the
// waveform at SampleRate.
func (w *Qwen25OmniToken2Wav) Speak(codes []int64, spk *Qwen25OmniSpeaker, o Qwen25OmniT2WOpts) ([]float32, *tensor.Tensor, error) {
	cond, err := qwen25OmniHostF32(spk.Cond)
	if err != nil {
		return nil, nil, err
	}
	ref, err := qwen25OmniHostF32(spk.RefMel)
	if err != nil {
		return nil, nil, err
	}
	refT := len(ref) / w.DiT.Cfg.MelDim
	mel, err := w.DiT.Sample(codes, cond, ref, refT, o)
	if err != nil {
		return nil, nil, err
	}
	wav, err := w.Vocode(mel)
	return wav, mel, err
}

func qwen25OmniHostF32(t *tensor.Tensor) ([]float32, error) {
	c, err := t.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if c.DType() != dtype.F32 {
		if c, err = ops.Cast(c, dtype.F32); err != nil {
			return nil, err
		}
	}
	if c, err = c.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...), nil
}

// kaiserSincFilter is kaiser_sinc_filter1d: a Kaiser-windowed sinc
// low-pass of k taps normalised to unit sum.
func kaiserSincFilter(cutoff, halfWidth float64, k int) []float32 {
	half := k / 2
	att := 2.285*float64(half-1)*math.Pi*4*halfWidth + 7.95
	beta := 0.0
	switch {
	case att > 50:
		beta = 0.1102 * (att - 8.7)
	case att >= 21:
		beta = 0.5842*math.Pow(att-21, 0.4) + 0.07886*(att-21)
	}
	i0 := func(x float64) float64 {
		sum, term := 1.0, 1.0
		for n := 1; n < 200; n++ {
			term *= (x / 2) / float64(n)
			sum += term * term
			if term*term < 1e-17*sum {
				break
			}
		}
		return sum
	}
	f := make([]float64, k)
	var s float64
	for n := range k {
		r := 2*float64(n)/float64(k-1) - 1
		w := i0(beta*math.Sqrt(max(0, 1-r*r))) / i0(beta)
		t := float64(n - half)
		if k%2 == 0 {
			t += 0.5
		}
		x := 2 * cutoff * t
		sinc := 1.0
		if x != 0 {
			sinc = math.Sin(math.Pi*x) / (math.Pi * x)
		}
		f[n] = 2 * cutoff * w * sinc
		s += f[n]
	}
	out := make([]float32, k)
	for i, v := range f {
		out[i] = float32(v / s)
	}
	return out
}

// Speak is the whole speech-out path on a thinker generation: talker codes
// for the reply, then token2wav. Returns the waveform at T2W.SampleRate
// and the codes.
func (m *Qwen25Omni) Speak(in *Qwen25OmniInput, text *Qwen25OmniText, spk *Qwen25OmniSpeaker, to Qwen25OmniTalkOpts, wo Qwen25OmniT2WOpts) ([]float32, []int64, error) {
	if m.T2W == nil {
		return nil, nil, fmt.Errorf("qwen2.5-omni: no token2wav loaded")
	}
	codes, err := m.Talk(in, text, spk, to)
	if err != nil {
		return nil, codes, err
	}
	if len(codes) == 0 {
		return nil, codes, fmt.Errorf("qwen2.5-omni: the talker produced no codes")
	}
	wav, _, err := m.T2W.Speak(codes, spk, wo)
	return wav, codes, err
}

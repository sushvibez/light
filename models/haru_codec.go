package models

import (
	"fmt"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The VibeVoice acoustic codec as Haru ships it (haru/models/vibevoice_codec.py):
// 24 kHz audio to and from one 64-dim latent per 3200 samples, both ways a
// causal convolution stack whose every layer carries its left context as an
// explicit state, so a whole clip (zero state) and frame after frame give
// the same numbers. Light runs it in F32 whatever the LM's dtype.

// HaruCodecConfig is the checkpoint's "codec" section.
type HaruCodecConfig struct {
	LatentDim     int     `json:"latent_dim"`
	BaseChannels  int     `json:"base_channels"`
	Ratios        []int   `json:"ratios"` // upsampling order
	EncoderDepths []int   `json:"encoder_depths"`
	DecoderDepths []int   `json:"decoder_depths"`
	NormEps       float64 `json:"norm_eps"`
	LatentStd     float64 `json:"latent_std"`
}

// FrameSamples is the product of the ratios (3200).
func (c HaruCodecConfig) FrameSamples() int {
	n := 1
	for _, r := range c.Ratios {
		n *= r
	}
	return n
}

// vvModule is one stateful layer: x (1, C, T) and its state (1, C', n).
type vvModule interface {
	forward(o *iop, x, state *tensor.Tensor) (y, next *tensor.Tensor)
	stateShape() (int, int)
}

// vvConv is CausalConv1d: kernel k, stride s, left context k - s.
type vvConv struct {
	w, b          *tensor.Tensor // (Cout, Cin, k), (Cout,)
	cin, k, s     int
	depthwise     bool
	dw, dwBias    *tensor.Tensor // depthwise: (C, k), (C, 1)
	contextLength int
}

func (c *vvConv) stateShape() (int, int) { return c.cin, c.contextLength }

func (c *vvConv) forward(o *iop, x, state *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
	if o.err != nil {
		return nil, nil
	}
	if c.depthwise {
		var y, next *tensor.Tensor
		o.do(func() (*tensor.Tensor, error) {
			var err error
			y, next, err = ops.CausalConv1dDepthwise(x, c.dw, state, false)
			return y, err
		})
		return o.add(y, c.dwBias), next
	}
	if tail := x.Dim(2) % c.s; tail != 0 { // the last partial hop of a whole-clip encode
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, 0, c.s-tail) })
	}
	if c.contextLength > 0 {
		x = o.cat(2, state, x)
	}
	if o.err != nil {
		return nil, nil
	}
	y := o.do(func() (*tensor.Tensor, error) { return ops.Conv1d(x, c.w, c.b, c.s, 0) })
	next := state
	if c.contextLength > 0 {
		next = o.narrowC(x, 2, x.Dim(2)-c.contextLength, c.contextLength)
	}
	return y, next
}

// vvConvT is CausalConvTranspose1d: kernel 2s; the state is the overlap tail.
type vvConvT struct {
	w, b    *tensor.Tensor // (Cin, Cout, 2s), (Cout, 1)
	cout, s int
}

func (c *vvConvT) stateShape() (int, int) { return c.cout, c.s }

func (c *vvConvT) forward(o *iop, x, state *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
	y := o.do(func() (*tensor.Tensor, error) { return ops.ConvTranspose1d(x, c.w, nil, c.s, 0, 0, 1, 1) })
	if o.err != nil {
		return nil, nil
	}
	n := x.Dim(2) * c.s
	first := o.add(o.narrowC(y, 2, 0, c.s), state)
	head := first
	if n > c.s {
		head = o.cat(2, first, o.narrowC(y, 2, c.s, n-c.s))
	}
	return o.add(head, c.b), o.narrowC(y, 2, n, c.s)
}

// vvBlock: a depthwise causal conv mixer and an MLP, each with a scaled residual.
type vvBlock struct {
	norm, ffnNorm *tensor.Tensor // (C,)
	conv          *vvConv
	gamma         *tensor.Tensor // (C, 1)
	fc1, fc2      *nn.Linear
	ffnGamma      *tensor.Tensor // (C,)
	eps           float64
}

func (b *vvBlock) stateShape() (int, int) { return b.conv.stateShape() }

func (b *vvBlock) forward(o *iop, x, state *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
	C, T := x.Dim(1), x.Dim(2)
	xt := o.reshape(o.perm(x, 0, 2, 1), T, C) // (T, C)
	h := o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(xt, b.norm, b.eps) })
	h = o.reshape(o.perm(h, 1, 0), 1, C, T)
	y, next := b.conv.forward(o, h, state)
	x = o.add(x, o.mul(y, b.gamma))
	xt = o.reshape(o.perm(x, 0, 2, 1), T, C)
	f := o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(xt, b.ffnNorm, b.eps) })
	f = o.lin(b.fc2, o.un(ops.GeluErf, o.lin(b.fc1, f)))
	f = o.mul(f, b.ffnGamma)
	return o.add(x, o.reshape(o.perm(f, 1, 0), 1, C, T)), next
}

// vvStack is the encoder or the decoder: its layers in order.
type vvStack struct{ seq []vvModule }

// HaruCodecState is the left context of every layer of one direction.
type HaruCodecState []*tensor.Tensor

func (s *vvStack) zeroState(dev device.Device) (HaruCodecState, error) {
	st := make(HaruCodecState, len(s.seq))
	for i, m := range s.seq {
		c, n := m.stateShape()
		var err error
		if st[i], err = tensor.Zeros(dtype.F32, []int{1, c, n}, dev); err != nil {
			return nil, err
		}
	}
	return st, nil
}

func (s *vvStack) run(x *tensor.Tensor, st HaruCodecState) (*tensor.Tensor, HaruCodecState, error) {
	if len(st) != len(s.seq) {
		return nil, nil, fmt.Errorf("haru codec: state has %d layers, the stack %d", len(st), len(s.seq))
	}
	o := &iop{}
	next := make(HaruCodecState, len(st))
	for i, m := range s.seq {
		x, next[i] = m.forward(o, x, st[i])
		if o.err != nil {
			return nil, nil, fmt.Errorf("haru codec layer %d: %w", i, o.err)
		}
	}
	return x, next, nil
}

// HaruCodec is the encoder and the decoder.
type HaruCodec struct {
	Cfg      HaruCodecConfig
	enc, dec vvStack
	dev      device.Device
}

// loadHaruCodec reads codec.* (any float dtype) into F32 modules on dev.
func loadHaruCodec(cfg HaruCodecConfig, hf map[string]*tensor.Tensor, prefix string, dev device.Device) (*HaruCodec, error) {
	n := len(cfg.Ratios)
	if n == 0 || len(cfg.EncoderDepths) != n+1 || len(cfg.DecoderDepths) != n+1 || cfg.LatentDim <= 0 || cfg.BaseChannels <= 0 {
		return nil, fmt.Errorf("haru codec: config %+v", cfg)
	}
	if cfg.NormEps == 0 {
		cfg.NormEps = 1e-5
	}
	ld := &haruLoader{hf: hf, dev: dev, dt: dtype.F32}
	conv := func(name string, s int) *vvConv {
		w := ld.take(name + ".weight")
		if ld.err != nil {
			return nil
		}
		return &vvConv{w: w, b: ld.take(name + ".bias"), cin: w.Dim(1), k: w.Dim(2), s: s, contextLength: w.Dim(2) - s}
	}
	block := func(name string, C int) *vvBlock {
		b := &vvBlock{eps: cfg.NormEps}
		b.norm = ld.take(name + ".norm.weight")
		b.ffnNorm = ld.take(name + ".ffn_norm.weight")
		w := ld.take(name + ".conv.weight") // (C, 1, 7)
		if ld.err == nil && (w.Dim(0) != C || w.Dim(1) != 1) {
			ld.err = fmt.Errorf("haru codec: %s.conv.weight %v, want (%d, 1, k)", name, w.Shape(), C)
		}
		if ld.err != nil {
			return nil
		}
		k := w.Dim(2)
		b.conv = &vvConv{depthwise: true, cin: C, k: k, s: 1, contextLength: k - 1}
		b.conv.dw = ld.reshape(w, C, k)
		b.conv.dwBias = ld.reshape(ld.take(name+".conv.bias"), C, 1)
		b.gamma = ld.reshape(ld.take(name+".gamma"), C, 1)
		b.ffnGamma = ld.take(name + ".ffn_gamma")
		b.fc1 = ld.linear(name+".fc1", true)
		b.fc2 = ld.linear(name+".fc2", true)
		return b
	}
	c := &HaruCodec{Cfg: cfg, dev: dev}
	ch := cfg.BaseChannels
	// Encoder: stem, stage 0, down 0, stage 1, ..., stage n, head; strides
	// are the ratios reversed.
	p := prefix + "encoder."
	for i, depth := range cfg.EncoderDepths {
		if i == 0 {
			c.enc.seq = append(c.enc.seq, conv(p+"stem", 1))
		} else {
			c.enc.seq = append(c.enc.seq, conv(p+"down."+strconv.Itoa(i-1), cfg.Ratios[n-i]))
		}
		for j := range depth {
			c.enc.seq = append(c.enc.seq, block(p+"stages."+strconv.Itoa(i)+"."+strconv.Itoa(j), ch<<i))
		}
	}
	c.enc.seq = append(c.enc.seq, conv(p+"head", 1))
	p = prefix + "decoder."
	for i, depth := range cfg.DecoderDepths {
		if i == 0 {
			c.dec.seq = append(c.dec.seq, conv(p+"stem", 1))
		} else {
			name := p + "up." + strconv.Itoa(i-1)
			w := ld.take(name + ".weight") // (Cin, Cout, 2s)
			if ld.err != nil {
				return nil, ld.err
			}
			s := cfg.Ratios[i-1]
			if w.Dim(2) != 2*s {
				return nil, fmt.Errorf("haru codec: %s.weight %v, want kernel %d", name, w.Shape(), 2*s)
			}
			c.dec.seq = append(c.dec.seq, &vvConvT{w: w, b: ld.reshape(ld.take(name+".bias"), w.Dim(1), 1), cout: w.Dim(1), s: s})
		}
		for j := range depth {
			c.dec.seq = append(c.dec.seq, block(p+"stages."+strconv.Itoa(i)+"."+strconv.Itoa(j), ch<<(n-i)))
		}
	}
	c.dec.seq = append(c.dec.seq, conv(p+"head", 1))
	if ld.err != nil {
		return nil, ld.err
	}
	return c, nil
}

// NewEncoderState and NewDecoderState are the zero states of a fresh stream.
func (c *HaruCodec) NewEncoderState() (HaruCodecState, error) { return c.enc.zeroState(c.dev) }
func (c *HaruCodec) NewDecoderState() (HaruCodecState, error) { return c.dec.zeroState(c.dev) }

// Encode maps audio (24 kHz) to latent means (T', D) row-major, T' = ceil(len
// / 3200), continuing from st (nil: a whole clip from silence). A streamed
// call takes whole frames. It returns the next state.
func (c *HaruCodec) Encode(audio []float32, st HaruCodecState) ([]float32, HaruCodecState, error) {
	if len(audio) == 0 {
		return nil, st, fmt.Errorf("haru codec: no audio")
	}
	if st == nil {
		var err error
		if st, err = c.NewEncoderState(); err != nil {
			return nil, nil, err
		}
	}
	x, err := tensor.New(audio, []int{1, 1, len(audio)}, c.dev)
	if err != nil {
		return nil, nil, err
	}
	y, next, err := c.enc.run(x, st)
	if err != nil {
		return nil, nil, err
	}
	o := &iop{}
	out := o.toHost(o.reshape(o.perm(y, 0, 2, 1), y.Dim(2), y.Dim(1)))
	return out, next, o.err
}

// Decode maps latents (T, D) row-major to T·3200 samples, continuing from st
// (nil: from a zero state).
func (c *HaruCodec) Decode(latents []float32, st HaruCodecState) ([]float32, HaruCodecState, error) {
	D := c.Cfg.LatentDim
	if len(latents) == 0 || len(latents)%D != 0 {
		return nil, st, fmt.Errorf("haru codec: %d latent values, not a multiple of %d", len(latents), D)
	}
	if st == nil {
		var err error
		if st, err = c.NewDecoderState(); err != nil {
			return nil, nil, err
		}
	}
	T := len(latents) / D
	o := &iop{}
	x := o.do(func() (*tensor.Tensor, error) { return tensor.New(latents, []int{1, T, D}, c.dev) })
	x = o.reshape(o.perm(x, 0, 2, 1), 1, D, T)
	if o.err != nil {
		return nil, nil, o.err
	}
	y, next, err := c.dec.run(x, st)
	if err != nil {
		return nil, nil, err
	}
	out := o.toHost(y)
	return out, next, o.err
}

// haruLoader reads checkpoint tensors at one dtype onto one device,
// keeping the first error.
type haruLoader struct {
	hf  map[string]*tensor.Tensor
	dev device.Device
	dt  dtype.DType
	err error
}

func (l *haruLoader) take(name string) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	src, ok := l.hf[name]
	if !ok {
		l.err = fmt.Errorf("haru: missing tensor %q", name)
		return nil
	}
	delete(l.hf, name)
	var err error
	if src.DType() != l.dt {
		if src, err = ops.Cast(src, l.dt); err != nil {
			l.err = fmt.Errorf("%s: %w", name, err)
			return nil
		}
	}
	if src, err = src.To(l.dev); err != nil {
		l.err = err
		return nil
	}
	if src, err = src.Contiguous(); err != nil {
		l.err = err
	}
	return src
}

func (l *haruLoader) reshape(t *tensor.Tensor, dims ...int) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	r, err := t.Reshape(dims...)
	l.err = err
	return r
}

func (l *haruLoader) linear(name string, bias bool) *nn.Linear {
	w := l.take(name + ".weight")
	if l.err != nil {
		return nil
	}
	lin, err := nn.NewLinearTied(w, false, l.dev)
	if err != nil {
		l.err = err
		return nil
	}
	if bias {
		lin.B = l.take(name + ".bias")
	}
	return lin
}

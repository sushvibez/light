package models

import (
	"fmt"
	"math"
	"strconv"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen3OmniCode2WavConfig is code2wav_config.
type Qwen3OmniCode2WavConfig struct {
	CodebookSize     int     `json:"codebook_size"`
	HiddenSize       int     `json:"hidden_size"`
	NumHeads         int     `json:"num_attention_heads"`
	NumKVHeads       int     `json:"num_key_value_heads"`
	SlidingWindow    int     `json:"sliding_window"`
	IntermediateSize int     `json:"intermediate_size"`
	RmsEps           float64 `json:"rms_norm_eps"`
	NumLayers        int     `json:"num_hidden_layers"`
	NumQuantizers    int     `json:"num_quantizers"`
	UpsampleRates    []int   `json:"upsample_rates"`
	UpsamplingRatios []int   `json:"upsampling_ratios"`
	DecoderDim       int     `json:"decoder_dim"`
	RopeTheta        float64 `json:"rope_theta"`
	RopeParameters   *struct {
		RopeTheta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`
}

// TotalUpsample is the number of samples per code frame.
func (c Qwen3OmniCode2WavConfig) TotalUpsample() int {
	n := 1
	for _, r := range c.UpsampleRates {
		n *= r
	}
	for _, r := range c.UpsamplingRatios {
		n *= r
	}
	return n
}

// Qwen3OmniCode2Wav is Qwen3-Omni's codec decoder: the mean of each
// frame's code embeddings, a pre-norm transformer with sliding-window
// causal attention and layer scale, ConvNeXt upsampling, then a causal
// convolutional decoder with SnakeBeta activations, clamped to [-1, 1].
type Qwen3OmniCode2Wav struct {
	Cfg    Qwen3OmniCode2WavConfig
	Embed  *nn.Embedding // (NumQuantizers·CodebookSize, D)
	Layers []*c2wLayer
	Norm   *nn.RMSNorm
	Up     []*c2wUpsample
	In     *c2wConv // D → DecoderDim, k 7
	Blocks []*c2wBlock
	Snake  *c2wSnake
	Out    *c2wConv // → 1, k 7
	dev    device.Device
}

type c2wLayer struct {
	N1, N2           *nn.RMSNorm
	Q, K, V, O       *nn.Linear
	Gate, Up, Down   *nn.Linear
	AttnScale, Scale *tensor.Tensor // layer scales (D)
}

// c2wConv is a causal 1-D convolution (left padding (k-1)·dil): groups 1
// as one matmul per tap, or depthwise (groups = channels).
type c2wConv struct {
	taps      []*tensor.Tensor // per tap: (Cout, Cin), or (C, 1) depthwise
	b         *tensor.Tensor   // (Cout, 1)
	dil       int
	depthwise bool
}

type c2wConvT struct {
	w, b       *tensor.Tensor // (Cin, Cout, k), (Cout)
	stride, k  int
	trim       int  // samples dropped on each side: k - stride
	rightOnly  bool // drop the trim samples from the right end only (Qwen3-TTS)
	cout       int
	transposed bool
}

type c2wSnake struct{ a, inv *tensor.Tensor } // (1, C, 1): exp(alpha), 1/(exp(beta)+1e-9)

type c2wConvNeXt struct {
	dw       *c2wConv
	norm     *nn.LayerNorm
	pw1, pw2 *nn.Linear
	gamma    *tensor.Tensor
}

type c2wUpsample struct {
	up   *c2wConvT
	next *c2wConvNeXt
}

type c2wResUnit struct {
	s1, s2       *c2wSnake
	conv1, conv2 *c2wConv
}

type c2wBlock struct {
	snake *c2wSnake
	up    *c2wConvT
	res   []*c2wResUnit
}

func loadQwen3OmniCode2Wav(cfg Qwen3OmniCode2WavConfig, hf map[string]*tensor.Tensor, p string, dev device.Device) (*Qwen3OmniCode2Wav, error) {
	if p := cfg.RopeParameters; p != nil && p.RopeTheta > 0 {
		cfg.RopeTheta = p.RopeTheta
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000
	}
	if cfg.RmsEps == 0 {
		cfg.RmsEps = 1e-5
	}
	if cfg.NumKVHeads == 0 {
		cfg.NumKVHeads = cfg.NumHeads
	}
	D := cfg.HiddenSize
	if D == 0 || cfg.NumHeads == 0 || D%cfg.NumHeads != 0 || cfg.NumHeads%cfg.NumKVHeads != 0 {
		return nil, fmt.Errorf("qwen3_omni code2wav: hidden %d, heads %d / %d", D, cfg.NumHeads, cfg.NumKVHeads)
	}
	m := &Qwen3OmniCode2Wav{Cfg: cfg, dev: dev}
	var err error
	get := func(name string) (*tensor.Tensor, error) {
		t, ok := hf[p+name]
		if !ok {
			return nil, fmt.Errorf("qwen3_omni code2wav: missing %s%s", p, name)
		}
		if t.DType() != dtype.F32 {
			var err error
			if t, err = ops.Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
		delete(hf, p+name)
		return t, nil
	}
	up := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		if t.Device().SameAs(dev) {
			return t, nil
		}
		return t.To(dev)
	}
	lin := func(name string, bias bool) (*nn.Linear, error) {
		w, err := get(name + ".weight")
		if err != nil {
			return nil, err
		}
		l, err := nn.NewLinearUninit(w.Dim(1), w.Dim(0), bias, dtype.F32, dev)
		if err != nil {
			return nil, err
		}
		if err := l.W.CopyFrom(w); err != nil {
			return nil, err
		}
		if bias {
			b, err := get(name + ".bias")
			if err != nil {
				return nil, err
			}
			if err := l.B.CopyFrom(b); err != nil {
				return nil, err
			}
		}
		return l, nil
	}
	vec := func(name string) (*tensor.Tensor, error) {
		t, err := get(name)
		if err != nil {
			return nil, err
		}
		return up(t)
	}
	rms := func(name string) (*nn.RMSNorm, error) {
		w, err := vec(name)
		if err != nil {
			return nil, err
		}
		return &nn.RMSNorm{Weight: w, Eps: cfg.RmsEps}, nil
	}
	ew, err := get("code_embedding.weight")
	if err != nil {
		return nil, err
	}
	if ew, err = up(ew); err != nil {
		return nil, err
	}
	if m.Embed, err = nn.NewEmbeddingFromWeight(ew); err != nil {
		return nil, err
	}
	for i := range cfg.NumLayers {
		lp := "pre_transformer.layers." + strconv.Itoa(i) + "."
		l := &c2wLayer{}
		if l.N1, err = rms(lp + "input_layernorm.weight"); err != nil {
			return nil, err
		}
		if l.N2, err = rms(lp + "post_attention_layernorm.weight"); err != nil {
			return nil, err
		}
		for _, x := range []struct {
			dst  **nn.Linear
			name string
		}{{&l.Q, "self_attn.q_proj"}, {&l.K, "self_attn.k_proj"}, {&l.V, "self_attn.v_proj"}, {&l.O, "self_attn.o_proj"},
			{&l.Gate, "mlp.gate_proj"}, {&l.Up, "mlp.up_proj"}, {&l.Down, "mlp.down_proj"}} {
			if *x.dst, err = lin(lp+x.name, false); err != nil {
				return nil, err
			}
		}
		if l.AttnScale, err = vec(lp + "self_attn_layer_scale.scale"); err != nil {
			return nil, err
		}
		if l.Scale, err = vec(lp + "mlp_layer_scale.scale"); err != nil {
			return nil, err
		}
		m.Layers = append(m.Layers, l)
	}
	if m.Norm, err = rms("pre_transformer.norm.weight"); err != nil {
		return nil, err
	}
	conv := func(name string, dil int, depthwise bool) (*c2wConv, error) {
		w, err := get(name + ".weight")
		if err != nil {
			return nil, err
		}
		b, err := get(name + ".bias")
		if err != nil {
			return nil, err
		}
		return newC2WConv(w, b, dil, depthwise, dev)
	}
	convT := func(name string, stride int) (*c2wConvT, error) {
		w, err := vec(name + ".weight")
		if err != nil {
			return nil, err
		}
		b, err := vec(name + ".bias")
		if err != nil {
			return nil, err
		}
		k := w.Dim(2)
		return &c2wConvT{w: w, b: b, stride: stride, k: k, trim: k - stride, cout: w.Dim(1)}, nil
	}
	snake := func(name string) (*c2wSnake, error) {
		a, err := get(name + ".alpha")
		if err != nil {
			return nil, err
		}
		bt, err := get(name + ".beta")
		if err != nil {
			return nil, err
		}
		av, bv := tensor.MustSlice[float32](a), tensor.MustSlice[float32](bt)
		ea, inv := make([]float32, len(av)), make([]float32, len(bv))
		for i := range av {
			ea[i] = float32(math.Exp(float64(av[i])))
			inv[i] = 1 / (float32(math.Exp(float64(bv[i]))) + 1e-9)
		}
		s := &c2wSnake{}
		if s.a, err = tensor.New(ea, []int{1, len(ea), 1}, dev); err != nil {
			return nil, err
		}
		if s.inv, err = tensor.New(inv, []int{1, len(inv), 1}, dev); err != nil {
			return nil, err
		}
		return s, nil
	}
	for i, f := range cfg.UpsamplingRatios {
		up := &c2wUpsample{next: &c2wConvNeXt{}}
		bp := "upsample." + strconv.Itoa(i) + "."
		if up.up, err = convT(bp+"0.conv", f); err != nil {
			return nil, err
		}
		n := up.next
		if n.dw, err = conv(bp+"1.dwconv.conv", 1, true); err != nil {
			return nil, err
		}
		nw, err := vec(bp + "1.norm.weight")
		if err != nil {
			return nil, err
		}
		nb, err := vec(bp + "1.norm.bias")
		if err != nil {
			return nil, err
		}
		n.norm = &nn.LayerNorm{Gamma: nw, Beta: nb, Eps: 1e-6}
		if n.pw1, err = lin(bp+"1.pwconv1", true); err != nil {
			return nil, err
		}
		if n.pw2, err = lin(bp+"1.pwconv2", true); err != nil {
			return nil, err
		}
		if n.gamma, err = vec(bp + "1.gamma"); err != nil {
			return nil, err
		}
		m.Up = append(m.Up, up)
	}
	if m.In, err = conv("decoder.0.conv", 1, false); err != nil {
		return nil, err
	}
	for i, r := range cfg.UpsampleRates {
		bp := "decoder." + strconv.Itoa(i+1) + ".block."
		b := &c2wBlock{}
		if b.snake, err = snake(bp + "0"); err != nil {
			return nil, err
		}
		if b.up, err = convT(bp+"1.conv", r); err != nil {
			return nil, err
		}
		for j, dil := range []int{1, 3, 9} {
			rp := bp + strconv.Itoa(j+2) + "."
			u := &c2wResUnit{}
			if u.s1, err = snake(rp + "act1"); err != nil {
				return nil, err
			}
			if u.conv1, err = conv(rp+"conv1.conv", dil, false); err != nil {
				return nil, err
			}
			if u.s2, err = snake(rp + "act2"); err != nil {
				return nil, err
			}
			if u.conv2, err = conv(rp+"conv2.conv", 1, false); err != nil {
				return nil, err
			}
			b.res = append(b.res, u)
		}
		m.Blocks = append(m.Blocks, b)
	}
	n := len(cfg.UpsampleRates)
	if m.Snake, err = snake("decoder." + strconv.Itoa(n+1)); err != nil {
		return nil, err
	}
	if m.Out, err = conv("decoder."+strconv.Itoa(n+2)+".conv", 1, false); err != nil {
		return nil, err
	}
	return m, nil
}

// newC2WConv splits a (Cout, Cin/groups, k) weight into per-tap matrices.
func newC2WConv(w, b *tensor.Tensor, dil int, depthwise bool, dev device.Device) (*c2wConv, error) {
	wc, err := w.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if wc, err = wc.Contiguous(); err != nil {
		return nil, err
	}
	wv := tensor.MustSlice[float32](wc)
	cout, cin, k := w.Dim(0), w.Dim(1), w.Dim(2)
	if depthwise && cin != 1 {
		return nil, fmt.Errorf("qwen3_omni code2wav: depthwise weight %v", w.Shape())
	}
	c := &c2wConv{dil: dil, depthwise: depthwise}
	for j := range k {
		tap := make([]float32, cout*cin)
		for o := range cout {
			for i := range cin {
				tap[o*cin+i] = wv[(o*cin+i)*k+j]
			}
		}
		t, err := tensor.New(tap, []int{cout, cin}, dev)
		if err != nil {
			return nil, err
		}
		c.taps = append(c.taps, t)
	}
	bc, err := b.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if c.b, err = tensor.New(append([]float32(nil), tensor.MustSlice[float32](bc)...), []int{cout, 1}, dev); err != nil {
		return nil, err
	}
	return c, nil
}

// forward maps x (1, Cin, L) → (1, Cout, L).
func (c *c2wConv) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	C, L := x.Dim(1), x.Dim(2)
	k := len(c.taps)
	xp := x
	var err error
	if pad := (k - 1) * c.dil; pad > 0 {
		if xp, err = ops.Pad(x, 2, pad, 0); err != nil {
			return nil, err
		}
	}
	if xp, err = xp.Reshape(C, xp.Dim(2)); err != nil {
		return nil, err
	}
	var y *tensor.Tensor
	for j, w := range c.taps {
		s := xp
		if k > 1 {
			if s, err = xp.Narrow(1, j*c.dil, L); err != nil {
				return nil, err
			}
			if s, err = s.Contiguous(); err != nil {
				return nil, err
			}
		}
		var t *tensor.Tensor
		if c.depthwise {
			t, err = ops.Mul(s, w)
		} else {
			t, err = ops.MatMul(w, s)
		}
		if err != nil {
			return nil, err
		}
		if y == nil {
			y = t
		} else if y, err = ops.Add(y, t); err != nil {
			return nil, err
		}
	}
	if y, err = ops.Add(y, c.b); err != nil {
		return nil, err
	}
	return y.Reshape(1, y.Dim(0), L)
}

// forward is the causal transposed convolution: (L-1)·stride + k samples,
// trimmed by k-stride on each side (on the right only with rightOnly).
func (c *c2wConvT) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := ops.ConvTranspose1d(x, c.w, c.b, c.stride, 0, 0, 1, 1)
	if err != nil {
		return nil, err
	}
	if c.trim == 0 {
		return y, nil
	}
	n, start := y.Dim(2)-2*c.trim, c.trim
	if c.rightOnly {
		n, start = y.Dim(2)-c.trim, 0
	}
	if n <= 0 {
		return nil, fmt.Errorf("qwen3_omni code2wav: %d frames too short for the transposed convolution", x.Dim(2))
	}
	if y, err = y.Narrow(2, start, n); err != nil {
		return nil, err
	}
	return y.Contiguous()
}

func (s *c2wSnake) forward(x *tensor.Tensor) (*tensor.Tensor, error) { return snake(x, s.a, s.inv) }

func (n *c2wConvNeXt) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := n.dw.forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = autograd.Permute(h, 0, 2, 1); err != nil {
		return nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	if h, err = n.norm.Forward(h); err != nil {
		return nil, err
	}
	if h, err = n.pw1.Forward(h); err != nil {
		return nil, err
	}
	if h, err = ops.GeluErf(h); err != nil {
		return nil, err
	}
	if h, err = n.pw2.Forward(h); err != nil {
		return nil, err
	}
	if h, err = ops.Mul(h, n.gamma); err != nil {
		return nil, err
	}
	if h, err = autograd.Permute(h, 0, 2, 1); err != nil {
		return nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	return ops.Add(x, h)
}

// transformer runs the pre_transformer on x (1, T, D).
func (m *Qwen3OmniCode2Wav) transformer(x *tensor.Tensor) (*tensor.Tensor, error) {
	cfg := m.Cfg
	return c2wTransformer(x, m.Layers, m.Norm, cfg.NumHeads, cfg.NumKVHeads, cfg.HiddenSize/cfg.NumHeads, cfg.RopeTheta, cfg.SlidingWindow, m.dev)
}

// c2wTransformer is the codec decoders' pre-norm transformer (Qwen3-Omni
// code2wav, the Qwen3-TTS 12 Hz tokenizer): causal attention over the last
// window positions with RoPE (rotate_half, base theta), layer-scaled
// residuals, SwiGLU MLPs and a final RMSNorm, on x (1, T, D). The heads
// are HD wide (NH·HD need not be D).
func c2wTransformer(x *tensor.Tensor, layers []*c2wLayer, norm *nn.RMSNorm, NH, KH, HD int, theta float64, window int, dev device.Device) (*tensor.Tensor, error) {
	T := x.Dim(1)
	// RoPE tables (T, HD), rotate_half layout.
	nf := HD / 2
	cs, sn := make([]float32, T*HD), make([]float32, T*HD)
	for j := range nf {
		inv := float32(1 / math.Pow(theta, float64(2*j)/float64(HD)))
		for t := range T {
			a := float32(t) * inv
			c, s := float32(math.Cos(float64(a))), float32(math.Sin(float64(a)))
			cs[t*HD+j], cs[t*HD+nf+j] = c, c
			sn[t*HD+j], sn[t*HD+nf+j] = s, s
		}
	}
	cos, err := tensor.New(cs, []int{T, HD}, dev)
	if err != nil {
		return nil, err
	}
	sin, err := tensor.New(sn, []int{T, HD}, dev)
	if err != nil {
		return nil, err
	}
	w := window
	if w <= 0 {
		w = T
	}
	mask, err := nn.SlidingWindowMask(T, T, w, dev)
	if err != nil {
		return nil, err
	}
	for _, l := range layers {
		h, err := l.N1.Forward(x)
		if err != nil {
			return nil, err
		}
		q, err := l.Q.Forward(h)
		if err != nil {
			return nil, err
		}
		k, err := l.K.Forward(h)
		if err != nil {
			return nil, err
		}
		v, err := l.V.Forward(h)
		if err != nil {
			return nil, err
		}
		if q, err = headsForward(q, 1, T, NH, HD); err != nil {
			return nil, err
		}
		if k, err = headsForward(k, 1, T, KH, HD); err != nil {
			return nil, err
		}
		if v, err = headsForward(v, 1, T, KH, HD); err != nil {
			return nil, err
		}
		if q, err = rotateHalfLast(q, cos, sin); err != nil {
			return nil, err
		}
		if k, err = rotateHalfLast(k, cos, sin); err != nil {
			return nil, err
		}
		if k, err = repeatKV(k, NH/KH, 1, KH, T, HD); err != nil {
			return nil, err
		}
		if v, err = repeatKV(v, NH/KH, 1, KH, T, HD); err != nil {
			return nil, err
		}
		a, err := nn.SDPA(q, k, v, mask)
		if err != nil {
			return nil, err
		}
		if a, err = autograd.Permute(a, 0, 2, 1, 3); err != nil {
			return nil, err
		}
		if a, err = a.Contiguous(); err != nil {
			return nil, err
		}
		if a, err = a.Reshape(1, T, NH*HD); err != nil {
			return nil, err
		}
		if a, err = l.O.Forward(a); err != nil {
			return nil, err
		}
		if a, err = ops.Mul(a, l.AttnScale); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, a); err != nil {
			return nil, err
		}
		if h, err = l.N2.Forward(x); err != nil {
			return nil, err
		}
		g, err := l.Gate.Forward(h)
		if err != nil {
			return nil, err
		}
		if g, err = ops.SiLU(g); err != nil {
			return nil, err
		}
		u, err := l.Up.Forward(h)
		if err != nil {
			return nil, err
		}
		if g, err = ops.Mul(g, u); err != nil {
			return nil, err
		}
		if g, err = l.Down.Forward(g); err != nil {
			return nil, err
		}
		if g, err = ops.Mul(g, l.Scale); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, g); err != nil {
			return nil, err
		}
	}
	return norm.Forward(x)
}

// Decode turns codes (NumQuantizers rows of T frames) into samples in
// [-1, 1] (transformers' Qwen3OmniMoeCode2Wav.forward, one pass).
func (m *Qwen3OmniCode2Wav) Decode(codes [][]int64) ([]float32, error) {
	cfg := m.Cfg
	Q := cfg.NumQuantizers
	if len(codes) != Q {
		return nil, fmt.Errorf("qwen3_omni code2wav: %d code rows, want %d", len(codes), Q)
	}
	T := len(codes[0])
	if T == 0 {
		return nil, nil
	}
	idx := make([]int64, 0, Q*T)
	for q, row := range codes {
		if len(row) != T {
			return nil, fmt.Errorf("qwen3_omni code2wav: row %d has %d frames, want %d", q, len(row), T)
		}
		for _, c := range row {
			if c < 0 || c >= int64(cfg.CodebookSize) {
				return nil, fmt.Errorf("qwen3_omni code2wav: code %d outside the codebook (%d)", c, cfg.CodebookSize)
			}
			idx = append(idx, c+int64(q*cfg.CodebookSize))
		}
	}
	it, err := tensor.New(idx, []int{Q, T}, m.dev)
	if err != nil {
		return nil, err
	}
	x, err := m.Embed.Forward(it) // (Q, T, D)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Mean(x, ops.ReduceOptions{Axes: []int{0}, KeepDims: true}); err != nil {
		return nil, err
	}
	if x, err = m.transformer(x); err != nil {
		return nil, err
	}
	if x, err = autograd.Permute(x, 0, 2, 1); err != nil { // (1, D, T)
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	for _, u := range m.Up {
		if x, err = u.up.forward(x); err != nil {
			return nil, err
		}
		if x, err = u.next.forward(x); err != nil {
			return nil, err
		}
	}
	if x, err = m.In.forward(x); err != nil {
		return nil, err
	}
	for _, b := range m.Blocks {
		if x, err = b.snake.forward(x); err != nil {
			return nil, err
		}
		if x, err = b.up.forward(x); err != nil {
			return nil, err
		}
		for _, r := range b.res {
			h, err := r.s1.forward(x)
			if err != nil {
				return nil, err
			}
			if h, err = r.conv1.forward(h); err != nil {
				return nil, err
			}
			if h, err = r.s2.forward(h); err != nil {
				return nil, err
			}
			if h, err = r.conv2.forward(h); err != nil {
				return nil, err
			}
			if x, err = ops.Add(h, x); err != nil {
				return nil, err
			}
		}
	}
	if x, err = m.Snake.forward(x); err != nil {
		return nil, err
	}
	if x, err = m.Out.forward(x); err != nil {
		return nil, err
	}
	cpu, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	out := append([]float32(nil), tensor.MustSlice[float32](cpu)...)
	for i, v := range out {
		out[i] = min(max(v, -1), 1)
	}
	return out, nil
}

// ChunkedDecode decodes long code sequences in chunks of chunk frames,
// each with up to left frames of left context whose samples are dropped
// (transformers' chunked_decode; generate uses 300 and 25).
func (m *Qwen3OmniCode2Wav) ChunkedDecode(codes [][]int64, chunk, left int) ([]float32, error) {
	if len(codes) == 0 {
		return nil, nil
	}
	T := len(codes[0])
	up := m.Cfg.TotalUpsample()
	var out []float32
	for start := 0; start < T; {
		end := min(start+chunk, T)
		ctx := start
		if start-left > 0 {
			ctx = left
		}
		part := make([][]int64, len(codes))
		for q := range codes {
			part[q] = codes[q][start-ctx : end]
		}
		w, err := m.Decode(part)
		if err != nil {
			return nil, err
		}
		if skip := ctx * up; skip < len(w) {
			out = append(out, w[skip:]...)
		}
		start = end
	}
	return out, nil
}

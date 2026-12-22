package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// SNACRepo is the 24 kHz SNAC codec (MIT) that Orpheus-style TTS models
// such as Veena emit tokens for.
const SNACRepo = "hubertsiuzdak/snac_24khz"

// SNACConfig is SNAC's config.json (the constructor arguments of
// snac.SNAC).
type SNACConfig struct {
	SamplingRate   int   `json:"sampling_rate"`
	EncoderDim     int   `json:"encoder_dim"`
	EncoderRates   []int `json:"encoder_rates"`
	LatentDim      int   `json:"latent_dim"`
	DecoderDim     int   `json:"decoder_dim"`
	DecoderRates   []int `json:"decoder_rates"`
	AttnWindowSize int   `json:"attn_window_size"` // 0: no local attention (config null)
	CodebookSize   int   `json:"codebook_size"`
	CodebookDim    int   `json:"codebook_dim"`
	VQStrides      []int `json:"vq_strides"`
	Noise          bool  `json:"noise"`
	Depthwise      bool  `json:"depthwise"`
}

// HopLength is the number of samples per finest code frame.
func (c SNACConfig) HopLength() int {
	h := 1
	for _, r := range c.EncoderRates {
		h *= r
	}
	return h
}

// SNAC is the Multi-Scale Neural Audio Codec (Siuzdak et al.): a DAC-style
// convolutional encoder and decoder (Snake activations, optionally
// depthwise residual units, optional windowed local attention) around a
// residual quantizer whose levels run at different frame rates (vq_strides:
// level i has one code per stride_i latent frames). The 24 kHz model has
// three levels at 12, 23 and 47 Hz.
type SNAC struct {
	Cfg SNACConfig
	dev device.Device

	enc0     *kConv
	encBlock []*snacEncBlock
	encAttn  *snacAttn
	encLast  snacConv

	vq []*snacVQ // host side: tiny projections and the codebooks

	decIn   []snacConv // depthwise k7 then 1x1, or one k7 conv
	decAttn *snacAttn
	blocks  []*snacDecBlock
	snake   *dacSnake
	decOut  *kConv
}

// snacConv is a regular or depthwise Conv1d.
type snacConv interface {
	forward(x *tensor.Tensor) (*tensor.Tensor, error)
}

type snacResUnit struct {
	s1, s2 *dacSnake
	conv1  snacConv // k7, dilated, depthwise when the codec is
	conv2  *kConv   // 1x1
}

func (r *snacResUnit) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := r.s1.forward(x)
	if err != nil {
		return nil, err
	}
	if y, err = r.conv1.forward(y); err != nil {
		return nil, err
	}
	if y, err = r.s2.forward(y); err != nil {
		return nil, err
	}
	if y, err = r.conv2.forward(y); err != nil {
		return nil, err
	}
	if pad := (x.Dim(2) - y.Dim(2)) / 2; pad > 0 {
		if x, err = x.Narrow(2, pad, y.Dim(2)); err != nil {
			return nil, err
		}
	}
	return ops.Add(x, y)
}

type snacEncBlock struct {
	res   [3]*snacResUnit
	snake *dacSnake
	down  *kConv
}

type snacDecBlock struct {
	snake *dacSnake
	up    *kConvT
	noise *kConv // 1x1 without bias, or nil
	res   [3]*snacResUnit
}

// snacVQ is one quantizer level (weights on the host).
type snacVQ struct {
	stride           int
	inW, inB         []float32 // (D, latent), (D)
	outW, outB       []float32 // (latent, D), (latent)
	codebook, cbNorm []float32 // (K, D) and its L2-normalized rows
}

// kDWConv is a depthwise Conv1d (groups = channels) as k shifted
// per-channel multiply-adds.
type kDWConv struct {
	taps        []*tensor.Tensor // (1, C, 1) per kernel tap
	b           *tensor.Tensor   // (1, C, 1) or nil
	k, dil, pad int
}

func (c *kDWConv) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := contig(x)
	if err != nil {
		return nil, err
	}
	L := x.Dim(2)
	xp := x
	if c.pad > 0 {
		if xp, err = ops.Pad(x, 2, c.pad, c.pad); err != nil {
			return nil, err
		}
	}
	n := L + 2*c.pad - c.dil*(c.k-1)
	var acc *tensor.Tensor
	for j, tap := range c.taps {
		v, err := xp.Narrow(2, j*c.dil, n)
		if err != nil {
			return nil, err
		}
		p, err := ops.Mul(v, tap)
		if err != nil {
			return nil, err
		}
		if acc == nil {
			acc = p
		} else if acc, err = ops.Add(acc, p); err != nil {
			return nil, err
		}
	}
	if c.b != nil {
		return ops.Add(acc, c.b)
	}
	return acc, nil
}

func (l *kokoroLoader) dwConv(p string, pad, dil int) (*kDWConv, error) {
	w, d, err := l.weight(p)
	if err != nil {
		return nil, err
	}
	C, k := d[0], d[2]
	if d[1] != 1 {
		return nil, fmt.Errorf("%s is not depthwise (%v)", p, d)
	}
	c := &kDWConv{k: k, dil: dil, pad: pad}
	for j := range k {
		tap := make([]float32, C)
		for ch := range C {
			tap[ch] = w[ch*k+j]
		}
		t, err := l.up(tap, 1, C, 1)
		if err != nil {
			return nil, err
		}
		c.taps = append(c.taps, t)
	}
	if l.has(p + "bias") {
		b, _, err := l.host(p + "bias")
		if err != nil {
			return nil, err
		}
		if c.b, err = l.up(b, 1, C, 1); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// snacAttn is LocalMHA: pre-LayerNorm, attention within windows of
// window frames (64-wide heads, rotary positions within the window,
// rotate-half layout), residual.
type snacAttn struct {
	norm        *kLN
	qkv, out    *kLinear
	window, dim int
	cos, sin    *tensor.Tensor // (window, 64)
}

const snacHeadDim = 64

func (l *kokoroLoader) snacAttn(p string, dim, window int) (*snacAttn, error) {
	a := &snacAttn{window: window, dim: dim}
	var err error
	if a.norm, err = l.ln(p+"norm.", "weight", "bias", 1e-5); err != nil {
		return nil, err
	}
	if a.qkv, err = l.linear(p + "to_qkv."); err != nil {
		return nil, err
	}
	if a.out, err = l.linear(p + "to_out."); err != nil {
		return nil, err
	}
	if dim%snacHeadDim != 0 {
		return nil, fmt.Errorf("snac: attention width %d is not a multiple of %d", dim, snacHeadDim)
	}
	half := snacHeadDim / 2
	cs, sn := make([]float32, window*snacHeadDim), make([]float32, window*snacHeadDim)
	for t := range window {
		for i := range half {
			f := float64(float32(1 / math.Pow(10000, float64(2*i)/snacHeadDim)))
			ang := float64(float32(float64(t) * f))
			c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
			cs[t*snacHeadDim+i], cs[t*snacHeadDim+half+i] = c, c
			sn[t*snacHeadDim+i], sn[t*snacHeadDim+half+i] = s, s
		}
	}
	if a.cos, err = l.up(cs, 1, window, snacHeadDim); err != nil {
		return nil, err
	}
	if a.sin, err = l.up(sn, 1, window, snacHeadDim); err != nil {
		return nil, err
	}
	return a, nil
}

// rope applies q·cos + rotate_half(q)·sin to (B, window, 64).
func (a *snacAttn) rope(x *tensor.Tensor) (*tensor.Tensor, error) {
	half := snacHeadDim / 2
	x1, err := x.Narrow(2, 0, half)
	if err != nil {
		return nil, err
	}
	x2, err := x.Narrow(2, half, half)
	if err != nil {
		return nil, err
	}
	if x2, err = contig(x2); err != nil {
		return nil, err
	}
	if x2, err = ops.Neg(x2); err != nil {
		return nil, err
	}
	x1c, err := contig(x1)
	if err != nil {
		return nil, err
	}
	rot, err := ops.Concat([]*tensor.Tensor{x2, x1c}, 2)
	if err != nil {
		return nil, err
	}
	y, err := ops.Mul(x, a.cos)
	if err != nil {
		return nil, err
	}
	if rot, err = ops.Mul(rot, a.sin); err != nil {
		return nil, err
	}
	return ops.Add(y, rot)
}

func (a *snacAttn) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	C, T := x.Dim(1), x.Dim(2)
	if T%a.window != 0 {
		return nil, fmt.Errorf("snac: %d frames is not a multiple of the attention window %d", T, a.window)
	}
	W, n, H, d := T/a.window, a.window, C/snacHeadDim, snacHeadDim
	h, err := transposeC(x) // (1, T, C)
	if err != nil {
		return nil, err
	}
	if h, err = h.Reshape(T, C); err != nil {
		return nil, err
	}
	if h, err = a.norm.forward(h); err != nil {
		return nil, err
	}
	qkv, err := a.qkv.forward(h) // (T, 3C)
	if err != nil {
		return nil, err
	}
	split := func(i int) (*tensor.Tensor, error) {
		v, err := qkv.Narrow(1, i*C, C)
		if err != nil {
			return nil, err
		}
		if v, err = contig(v); err != nil {
			return nil, err
		}
		if v, err = v.Reshape(W, n, H, d); err != nil {
			return nil, err
		}
		if v, err = v.Permute(2, 0, 1, 3); err != nil {
			return nil, err
		}
		if v, err = v.Contiguous(); err != nil {
			return nil, err
		}
		return v.Reshape(H*W, n, d)
	}
	q, err := split(0)
	if err != nil {
		return nil, err
	}
	k, err := split(1)
	if err != nil {
		return nil, err
	}
	v, err := split(2)
	if err != nil {
		return nil, err
	}
	if q, err = a.rope(q); err != nil {
		return nil, err
	}
	if k, err = a.rope(k); err != nil {
		return nil, err
	}
	kt, err := transposeC(k)
	if err != nil {
		return nil, err
	}
	s, err := ops.MatMul(q, kt)
	if err != nil {
		return nil, err
	}
	if s, err = ops.Affine(s, 1/math.Sqrt(float64(d)), 0); err != nil {
		return nil, err
	}
	if s, err = ops.Softmax(s, -1); err != nil {
		return nil, err
	}
	o, err := ops.MatMul(s, v) // (H·W, n, d)
	if err != nil {
		return nil, err
	}
	if o, err = o.Reshape(H, W, n, d); err != nil {
		return nil, err
	}
	if o, err = o.Permute(1, 2, 0, 3); err != nil {
		return nil, err
	}
	if o, err = o.Contiguous(); err != nil {
		return nil, err
	}
	if o, err = o.Reshape(T, C); err != nil {
		return nil, err
	}
	if o, err = a.out.forward(o); err != nil {
		return nil, err
	}
	if o, err = transposeC(o); err != nil {
		return nil, err
	}
	if o, err = o.Reshape(1, C, T); err != nil {
		return nil, err
	}
	return ops.Add(o, x)
}

// renameWeightNorm maps torch.nn.utils.parametrizations.weight_norm names
// (…parametrizations.weight.original0 / original1) to weight_g / weight_v.
func renameWeightNorm(hf map[string]*tensor.Tensor) {
	for k, v := range hf {
		for suf, to := range map[string]string{".parametrizations.weight.original0": ".weight_g", ".parametrizations.weight.original1": ".weight_v"} {
			if strings.HasSuffix(k, suf) {
				delete(hf, k)
				hf[strings.TrimSuffix(k, suf)+to] = v
			}
		}
	}
}

// LoadSNAC loads a SNAC checkpoint from a Hub repo or a folder
// (config.json and pytorch_model.bin or model.safetensors).
func LoadSNAC(repo string, dev device.Device) (*SNAC, error) {
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	var cfg SNACConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("snac config: %w", err)
	}
	var hf map[string]*tensor.Tensor
	if w, err := repoFile(repo, "model.safetensors"); err == nil {
		if hf, _, err = safetensors.LoadFiles([]string{w}, device.CPU()); err != nil {
			return nil, err
		}
	} else {
		w, err := repoFile(repo, "pytorch_model.bin")
		if err != nil {
			return nil, err
		}
		if hf, err = pth.Load(w, "", device.CPU()); err != nil {
			return nil, err
		}
	}
	return LoadSNACTensors(cfg, hf, dev)
}

// LoadSNACTensors builds the codec from a state dict.
func LoadSNACTensors(cfg SNACConfig, hf map[string]*tensor.Tensor, dev device.Device) (*SNAC, error) {
	if len(cfg.EncoderRates) == 0 || len(cfg.DecoderRates) == 0 || len(cfg.VQStrides) == 0 || cfg.EncoderDim <= 0 {
		return nil, fmt.Errorf("snac: incomplete config %+v", cfg)
	}
	if cfg.LatentDim == 0 {
		cfg.LatentDim = cfg.EncoderDim << len(cfg.EncoderRates)
	}
	renameWeightNorm(hf)
	l := &kokoroLoader{hf: hf, dev: dev}
	m := &SNAC{Cfg: cfg, dev: dev}
	resUnit := func(p string, dil int) (*snacResUnit, error) {
		r := &snacResUnit{}
		var err error
		if r.s1, err = l.dacSnake(p + "block.0.alpha"); err != nil {
			return nil, err
		}
		if cfg.Depthwise {
			r.conv1, err = l.dwConv(p+"block.1.", 3*dil, dil)
		} else {
			r.conv1, err = l.conv(p+"block.1.", 1, 3*dil, dil)
		}
		if err != nil {
			return nil, err
		}
		if r.s2, err = l.dacSnake(p + "block.2.alpha"); err != nil {
			return nil, err
		}
		if r.conv2, err = l.conv(p+"block.3.", 1, 0, 1); err != nil {
			return nil, err
		}
		return r, nil
	}
	var err error
	// Encoder.
	if m.enc0, err = l.conv("encoder.block.0.", 1, 3, 1); err != nil {
		return nil, err
	}
	d := cfg.EncoderDim
	i := 1
	for _, s := range cfg.EncoderRates {
		d *= 2
		p := "encoder.block." + strconv.Itoa(i) + ".block."
		b := &snacEncBlock{}
		for j, dil := range []int{1, 3, 9} {
			if b.res[j], err = resUnit(p+strconv.Itoa(j)+".", dil); err != nil {
				return nil, err
			}
		}
		if b.snake, err = l.dacSnake(p + "3.alpha"); err != nil {
			return nil, err
		}
		if b.down, err = l.conv(p+"4.", s, (s+1)/2, 1); err != nil {
			return nil, err
		}
		m.encBlock = append(m.encBlock, b)
		i++
	}
	if cfg.AttnWindowSize > 0 {
		if m.encAttn, err = l.snacAttn("encoder.block."+strconv.Itoa(i)+".", d, cfg.AttnWindowSize); err != nil {
			return nil, err
		}
		i++
	}
	p := "encoder.block." + strconv.Itoa(i) + "."
	if cfg.Depthwise {
		m.encLast, err = l.dwConv(p, 3, 1)
	} else {
		m.encLast, err = l.conv(p, 1, 3, 1)
	}
	if err != nil {
		return nil, err
	}
	// Quantizer.
	for k, s := range cfg.VQStrides {
		q := "quantizer.quantizers." + strconv.Itoa(k) + "."
		v := &snacVQ{stride: s}
		if v.inW, _, err = l.weight(q + "in_proj."); err != nil {
			return nil, err
		}
		if v.inB, _, err = l.host(q + "in_proj.bias"); err != nil {
			return nil, err
		}
		if v.outW, _, err = l.weight(q + "out_proj."); err != nil {
			return nil, err
		}
		if v.outB, _, err = l.host(q + "out_proj.bias"); err != nil {
			return nil, err
		}
		var dims []int
		if v.codebook, dims, err = l.host(q + "codebook.weight"); err != nil {
			return nil, err
		}
		if len(dims) != 2 || dims[0] != cfg.CodebookSize || dims[1] != cfg.CodebookDim {
			return nil, fmt.Errorf("snac: codebook %d is %v, want (%d, %d)", k, dims, cfg.CodebookSize, cfg.CodebookDim)
		}
		v.cbNorm = l2Rows(v.codebook, cfg.CodebookDim)
		m.vq = append(m.vq, v)
	}
	// Decoder.
	j := 0
	if cfg.Depthwise {
		dw, err := l.dwConv("decoder.model.0.", 3, 1)
		if err != nil {
			return nil, err
		}
		pw, err := l.conv("decoder.model.1.", 1, 0, 1)
		if err != nil {
			return nil, err
		}
		m.decIn, j = []snacConv{dw, pw}, 2
	} else {
		c, err := l.conv("decoder.model.0.", 1, 3, 1)
		if err != nil {
			return nil, err
		}
		m.decIn, j = []snacConv{c}, 1
	}
	if cfg.AttnWindowSize > 0 {
		if m.decAttn, err = l.snacAttn("decoder.model."+strconv.Itoa(j)+".", cfg.DecoderDim, cfg.AttnWindowSize); err != nil {
			return nil, err
		}
		j++
	}
	for _, s := range cfg.DecoderRates {
		p := "decoder.model." + strconv.Itoa(j) + ".block."
		b := &snacDecBlock{}
		if b.snake, err = l.dacSnake(p + "0.alpha"); err != nil {
			return nil, err
		}
		if b.up, err = l.convT(p+"1.", s, (s+1)/2, s%2); err != nil {
			return nil, err
		}
		r := 2
		if cfg.Noise {
			if b.noise, err = l.conv(p+"2.linear.", 1, 0, 1); err != nil {
				return nil, err
			}
			r = 3
		}
		for k, dil := range []int{1, 3, 9} {
			if b.res[k], err = resUnit(p+strconv.Itoa(r+k)+".", dil); err != nil {
				return nil, err
			}
		}
		m.blocks = append(m.blocks, b)
		j++
	}
	if m.snake, err = l.dacSnake("decoder.model." + strconv.Itoa(j) + ".alpha"); err != nil {
		return nil, err
	}
	if m.decOut, err = l.conv("decoder.model."+strconv.Itoa(j+1)+".", 1, 3, 1); err != nil {
		return nil, err
	}
	return m, nil
}

func l2Rows(v []float32, D int) []float32 {
	out := make([]float32, len(v))
	for r := 0; r < len(v)/D; r++ {
		var ss float64
		for _, x := range v[r*D : (r+1)*D] {
			ss += float64(x) * float64(x)
		}
		n := max(math.Sqrt(ss), 1e-12)
		for i := r * D; i < (r+1)*D; i++ {
			out[i] = float32(float64(v[i]) / n)
		}
	}
	return out
}

// padLength is the encoder's input length for n samples: SNAC.preprocess
// pads on the right to a multiple of hop · lcm(vq_strides[0], window).
func (m *SNAC) padLength(n int) int {
	w := max(m.Cfg.AttnWindowSize, 1)
	a, b := m.Cfg.VQStrides[0], w
	g := a
	for x := b; x != 0; {
		g, x = x, g%x
	}
	to := m.Cfg.HopLength() * a / g * b
	return (n + to - 1) / to * to
}

// Latent runs the encoder on mono samples: (1, latent_dim, T) at the
// finest frame rate.
func (m *SNAC) Latent(samples []float32) (*tensor.Tensor, error) {
	if len(samples) == 0 {
		return nil, fmt.Errorf("snac: no samples")
	}
	n := m.padLength(len(samples))
	buf := make([]float32, n)
	copy(buf, samples)
	x, err := tensor.New(buf, []int{1, 1, n}, m.dev)
	if err != nil {
		return nil, err
	}
	if x, err = m.enc0.forward(x); err != nil {
		return nil, err
	}
	for _, b := range m.encBlock {
		for _, r := range b.res {
			if x, err = r.forward(x); err != nil {
				return nil, err
			}
		}
		if x, err = b.snake.forward(x); err != nil {
			return nil, err
		}
		if x, err = b.down.forward(x); err != nil {
			return nil, err
		}
	}
	if m.encAttn != nil {
		if x, err = m.encAttn.forward(x); err != nil {
			return nil, err
		}
	}
	return m.encLast.forward(x)
}

// Encode turns mono samples at Cfg.SamplingRate into codes: one row per
// level, level i holding T/stride_i codes.
func (m *SNAC) Encode(samples []float32) ([][]int, error) {
	z, err := m.Latent(samples)
	if err != nil {
		return nil, err
	}
	return m.Quantize(z)
}

// Quantize runs the residual quantizer on a latent (1, latent_dim, T).
func (m *SNAC) Quantize(z *tensor.Tensor) ([][]int, error) {
	C, T := z.Dim(1), z.Dim(2)
	res, err := kHost(z)
	if err != nil {
		return nil, err
	}
	D := m.Cfg.CodebookDim
	var codes [][]int
	for _, q := range m.vq {
		s := q.stride
		if T%s != 0 {
			return nil, fmt.Errorf("snac: %d frames is not a multiple of stride %d", T, s)
		}
		Tq := T / s
		// avg_pool1d(stride, stride)
		pooled := make([]float32, C*Tq)
		for c := range C {
			for t := range Tq {
				var acc float32
				for u := range s {
					acc += res[c*T+t*s+u]
				}
				pooled[c*Tq+t] = acc / float32(s)
			}
		}
		row := make([]int, Tq)
		e := make([]float64, D)
		for t := range Tq {
			var ss float64
			for dd := range D {
				acc := float64(q.inB[dd])
				for c := range C {
					acc += float64(q.inW[dd*C+c]) * float64(pooled[c*Tq+t])
				}
				e[dd] = acc
				ss += acc * acc
			}
			nrm := max(math.Sqrt(ss), 1e-12)
			best, bi := math.Inf(-1), 0
			for k := range m.Cfg.CodebookSize {
				var dot float64
				for dd := range D {
					dot += e[dd] / nrm * float64(q.cbNorm[k*D+dd])
				}
				if dot > best {
					best, bi = dot, k
				}
			}
			row[t] = bi
		}
		codes = append(codes, row)
		zq := q.project(row, C, D)
		for c := range C {
			for t := range T {
				res[c*T+t] -= zq[c*Tq+t/s]
			}
		}
	}
	return codes, nil
}

// project is out_proj(codebook[codes]): (C, len(codes)) on the host.
func (q *snacVQ) project(codes []int, C, D int) []float32 {
	Tq := len(codes)
	out := make([]float32, C*Tq)
	for t, k := range codes {
		e := q.codebook[k*D : (k+1)*D]
		for c := range C {
			acc := q.outB[c]
			for dd := range D {
				acc += q.outW[c*D+dd] * e[dd]
			}
			out[c*Tq+t] = acc
		}
	}
	return out
}

// SNACNoise supplies the decoder's noise blocks: n standard normal values
// for decoder block i (one per frame, shared by every channel).
type SNACNoise func(block, n int) []float32

// SNACSeededNoise draws the decoder noise from a fixed-seed generator.
func SNACSeededNoise(seed uint64) SNACNoise {
	r := rand.New(rand.NewPCG(seed, 0x5eed))
	return func(_, n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64())
		}
		return v
	}
}

// Decode turns codes (one row per level, level i with T/stride_i codes)
// into T·HopLength samples. noise feeds the decoder's noise blocks (nil:
// SNACSeededNoise(0)).
func (m *SNAC) Decode(codes [][]int, noise SNACNoise) ([]float32, error) {
	if noise == nil {
		noise = SNACSeededNoise(0)
	}
	x, err := m.FromCodes(codes)
	if err != nil {
		return nil, err
	}
	return m.DecodeLatent(x, noise)
}

// FromCodes is the quantizer's from_codes: the sum over levels of
// out_proj(codebook[code]) repeated stride times, (1, latent_dim, T).
func (m *SNAC) FromCodes(codes [][]int) (*tensor.Tensor, error) {
	if len(codes) != len(m.vq) {
		return nil, fmt.Errorf("snac: %d code levels, want %d", len(codes), len(m.vq))
	}
	C, D := m.Cfg.LatentDim, m.Cfg.CodebookDim
	T := len(codes[0]) * m.vq[0].stride
	if T == 0 {
		return nil, fmt.Errorf("snac: no codes")
	}
	z := make([]float32, C*T)
	for i, q := range m.vq {
		if len(codes[i])*q.stride != T {
			return nil, fmt.Errorf("snac: level %d has %d codes, want %d", i, len(codes[i]), T/q.stride)
		}
		for _, k := range codes[i] {
			if k < 0 || k >= m.Cfg.CodebookSize {
				return nil, fmt.Errorf("snac: code %d outside the codebook (%d)", k, m.Cfg.CodebookSize)
			}
		}
		zq := q.project(codes[i], C, D)
		Tq := len(codes[i])
		for c := range C {
			for t := range T {
				z[c*T+t] += zq[c*Tq+t/q.stride]
			}
		}
	}
	return tensor.New(z, []int{1, C, T}, m.dev)
}

// DecodeLatent runs the decoder on a quantized latent (1, latent_dim, T).
func (m *SNAC) DecodeLatent(x *tensor.Tensor, noise SNACNoise) ([]float32, error) {
	var err error
	for _, c := range m.decIn {
		if x, err = c.forward(x); err != nil {
			return nil, err
		}
	}
	if m.decAttn != nil {
		if x, err = m.decAttn.forward(x); err != nil {
			return nil, err
		}
	}
	for i, b := range m.blocks {
		if x, err = b.snake.forward(x); err != nil {
			return nil, err
		}
		if x, err = b.up.forward(x); err != nil {
			return nil, err
		}
		if b.noise != nil {
			h, err := b.noise.forward(x)
			if err != nil {
				return nil, err
			}
			nv := noise(i, x.Dim(2))
			if len(nv) != x.Dim(2) {
				return nil, fmt.Errorf("snac: noise for block %d has %d values, want %d", i, len(nv), x.Dim(2))
			}
			nt, err := tensor.New(nv, []int{1, 1, len(nv)}, m.dev)
			if err != nil {
				return nil, err
			}
			if h, err = ops.Mul(h, nt); err != nil {
				return nil, err
			}
			if x, err = ops.Add(x, h); err != nil {
				return nil, err
			}
		}
		for _, r := range b.res {
			if x, err = r.forward(x); err != nil {
				return nil, err
			}
		}
	}
	if x, err = m.snake.forward(x); err != nil {
		return nil, err
	}
	if x, err = m.decOut.forward(x); err != nil {
		return nil, err
	}
	if x, err = ops.Tanh(x); err != nil {
		return nil, err
	}
	out, err := kHost(x)
	if err != nil {
		return nil, err
	}
	for i, v := range out {
		if math.IsNaN(float64(v)) {
			return nil, fmt.Errorf("snac: NaN at sample %d", i)
		}
	}
	return out, nil
}

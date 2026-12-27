package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// ConformerConfig is the FastConformer encoder shared by NVIDIA Parakeet
// (transformers' ParakeetEncoderConfig) and AI4Bharat IndicConformer:
// 8x depthwise-separable conv subsampling, then Conformer blocks of
// half-step feed-forward, relative-position multi-head attention
// (Transformer-XL, untied biases u and v), a conv module (GLU, depthwise
// conv, BatchNorm, SiLU) and a second half-step feed-forward.
type ConformerConfig struct {
	NumMelBins          int
	Hidden              int
	Layers              int
	Heads               int
	FFN                 int
	ConvKernel          int  // depthwise conv kernel (9)
	SubsamplingFactor   int  // 8: log2 of it stride-2 conv stages
	SubsamplingChannels int  // 256
	SubsamplingKernel   int  // 3
	Bias                bool // attention and feed-forward linears carry biases
	ConvBias            bool // conv module convolutions carry biases
	ScaleInput          bool // multiply the subsampled input by sqrt(Hidden) (xscaling)
	SubsamplingSiLU     bool // SiLU after the subsampling convs (Cohere ASR v2); ReLU otherwise
}

// SubsampledLen is the encoder frame count for `frames` feature frames.
func (c ConformerConfig) SubsampledLen(frames int) int {
	k := c.SubsamplingKernel
	p := (k - 1) / 2
	for range c.stages() {
		frames = (frames+2*p-k)/2 + 1
	}
	return frames
}

func (c ConformerConfig) stages() int {
	n := 0
	for f := c.SubsamplingFactor; f > 1; f /= 2 {
		n++
	}
	return n
}

// conformerSubDW is one depthwise (per-tap weights) + pointwise stage.
type conformerSubDW struct {
	Taps  []*tensor.Tensor // k*k of (C, 1, 1)
	Bias  *tensor.Tensor   // (C, 1, 1) or nil
	PW    *tensor.Tensor   // (C, C, 1, 1)
	PWB   *tensor.Tensor   // (C,) or nil
	kSize int
}

type conformerLayer struct {
	NormFF1, NormAttn, NormConv, NormFF2, NormOut *nn.LayerNorm
	FF1a, FF1b, FF2a, FF2b                        *nn.Linear
	Q, K, V, O, Pos                               *nn.Linear
	BiasU, BiasV                                  *tensor.Tensor // (H, 1, HD)
	PW1, PW2                                      *nn.Linear
	DW                                            []*tensor.Tensor // ConvKernel taps of (D,), BatchNorm folded in
	DWB                                           *tensor.Tensor   // (D,)
}

// Conformer is the encoder; weights in F32 on one device.
type Conformer struct {
	Cfg     ConformerConfig
	Sub0W   *tensor.Tensor // (C, 1, k, k)
	Sub0B   *tensor.Tensor // (C,)
	SubDW   []*conformerSubDW
	SubOut  *nn.Linear
	Layers  []*conformerLayer
	scale   *tensor.Tensor
	xscale  float64
	dev     device.Device
	nParams int
}

// Device returns the device the weights live on.
func (m *Conformer) Device() device.Device { return m.dev }

// ParamCount counts the encoder's weights.
func (m *Conformer) ParamCount() int { return m.nParams }

// conformerWeights reads F32 tensors from a checkpoint map.
type conformerWeights struct {
	hf  map[string]*tensor.Tensor
	dev device.Device
	n   int
}

func (w *conformerWeights) has(name string) bool { _, ok := w.hf[name]; return ok }

// host returns name as an F32 host slice with numel checked.
func (w *conformerWeights) host(name string, numel int) ([]float32, error) {
	t, ok := w.hf[name]
	if !ok {
		return nil, fmt.Errorf("conformer: missing tensor %q", name)
	}
	if t.NumElements() != numel {
		return nil, fmt.Errorf("conformer: %s has %d values (shape %v), want %d", name, t.NumElements(), t.Shape(), numel)
	}
	var err error
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
	}
	if t, err = contig(t); err != nil {
		return nil, err
	}
	w.n += numel
	return append([]float32(nil), tensor.MustSlice[float32](t)...), nil
}

// tensor returns name reshaped to dims on the device.
func (w *conformerWeights) tensor(name string, dims ...int) (*tensor.Tensor, error) {
	n := 1
	for _, d := range dims {
		n *= d
	}
	v, err := w.host(name, n)
	if err != nil {
		return nil, err
	}
	return tensor.New(v, dims, w.dev)
}

func (w *conformerWeights) linear(name string, in, out int, bias bool) (*nn.Linear, error) {
	l, err := nn.NewLinearPlaceholder(in, out, false, w.dev)
	if err != nil {
		return nil, err
	}
	wt, err := w.weight16(name+".weight", out, in)
	if err != nil {
		return nil, err
	}
	if wt == nil {
		if wt, err = w.tensor(name+".weight", out, in); err != nil {
			return nil, err
		}
	}
	if err = l.SetWeight(wt); err != nil {
		return nil, err
	}
	if bias {
		if l.B, err = w.tensor(name+".bias", out); err != nil {
			return nil, err
		}
	}
	return l, nil
}

// weight16 is a matmul weight (out × in) kept in the checkpoint's 16-bit
// dtype, with no F32 copy, when it loads under nn.WithWeightStorage16 at
// that dtype onto the CPU; nil otherwise (the F32 path).
func (w *conformerWeights) weight16(name string, out, in int) (*tensor.Tensor, error) {
	t, ok := w.hf[name]
	if !ok || !device.IsCPU(w.dev) || t.DType() == dtype.F32 || nn.WeightStorageDType(dtype.F32, in) != t.DType() {
		return nil, nil
	}
	if t.NumElements() != out*in {
		return nil, fmt.Errorf("conformer: %s has %d values (shape %v), want %d", name, t.NumElements(), t.Shape(), out*in)
	}
	t, err := contig(t)
	if err != nil {
		return nil, err
	}
	if t, err = t.Reshape(out, in); err != nil {
		return nil, err
	}
	w.n += out * in
	return t, nil
}

func (w *conformerWeights) layerNorm(name string, d int) (*nn.LayerNorm, error) {
	l, err := nn.NewLayerNorm(d, 1e-5, w.dev)
	if err != nil {
		return nil, err
	}
	if l.Gamma, err = w.tensor(name+".weight", d); err != nil {
		return nil, err
	}
	if l.Beta, err = w.tensor(name+".bias", d); err != nil {
		return nil, err
	}
	return l, nil
}

// loadConformer builds the encoder from transformers' Parakeet names under
// prefix ("encoder."). A missing conv.norm (BatchNorm folded into the
// depthwise conv, as ONNX exports do) is allowed.
func loadConformer(cfg ConformerConfig, hf map[string]*tensor.Tensor, prefix string, dev device.Device) (*Conformer, error) {
	D, H := cfg.Hidden, cfg.Heads
	if D%H != 0 {
		return nil, fmt.Errorf("conformer: hidden %d not divisible by %d heads", D, H)
	}
	if cfg.SubsamplingFactor < 2 || cfg.SubsamplingFactor&(cfg.SubsamplingFactor-1) != 0 {
		return nil, fmt.Errorf("conformer: subsampling factor %d is not a power of two", cfg.SubsamplingFactor)
	}
	if cfg.ConvKernel%2 == 0 || cfg.SubsamplingKernel%2 == 0 {
		return nil, fmt.Errorf("conformer: kernels %d / %d must be odd", cfg.ConvKernel, cfg.SubsamplingKernel)
	}
	HD := D / H
	w := &conformerWeights{hf: hf, dev: dev}
	m := &Conformer{Cfg: cfg, dev: dev, xscale: 1}
	if cfg.ScaleInput {
		m.xscale = math.Sqrt(float64(D))
	}
	if err := m.loadSubsampling(w, prefix+"subsampling."); err != nil {
		return nil, err
	}
	var err error
	for i := range cfg.Layers {
		p := fmt.Sprintf("%slayers.%d.", prefix, i)
		l := &conformerLayer{}
		for _, n := range []struct {
			dst  **nn.LayerNorm
			name string
		}{{&l.NormFF1, "norm_feed_forward1"}, {&l.NormAttn, "norm_self_att"}, {&l.NormConv, "norm_conv"}, {&l.NormFF2, "norm_feed_forward2"}, {&l.NormOut, "norm_out"}} {
			if *n.dst, err = w.layerNorm(p+n.name, D); err != nil {
				return nil, err
			}
		}
		for _, f := range []struct {
			dst     **nn.Linear
			name    string
			in, out int
			bias    bool
		}{
			{&l.FF1a, "feed_forward1.linear1", D, cfg.FFN, cfg.Bias}, {&l.FF1b, "feed_forward1.linear2", cfg.FFN, D, cfg.Bias},
			{&l.FF2a, "feed_forward2.linear1", D, cfg.FFN, cfg.Bias}, {&l.FF2b, "feed_forward2.linear2", cfg.FFN, D, cfg.Bias},
			{&l.Q, "self_attn.q_proj", D, D, cfg.Bias}, {&l.K, "self_attn.k_proj", D, D, cfg.Bias},
			{&l.V, "self_attn.v_proj", D, D, cfg.Bias}, {&l.O, "self_attn.o_proj", D, D, cfg.Bias},
			{&l.Pos, "self_attn.relative_k_proj", D, D, false},
		} {
			if *f.dst, err = w.linear(p+f.name, f.in, f.out, f.bias); err != nil {
				return nil, err
			}
		}
		if l.BiasU, err = w.tensor(p+"self_attn.bias_u", H, 1, HD); err != nil {
			return nil, err
		}
		if l.BiasV, err = w.tensor(p+"self_attn.bias_v", H, 1, HD); err != nil {
			return nil, err
		}
		if err := w.convModule(l, p+"conv.", "norm", D, cfg.ConvKernel, cfg.ConvBias); err != nil {
			return nil, err
		}
		m.Layers = append(m.Layers, l)
	}
	if m.scale, err = tensor.New([]float32{float32(1 / math.Sqrt(float64(HD)))}, []int{1}, dev); err != nil {
		return nil, err
	}
	m.nParams = w.n
	return m, nil
}

// loadSubsampling reads the 8x depthwise-separable conv subsampling under sp
// (transformers' "subsampling.layers.N" or NeMo's "pre_encode.conv.N": the
// first conv at 0, then depthwise / pointwise pairs at 3i-1 / 3i, then
// "linear" or "out" for the projection).
func (m *Conformer) loadSubsampling(w *conformerWeights, sp string) error {
	cfg := m.Cfg
	C, D, k := cfg.SubsamplingChannels, cfg.Hidden, cfg.SubsamplingKernel
	conv, out := "layers.", "linear"
	if w.has(sp + "conv.0.weight") {
		conv, out = "conv.", "out"
	}
	var err error
	if m.Sub0W, err = w.tensor(sp+conv+"0.weight", C, 1, k, k); err != nil {
		return err
	}
	if m.Sub0B, err = w.tensor(sp+conv+"0.bias", C); err != nil {
		return err
	}
	for i := 1; i < cfg.stages(); i++ {
		s := &conformerSubDW{kSize: k}
		dw, err := w.host(fmt.Sprintf("%s%s%d.weight", sp, conv, 3*i-1), C*k*k)
		if err != nil {
			return err
		}
		for t := range k * k {
			col := make([]float32, C)
			for c := range C {
				col[c] = dw[c*k*k+t]
			}
			tt, err := tensor.New(col, []int{C, 1, 1}, w.dev)
			if err != nil {
				return err
			}
			s.Taps = append(s.Taps, tt)
		}
		if name := fmt.Sprintf("%s%s%d.bias", sp, conv, 3*i-1); w.has(name) {
			if s.Bias, err = w.tensor(name, C, 1, 1); err != nil {
				return err
			}
		}
		if s.PW, err = w.tensor(fmt.Sprintf("%s%s%d.weight", sp, conv, 3*i), C, C, 1, 1); err != nil {
			return err
		}
		if name := fmt.Sprintf("%s%s%d.bias", sp, conv, 3*i); w.has(name) {
			if s.PWB, err = w.tensor(name, C); err != nil {
				return err
			}
		}
		m.SubDW = append(m.SubDW, s)
	}
	freq := cfg.NumMelBins
	for range cfg.stages() {
		freq = (freq+2*((k-1)/2)-k)/2 + 1
	}
	m.SubOut, err = w.linear(sp+out, C*freq, D, true)
	return err
}

// convModule reads a Conformer conv module under p (pointwise_conv1,
// depthwise_conv, the BatchNorm named bn, pointwise_conv2) into l, the
// eval-mode BatchNorm folded into the depthwise conv:
// y = (conv(x) + b - mean) * g / sqrt(var + eps) + beta. A missing
// BatchNorm (folded already, as ONNX exports do) is allowed.
func (w *conformerWeights) convModule(l *conformerLayer, p, bn string, D, K int, bias bool) error {
	var err error
	if l.PW1, err = w.linear(p+"pointwise_conv1", D, 2*D, bias); err != nil {
		return err
	}
	if l.PW2, err = w.linear(p+"pointwise_conv2", D, D, bias); err != nil {
		return err
	}
	dw, err := w.host(p+"depthwise_conv.weight", D*K)
	if err != nil {
		return err
	}
	b := make([]float32, D)
	if name := p + "depthwise_conv.bias"; w.has(name) {
		if b, err = w.host(name, D); err != nil {
			return err
		}
	}
	if bp := p + bn + "."; w.has(bp + "running_mean") {
		g, err := w.host(bp+"weight", D)
		if err != nil {
			return err
		}
		beta, err := w.host(bp+"bias", D)
		if err != nil {
			return err
		}
		mean, err := w.host(bp+"running_mean", D)
		if err != nil {
			return err
		}
		vr, err := w.host(bp+"running_var", D)
		if err != nil {
			return err
		}
		for c := range D {
			s := float64(g[c]) / math.Sqrt(float64(vr[c])+1e-5)
			for j := range K {
				dw[c*K+j] = float32(float64(dw[c*K+j]) * s)
			}
			b[c] = float32((float64(b[c])-float64(mean[c]))*s + float64(beta[c]))
		}
	}
	for j := range K {
		col := make([]float32, D)
		for c := range D {
			col[c] = dw[c*K+j]
		}
		tt, err := tensor.New(col, []int{D}, w.dev)
		if err != nil {
			return err
		}
		l.DW = append(l.DW, tt)
	}
	l.DWB, err = tensor.New(b, []int{D}, w.dev)
	return err
}

// Encode runs the encoder on (NumMelBins × frames) row-major features
// (audio.NeMoLogMel) and returns (SubsampledLen(frames), Hidden).
func (m *Conformer) Encode(mel []float32, frames int) (*tensor.Tensor, error) {
	return m.encode(mel, frames, 0)
}

// EncodeLocal is Encode with NeMo's local attention (the encoder's
// change_attention_model("rel_pos_local_attn", [w, w]), NeMo's recipe for
// long audio, w = 256 there): each frame attends to the w frames on either
// side, with the relative positions -w … w, so memory grows linearly with
// the audio instead of with its square.
func (m *Conformer) EncodeLocal(mel []float32, frames, w int) (*tensor.Tensor, error) {
	if w <= 0 {
		return nil, fmt.Errorf("Conformer.EncodeLocal: context %d, want > 0", w)
	}
	return m.encode(mel, frames, w)
}

func (m *Conformer) encode(mel []float32, frames, w int) (*tensor.Tensor, error) {
	cfg := m.Cfg
	F := cfg.NumMelBins
	if frames <= 0 || len(mel) != F*frames {
		return nil, fmt.Errorf("Conformer.Encode: %d values for %d frames of %d bins", len(mel), frames, F)
	}
	// (1, 1, T, F): time-major.
	tm := make([]float32, frames*F)
	for b := range F {
		for t := range frames {
			tm[t*F+b] = mel[b*frames+t]
		}
	}
	x, err := tensor.New(tm, []int{1, 1, frames, F}, m.dev)
	if err != nil {
		return nil, err
	}
	if x, err = m.subsample(x); err != nil {
		return nil, err
	}
	if m.xscale != 1 {
		if x, err = ops.Affine(x, m.xscale, 0); err != nil {
			return nil, err
		}
	}
	T := x.Dim(0)
	var pos *tensor.Tensor
	if w > 0 {
		pos, err = conformerPositions(w, 2*w+1, cfg.Hidden, m.dev) // LocalAttRelPositionalEncoding: w … -w
	} else {
		pos, err = relPositions(T, cfg.Hidden, m.dev)
	}
	if err != nil {
		return nil, err
	}
	la := &localAttn{w: w}
	for _, l := range m.Layers {
		if x, err = m.block(l, x, pos, la); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// subsample runs the conv stages on (1, 1, T, F) and returns (T', Hidden).
func (m *Conformer) subsample(x *tensor.Tensor) (*tensor.Tensor, error) {
	k := m.Cfg.SubsamplingKernel
	p := (k - 1) / 2
	act := ops.Relu
	if m.Cfg.SubsamplingSiLU {
		act = ops.SiLU
	}
	x, err := ops.Conv2d(x, m.Sub0W, m.Sub0B, [2]int{2, 2}, [2]int{p, p})
	if err != nil {
		return nil, err
	}
	if x, err = act(x); err != nil {
		return nil, err
	}
	for _, s := range m.SubDW {
		if x, err = depthwiseStride2(x, s.Taps, s.Bias, k); err != nil {
			return nil, err
		}
		if x, err = ops.Conv2d(x, s.PW, s.PWB, [2]int{1, 1}, [2]int{0, 0}); err != nil {
			return nil, err
		}
		if x, err = act(x); err != nil {
			return nil, err
		}
	}
	// (1, C, T', F') → (T', C·F')
	C, T, F := x.Dim(1), x.Dim(2), x.Dim(3)
	if x, err = autograd.Reshape(x, C, T, F); err != nil {
		return nil, err
	}
	if x, err = autograd.Permute(x, 1, 0, 2); err != nil {
		return nil, err
	}
	if x, err = autograd.Contiguous(x); err != nil {
		return nil, err
	}
	if x, err = autograd.Reshape(x, T, C*F); err != nil {
		return nil, err
	}
	return m.SubOut.Forward(x)
}

// depthwiseStride2 is a depthwise k×k convolution with stride 2 and
// padding (k-1)/2 on (1, C, H, W), one broadcast multiply per tap: the
// zero-padded input is viewed as (C, H'/2, 2, W'/2, 2) so tap (ky, kx)
// reads rows 2·oy+ky as (pair oy+ky/2, parity ky%2).
func depthwiseStride2(x *tensor.Tensor, taps []*tensor.Tensor, bias *tensor.Tensor, k int) (*tensor.Tensor, error) {
	C, H, W := x.Dim(1), x.Dim(2), x.Dim(3)
	p := (k - 1) / 2
	OH, OW := (H+2*p-k)/2+1, (W+2*p-k)/2+1
	PH, PW := OH+(k-1)/2, OW+(k-1)/2 // pairs
	x, err := autograd.Reshape(x, C, H, W)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Pad(x, 1, p, 2*PH-H-p); err != nil {
		return nil, err
	}
	if x, err = ops.Pad(x, 2, p, 2*PW-W-p); err != nil {
		return nil, err
	}
	if x, err = autograd.Reshape(x, C, PH, 2, PW, 2); err != nil {
		return nil, err
	}
	var acc *tensor.Tensor
	for ky := range k {
		for kx := range k {
			v, err := x.Narrow(1, ky/2, OH)
			if err == nil {
				v, err = v.Narrow(2, ky%2, 1)
			}
			if err == nil {
				v, err = v.Narrow(3, kx/2, OW)
			}
			if err == nil {
				v, err = v.Narrow(4, kx%2, 1)
			}
			if err == nil {
				v, err = v.Contiguous()
			}
			if err == nil {
				v, err = v.Reshape(C, OH, OW)
			}
			if err == nil {
				v, err = ops.Mul(v, taps[ky*k+kx])
			}
			if err == nil && acc != nil {
				v, err = ops.Add(acc, v)
			}
			if err != nil {
				return nil, err
			}
			acc = v
		}
	}
	if bias != nil {
		if acc, err = ops.Add(acc, bias); err != nil {
			return nil, err
		}
	}
	return autograd.Reshape(acc, 1, C, OH, OW)
}

// relPositions is the (2T-1, D) relative position table for positions
// T-1 … -(T-1), sin and cos interleaved (transformers'
// ParakeetEncoderRelPositionalEncoding, NeMo's RelPositionalEncoding).
func relPositions(T, D int, dev device.Device) (*tensor.Tensor, error) {
	return conformerPositions(T-1, 2*T-1, D, dev)
}

// conformerPositions is the (n, D) table for positions top, top-1, …,
// top-n+1.
func conformerPositions(top, n, D int, dev device.Device) (*tensor.Tensor, error) {
	data := make([]float32, n*D)
	inv := make([]float32, D/2)
	for i := range D / 2 {
		inv[i] = float32(1 / math.Pow(10000, float64(2*i)/float64(D)))
	}
	for r := range n {
		pos := float32(top - r)
		for i := range D / 2 {
			a := float64(pos * inv[i]) // F32 product, as the reference
			data[r*D+2*i] = float32(math.Sin(a))
			data[r*D+2*i+1] = float32(math.Cos(a))
		}
	}
	return tensor.New(data, []int{n, D}, dev)
}

// block is one Conformer layer on (T, D).
func (m *Conformer) block(l *conformerLayer, x, pos *tensor.Tensor, la *localAttn) (*tensor.Tensor, error) {
	half := func(x *tensor.Tensor, norm *nn.LayerNorm, a, b *nn.Linear) (*tensor.Tensor, error) {
		h, err := norm.Forward(x)
		if err != nil {
			return nil, err
		}
		if h, err = a.Forward(h); err != nil {
			return nil, err
		}
		if h, err = ops.SiLU(h); err != nil {
			return nil, err
		}
		if h, err = b.Forward(h); err != nil {
			return nil, err
		}
		if h, err = ops.Affine(h, 0.5, 0); err != nil {
			return nil, err
		}
		return ops.Add(x, h)
	}
	x, err := half(x, l.NormFF1, l.FF1a, l.FF1b)
	if err != nil {
		return nil, err
	}
	h, err := l.NormAttn.Forward(x)
	if err != nil {
		return nil, err
	}
	if la.w > 0 {
		h, err = m.attendLocal(l, h, pos, la)
	} else {
		h, err = m.attend(l, h, pos)
	}
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, h); err != nil {
		return nil, err
	}
	if h, err = l.NormConv.Forward(x); err != nil {
		return nil, err
	}
	if h, err = m.convModule(l, h); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, h); err != nil {
		return nil, err
	}
	if x, err = half(x, l.NormFF2, l.FF2a, l.FF2b); err != nil {
		return nil, err
	}
	return l.NormOut.Forward(x)
}

// attend is relative-position multi-head self-attention on (T, D):
// softmax(((q+u)·kᵀ + relshift((q+v)·pᵀ)) / √hd) · v.
func (m *Conformer) attend(l *conformerLayer, x, pos *tensor.Tensor) (*tensor.Tensor, error) {
	T, D, H := x.Dim(0), m.Cfg.Hidden, m.Cfg.Heads
	HD := D / H
	heads := func(lin *nn.Linear, in *tensor.Tensor, rows int) (*tensor.Tensor, error) {
		y, err := lin.Forward(in)
		if err != nil {
			return nil, err
		}
		return headsForward(y, 1, rows, H, HD) // (1, H, rows, HD)
	}
	q, err := heads(l.Q, x, T)
	if err != nil {
		return nil, err
	}
	k, err := heads(l.K, x, T)
	if err != nil {
		return nil, err
	}
	v, err := heads(l.V, x, T)
	if err != nil {
		return nil, err
	}
	p, err := heads(l.Pos, pos, 2*T-1)
	if err != nil {
		return nil, err
	}
	if q, err = autograd.Reshape(q, H, T, HD); err != nil {
		return nil, err
	}
	qu, err := ops.Add(q, l.BiasU)
	if err != nil {
		return nil, err
	}
	qv, err := ops.Add(q, l.BiasV)
	if err != nil {
		return nil, err
	}
	kT, err := transposeLast(k, H, T, HD)
	if err != nil {
		return nil, err
	}
	pT, err := transposeLast(p, H, 2*T-1, HD)
	if err != nil {
		return nil, err
	}
	ac, err := autograd.MatMul(qu, kT) // (H, T, T)
	if err != nil {
		return nil, err
	}
	bd, err := autograd.MatMul(qv, pT) // (H, T, 2T-1)
	if err != nil {
		return nil, err
	}
	if bd, err = relShift(bd, H, T); err != nil {
		return nil, err
	}
	s, err := ops.Add(ac, bd)
	if err != nil {
		return nil, err
	}
	if s, err = ops.Mul(s, m.scale); err != nil {
		return nil, err
	}
	if s, err = ops.Softmax(s, -1); err != nil {
		return nil, err
	}
	if v, err = autograd.Reshape(v, H, T, HD); err != nil {
		return nil, err
	}
	ctx, err := autograd.MatMul(s, v) // (H, T, HD)
	if err != nil {
		return nil, err
	}
	if ctx, err = autograd.Permute(ctx, 1, 0, 2); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Contiguous(ctx); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Reshape(ctx, T, D); err != nil {
		return nil, err
	}
	return l.O.Forward(ctx)
}

// localAttnBlock, when > 0, sets attendLocal's query block (2w
// otherwise); tests use it to cut the audio into many blocks.
var localAttnBlock int

// localAttn is the state of local attention over one Encode: the context
// w on either side and the masks of the query blocks, by shape.
type localAttn struct {
	w     int
	masks map[[3]int]*tensor.Tensor
}

// mask is the additive (1, n, m) mask of a block of n queries over a
// window of m keys starting w - off frames before the block: key jj of
// query ii is at row off + jj - ii of the position table, kept when within
// 0 … 2w.
func (la *localAttn) mask(n, m, off int, dev device.Device) (*tensor.Tensor, error) {
	key := [3]int{n, m, off}
	if t, ok := la.masks[key]; ok {
		return t, nil
	}
	v := make([]float32, n*m)
	for ii := range n {
		for jj := range m {
			if r := off + jj - ii; r < 0 || r > 2*la.w {
				v[ii*m+jj] = -1e30
			}
		}
	}
	t, err := tensor.New(v, []int{1, n, m}, dev)
	if err != nil {
		return nil, err
	}
	if la.masks == nil {
		la.masks = map[[3]int]*tensor.Tensor{}
	}
	la.masks[key] = t
	return t, nil
}

// attendLocal is NeMo's RelPositionMultiHeadAttentionLongformer with
// att_context_size [w, w] and no global tokens on (T, D): query i attends
// to the keys max(0, i-w) … min(T-1, i+w) with the scores of attend
// (Transformer-XL with biases u and v), the relative position i-j taken
// from pos, the (2w+1, D) table for w … -w. NeMo computes it over
// overlapping chunks of 2w frames, keys beyond the band or the audio
// masked out; here queries go in blocks of 2w, each against its own key
// window, the position term skewed into place.
func (m *Conformer) attendLocal(l *conformerLayer, x, pos *tensor.Tensor, la *localAttn) (*tensor.Tensor, error) {
	T, D, H := x.Dim(0), m.Cfg.Hidden, m.Cfg.Heads
	HD, w := D/H, la.w
	W := 2*w + 1
	heads := func(lin *nn.Linear, in *tensor.Tensor, rows int) (*tensor.Tensor, error) {
		y, err := lin.Forward(in)
		if err != nil {
			return nil, err
		}
		if y, err = headsForward(y, 1, rows, H, HD); err != nil {
			return nil, err
		}
		return autograd.Reshape(y, H, rows, HD)
	}
	q, err := heads(l.Q, x, T)
	if err != nil {
		return nil, err
	}
	k, err := heads(l.K, x, T)
	if err != nil {
		return nil, err
	}
	v, err := heads(l.V, x, T)
	if err != nil {
		return nil, err
	}
	p, err := heads(l.Pos, pos, W)
	if err != nil {
		return nil, err
	}
	qu, err := ops.Add(q, l.BiasU)
	if err != nil {
		return nil, err
	}
	qv, err := ops.Add(q, l.BiasV)
	if err != nil {
		return nil, err
	}
	kT, err := transposeLast(k, H, T, HD) // (H, HD, T)
	if err != nil {
		return nil, err
	}
	pT, err := transposeLast(p, H, W, HD) // (H, HD, 2w+1)
	if err != nil {
		return nil, err
	}
	C := 2 * w
	if localAttnBlock > 0 {
		C = localAttnBlock
	}
	var outs []*tensor.Tensor
	for a := 0; a < T; a += C {
		n := min(C, T-a)
		ka, kb := max(0, a-w), min(T, a+n+w)
		mw, off := kb-ka, max(0, a-w)-a+w
		quB, err := narrowContig(qu, 1, a, n)
		if err != nil {
			return nil, err
		}
		qvB, err := narrowContig(qv, 1, a, n)
		if err != nil {
			return nil, err
		}
		kw, err := narrowContig(kT, 2, ka, mw)
		if err != nil {
			return nil, err
		}
		vw, err := narrowContig(v, 1, ka, mw)
		if err != nil {
			return nil, err
		}
		ac, err := autograd.MatMul(quB, kw) // (H, n, mw)
		if err != nil {
			return nil, err
		}
		bd, err := autograd.MatMul(qvB, pT) // (H, n, 2w+1): row r is the relative position w - r
		if err != nil {
			return nil, err
		}
		// Skew: out[ii][jj] = bd[ii][off+jj-ii]. Pad each row to Wd = 2w+1+n
		// columns, flatten, shift by off and read rows of Wd-1.
		Wd := W + n
		if bd, err = ops.Pad(bd, 2, 0, n); err != nil {
			return nil, err
		}
		if bd, err = autograd.Reshape(bd, H, n*Wd); err != nil {
			return nil, err
		}
		if bd, err = ops.Pad(bd, 1, 0, off); err != nil {
			return nil, err
		}
		if bd, err = narrowContig(bd, 1, off, n*(Wd-1)); err != nil {
			return nil, err
		}
		if bd, err = autograd.Reshape(bd, H, n, Wd-1); err != nil {
			return nil, err
		}
		if bd, err = narrowContig(bd, 2, 0, mw); err != nil {
			return nil, err
		}
		s, err := ops.Add(ac, bd)
		if err != nil {
			return nil, err
		}
		if s, err = ops.Mul(s, m.scale); err != nil {
			return nil, err
		}
		mask, err := la.mask(n, mw, off, m.dev)
		if err != nil {
			return nil, err
		}
		if s, err = ops.Add(s, mask); err != nil {
			return nil, err
		}
		if s, err = ops.Softmax(s, -1); err != nil {
			return nil, err
		}
		ctx, err := autograd.MatMul(s, vw) // (H, n, HD)
		if err != nil {
			return nil, err
		}
		outs = append(outs, ctx)
	}
	ctx := outs[0]
	if len(outs) > 1 {
		if ctx, err = ops.Concat(outs, 1); err != nil {
			return nil, err
		}
	}
	if ctx, err = autograd.Permute(ctx, 1, 0, 2); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Contiguous(ctx); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Reshape(ctx, T, D); err != nil {
		return nil, err
	}
	return l.O.Forward(ctx)
}

// transposeLast turns (1, H, N, HD) into a contiguous (H, HD, N).
func transposeLast(x *tensor.Tensor, H, N, HD int) (*tensor.Tensor, error) {
	x, err := autograd.Reshape(x, H, N, HD)
	if err != nil {
		return nil, err
	}
	if x, err = autograd.Transpose(x, 1, 2); err != nil {
		return nil, err
	}
	return autograd.Contiguous(x)
}

// relShift maps (H, T, 2T-1) scores over positions T-1 … -(T-1) to
// (H, T, T) with out[i][j] = in[i][T-1-i+j] (Transformer-XL's shift: pad
// one column on the left, view as (2T, T), drop the first row).
func relShift(x *tensor.Tensor, H, T int) (*tensor.Tensor, error) {
	x, err := ops.Pad(x, 2, 1, 0)
	if err != nil {
		return nil, err
	}
	if x, err = autograd.Reshape(x, H, 2*T, T); err != nil {
		return nil, err
	}
	if x, err = narrowContig(x, 1, 1, 2*T-1); err != nil {
		return nil, err
	}
	if x, err = autograd.Reshape(x, H, T, 2*T-1); err != nil {
		return nil, err
	}
	return narrowContig(x, 2, 0, T)
}

// convModule is pointwise conv → GLU → depthwise conv (+ folded
// BatchNorm) → SiLU → pointwise conv on (T, D).
func (m *Conformer) convModule(l *conformerLayer, x *tensor.Tensor) (*tensor.Tensor, error) {
	T, D := x.Dim(0), m.Cfg.Hidden
	h, err := l.PW1.Forward(x) // (T, 2D)
	if err != nil {
		return nil, err
	}
	a, err := narrowContig(h, 1, 0, D)
	if err != nil {
		return nil, err
	}
	g, err := narrowContig(h, 1, D, D)
	if err != nil {
		return nil, err
	}
	if g, err = ops.Sigmoid(g); err != nil {
		return nil, err
	}
	if h, err = ops.Mul(a, g); err != nil {
		return nil, err
	}
	K := len(l.DW)
	pad := (K - 1) / 2
	if h, err = ops.Pad(h, 0, pad, pad); err != nil {
		return nil, err
	}
	var acc *tensor.Tensor
	for j := range K {
		v, err := narrowContig(h, 0, j, T)
		if err != nil {
			return nil, err
		}
		if v, err = ops.Mul(v, l.DW[j]); err != nil {
			return nil, err
		}
		if acc != nil {
			if v, err = ops.Add(acc, v); err != nil {
				return nil, err
			}
		}
		acc = v
	}
	if acc, err = ops.Add(acc, l.DWB); err != nil {
		return nil, err
	}
	if acc, err = ops.SiLU(acc); err != nil {
		return nil, err
	}
	return l.PW2.Forward(acc)
}

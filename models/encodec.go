package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// EncodecRepo is Meta's 24 kHz EnCodec in transformers' layout.
const EncodecRepo = "facebook/encodec_24khz"

// EncodecConfig is transformers' EncodecConfig.
type EncodecConfig struct {
	TargetBandwidths  []float64 `json:"target_bandwidths"`
	SamplingRate      int       `json:"sampling_rate"`
	AudioChannels     int       `json:"audio_channels"`
	Normalize         bool      `json:"normalize"`
	ChunkLengthS      *float64  `json:"chunk_length_s"`
	Overlap           *float64  `json:"overlap"`
	HiddenSize        int       `json:"hidden_size"`
	NumFilters        int       `json:"num_filters"`
	NumResidualLayers int       `json:"num_residual_layers"`
	UpsamplingRatios  []int     `json:"upsampling_ratios"`
	NormType          string    `json:"norm_type"`
	KernelSize        int       `json:"kernel_size"`
	LastKernelSize    int       `json:"last_kernel_size"`
	ResidualKernel    int       `json:"residual_kernel_size"`
	DilationGrowth    int       `json:"dilation_growth_rate"`
	UseCausalConv     bool      `json:"use_causal_conv"`
	PadMode           string    `json:"pad_mode"`
	Compress          int       `json:"compress"`
	NumLSTMLayers     int       `json:"num_lstm_layers"`
	TrimRightRatio    float64   `json:"trim_right_ratio"`
	CodebookSize      int       `json:"codebook_size"`
	CodebookDim       int       `json:"codebook_dim"`
	UseConvShortcut   *bool     `json:"use_conv_shortcut"`
}

// defaults fills what transformers' EncodecConfig defaults when a
// config.json leaves it out.
func (c *EncodecConfig) defaults() {
	set := func(v *int, d int) {
		if *v == 0 {
			*v = d
		}
	}
	if len(c.TargetBandwidths) == 0 {
		c.TargetBandwidths = []float64{1.5, 3, 6, 12, 24}
	}
	set(&c.SamplingRate, 24000)
	set(&c.AudioChannels, 1)
	set(&c.HiddenSize, 128)
	set(&c.NumFilters, 32)
	set(&c.NumResidualLayers, 1)
	if len(c.UpsamplingRatios) == 0 {
		c.UpsamplingRatios = []int{8, 5, 4, 2}
	}
	if c.NormType == "" {
		c.NormType = "weight_norm"
	}
	set(&c.KernelSize, 7)
	set(&c.LastKernelSize, 7)
	set(&c.ResidualKernel, 3)
	set(&c.DilationGrowth, 2)
	if c.PadMode == "" {
		c.PadMode = "reflect"
	}
	set(&c.Compress, 2)
	set(&c.NumLSTMLayers, 2)
	if c.TrimRightRatio == 0 {
		c.TrimRightRatio = 1
	}
	set(&c.CodebookSize, 1024)
	set(&c.CodebookDim, c.HiddenSize)
	if c.UseConvShortcut == nil {
		t := true
		c.UseConvShortcut = &t
	}
}

// HopLength is the number of samples per code frame.
func (c EncodecConfig) HopLength() int {
	h := 1
	for _, r := range c.UpsamplingRatios {
		h *= r
	}
	return h
}

// FrameRate is ceil(sampling_rate / hop).
func (c EncodecConfig) FrameRate() int {
	return (c.SamplingRate + c.HopLength() - 1) / c.HopLength()
}

// ChunkLength is the chunk size in samples (0: the whole clip at once).
func (c EncodecConfig) ChunkLength() int {
	if c.ChunkLengthS == nil {
		return 0
	}
	return int(*c.ChunkLengthS * float64(c.SamplingRate))
}

// ChunkStride is the hop between chunks (0 without chunking).
func (c EncodecConfig) ChunkStride() int {
	if c.ChunkLengthS == nil || c.Overlap == nil {
		return 0
	}
	return max(1, int((1-*c.Overlap)*float64(c.ChunkLength())))
}

// Quantizers is the number of codebooks used at a bandwidth in kbps (0:
// the lowest target bandwidth).
func (c EncodecConfig) Quantizers(bandwidth float64) int {
	if bandwidth <= 0 {
		bandwidth = c.TargetBandwidths[0]
	}
	bits := math.Ceil(math.Log2(float64(c.CodebookSize)))
	return max(1, int(math.Floor(bandwidth*1000/(bits*float64(c.FrameRate())))))
}

// Encodec is Meta's EnCodec neural codec (transformers' EncodecModel):
// SEANet convolutional encoder and decoder with an LSTM at the bottleneck,
// causal or centred padded convolutions (weight norm or time group norm)
// and a residual vector quantizer with Euclidean codebooks. The 48 kHz
// model also normalizes each chunk's loudness and overlap-adds chunks.
type Encodec struct {
	Cfg EncodecConfig
	dev device.Device

	enc []encodecLayer
	dec []encodecLayer
	cb  [][]float32 // per quantizer (K, D), host
}

// encodecLayer is one entry of the encoder's or decoder's layer list.
type encodecLayer interface {
	forward(x *tensor.Tensor) (*tensor.Tensor, error)
}

type encodecELU struct{}

func (encodecELU) forward(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.ELU(x, 1) }

// encodecConv is EncodecConv1d: pad (reflect or zeros; causal on the left,
// otherwise split) so the frames tile the input, convolve, group-norm.
type encodecConv struct {
	conv      *kConv
	crop      int // dilated: kConv pads "same"; the valid part starts here
	k, stride int // effective kernel (dilation included)
	causal    bool
	reflect   bool
	gnG, gnB  *tensor.Tensor // time_group_norm affine or nil
}

func (c *encodecConv) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	L := x.Dim(2)
	total := c.k - c.stride
	frames := int(math.Ceil(float64(L-c.k+total)/float64(c.stride)+1)) - 1
	extra := frames*c.stride + c.k - total - L
	left, right := total, extra
	if !c.causal {
		r := total / 2
		left, right = total-r, r+extra
	}
	x, err := encodecPad(x, left, right, c.reflect)
	if err != nil {
		return nil, err
	}
	y, err := c.conv.forward(x)
	if err != nil {
		return nil, err
	}
	if c.crop > 0 {
		if y, err = y.Narrow(2, c.crop, x.Dim(2)-(c.k-1)); err != nil {
			return nil, err
		}
		if y, err = contig(y); err != nil {
			return nil, err
		}
	}
	if c.gnG == nil {
		return y, nil
	}
	return encodecGroupNorm(y, c.gnG, c.gnB)
}

// encodecGroupNorm is GroupNorm(1, C) on (1, C, L).
func encodecGroupNorm(y, g, b *tensor.Tensor) (*tensor.Tensor, error) {
	C, L := y.Dim(1), y.Dim(2)
	y4, err := y.Reshape(1, C, 1, L)
	if err != nil {
		return nil, err
	}
	if y4, err = ops.GroupNorm(y4, g, b, 1, 1e-5); err != nil {
		return nil, err
	}
	return y4.Reshape(1, C, L)
}

// encodecPad pads the last axis of (1, C, L) with zeros or by reflection
// (_pad1d: a clip shorter than the padding is zero-extended first).
func encodecPad(x *tensor.Tensor, left, right int, reflect bool) (*tensor.Tensor, error) {
	if left == 0 && right == 0 {
		return x, nil
	}
	x, err := contig(x)
	if err != nil {
		return nil, err
	}
	if !reflect {
		return ops.Pad(x, 2, left, right)
	}
	L := x.Dim(2)
	extra := 0
	if mp := max(left, right); L <= mp {
		extra = mp - L + 1
		if x, err = ops.Pad(x, 2, 0, extra); err != nil {
			return nil, err
		}
		L += extra
	}
	parts := make([]*tensor.Tensor, 0, left+right+1)
	col := func(i int) error {
		v, err := x.Narrow(2, i, 1)
		if err != nil {
			return err
		}
		parts = append(parts, v)
		return nil
	}
	for i := left; i >= 1; i-- {
		if err := col(i); err != nil {
			return nil, err
		}
	}
	parts = append(parts, x)
	for i := 1; i <= right; i++ {
		if err := col(L - 1 - i); err != nil {
			return nil, err
		}
	}
	y, err := ops.Concat(parts, 2)
	if err != nil {
		return nil, err
	}
	if extra > 0 {
		if y, err = y.Narrow(2, 0, y.Dim(2)-extra); err != nil {
			return nil, err
		}
		return contig(y)
	}
	return y, nil
}

// encodecConvT is EncodecConvTranspose1d: the full transposed convolution
// then a fixed trim (causal: right by trim_right_ratio; else split).
type encodecConvT struct {
	conv        *kConvT
	left, right int
	gnG, gnB    *tensor.Tensor
}

func (c *encodecConvT) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := c.conv.forward(x)
	if err != nil {
		return nil, err
	}
	if c.gnG != nil {
		if y, err = encodecGroupNorm(y, c.gnG, c.gnB); err != nil {
			return nil, err
		}
	}
	if y, err = y.Narrow(2, c.left, y.Dim(2)-c.left-c.right); err != nil {
		return nil, err
	}
	return contig(y)
}

type encodecResnet struct {
	elu      encodecELU
	c1, c2   *encodecConv
	shortcut *encodecConv // nil: identity
}

func (r *encodecResnet) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := r.elu.forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = r.c1.forward(h); err != nil {
		return nil, err
	}
	if h, err = r.elu.forward(h); err != nil {
		return nil, err
	}
	if h, err = r.c2.forward(h); err != nil {
		return nil, err
	}
	s := x
	if r.shortcut != nil {
		if s, err = r.shortcut.forward(x); err != nil {
			return nil, err
		}
	}
	return ops.Add(s, h)
}

// encodecLSTM is a stacked unidirectional torch LSTM over the frames with
// a residual connection: input projections on the device, recurrences on
// the host.
type encodecLSTM struct {
	layers []encodecLSTMLayer
	dev    device.Device
}

type encodecLSTMLayer struct {
	wih  *tensor.Tensor // (In, 4H)
	bias []float32      // b_ih + b_hh (4H)
	whh  []float32      // (4H, H)
	H    int
}

func (l *encodecLSTM) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	C, T := x.Dim(1), x.Dim(2)
	h, err := transposeC(x)
	if err != nil {
		return nil, err
	}
	if h, err = h.Reshape(T, C); err != nil {
		return nil, err
	}
	in := h
	for _, ly := range l.layers {
		g, err := ops.MatMul(in, ly.wih)
		if err != nil {
			return nil, err
		}
		gates, err := kHost(g)
		if err != nil {
			return nil, err
		}
		H := ly.H
		out := make([]float32, T*H)
		hs, cs, z := make([]float32, H), make([]float32, H), make([]float32, 4*H)
		for t := range T {
			for r := range 4 * H {
				w := ly.whh[r*H : (r+1)*H]
				acc := gates[t*4*H+r] + ly.bias[r]
				for k, hv := range hs {
					acc += w[k] * hv
				}
				z[r] = acc
			}
			for k := range H {
				i := kSigmoid(z[k])
				f := kSigmoid(z[H+k])
				gg := float32(math.Tanh(float64(z[2*H+k])))
				o := kSigmoid(z[3*H+k])
				cs[k] = f*cs[k] + i*gg
				hs[k] = o * float32(math.Tanh(float64(cs[k])))
			}
			copy(out[t*H:(t+1)*H], hs)
		}
		if in, err = tensor.New(out, []int{T, H}, l.dev); err != nil {
			return nil, err
		}
	}
	y, err := ops.Add(in, h)
	if err != nil {
		return nil, err
	}
	if y, err = transposeC(y); err != nil {
		return nil, err
	}
	return y.Reshape(1, C, T)
}

// LoadEncodec loads a transformers EnCodec checkpoint (config.json and
// model.safetensors) from a Hub repo or a folder.
func LoadEncodec(repo string, dev device.Device) (*Encodec, error) {
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	var cfg EncodecConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("encodec config: %w", err)
	}
	w, err := repoFile(repo, "model.safetensors")
	if err != nil {
		return nil, err
	}
	hf, _, err := safetensors.LoadFiles([]string{w}, device.CPU())
	if err != nil {
		return nil, err
	}
	return LoadEncodecTensors(cfg, hf, dev)
}

// LoadEncodecTensors builds the codec from an EncodecModel state dict.
func LoadEncodecTensors(cfg EncodecConfig, hf map[string]*tensor.Tensor, dev device.Device) (*Encodec, error) {
	cfg.defaults()
	switch {
	case cfg.NormType != "weight_norm" && cfg.NormType != "time_group_norm":
		return nil, fmt.Errorf("encodec: norm_type %q", cfg.NormType)
	case cfg.PadMode != "reflect" && cfg.PadMode != "constant" && cfg.PadMode != "zero":
		return nil, fmt.Errorf("encodec: pad_mode %q", cfg.PadMode)
	}
	renameWeightNorm(hf)
	l := &kokoroLoader{hf: hf, dev: dev}
	m := &Encodec{Cfg: cfg, dev: dev}
	gn := func(p string) (*tensor.Tensor, *tensor.Tensor, error) {
		if cfg.NormType != "time_group_norm" {
			return nil, nil, nil
		}
		g, err := l.tensor(p + "norm.weight")
		if err != nil {
			return nil, nil, err
		}
		b, err := l.tensor(p + "norm.bias")
		return g, b, err
	}
	conv := func(p string, stride, dil int) (*encodecConv, error) {
		w, d, err := l.weight(p + "conv.")
		if err != nil {
			return nil, err
		}
		k := d[2]
		c := &encodecConv{k: (k-1)*dil + 1, stride: stride, causal: cfg.UseCausalConv, reflect: cfg.PadMode == "reflect"}
		pad := 0
		if dil > 1 {
			if stride != 1 || k%2 == 0 {
				return nil, fmt.Errorf("encodec: %s: dilated convolutions need stride 1 and an odd kernel", p)
			}
			pad = dil * (k - 1) / 2
			c.crop = pad
		}
		b, _, err := l.host(p + "conv.bias")
		if err != nil {
			return nil, err
		}
		if c.conv, err = l.newConv(w, b, d[0], d[1], k, stride, pad, dil); err != nil {
			return nil, err
		}
		if c.gnG, c.gnB, err = gn(p); err != nil {
			return nil, err
		}
		return c, nil
	}
	resnet := func(p string, j int) (*encodecResnet, error) {
		r := &encodecResnet{}
		var err error
		if r.c1, err = conv(p+"block.1.", 1, ipow(cfg.DilationGrowth, j)); err != nil {
			return nil, err
		}
		if r.c2, err = conv(p+"block.3.", 1, 1); err != nil {
			return nil, err
		}
		if *cfg.UseConvShortcut {
			if r.shortcut, err = conv(p+"shortcut.", 1, 1); err != nil {
				return nil, err
			}
		}
		return r, nil
	}
	lstm := func(p string) (*encodecLSTM, error) {
		ls := &encodecLSTM{dev: dev}
		for k := range cfg.NumLSTMLayers {
			s := strconv.Itoa(k)
			wih, d, err := l.host(p + "lstm.weight_ih_l" + s)
			if err != nil {
				return nil, err
			}
			G, in := d[0], d[1]
			ly := encodecLSTMLayer{H: G / 4}
			wt := make([]float32, len(wih))
			for g := range G {
				for i := range in {
					wt[i*G+g] = wih[g*in+i]
				}
			}
			if ly.wih, err = l.up(wt, in, G); err != nil {
				return nil, err
			}
			if ly.whh, _, err = l.host(p + "lstm.weight_hh_l" + s); err != nil {
				return nil, err
			}
			bi, _, err := l.host(p + "lstm.bias_ih_l" + s)
			if err != nil {
				return nil, err
			}
			bh, _, err := l.host(p + "lstm.bias_hh_l" + s)
			if err != nil {
				return nil, err
			}
			ly.bias = make([]float32, G)
			for g := range G {
				ly.bias[g] = bi[g] + bh[g]
			}
			ls.layers = append(ls.layers, ly)
		}
		return ls, nil
	}
	name := func(part string, i int) string { return part + ".layers." + strconv.Itoa(i) + "." }
	// Encoder.
	i := 0
	c, err := conv(name("encoder", i), 1, 1)
	if err != nil {
		return nil, err
	}
	m.enc = append(m.enc, c)
	i++
	for r := len(cfg.UpsamplingRatios) - 1; r >= 0; r-- {
		ratio := cfg.UpsamplingRatios[r]
		for j := range cfg.NumResidualLayers {
			b, err := resnet(name("encoder", i), j)
			if err != nil {
				return nil, err
			}
			m.enc = append(m.enc, b)
			i++
		}
		m.enc = append(m.enc, encodecELU{})
		i++
		if c, err = conv(name("encoder", i), ratio, 1); err != nil {
			return nil, err
		}
		m.enc = append(m.enc, c)
		i++
	}
	ls, err := lstm(name("encoder", i))
	if err != nil {
		return nil, err
	}
	m.enc = append(m.enc, ls, encodecELU{})
	i += 2
	if c, err = conv(name("encoder", i), 1, 1); err != nil {
		return nil, err
	}
	m.enc = append(m.enc, c)
	// Decoder.
	if c, err = conv(name("decoder", 0), 1, 1); err != nil {
		return nil, err
	}
	if ls, err = lstm(name("decoder", 1)); err != nil {
		return nil, err
	}
	m.dec = append(m.dec, c, ls)
	i = 2
	for _, ratio := range cfg.UpsamplingRatios {
		m.dec = append(m.dec, encodecELU{})
		i++
		p := name("decoder", i)
		ct, err := l.convT(p+"conv.", ratio, 0, 0)
		if err != nil {
			return nil, err
		}
		total := 2*ratio - ratio
		right := total / 2
		if cfg.UseCausalConv {
			right = int(math.Ceil(float64(total) * cfg.TrimRightRatio))
		}
		t := &encodecConvT{conv: ct, left: total - right, right: right}
		if t.gnG, t.gnB, err = gn(p); err != nil {
			return nil, err
		}
		m.dec = append(m.dec, t)
		i++
		for j := range cfg.NumResidualLayers {
			b, err := resnet(name("decoder", i), j)
			if err != nil {
				return nil, err
			}
			m.dec = append(m.dec, b)
			i++
		}
	}
	m.dec = append(m.dec, encodecELU{})
	i++
	if c, err = conv(name("decoder", i), 1, 1); err != nil {
		return nil, err
	}
	m.dec = append(m.dec, c)
	// Quantizer: as many codebooks as the highest bandwidth uses.
	for q := range cfg.Quantizers(cfg.TargetBandwidths[len(cfg.TargetBandwidths)-1]) {
		e, d, err := l.host("quantizer.layers." + strconv.Itoa(q) + ".codebook.embed")
		if err != nil {
			return nil, err
		}
		if len(d) != 2 || d[0] != cfg.CodebookSize || d[1] != cfg.CodebookDim {
			return nil, fmt.Errorf("encodec: codebook %d is %v", q, d)
		}
		m.cb = append(m.cb, e)
	}
	return m, nil
}

func ipow(b, e int) int {
	r := 1
	for range e {
		r *= b
	}
	return r
}

// EncodecCodes is what Encode returns: per chunk (one without chunking)
// the codes (quantizer, frame), the chunk's loudness scale (normalizing
// models) and how many frames of the last chunk are padding.
type EncodecCodes struct {
	Frames [][][]int
	Scales []float32
	Pad    int
}

// Embeddings runs the encoder on one chunk (channel-major samples, each
// channel of the same length): (1, hidden, T).
func (m *Encodec) Embeddings(chunk [][]float32) (*tensor.Tensor, error) {
	C := len(chunk)
	if C != m.Cfg.AudioChannels {
		return nil, fmt.Errorf("encodec: %d channels, want %d", C, m.Cfg.AudioChannels)
	}
	L := len(chunk[0])
	buf := make([]float32, 0, C*L)
	for _, ch := range chunk {
		if len(ch) != L {
			return nil, fmt.Errorf("encodec: channels differ in length")
		}
		buf = append(buf, ch...)
	}
	x, err := tensor.New(buf, []int{1, C, L}, m.dev)
	if err != nil {
		return nil, err
	}
	for _, ly := range m.enc {
		if x, err = ly.forward(x); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// Encode turns channel-major samples at Cfg.SamplingRate into codes at a
// bandwidth in kbps (0: the lowest target).
func (m *Encodec) Encode(audio [][]float32, bandwidth float64) (*EncodecCodes, error) {
	if len(audio) == 0 || len(audio[0]) == 0 {
		return nil, fmt.Errorf("encodec: no samples")
	}
	if bandwidth <= 0 {
		bandwidth = m.Cfg.TargetBandwidths[0]
	}
	ok := false
	for _, b := range m.Cfg.TargetBandwidths {
		ok = ok || b == bandwidth
	}
	if !ok {
		return nil, fmt.Errorf("encodec: bandwidth %g not in %v", bandwidth, m.Cfg.TargetBandwidths)
	}
	nq := m.Cfg.Quantizers(bandwidth)
	L := len(audio[0])
	chunk, stride := m.Cfg.ChunkLength(), m.Cfg.ChunkStride()
	if chunk == 0 {
		chunk, stride = L, L
	} else if stride == 0 {
		stride = chunk
	}
	out := &EncodecCodes{}
	for off := 0; off < L; off += stride {
		end := min(off+chunk, L)
		frame := make([][]float32, len(audio))
		for c := range audio {
			frame[c] = append([]float32(nil), audio[c][off:end]...)
		}
		if m.Cfg.Normalize {
			var ss float64
			n := end - off
			for t := range n {
				var mono float32
				for c := range frame {
					mono += frame[c][t]
				}
				mono /= float32(len(frame))
				ss += float64(mono) * float64(mono)
			}
			scale := float32(math.Sqrt(ss/float64(n))) + 1e-8
			for c := range frame {
				for t := range frame[c] {
					frame[c][t] /= scale
				}
			}
			out.Scales = append(out.Scales, scale)
		}
		emb, err := m.Embeddings(frame)
		if err != nil {
			return nil, err
		}
		codes, err := m.Quantize(emb, nq)
		if err != nil {
			return nil, err
		}
		out.Frames = append(out.Frames, codes)
	}
	// The last chunk's codes are zero-padded to the others' length (Pad
	// says by how much), as EncodecModel.encode stacks them.
	first, last := out.Frames[0], out.Frames[len(out.Frames)-1]
	if out.Pad = len(first[0]) - len(last[0]); out.Pad > 0 {
		for q := range last {
			last[q] = append(last[q], make([]int, out.Pad)...)
		}
	}
	return out, nil
}

// Quantize runs the residual quantizer with nq codebooks on embeddings
// (1, D, T): codes (nq, T).
func (m *Encodec) Quantize(emb *tensor.Tensor, nq int) ([][]int, error) {
	if nq > len(m.cb) {
		return nil, fmt.Errorf("encodec: %d quantizers, the model has %d", nq, len(m.cb))
	}
	D, T := emb.Dim(1), emb.Dim(2)
	res, err := kHost(emb)
	if err != nil {
		return nil, err
	}
	K := m.Cfg.CodebookSize
	codes := make([][]int, nq)
	x := make([]float64, D)
	for q := range nq {
		cb := m.cb[q]
		norms := make([]float64, K)
		for k := range K {
			for d := range D {
				norms[k] += float64(cb[k*D+d]) * float64(cb[k*D+d])
			}
		}
		codes[q] = make([]int, T)
		for t := range T {
			for d := range D {
				x[d] = float64(res[d*T+t])
			}
			best, bi := math.Inf(1), 0
			for k := range K {
				var dot float64
				for d := range D {
					dot += x[d] * float64(cb[k*D+d])
				}
				if dist := norms[k] - 2*dot; dist < best {
					best, bi = dist, k
				}
			}
			codes[q][t] = bi
			for d := range D {
				res[d*T+t] -= cb[bi*D+d]
			}
		}
	}
	return codes, nil
}

// decodeFrame decodes one chunk's codes (nq, T) into (channels, samples).
func (m *Encodec) decodeFrame(codes [][]int, scale float32) ([][]float32, error) {
	D, T := m.Cfg.CodebookDim, len(codes[0])
	z := make([]float32, D*T)
	for q, row := range codes {
		if q >= len(m.cb) || len(row) != T {
			return nil, fmt.Errorf("encodec: bad codes (quantizer %d, %d frames)", q, len(row))
		}
		for t, k := range row {
			if k < 0 || k >= m.Cfg.CodebookSize {
				return nil, fmt.Errorf("encodec: code %d outside the codebook", k)
			}
			for d := range D {
				z[d*T+t] += m.cb[q][k*D+d]
			}
		}
	}
	x, err := tensor.New(z, []int{1, D, T}, m.dev)
	if err != nil {
		return nil, err
	}
	for _, ly := range m.dec {
		if x, err = ly.forward(x); err != nil {
			return nil, err
		}
	}
	v, err := kHost(x)
	if err != nil {
		return nil, err
	}
	C, n := x.Dim(1), x.Dim(2)
	out := make([][]float32, C)
	for c := range C {
		out[c] = v[c*n : (c+1)*n]
		if scale != 0 {
			for i := range out[c] {
				out[c][i] *= scale
			}
		}
	}
	return out, nil
}

// Decode turns codes back into channel-major samples (chunks overlap-added
// with linear fades, as EncodecModel.decode).
func (m *Encodec) Decode(codes *EncodecCodes) ([][]float32, error) {
	if len(codes.Frames) == 0 {
		return nil, fmt.Errorf("encodec: no codes")
	}
	var frames [][][]float32
	for i, f := range codes.Frames {
		if i == len(codes.Frames)-1 && codes.Pad > 0 {
			trim := make([][]int, len(f))
			for q := range f {
				trim[q] = f[q][:len(f[q])-codes.Pad]
			}
			f = trim
		}
		var scale float32
		if i < len(codes.Scales) {
			scale = codes.Scales[i]
		}
		a, err := m.decodeFrame(f, scale)
		if err != nil {
			return nil, err
		}
		frames = append(frames, a)
	}
	if m.Cfg.ChunkLength() == 0 {
		if len(frames) != 1 {
			return nil, fmt.Errorf("encodec: %d chunks for an unchunked model", len(frames))
		}
		return frames[0], nil
	}
	stride := max(m.Cfg.ChunkStride(), 1)
	if m.Cfg.ChunkStride() == 0 {
		stride = 1
	}
	return encodecOverlapAdd(frames, stride), nil
}

// encodecOverlapAdd is EncodecModel._linear_overlap_add: triangular
// weights peaking mid-chunk, normalized by their sum.
func encodecOverlapAdd(frames [][][]float32, stride int) [][]float32 {
	C := len(frames[0])
	fl := len(frames[0][0])
	total := stride*(len(frames)-1) + len(frames[len(frames)-1][0])
	w := make([]float32, fl)
	for i := range fl {
		t := float32(i+1) / float32(fl+1)
		w[i] = 0.5 - float32(math.Abs(float64(t-0.5)))
	}
	out := make([][]float32, C)
	for c := range out {
		out[c] = make([]float32, total)
	}
	sum := make([]float32, total)
	off := 0
	for _, f := range frames {
		n := len(f[0])
		for i := range n {
			for c := range C {
				out[c][off+i] += w[i] * f[c][i]
			}
			sum[off+i] += w[i]
		}
		off += stride
	}
	for c := range out {
		for i := range out[c] {
			out[c][i] /= sum[i]
		}
	}
	return out
}

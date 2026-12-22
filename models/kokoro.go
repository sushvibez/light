package models

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// KokoroConfig is hexgrad/Kokoro-82M's config.json (kokoro's KModel): a
// StyleTTS 2 text-to-speech model with an ALBERT ("PL-BERT") phoneme
// encoder, a prosody predictor (duration, F0 and energy), a CNN + LSTM text
// encoder and an iSTFTNet decoder producing 24 kHz audio.
type KokoroConfig struct {
	NToken     int            `json:"n_token"`
	HiddenDim  int            `json:"hidden_dim"`
	StyleDim   int            `json:"style_dim"`
	NLayer     int            `json:"n_layer"`
	MaxDur     int            `json:"max_dur"`
	TextKernel int            `json:"text_encoder_kernel_size"`
	Vocab      map[string]int `json:"vocab"`
	PLBert     struct {
		HiddenSize       int     `json:"hidden_size"`
		NumHeads         int     `json:"num_attention_heads"`
		IntermediateSize int     `json:"intermediate_size"`
		MaxPosition      int     `json:"max_position_embeddings"`
		NumLayers        int     `json:"num_hidden_layers"`
		EmbeddingSize    int     `json:"embedding_size"`  // ALBERT's default 128 when absent
		LayerNormEps     float64 `json:"layer_norm_eps"`  // 1e-12 when absent
		HiddenAct        string  `json:"hidden_act"`      // gelu_new when absent
		TypeVocabSize    int     `json:"type_vocab_size"` // 2 when absent
	} `json:"plbert"`
	ISTFTNet struct {
		UpsampleKernels  []int   `json:"upsample_kernel_sizes"`
		UpsampleRates    []int   `json:"upsample_rates"`
		Hop              int     `json:"gen_istft_hop_size"`
		NFFT             int     `json:"gen_istft_n_fft"`
		ResDilations     [][]int `json:"resblock_dilation_sizes"`
		ResKernels       []int   `json:"resblock_kernel_sizes"`
		UpsampleInitialC int     `json:"upsample_initial_channel"`
	} `json:"istftnet"`
}

// KokoroSampleRate is the output rate of every Kokoro voice.
const KokoroSampleRate = 24000

// KokoroMaxPhonemes is the longest phoneme string one forward pass takes
// (the 512-position ALBERT less the two boundary tokens).
const KokoroMaxPhonemes = 510

func (c *KokoroConfig) defaults() {
	if c.PLBert.EmbeddingSize == 0 {
		c.PLBert.EmbeddingSize = 128
	}
	if c.PLBert.LayerNormEps == 0 {
		c.PLBert.LayerNormEps = 1e-12
	}
	if c.PLBert.HiddenAct == "" {
		c.PLBert.HiddenAct = "gelu_new"
	}
	if c.PLBert.TypeVocabSize == 0 {
		c.PLBert.TypeVocabSize = 2
	}
}

// Kokoro is a loaded model. Synthesize turns phoneme ids and a 256-d style
// vector (a row of a voice pack) into audio.
//
// Everything with work in it runs as tensor ops on the model's device
// (CPU, WebGPU, CUDA). Four small steps run on the host: the LSTM
// recurrences (the input projections are device matmuls; the step-by-step
// 256-wide recurrences are dispatch-bound on a GPU), the duration rounding,
// the harmonic-plus-noise source (sine generator and STFT of the F0 curve)
// and the final 20-point inverse STFT.
type Kokoro struct {
	Cfg KokoroConfig
	dev device.Device

	bert        *kAlbert
	bertEncoder *kLinear

	// prosody predictor
	durEnc       []*kLSTM // DurationEncoder LSTMs (one per layer)
	durNorm      []*kLinear
	predLSTM     *kLSTM
	durationProj *kLinear
	shared       *kLSTM
	f0Blocks     []*kAdainResBlk
	nBlocks      []*kAdainResBlk
	f0Proj       *kConv
	nProj        *kConv

	// text encoder
	textEmb  *tensor.Tensor // (n_token, hidden)
	textCNN  []*kConv
	textLN   []*kLN
	textLSTM *kLSTM

	dec *kDecoder

	// Noise, when set, replaces the source's Gaussian noise: it returns n
	// standard-normal draws (tests feed the reference's values). Otherwise
	// Rand draws them.
	Noise func(n int) []float32
	Rand  *rand.Rand

	trace *kokoroTrace

	mu      sync.Mutex
	normOne map[int][2]*tensor.Tensor // cached LayerNorm gamma=1 / beta=0 by width
}

// kokoroTrace collects the intermediate stages (tests compare them with the
// reference).
type kokoroTrace struct {
	bert, d, f0, n, tEn []float32
	dur                 []int
	har                 []float32 // the source spectrogram
	harIn               []float32 // replaces the source spectrogram when set
}

// KokoroOutput is one synthesized utterance.
type KokoroOutput struct {
	Audio     []float32 // 24 kHz mono, [-1, 1] nominal
	Durations []int     // frames (600 samples each) per input id, boundary tokens included
}

func (m *Kokoro) ones(n int) (*tensor.Tensor, *tensor.Tensor, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if p, ok := m.normOne[n]; ok {
		return p[0], p[1], nil
	}
	g, err := tensor.Ones(dtype.F32, []int{n}, m.dev)
	if err != nil {
		return nil, nil, err
	}
	b, err := tensor.Zeros(dtype.F32, []int{n}, m.dev)
	if err != nil {
		return nil, nil, err
	}
	if m.normOne == nil {
		m.normOne = map[int][2]*tensor.Tensor{}
	}
	m.normOne[n] = [2]*tensor.Tensor{g, b}
	return g, b, nil
}

// normLast is a LayerNorm over the last axis without affine parameters
// (F.layer_norm without weight; InstanceNorm1d on a (1, C, L) tensor).
func (m *Kokoro) normLast(x *tensor.Tensor, eps float64) (*tensor.Tensor, error) {
	g, b, err := m.ones(x.Dim(-1))
	if err != nil {
		return nil, err
	}
	return ops.LayerNorm(x, g, b, eps)
}

// ---------------------------------------------------------------------------
// Building blocks

// kLinear is y = x·Wᵀ + b with Wᵀ stored (in, out).
type kLinear struct {
	wt, b *tensor.Tensor
}

func (l *kLinear) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	in := l.wt.Dim(0)
	dims := x.Shape().Dims()
	rows := x.NumElements() / in
	x2, err := contig(x)
	if err != nil {
		return nil, err
	}
	if x2, err = x2.Reshape(rows, in); err != nil {
		return nil, err
	}
	y, err := ops.MatMul(x2, l.wt)
	if err != nil {
		return nil, err
	}
	if l.b != nil {
		if y, err = ops.Add(y, l.b); err != nil {
			return nil, err
		}
	}
	dims[len(dims)-1] = l.wt.Dim(1)
	return y.Reshape(dims...)
}

// kLN is a LayerNorm with weights over the last axis.
type kLN struct {
	g, b *tensor.Tensor
	eps  float64
}

func (l *kLN) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := contig(x)
	if err != nil {
		return nil, err
	}
	return ops.LayerNorm(x, l.g, l.b, l.eps)
}

func contig(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.IsContiguous() {
		return x, nil
	}
	return x.Contiguous()
}

// transposeC swaps the last two axes of a rank-2 or rank-3 tensor into a
// contiguous result.
func transposeC(x *tensor.Tensor) (*tensor.Tensor, error) {
	t, err := x.Transpose(x.Rank()-2, x.Rank()-1)
	if err != nil {
		return nil, err
	}
	return t.Contiguous()
}

// kConv is a Conv1d (weight-norm folded at load) run as a Conv2d over a
// (1, C, 1, L) view. Dilated convolutions ("same" padding) split the
// sequence into its dilation residues, which become the batch of an
// undilated convolution.
//
// On WebGPU, whose Conv2d is a direct loop, stride-1 convolutions run as
// im2col (k shifted views concatenated) and one matmul per column tile.
type kConv struct {
	w, b                *tensor.Tensor // (Cout, Cin, 1, k), (Cout) or nil
	wcol, bcol          *tensor.Tensor // WebGPU: (Cout, k·Cin), (Cout, 1) or nil
	k, stride, pad, dil int
}

func (c *kConv) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := contig(x)
	if err != nil {
		return nil, err
	}
	if c.wcol != nil && c.stride == 1 {
		return c.im2col(x)
	}
	cin, L := x.Dim(1), x.Dim(2)
	cout := c.w.Dim(0)
	if c.dil <= 1 {
		x4, err := x.Reshape(1, cin, 1, L)
		if err != nil {
			return nil, err
		}
		y, err := ops.Conv2d(x4, c.w, c.b, [2]int{1, c.stride}, [2]int{0, c.pad})
		if err != nil {
			return nil, err
		}
		return y.Reshape(1, cout, y.Dim(3))
	}
	d := c.dil
	if c.stride != 1 || 2*c.pad != d*(c.k-1) {
		return nil, fmt.Errorf("kokoro: dilated conv needs stride 1 and same padding")
	}
	Lp := (L + d - 1) / d * d
	xp, err := ops.Pad(x, 2, c.pad, c.pad+Lp-L)
	if err != nil {
		return nil, err
	}
	M := (Lp + 2*c.pad) / d
	if xp, err = xp.Reshape(cin, M, d); err != nil {
		return nil, err
	}
	xr, err := xp.Permute(2, 0, 1)
	if err != nil {
		return nil, err
	}
	if xr, err = xr.Contiguous(); err != nil {
		return nil, err
	}
	if xr, err = xr.Reshape(d, cin, 1, M); err != nil {
		return nil, err
	}
	y, err := ops.Conv2d(xr, c.w, c.b, [2]int{1, 1}, [2]int{0, 0})
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(d, cout, Lp/d); err != nil {
		return nil, err
	}
	if y, err = y.Permute(1, 2, 0); err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	if y, err = y.Reshape(1, cout, Lp); err != nil {
		return nil, err
	}
	if Lp == L {
		return y, nil
	}
	if y, err = y.Narrow(2, 0, L); err != nil {
		return nil, err
	}
	return y.Contiguous()
}

// im2colBudget bounds one column tile (k·Cin × columns floats).
const im2colBudget = 1 << 24

func (c *kConv) im2col(x *tensor.Tensor) (*tensor.Tensor, error) {
	cin, L := x.Dim(1), x.Dim(2)
	d := max(c.dil, 1)
	lout := L + 2*c.pad - d*(c.k-1)
	tile := max(256, im2colBudget/(c.k*cin))
	var outs []*tensor.Tensor
	for t0 := 0; t0 < lout; t0 += tile {
		tn := min(tile, lout-t0)
		// The k dilated taps of columns t0.. in one gather (padding
		// included): (k·Cin, tn).
		cols, err := ops.Im2Col1d(x, c.k, d, c.pad, t0, tn)
		if err != nil {
			return nil, err
		}
		y, err := ops.MatMul(c.wcol, cols)
		if err != nil {
			return nil, err
		}
		if c.bcol != nil {
			if y, err = ops.Add(y, c.bcol); err != nil {
				return nil, err
			}
		}
		outs = append(outs, y)
	}
	y := outs[0]
	if len(outs) > 1 {
		var err error
		if y, err = ops.Concat(outs, 1); err != nil {
			return nil, err
		}
	}
	return y.Reshape(1, y.Dim(0), lout)
}

// kConvT is a ConvTranspose1d in polyphase form: the s output phases are
// s·Cout channels of one ordinary convolution over the input (each phase
// uses every s-th kernel tap), interleaved and cropped by the padding.
type kConvT struct {
	conv           *kConv // the phases: (s·Cout, Cin, 1, T), no padding
	cout, s, T     int
	k, pad, outPad int
}

func (c *kConvT) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := contig(x)
	if err != nil {
		return nil, err
	}
	L := x.Dim(2)
	xp, err := ops.Pad(x, 2, c.T-1, c.T-1)
	if err != nil {
		return nil, err
	}
	y, err := c.conv.forward(xp)
	if err != nil {
		return nil, err
	}
	Q := L + c.T - 1
	return interleavePhases(y, c.s, c.cout, Q, c.pad, (L-1)*c.s-2*c.pad+c.k+c.outPad)
}

// interleavePhases turns (s·C, Q) phase outputs into (1, C, Q·s) samples
// and keeps [start, start+n).
func interleavePhases(y *tensor.Tensor, s, C, Q, start, n int) (*tensor.Tensor, error) {
	y, err := y.Reshape(s, C, Q)
	if err != nil {
		return nil, err
	}
	if y, err = y.Permute(1, 2, 0); err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	if y, err = y.Reshape(1, C, Q*s); err != nil {
		return nil, err
	}
	if y, err = y.Narrow(2, start, n); err != nil {
		return nil, err
	}
	return y.Contiguous()
}

// kDWConvT is the depthwise (groups = channels) ConvTranspose1d of an
// upsampling AdainResBlk1d, as per-channel multiply-adds of shifted inputs.
type kDWConvT struct {
	taps             [][]*tensor.Tensor // [phase][u] (1, C, 1)
	b                *tensor.Tensor     // (1, C, 1)
	s, T, k, pad, op int
}

func (c *kDWConvT) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := contig(x)
	if err != nil {
		return nil, err
	}
	C, L := x.Dim(1), x.Dim(2)
	xp, err := ops.Pad(x, 2, c.T-1, c.T-1)
	if err != nil {
		return nil, err
	}
	Q := L + c.T - 1
	phases := make([]*tensor.Tensor, c.s)
	for r := 0; r < c.s; r++ {
		var acc *tensor.Tensor
		for u := 0; u < c.T; u++ {
			if c.taps[r][u] == nil {
				continue
			}
			v, err := xp.Narrow(2, u, Q)
			if err != nil {
				return nil, err
			}
			p, err := ops.Mul(v, c.taps[r][u])
			if err != nil {
				return nil, err
			}
			if acc == nil {
				acc = p
			} else if acc, err = ops.Add(acc, p); err != nil {
				return nil, err
			}
		}
		if acc == nil {
			if acc, err = tensor.Zeros(dtype.F32, []int{1, C, Q}, x.Device()); err != nil {
				return nil, err
			}
		}
		phases[r] = acc
	}
	y, err := interleaveLast(phases) // (1, C, Q·s)
	if err != nil {
		return nil, err
	}
	if y, err = y.Narrow(2, c.pad, (L-1)*c.s-2*c.pad+c.k+c.op); err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	return ops.Add(y, c.b)
}

// upsample2 is F.interpolate(scale_factor=2, mode="nearest") on (1, C, L).
func upsample2(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := contig(x)
	if err != nil {
		return nil, err
	}
	return interleaveLast([]*tensor.Tensor{x, x})
}

// interleaveLast turns s tensors (1, C, Q) into (1, C, Q·s) with element
// q·s + r from part r: the parts stacked in front, then one permuting
// copy. (A concatenation along a new unit last axis copies one element per
// region: on WebGPU ~0.6 s for 512 x 200.)
func interleaveLast(parts []*tensor.Tensor) (*tensor.Tensor, error) {
	C, Q := parts[0].Dim(1), parts[0].Dim(2)
	y, err := ops.Concat(parts, 0) // (s, C, Q)
	if err != nil {
		return nil, err
	}
	if y, err = y.Permute(1, 2, 0); err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	return y.Reshape(1, C, Q*len(parts))
}

// kAdaIN is AdaIN1d: an instance norm (affine weights when the checkpoint
// has them) scaled and shifted by the style: (1 + γ(s))·norm(x) + β(s).
type kAdaIN struct {
	fc     *kLinear
	nw, nb *tensor.Tensor // (1, C, 1) InstanceNorm affine, or nil
}

func (a *kAdaIN) forward(m *Kokoro, x, s *tensor.Tensor) (*tensor.Tensor, error) {
	C := x.Dim(1)
	h, err := a.fc.forward(s) // (1, 2C)
	if err != nil {
		return nil, err
	}
	gamma, err := h.Narrow(1, 0, C)
	if err != nil {
		return nil, err
	}
	if gamma, err = gamma.Contiguous(); err != nil {
		return nil, err
	}
	if gamma, err = gamma.Reshape(1, C, 1); err != nil {
		return nil, err
	}
	if gamma, err = ops.Affine(gamma, 1, 1); err != nil {
		return nil, err
	}
	beta, err := h.Narrow(1, C, C)
	if err != nil {
		return nil, err
	}
	if beta, err = beta.Contiguous(); err != nil {
		return nil, err
	}
	if beta, err = beta.Reshape(1, C, 1); err != nil {
		return nil, err
	}
	xc, err := contig(x)
	if err != nil {
		return nil, err
	}
	n, err := m.normLast(xc, 1e-5)
	if err != nil {
		return nil, err
	}
	if a.nw != nil {
		if n, err = ops.Mul(n, a.nw); err != nil {
			return nil, err
		}
		if n, err = ops.Add(n, a.nb); err != nil {
			return nil, err
		}
	}
	if n, err = ops.Mul(n, gamma); err != nil {
		return nil, err
	}
	return ops.Add(n, beta)
}

// kAdainResBlk is AdainResBlk1d (prosody predictor and decoder).
type kAdainResBlk struct {
	conv1, conv2 *kConv
	norm1, norm2 *kAdaIN
	conv1x1      *kConv    // learned shortcut, or nil
	pool         *kDWConvT // upsampling, or nil
}

func (b *kAdainResBlk) forward(m *Kokoro, x, s *tensor.Tensor) (*tensor.Tensor, error) {
	r, err := b.norm1.forward(m, x, s)
	if err != nil {
		return nil, err
	}
	if r, err = ops.LeakyReLU(r, 0.2); err != nil {
		return nil, err
	}
	if b.pool != nil {
		if r, err = b.pool.forward(r); err != nil {
			return nil, err
		}
	}
	if r, err = b.conv1.forward(r); err != nil {
		return nil, err
	}
	if r, err = b.norm2.forward(m, r, s); err != nil {
		return nil, err
	}
	if r, err = ops.LeakyReLU(r, 0.2); err != nil {
		return nil, err
	}
	if r, err = b.conv2.forward(r); err != nil {
		return nil, err
	}
	sc := x
	if b.pool != nil {
		if sc, err = upsample2(sc); err != nil {
			return nil, err
		}
	}
	if b.conv1x1 != nil {
		if sc, err = b.conv1x1.forward(sc); err != nil {
			return nil, err
		}
	}
	y, err := ops.Add(r, sc)
	if err != nil {
		return nil, err
	}
	return ops.Affine(y, float64(float32(1/math.Sqrt2)), 0)
}

// kResBlock1 is the generator's AdaINResBlock1: three (AdaIN, Snake,
// dilated conv, AdaIN, Snake, conv) residual units.
type kResBlock1 struct {
	convs1, convs2 []*kConv
	adain1, adain2 []*kAdaIN
	alpha1, alpha2 []*tensor.Tensor // (1, C, 1)
	inv1, inv2     []*tensor.Tensor // 1/alpha
}

func snake(x, a, inv *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := ops.Mul(x, a)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Sin(y); err != nil {
		return nil, err
	}
	if y, err = ops.Sqr(y); err != nil {
		return nil, err
	}
	if y, err = ops.Mul(y, inv); err != nil {
		return nil, err
	}
	return ops.Add(x, y)
}

func (b *kResBlock1) forward(m *Kokoro, x, s *tensor.Tensor) (*tensor.Tensor, error) {
	for j := range b.convs1 {
		xt, err := b.adain1[j].forward(m, x, s)
		if err != nil {
			return nil, err
		}
		if xt, err = snake(xt, b.alpha1[j], b.inv1[j]); err != nil {
			return nil, err
		}
		if xt, err = b.convs1[j].forward(xt); err != nil {
			return nil, err
		}
		if xt, err = b.adain2[j].forward(m, xt, s); err != nil {
			return nil, err
		}
		if xt, err = snake(xt, b.alpha2[j], b.inv2[j]); err != nil {
			return nil, err
		}
		if xt, err = b.convs2[j].forward(xt); err != nil {
			return nil, err
		}
		if x, err = ops.Add(xt, x); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// kDecoder is the iSTFTNet decoder with its generator.
type kDecoder struct {
	f0Conv, nConv *kConv
	asrRes        *kConv
	encode        *kAdainResBlk
	decode        []*kAdainResBlk

	// generator
	srcW       [9]float32 // m_source.l_linear
	srcB       float32
	ups        []*kConvT
	noiseConvs []*kConv
	noiseRes   []*kResBlock1
	resblocks  []*kResBlock1 // len(ups) × len(resblock kernels)
	convPost   *kConv
}

// ---------------------------------------------------------------------------
// ALBERT

type kAlbert struct {
	word, pos, typ *tensor.Tensor // (V, E), (P, E), (types, E)
	embLN          *kLN
	mapIn          *kLinear
	q, k, v, dense *kLinear
	attnLN         *kLN
	ffn, ffnOut    *kLinear
	fullLN         *kLN
	layers, heads  int
	act            string
}

func (a *kAlbert) forward(ids *tensor.Tensor) (*tensor.Tensor, error) {
	n := ids.Dim(0)
	x, err := ops.IndexSelect(a.word, ids) // (n, E)
	if err != nil {
		return nil, err
	}
	pos, err := a.pos.Narrow(0, 0, n)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, pos); err != nil {
		return nil, err
	}
	typ, err := a.typ.Narrow(0, 0, 1)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, typ); err != nil {
		return nil, err
	}
	if x, err = a.embLN.forward(x); err != nil {
		return nil, err
	}
	if x, err = a.mapIn.forward(x); err != nil {
		return nil, err
	}
	H := x.Dim(1)
	hd := H / a.heads
	scale := 1 / math.Sqrt(float64(hd))
	heads := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		r, err := t.Reshape(n, a.heads, hd)
		if err != nil {
			return nil, err
		}
		if r, err = r.Permute(1, 0, 2); err != nil {
			return nil, err
		}
		return r.Contiguous()
	}
	for range a.layers {
		q, err := a.q.forward(x)
		if err != nil {
			return nil, err
		}
		k, err := a.k.forward(x)
		if err != nil {
			return nil, err
		}
		v, err := a.v.forward(x)
		if err != nil {
			return nil, err
		}
		if q, err = heads(q); err != nil {
			return nil, err
		}
		if k, err = heads(k); err != nil {
			return nil, err
		}
		if v, err = heads(v); err != nil {
			return nil, err
		}
		kt, err := transposeC(k)
		if err != nil {
			return nil, err
		}
		sc, err := ops.MatMul(q, kt) // (heads, n, n)
		if err != nil {
			return nil, err
		}
		if sc, err = ops.Affine(sc, scale, 0); err != nil {
			return nil, err
		}
		if sc, err = ops.Softmax(sc, -1); err != nil {
			return nil, err
		}
		ctx, err := ops.MatMul(sc, v) // (heads, n, hd)
		if err != nil {
			return nil, err
		}
		if ctx, err = ctx.Permute(1, 0, 2); err != nil {
			return nil, err
		}
		if ctx, err = ctx.Contiguous(); err != nil {
			return nil, err
		}
		if ctx, err = ctx.Reshape(n, H); err != nil {
			return nil, err
		}
		if ctx, err = a.dense.forward(ctx); err != nil {
			return nil, err
		}
		if ctx, err = ops.Add(x, ctx); err != nil {
			return nil, err
		}
		attn, err := a.attnLN.forward(ctx)
		if err != nil {
			return nil, err
		}
		f, err := a.ffn.forward(attn)
		if err != nil {
			return nil, err
		}
		if a.act == "gelu" {
			f, err = ops.GeluErf(f)
		} else {
			f, err = ops.Gelu(f)
		}
		if err != nil {
			return nil, err
		}
		if f, err = a.ffnOut.forward(f); err != nil {
			return nil, err
		}
		if f, err = ops.Add(f, attn); err != nil {
			return nil, err
		}
		if x, err = a.fullLN.forward(f); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// ---------------------------------------------------------------------------
// Forward

// kHost copies a tensor to a host slice.
func kHost(x *tensor.Tensor) ([]float32, error) {
	var err error
	if x.Device().Kind() != device.KindCPU {
		if x, err = x.To(device.CPU()); err != nil {
			return nil, err
		}
	}
	if x, err = contig(x); err != nil {
		return nil, err
	}
	out := make([]float32, x.NumElements())
	copy(out, tensor.MustSlice[float32](x))
	return out, nil
}

// PhonemeIDs maps a phoneme string to vocabulary ids, dropping characters
// the vocabulary lacks (as KModel.forward does).
func (m *Kokoro) PhonemeIDs(phonemes string) []int {
	var ids []int
	for _, r := range phonemes {
		if id, ok := m.Cfg.Vocab[string(r)]; ok {
			ids = append(ids, id)
		}
	}
	return ids
}

// Synthesize speaks one phoneme string (at most KokoroMaxPhonemes
// characters) with a voice pack (510 × 256 style vectors: the row for the
// string's length is used, as KPipeline.infer does). speed > 1 is faster.
func (m *Kokoro) Synthesize(phonemes string, voice []float32, speed float64) (*KokoroOutput, error) {
	n := len([]rune(phonemes))
	if n == 0 {
		return nil, fmt.Errorf("kokoro: empty phoneme string")
	}
	if n > KokoroMaxPhonemes {
		return nil, fmt.Errorf("kokoro: phoneme string has %d characters (at most %d per pass)", n, KokoroMaxPhonemes)
	}
	sd := 2 * m.Cfg.StyleDim
	rows := len(voice) / sd
	if rows == 0 || len(voice)%sd != 0 {
		return nil, fmt.Errorf("kokoro: voice pack has %d values, want rows of %d", len(voice), sd)
	}
	row := min(n-1, rows-1)
	ids := append(append([]int{0}, m.PhonemeIDs(phonemes)...), 0)
	return m.SynthesizeIDs(ids, voice[row*sd:(row+1)*sd], speed)
}

// SynthesizeIDs is KModel.forward_with_tokens: ids include the boundary
// zeros; ref is one 256-d style vector (decoder style, then prosody style).
func (m *Kokoro) SynthesizeIDs(ids []int, ref []float32, speed float64) (*KokoroOutput, error) {
	if len(ids) > m.Cfg.PLBert.MaxPosition {
		return nil, fmt.Errorf("kokoro: %d tokens exceed the %d positions", len(ids), m.Cfg.PLBert.MaxPosition)
	}
	if len(ref) != 2*m.Cfg.StyleDim {
		return nil, fmt.Errorf("kokoro: style vector has %d values, want %d", len(ref), 2*m.Cfg.StyleDim)
	}
	if speed <= 0 {
		speed = 1
	}
	dev := m.dev
	n := len(ids)
	id64 := make([]int64, n)
	for i, v := range ids {
		if v < 0 || v >= m.Cfg.NToken {
			return nil, fmt.Errorf("kokoro: token id %d out of range", v)
		}
		id64[i] = int64(v)
	}
	idT, err := tensor.New(id64, []int{n}, dev)
	if err != nil {
		return nil, err
	}
	SD := m.Cfg.StyleDim
	sDec, err := tensor.New(append([]float32(nil), ref[:SD]...), []int{1, SD}, dev)
	if err != nil {
		return nil, err
	}
	sPros, err := tensor.New(append([]float32(nil), ref[SD:]...), []int{1, SD}, dev)
	if err != nil {
		return nil, err
	}

	st := newKStageTimer()
	// PL-BERT → d_en (n, hidden).
	bertOut, err := m.bert.forward(idT)
	if err != nil {
		return nil, fmt.Errorf("kokoro bert: %w", err)
	}
	if m.trace != nil {
		if m.trace.bert, err = kHost(bertOut); err != nil {
			return nil, err
		}
	}
	dEn, err := m.bertEncoder.forward(bertOut)
	if err != nil {
		return nil, err
	}

	// Duration encoder: [x, s] → (LSTM → AdaLayerNorm → [·, s]) × n_layer.
	sRows, err := sPros.Expand(n, SD)
	if err != nil {
		return nil, err
	}
	if sRows, err = sRows.Contiguous(); err != nil {
		return nil, err
	}
	x, err := ops.Concat([]*tensor.Tensor{dEn, sRows}, 1)
	if err != nil {
		return nil, err
	}
	for i := range m.durEnc {
		if x, err = m.durEnc[i].forward(x); err != nil {
			return nil, err
		}
		if x, err = m.adaLayerNorm(m.durNorm[i], x, sPros); err != nil {
			return nil, err
		}
		if x, err = ops.Concat([]*tensor.Tensor{x, sRows}, 1); err != nil {
			return nil, err
		}
	}
	d := x // (n, hidden + style)
	st.mark("bert + dur enc", d)
	if m.trace != nil {
		if m.trace.d, err = kHost(d); err != nil {
			return nil, err
		}
	}

	// Durations.
	h, err := m.predLSTM.forward(d)
	if err != nil {
		return nil, err
	}
	logits, err := m.durationProj.forward(h)
	if err != nil {
		return nil, err
	}
	if logits, err = ops.Sigmoid(logits); err != nil {
		return nil, err
	}
	sig, err := kHost(logits)
	if err != nil {
		return nil, err
	}
	md := m.Cfg.MaxDur
	dur := make([]int, n)
	frames := 0
	for i := range n {
		var s float32
		for _, v := range sig[i*md : (i+1)*md] {
			s += v
		}
		v := math.RoundToEven(float64(s / float32(speed)))
		dur[i] = max(1, int(v))
		frames += dur[i]
	}
	if m.trace != nil {
		m.trace.dur = dur
	}
	st.mark("durations", nil)
	idx := make([]int64, 0, frames)
	for i, k := range dur {
		for range k {
			idx = append(idx, int64(i))
		}
	}
	idxT, err := tensor.New(idx, []int{frames}, dev)
	if err != nil {
		return nil, err
	}

	// F0 and energy at twice the frame rate.
	en, err := ops.IndexSelect(d, idxT) // (F, hidden + style)
	if err != nil {
		return nil, err
	}
	sh, err := m.shared.forward(en)
	if err != nil {
		return nil, err
	}
	shC, err := transposeC(sh)
	if err != nil {
		return nil, err
	}
	if shC, err = shC.Reshape(1, shC.Dim(0), frames); err != nil {
		return nil, err
	}
	curve := func(blocks []*kAdainResBlk, proj *kConv) (*tensor.Tensor, error) {
		y := shC
		var err error
		for _, b := range blocks {
			if y, err = b.forward(m, y, sPros); err != nil {
				return nil, err
			}
		}
		return proj.forward(y) // (1, 1, 2F)
	}
	f0, err := curve(m.f0Blocks, m.f0Proj)
	if err != nil {
		return nil, fmt.Errorf("kokoro F0: %w", err)
	}
	nCurve, err := curve(m.nBlocks, m.nProj)
	if err != nil {
		return nil, fmt.Errorf("kokoro N: %w", err)
	}
	f0Host, err := kHost(f0)
	if err != nil {
		return nil, err
	}
	st.mark("F0 / N", nCurve)
	if m.trace != nil {
		m.trace.f0 = f0Host
		if m.trace.n, err = kHost(nCurve); err != nil {
			return nil, err
		}
	}

	// Text encoder, aligned to frames.
	tEn, err := m.textEncoder(idT)
	if err != nil {
		return nil, fmt.Errorf("kokoro text encoder: %w", err)
	}
	if m.trace != nil {
		if m.trace.tEn, err = kHost(tEn); err != nil {
			return nil, err
		}
	}
	st.mark("text encoder", tEn)
	asr, err := ops.IndexSelect(tEn, idxT) // (F, hidden)
	if err != nil {
		return nil, err
	}
	if asr, err = transposeC(asr); err != nil {
		return nil, err
	}
	if asr, err = asr.Reshape(1, asr.Dim(0), frames); err != nil {
		return nil, err
	}

	audio, err := m.decode(asr, f0, nCurve, f0Host, sDec, st)
	if err != nil {
		return nil, fmt.Errorf("kokoro decoder: %w", err)
	}
	return &KokoroOutput{Audio: audio, Durations: dur}, nil
}

// adaLayerNorm is AdaLayerNorm over the channel axis of a time-major
// (n, C) tensor: (1 + γ(s))·LN(x) + β(s).
func (m *Kokoro) adaLayerNorm(fc *kLinear, x, s *tensor.Tensor) (*tensor.Tensor, error) {
	C := x.Dim(1)
	h, err := fc.forward(s) // (1, 2C)
	if err != nil {
		return nil, err
	}
	gamma, err := h.Narrow(1, 0, C)
	if err != nil {
		return nil, err
	}
	if gamma, err = gamma.Contiguous(); err != nil {
		return nil, err
	}
	if gamma, err = ops.Affine(gamma, 1, 1); err != nil {
		return nil, err
	}
	beta, err := h.Narrow(1, C, C)
	if err != nil {
		return nil, err
	}
	if beta, err = beta.Contiguous(); err != nil {
		return nil, err
	}
	y, err := m.normLast(x, 1e-5)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Mul(y, gamma); err != nil {
		return nil, err
	}
	return ops.Add(y, beta)
}

// textEncoder returns (n, hidden) time-major.
func (m *Kokoro) textEncoder(ids *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := ops.IndexSelect(m.textEmb, ids) // (n, C)
	if err != nil {
		return nil, err
	}
	n, C := x.Dim(0), x.Dim(1)
	for i, c := range m.textCNN {
		xc, err := transposeC(x)
		if err != nil {
			return nil, err
		}
		if xc, err = xc.Reshape(1, C, n); err != nil {
			return nil, err
		}
		y, err := c.forward(xc)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(C, n); err != nil {
			return nil, err
		}
		if x, err = transposeC(y); err != nil {
			return nil, err
		}
		if x, err = m.textLN[i].forward(x); err != nil {
			return nil, err
		}
		if x, err = ops.LeakyReLU(x, 0.2); err != nil {
			return nil, err
		}
	}
	return m.textLSTM.forward(x)
}

// decode runs the decoder and generator: asr (1, hidden, F), F0 and N
// curves (1, 1, 2F), style (1, style).
func (m *Kokoro) decode(asr, f0, nCurve *tensor.Tensor, f0Host []float32, s *tensor.Tensor, st *kStageTimer) ([]float32, error) {
	D := m.dec
	F0, err := D.f0Conv.forward(f0)
	if err != nil {
		return nil, err
	}
	N, err := D.nConv.forward(nCurve)
	if err != nil {
		return nil, err
	}
	x, err := ops.Concat([]*tensor.Tensor{asr, F0, N}, 1)
	if err != nil {
		return nil, err
	}
	if x, err = D.encode.forward(m, x, s); err != nil {
		return nil, err
	}

	asrRes, err := D.asrRes.forward(asr)
	if err != nil {
		return nil, err
	}
	res := true
	for _, b := range D.decode {
		if res {
			if x, err = ops.Concat([]*tensor.Tensor{x, asrRes, F0, N}, 1); err != nil {
				return nil, err
			}
		}
		if x, err = b.forward(m, x, s); err != nil {
			return nil, err
		}
		if b.pool != nil {
			res = false
		}
	}
	st.mark("decoder", x)
	return m.generate(x, s, f0Host, st)
}

func (m *Kokoro) generate(x, s *tensor.Tensor, f0 []float32, st *kStageTimer) ([]float32, error) {
	D := m.dec
	cfg := m.Cfg.ISTFTNet
	up := cfg.Hop
	for _, r := range cfg.UpsampleRates {
		up *= r
	}
	noise := m.Noise
	if noise == nil {
		rng := m.Rand
		if rng == nil {
			rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
		}
		noise = func(n int) []float32 {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(rng.NormFloat64())
			}
			return v
		}
	}
	har, frames := kokoroSource(f0, D.srcW, D.srcB, noise, up, cfg.NFFT, cfg.Hop)
	if m.trace != nil {
		m.trace.har = har
		if m.trace.harIn != nil {
			har = m.trace.harIn
		}
	}
	harT, err := tensor.New(har, []int{1, cfg.NFFT + 2, frames}, m.dev)
	if err != nil {
		return nil, err
	}
	st.mark("source", harT)
	nk := len(cfg.ResKernels)
	for i, u := range D.ups {
		if x, err = ops.LeakyReLU(x, 0.1); err != nil {
			return nil, err
		}
		xs, err := D.noiseConvs[i].forward(harT)
		if err != nil {
			return nil, err
		}
		if xs, err = D.noiseRes[i].forward(m, xs, s); err != nil {
			return nil, err
		}
		if x, err = u.forward(x); err != nil {
			return nil, err
		}
		if i == len(D.ups)-1 { // ReflectionPad1d((1, 0))
			first, err := x.Narrow(2, 1, 1)
			if err != nil {
				return nil, err
			}
			if x, err = ops.Concat([]*tensor.Tensor{first, x}, 2); err != nil {
				return nil, err
			}
		}
		if x, err = ops.Add(x, xs); err != nil {
			return nil, err
		}
		var sum *tensor.Tensor
		for j := range nk {
			y, err := D.resblocks[i*nk+j].forward(m, x, s)
			if err != nil {
				return nil, err
			}
			if sum == nil {
				sum = y
			} else if sum, err = ops.Add(sum, y); err != nil {
				return nil, err
			}
		}
		if x, err = ops.Affine(sum, 1/float64(nk), 0); err != nil {
			return nil, err
		}
		st.mark(fmt.Sprintf("generator up %d", i), x)
	}
	if x, err = ops.LeakyReLU(x, 0.01); err != nil {
		return nil, err
	}
	if x, err = D.convPost.forward(x); err != nil {
		return nil, err
	}
	spec, err := kHost(x)
	if err != nil {
		return nil, err
	}
	st.mark("conv_post", nil)
	audio := kokoroISTFT(spec, x.Dim(2), cfg.NFFT, cfg.Hop)
	st.mark("istft", nil)
	return audio, nil
}

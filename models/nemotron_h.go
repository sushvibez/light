package models

import (
	"fmt"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// NemotronHConfig is the dense `model_type: nemotron_h` (Nemotron 3 Nano 4B,
// Nemotron Nano 9B v2): a stack of Mamba-2, MLP and a few attention layers,
// each a layer of its own (one norm, one mixer, one residual add), with no
// position encoding.
type NemotronHConfig struct {
	VocabSize, HiddenSize, IntermediateSize int
	Layers                                  []NemotronHLayer

	NumHeads, NumKVHeads, HeadDim int
	Mamba                         ops.Mamba2
	ConvKernel                    int

	NormEps     float64
	MaxPosition int
	WeightDType dtype.DType // F32 or BF16; activations run at the same dtype

	lazyWeights bool
}

// NemotronHLayer is a layer's mixer, spelled as in hybrid_override_pattern.
type NemotronHLayer byte

const (
	NemotronHMamba     NemotronHLayer = 'M'
	NemotronHMLP       NemotronHLayer = '-'
	NemotronHAttention NemotronHLayer = '*'
)

func (c NemotronHConfig) activationDType() dtype.DType {
	if c.WeightDType == dtype.BF16 {
		return dtype.BF16
	}
	return dtype.F32
}

// nemotronHBlock is one layer; the fields of the other kinds are nil.
type nemotronHBlock struct {
	kind NemotronHLayer
	Norm *nn.RMSNorm

	InProj, OutProj *nn.Linear     // Mamba-2
	ConvW, ConvB    *tensor.Tensor // (C, K), (C,) F32
	NegA, DtBias, D *tensor.Tensor // (heads,) F32; NegA = -exp(A_log)
	NormW           *tensor.Tensor // gated norm (inner,) F32

	QProj, KProj, VProj, OProj *nn.Linear // attention

	Up, Down *nn.Linear // MLP: down(relu(up(x))^2)
}

// NemotronH is the Nemotron-H causal LM. Its KVCache holds K / V for the
// attention layers and the conv and SSM states for the Mamba-2 ones.
type NemotronH struct {
	Cfg       NemotronHConfig
	TokenEmb  *nn.Embedding
	Blocks    []*nemotronHBlock
	FinalNorm *nn.RMSNorm
	LMHead    *nn.Linear

	attnScale float64
	causalMasks
	lastOnly bool // the LM head runs on the last position only (Prefill)
}

// NewNemotronH allocates an uninitialised model; LoadNemotronHFromHF fills it.
func NewNemotronH(cfg NemotronHConfig, dev device.Device) (*NemotronH, error) {
	if cfg.NumKVHeads <= 0 || cfg.NumHeads%cfg.NumKVHeads != 0 {
		return nil, fmt.Errorf("nemotron_h: %d heads over %d KV heads", cfg.NumHeads, cfg.NumKVHeads)
	}
	if cfg.WeightDType != dtype.BF16 {
		cfg.WeightDType = dtype.F32
	}
	act := cfg.activationDType()
	D, M := cfg.HiddenSize, cfg.Mamba
	var first error
	keep := func(err error) {
		if first == nil {
			first = err
		}
	}
	lin := func(in, out int) *nn.Linear {
		var l *nn.Linear
		var err error
		if cfg.lazyWeights {
			l, err = nn.NewLinearPlaceholder(in, out, false, dev)
		} else {
			l, err = nn.NewLinearUninit(in, out, false, act, dev)
		}
		keep(err)
		return l
	}
	norm := func() *nn.RMSNorm {
		n, err := nn.NewRMSNormWithDType(D, cfg.NormEps, act, dev)
		keep(err)
		return n
	}
	f32 := func(dims ...int) *tensor.Tensor {
		t, err := tensor.Zeros(dtype.F32, dims, dev)
		keep(err)
		return t
	}
	m := &NemotronH{Cfg: cfg, attnScale: attnScaleFor(cfg.HeadDim, act), FinalNorm: norm(), LMHead: lin(D, cfg.VocabSize)}
	if !cfg.lazyWeights {
		var err error
		m.TokenEmb, err = nn.NewEmbeddingUninit(cfg.VocabSize, D, act, dev)
		keep(err)
	}
	for i, kind := range cfg.Layers {
		b := &nemotronHBlock{kind: kind, Norm: norm()}
		switch kind {
		case NemotronHMamba:
			b.InProj, b.OutProj = lin(D, M.Width()), lin(M.Inner(), D)
			b.ConvW, b.ConvB = f32(M.ConvDim(), cfg.ConvKernel), f32(M.ConvDim())
			b.NegA, b.DtBias, b.D = f32(M.Heads), f32(M.Heads), f32(M.Heads)
			b.NormW = f32(M.Inner())
		case NemotronHAttention:
			b.QProj, b.OProj = lin(D, cfg.NumHeads*cfg.HeadDim), lin(cfg.NumHeads*cfg.HeadDim, D)
			b.KProj, b.VProj = lin(D, cfg.NumKVHeads*cfg.HeadDim), lin(D, cfg.NumKVHeads*cfg.HeadDim)
		case NemotronHMLP:
			b.Up, b.Down = lin(D, cfg.IntermediateSize), lin(cfg.IntermediateSize, D)
		default:
			return nil, fmt.Errorf("nemotron_h layer %d: unknown kind %q", i, kind)
		}
		m.Blocks = append(m.Blocks, b)
	}
	if first != nil {
		return nil, fmt.Errorf("nemotron_h: %w", first)
	}
	return m, nil
}

func (m *NemotronH) NumLayers() int     { return len(m.Cfg.Layers) }
func (m *NemotronH) VocabSize() int     { return m.Cfg.VocabSize }
func (m *NemotronH) MaxContext() int    { return m.Cfg.MaxPosition }
func (m *NemotronH) SlidingWindow() int { return 0 }

// Parameters lists every weight tensor.
func (m *NemotronH) Parameters() []*tensor.Tensor {
	ps := []*tensor.Tensor{m.TokenEmb.Weight, m.FinalNorm.Weight, m.LMHead.W}
	for _, b := range m.Blocks {
		ps = append(ps, b.Norm.Weight)
		for _, l := range []*nn.Linear{b.InProj, b.OutProj, b.QProj, b.KProj, b.VProj, b.OProj, b.Up, b.Down} {
			if l != nil {
				ps = append(ps, l.W)
			}
		}
		if b.kind == NemotronHMamba {
			ps = append(ps, b.ConvW, b.ConvB, b.NegA, b.DtBias, b.D, b.NormW)
		}
	}
	return ps
}

func (m *NemotronH) ParamCount() int {
	n := 0
	for _, p := range m.Parameters() {
		n += p.NumElements()
	}
	return n
}

// DecodeGraphOK: the decode step reads the position on the device only (the
// KV append and the attention length), and keeps the Mamba states in place.
func (m *NemotronH) DecodeGraphOK() error { return nil }

func (m *NemotronH) setLastOnly(on bool) { m.lastOnly = on }
func (m *NemotronH) prefillHeads() int   { return m.Cfg.NumHeads }

// wholePrefill: never. Everything but the attention works on a slice of the
// prompt with the state before it, and flashChunk's slices attend to the
// cached keys without materialised scores.
func (m *NemotronH) wholePrefill(int, device.Device) bool { return false }

// nemotronHChunk is the prompt tokens a forward takes on CUDA: enough to keep
// the matmuls busy, while a Mamba layer's F32 activations stay near 0.5 GB.
const nemotronHChunk = 4096

// flashChunk implements flashChunker.
func (m *NemotronH) flashChunk(prior, left int, dev device.Device) int {
	if !m.flash(prior+left, dev) {
		return 0
	}
	n := nemotronHChunk
	if env := prefillChunkEnv(); env > 0 {
		n = env
	}
	return min(n, left)
}

// flash reports whether attention over S keys runs without materialised scores.
func (m *NemotronH) flash(S int, dev device.Device) bool {
	if S < flashPrefillMin || m.Cfg.HeadDim != 128 || m.Cfg.WeightDType != dtype.BF16 || flashPrefillOff() {
		return false
	}
	major, _, ok := flashCard(dev)
	return ok && major >= 8
}

// ForwardWithCache runs tokens (B, T) I64 and returns F32 logits (B, T, V).
func (m *NemotronH) ForwardWithCache(tokens *tensor.Tensor, cache *KVCache) (*tensor.Tensor, error) {
	if tokens.Rank() != 2 || tokens.DType() != dtype.I64 {
		return nil, fmt.Errorf("NemotronH.Forward: tokens must be (B, T) I64, got %v %v", tokens.Shape(), tokens.DType())
	}
	T, dev := tokens.Dim(1), tokens.Device()
	prior := 0
	if cache != nil {
		if len(cache.K) != m.NumLayers() || len(cache.Conv) != m.NumLayers() {
			return nil, fmt.Errorf("NemotronH.ForwardWithCache: cache has %d layers, model %d", len(cache.K), m.NumLayers())
		}
		prior = cache.Len
	}
	if m.Cfg.MaxPosition > 0 && prior+T > m.Cfg.MaxPosition {
		return nil, fmt.Errorf("NemotronH.Forward: sequence length %d > MaxPosition %d", prior+T, m.Cfg.MaxPosition)
	}
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, err
	}
	var pos *tensor.Tensor
	if cache != nil && T == 1 {
		if pos, err = cache.position(dev); err != nil {
			return nil, err
		}
	}
	rows := T
	if cache != nil { // the states carry from slice to slice in the cache
		rows = mambaRows(dev)
	}
	for i, b := range m.Blocks {
		x, err := b.Norm.Forward(h)
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		switch b.kind {
		case NemotronHMamba:
			x, err = byRows(x, rows, func(x *tensor.Tensor) (*tensor.Tensor, error) { return m.mamba(b, x, cache, i) })
		case NemotronHAttention:
			x, err = m.attention(b, x, prior, pos, cache, i)
		default:
			x, err = byRows(x, rows, b.mlp)
		}
		if err == nil {
			h, err = ops.Add(h, x)
		}
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		prefillGC(dev, T, i)
	}
	if h, err = m.FinalNorm.Forward(h); err != nil {
		return nil, err
	}
	if cache != nil {
		if err := cache.advance(T); err != nil {
			return nil, err
		}
	}
	if m.lastOnly {
		if h, err = lastPosition(h); err != nil {
			return nil, err
		}
	}
	logits, err := m.LMHead.Forward(h)
	if err != nil {
		return nil, err
	}
	if logits.DType() != dtype.F32 {
		return ops.Cast(logits, dtype.F32)
	}
	return logits, nil
}

// mambaRows is the positions a Mamba-2 or MLP layer runs at a time: their
// activations are 4 to 9 times the hidden states, in F32.
func mambaRows(dev device.Device) int {
	switch {
	case device.IsCUDA(dev):
		return nemotronHChunk
	case device.IsWebGPU(dev):
		return 256 // the scan is one dispatch, and a long one looks like a hang to the driver
	}
	return 1024
}

// mlp is down(relu(up(x))^2).
func (b *nemotronHBlock) mlp(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := b.Up.Forward(x)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Relu(x); err != nil {
		return nil, err
	}
	if x, err = ops.Sqr(x); err != nil {
		return nil, err
	}
	return b.Down.Forward(x)
}

// mamba is the Mamba-2 mixer. Between the two projections it computes in F32.
func (m *NemotronH) mamba(b *nemotronHBlock, x *tensor.Tensor, cache *KVCache, layer int) (*tensor.Tensor, error) {
	M := m.Cfg.Mamba
	proj, err := b.InProj.Forward(x)
	if err != nil {
		return nil, err
	}
	var conv, rec *tensor.Tensor
	if cache != nil {
		conv, rec = cache.Conv[layer], cache.Rec[layer]
	}
	// One token updates the states it finds in place: their addresses stay
	// fixed, as a captured decode graph needs.
	inPlace := x.Dim(1) == 1 && conv != nil && rec != nil
	xbc, conv, err := M.Conv(proj, b.ConvW, b.ConvB, conv, inPlace)
	if err != nil {
		return nil, err
	}
	y, rec, err := M.Scan(xbc, proj, b.DtBias, b.NegA, b.D, rec, inPlace)
	if err != nil {
		return nil, err
	}
	if cache != nil {
		cache.Conv[layer], cache.Rec[layer] = conv, rec
	}
	if y, err = M.Norm(y, proj, b.NormW, m.Cfg.NormEps, m.Cfg.activationDType()); err != nil {
		return nil, err
	}
	return b.OutProj.Forward(y)
}

// attention is causal grouped-query attention without position encoding.
func (m *NemotronH) attention(b *nemotronHBlock, x *tensor.Tensor, prior int, pos *tensor.Tensor, cache *KVCache, layer int) (*tensor.Tensor, error) {
	NH, KH, HD := m.Cfg.NumHeads, m.Cfg.NumKVHeads, m.Cfg.HeadDim
	B, T, dev := x.Dim(0), x.Dim(1), x.Device()
	var qkv [3]*tensor.Tensor
	for i, p := range []*nn.Linear{b.QProj, b.KProj, b.VProj} {
		y, err := p.Forward(x)
		if err != nil {
			return nil, err
		}
		heads := KH
		if i == 0 {
			heads = NH
		}
		if qkv[i], err = headsForward(y, B, T, heads, HD); err != nil {
			return nil, err
		}
	}
	q, k, v := qkv[0], qkv[1], qkv[2]
	var ctx *tensor.Tensor
	var err error
	switch {
	case pos != nil:
		ctx, err = cache.decodeAttend(layer, q, k, v, pos, m.attnScale, 0)
	default:
		if cache != nil {
			if k, v, err = cache.appendKV(layer, k, v); err != nil {
				return nil, err
			}
		}
		if cache != nil && m.flash(prior+T, dev) {
			ctx, err = flashAttendCached(q, k, v)
			break
		}
		var mask *tensor.Tensor
		if T > 1 {
			if mask, err = m.causalMask(T, prior, q.DType(), dev); err != nil {
				return nil, err
			}
		}
		ctx, err = scoredAttend(q, k, v, m.attnScale, mask)
	}
	if err != nil {
		return nil, err
	}
	if ctx, err = autograd.Reshape(ctx, B, NH, T, HD); err != nil {
		return nil, err
	}
	if ctx, err = transposeContig(ctx, 1, 2); err != nil {
		return nil, err
	}
	if ctx, err = ctx.Reshape(B, T, NH*HD); err != nil {
		return nil, err
	}
	return b.OProj.Forward(ctx)
}

var (
	_ CausalLM     = (*NemotronH)(nil)
	_ flashChunker = (*NemotronH)(nil)
)

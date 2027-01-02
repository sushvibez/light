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

// Qwen35Config is the text decoder of `model_type: qwen3_5` (Qwen3.5 0.8B …
// 27B, Qwen3.6, Qwen3.8): a hybrid stack in which most layers are Gated
// DeltaNet linear attention and every few is gated full attention.
type Qwen35Config struct {
	VocabSize, HiddenSize, IntermediateSize, NumLayers int
	LinearLayers                                       []bool // per layer: true = Gated DeltaNet, false = full attention

	// Full attention: GQA with QK-norm, partial RoPE and (AttnOutputGate)
	// a per-head sigmoid output gate packed into q_proj.
	NumHeads, NumKVHeads, HeadDim int
	PartialRotary                 float64 // fraction of HeadDim RoPE rotates (0.25); 0 or 1 = all
	MRoPESection                  []int   // interleaved MRoPE frequencies per (t, h, w) stream, e.g. 11, 11, 10
	ImageTokenID                  int64   // the image placeholder token of the multimodal checkpoint
	RopeBase                      float64
	AttnOutputGate                bool

	// Gated DeltaNet: key / value heads and dims, short-conv kernel.
	LinearKHeads, LinearVHeads, LinearKDim, LinearVDim, ConvKernel int
	// VHeadsTiled: the value heads are in llama.cpp's tiled order
	// [G0v0, G1v0, …, G0v1, G1v1, …] (every GGUF qwen35 file) rather than HF's
	// grouped order [G0v0, G0v1, …, G1v0, …], so value head j reads key head
	// j mod LinearKHeads instead of j / (LinearVHeads / LinearKHeads). The
	// weights that touch value heads are all reordered consistently, so only
	// the q / k head repeat differs.
	VHeadsTiled bool

	// MoE (qwen3_5_moe): each layer's MLP is NumExperts routed SwiGLU
	// experts of width MoEIntermediate (softmax, top MoETopK, renormalised)
	// plus a shared expert of width IntermediateSize scaled by
	// sigmoid(shared_expert_gate). NumExperts 0 is the dense MLP.
	NumExperts, MoETopK, MoEIntermediate int
	// ExpertSlots > 0 streams the routed experts (LIGHT_EXPERT_SLOTS).
	ExpertSlots int

	// Qwen4 is set for qwen4_moe and qwen4_exp.
	Qwen4 *Qwen4Config

	RmsEps      float64
	MaxPosition int
	TieEmbed    bool
	WeightDType dtype.DType // F32 or BF16; activations run at the same dtype

	// MTPLayers is the number of layers of the checkpoint's
	// multi-token-prediction head (0: none); LoadMTP reads it.
	MTPLayers       int
	mtpOwnEmbedding bool

	// lazyWeights: allocate no Linear or embedding weights (the loaders
	// install them at their final dtype / format).
	lazyWeights bool
	// fp8Block is the weight_block_size of a fine-grained FP8 checkpoint
	// (zero otherwise).
	fp8Block [2]int
	// fp8Channel: a compressed-tensors float-quantized checkpoint (e.g.
	// ACE Music's lm-fp8): F8E4M3 weights with a per-row weight_scale.
	fp8Channel bool
	// nvfp4: a Model Optimizer checkpoint; its NVFP4 linears are recognised
	// by their weight_scale_2 (see qwen3_5_nvfp4.go).
	nvfp4 bool
	// mlx is the affine quantization of an MLX checkpoint (nil otherwise).
	mlx *mlxQuant
}

func (c Qwen35Config) activationDType() dtype.DType {
	if c.WeightDType == dtype.BF16 {
		return dtype.BF16
	}
	return dtype.F32
}

func (c Qwen35Config) rotaryDim() int {
	if f := c.PartialRotary; f > 0 && f < 1 {
		return int(f*float64(c.HeadDim)) &^ 1
	}
	return c.HeadDim
}

// convChannels is the width of the fused q/k/v projection the short conv
// runs over.
func (c Qwen35Config) convChannels() int {
	return 2*c.LinearKHeads*c.LinearKDim + c.LinearVHeads*c.LinearVDim
}

type qwen35Block struct {
	linear           bool
	InNorm, PostNorm *nn.RMSNorm // zero-centred: (1 + w) stored pre-added; nil for Qwen4
	q4               *qwen4Block // Qwen4

	// Full attention.
	QProj, KProj, VProj, OProj *nn.Linear
	QNorm, KNorm               *nn.RMSNorm

	// Gated DeltaNet.
	InQKV, InZ, InB, InA, OutProj *nn.Linear
	ConvW                         *tensor.Tensor // (C, K) F32
	NegA                          *tensor.Tensor // −exp(A_log), (Hv,) F32
	DtBias                        *tensor.Tensor // (Hv,) F32
	GNorm                         *nn.RMSNorm    // gated output norm over dv, plain weight, F32

	Gate, Up, Down *nn.Linear // the MLP, or the MoE's shared expert

	MoE        *nn.SparseMoE // routed experts (MoE configs)
	SharedGate *nn.Linear    // (1, D) shared-expert gate
}

// Qwen35 is the Qwen3.5 text model. It implements CausalLM; its KVCache
// holds K/V for full-attention layers and conv + delta-rule state for the
// linear ones.
type Qwen35 struct {
	Cfg       Qwen35Config
	TokenEmb  *nn.Embedding
	Blocks    []*qwen35Block
	FinalNorm *nn.RMSNorm
	Mixer     *gatedResidual // Qwen4: in place of FinalNorm
	LMHead    *nn.Linear

	attnScale *tensor.Tensor
	// attnScaleVal is attnScale as a scalar (BF16-rounded with BF16 activations).
	attnScaleVal float64
	causalMasks
	lastOnly bool // the LM head runs on the last position only (Prefill)

	// deltaMode picks the delta-rule form; the zero value (Auto) is chunked
	// for prefill and recurrent for decode. Tests force one form to check
	// the two agree on a real checkpoint.
	deltaMode ops.GatedDeltaMode

	// mrope, when set (during ForwardMultimodal), holds per-token cos / sin
	// tables (T, rotaryDim) for three-stream positions; rope uses them
	// instead of the 1-D positions.
	mrope *[2]*tensor.Tensor

	// MTP is the draft head once LoadMTP read it.
	MTP *Qwen35MTP
	// spec, when set, makes a forward over a few tokens leave the cache as it
	// was (see specPass); onHidden gets the hidden states after the final
	// norm, every position's (Qwen4: the streams before its last mixer).
	spec     *specPass
	onHidden func(*tensor.Tensor)

	q4     *qwen4Pass     // Qwen4: the forward under way
	q4Ones *tensor.Tensor // (D,) F32
	// q4ForceDevice runs Qwen4's device step on the CPU too (tests).
	q4ForceDevice bool

	// beforeBlock, when set, rewrites the hidden states in front of layer i
	// of a forward whose first token sits at position prior, at the positions
	// pos (T,) on the device (ACE Music's looped LM injects there). It turns
	// the fused decode step off, and the decode graph unless hooksGraphSafe.
	beforeBlock func(i int, h *tensor.Tensor, prior int, pos *tensor.Tensor) (*tensor.Tensor, error)
	// afterBlock, when set, sees the hidden states (B, T, D) after layer i
	// (ACE Music's DSpark drafter reads them).
	afterBlock func(i int, h *tensor.Tensor) error
	// hooksGraphSafe: beforeBlock reads the position on the device and
	// uploads nothing in a single-token step (DecodeGraphOK).
	hooksGraphSafe bool

	// bidirectional: full attention without the causal mask (ACE Music's
	// DiT backbone); only for cache-less forwards.
	bidirectional bool
	// keepQuery: attention and deltaNet leave their query in keptQuery
	// (the rotated query; DeltaNet's q, k, v after the conv), which ACE
	// Music's refiner layers read instead of projecting again.
	keepQuery bool
	keptQuery *tensor.Tensor

	eagerSteps int  // single-token steps run eagerly on CUDA (LIGHT_PROFILE_DECODE)
	hcUnfused  bool // Qwen4: the hyper-connections as separate ops (tests)

	// The fused decode step (qwen_step.go): off for tests, whether the model
	// can take it, and its norms' weights in F32.
	noStep, stepChecked bool
	stepErr             error
	stepNorms           map[*tensor.Tensor]*tensor.Tensor
	stepInt8            bool // LIGHT_DECODE_INT8 (tests)
	step8               map[*nn.Linear]stepWeight
}

// newLinear is an uninitialised projection at the activation dtype, or a
// placeholder for a loader to fill (lazyWeights).
func (c Qwen35Config) newLinear(in, out int, dev device.Device) (*nn.Linear, error) {
	if c.lazyWeights {
		return nn.NewLinearPlaceholder(in, out, false, dev)
	}
	return nn.NewLinearUninit(in, out, false, c.activationDType(), dev)
}

// newQwen35Block allocates one uninitialised decoder layer (layer -1: the MTP
// head's).
func newQwen35Block(cfg Qwen35Config, linear bool, layer int, dev device.Device) (*qwen35Block, error) {
	act := cfg.activationDType()
	D, NH, KH, HD, IM := cfg.HiddenSize, cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim, cfg.IntermediateSize
	norm := func(n int, dt dtype.DType) (*nn.RMSNorm, error) {
		return nn.NewRMSNormWithDType(n, cfg.RmsEps, dt, dev)
	}
	lin := func(in, out int) (*nn.Linear, error) { return cfg.newLinear(in, out, dev) }
	f32 := func(dims ...int) (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, dims, dev) }
	qOut := NH * HD
	if cfg.AttnOutputGate {
		qOut *= 2
	}
	Hv, dv := cfg.LinearVHeads, cfg.LinearVDim
	b := &qwen35Block{linear: linear}
	var err error
	var errs []error
	push := func(err error) {
		if err != nil {
			errs = append(errs, err)
		}
	}
	if cfg.Qwen4 != nil {
		b.q4, err = newQwen4Block(cfg, linear, layer, dev)
		push(err)
	} else {
		b.InNorm, err = norm(D, act)
		push(err)
		b.PostNorm, err = norm(D, act)
		push(err)
	}
	if b.linear {
		b.InQKV, err = lin(D, cfg.convChannels())
		push(err)
		b.InZ, err = lin(D, Hv*dv)
		push(err)
		b.InB, err = lin(D, Hv)
		push(err)
		b.InA, err = lin(D, Hv)
		push(err)
		b.OutProj, err = lin(Hv*dv, D)
		push(err)
		b.ConvW, err = f32(cfg.convChannels(), cfg.ConvKernel)
		push(err)
		b.NegA, err = f32(Hv)
		push(err)
		b.DtBias, err = f32(Hv)
		push(err)
		b.GNorm, err = norm(dv, dtype.F32)
		push(err)
	} else {
		b.QProj, err = lin(D, qOut)
		push(err)
		b.KProj, err = lin(D, KH*HD)
		push(err)
		b.VProj, err = lin(D, KH*HD)
		push(err)
		b.OProj, err = lin(NH*HD, D)
		push(err)
		b.QNorm, err = norm(HD, act)
		push(err)
		b.KNorm, err = norm(HD, act)
		push(err)
	}
	if cfg.NumExperts > 0 {
		E, k := cfg.NumExperts, cfg.MoETopK
		if cfg.lazyWeights {
			b.MoE, err = nn.NewSparseMoELazy(D, E, k, true, dev)
		} else {
			b.MoE, err = nn.NewSparseMoEUninit(D, cfg.MoEIntermediate, E, k, true, act, dev)
		}
		push(err)
		if b.MoE != nil {
			b.MoE.StreamSlots = cfg.ExpertSlots
		}
		b.SharedGate, err = lin(D, 1)
		push(err)
	}
	b.Gate, err = lin(D, IM)
	push(err)
	b.Up, err = lin(D, IM)
	push(err)
	b.Down, err = lin(IM, D)
	push(err)
	if len(errs) > 0 {
		return nil, errs[0]
	}
	return b, nil
}

// NewQwen35 allocates an uninitialised model; LoadQwen35FromHF fills it.
func NewQwen35(cfg Qwen35Config, dev device.Device) (*Qwen35, error) {
	if len(cfg.LinearLayers) != cfg.NumLayers {
		return nil, fmt.Errorf("qwen3.5: %d layer types for %d layers", len(cfg.LinearLayers), cfg.NumLayers)
	}
	if cfg.NumKVHeads <= 0 || cfg.NumHeads%cfg.NumKVHeads != 0 {
		return nil, fmt.Errorf("qwen3.5: NumHeads %d not divisible by NumKVHeads %d", cfg.NumHeads, cfg.NumKVHeads)
	}
	if cfg.LinearKHeads <= 0 || cfg.LinearVHeads%cfg.LinearKHeads != 0 {
		return nil, fmt.Errorf("qwen3.5: linear value heads %d not divisible by key heads %d", cfg.LinearVHeads, cfg.LinearKHeads)
	}
	if cfg.WeightDType != dtype.BF16 {
		cfg.WeightDType = dtype.F32
	}
	act := cfg.activationDType()
	D, HD := cfg.HiddenSize, cfg.HeadDim
	var emb *nn.Embedding
	var err error
	if !cfg.lazyWeights {
		if emb, err = nn.NewEmbeddingUninit(cfg.VocabSize, D, act, dev); err != nil {
			return nil, err
		}
	}
	blocks := make([]*qwen35Block, cfg.NumLayers)
	for i := range blocks {
		if blocks[i], err = newQwen35Block(cfg, cfg.LinearLayers[i], i, dev); err != nil {
			return nil, fmt.Errorf("qwen3.5 layer %d: %w", i, err)
		}
	}
	var fn *nn.RMSNorm
	var mixer *gatedResidual
	var ones *tensor.Tensor
	if cfg.Qwen4 != nil {
		if mixer, err = cfg.newGatedResidual(false, dev); err != nil {
			return nil, err
		}
		ones, err = tensor.Ones(dtype.F32, []int{D}, dev)
	} else {
		fn, err = nn.NewRMSNormWithDType(D, cfg.RmsEps, act, dev)
	}
	if err != nil {
		return nil, err
	}
	var head *nn.Linear
	if cfg.TieEmbed && !cfg.lazyWeights {
		head, err = nn.NewLinearTied(emb.Weight, false, dev)
	} else {
		head, err = cfg.newLinear(D, cfg.VocabSize, dev)
	}
	if err != nil {
		return nil, err
	}
	scale, err := tensor.New([]float32{float32(1 / math.Sqrt(float64(HD)))}, []int{1}, dev)
	if err != nil {
		return nil, err
	}
	if act != dtype.F32 {
		if scale, err = ops.Cast(scale, act); err != nil {
			return nil, err
		}
	}
	return &Qwen35{Cfg: cfg, TokenEmb: emb, Blocks: blocks, FinalNorm: fn, Mixer: mixer, q4Ones: ones, LMHead: head, attnScale: scale, attnScaleVal: attnScaleFor(HD, act)}, nil
}

func (m *Qwen35) NumLayers() int     { return m.Cfg.NumLayers }
func (m *Qwen35) VocabSize() int     { return m.Cfg.VocabSize }
func (m *Qwen35) MaxContext() int    { return m.Cfg.MaxPosition }
func (m *Qwen35) SlidingWindow() int { return 0 }

// Parameters lists every dense weight tensor (the tied head counted once;
// 4-bit and streamed weights are not tensors of the model).
func (m *Qwen35) Parameters() []*tensor.Tensor {
	ps := []*tensor.Tensor{m.TokenEmb.Weight}
	if m.Mixer != nil {
		ps = append(ps, m.Mixer.Norm)
	} else {
		ps = append(ps, m.FinalNorm.Weight)
	}
	for _, l := range m.linears() {
		if l.W != nil {
			ps = append(ps, l.W)
		}
	}
	for _, b := range m.Blocks {
		if b.q4 != nil {
			ps = append(ps, b.q4.parameters()...)
		} else {
			ps = append(ps, b.InNorm.Weight, b.PostNorm.Weight)
		}
		if b.linear {
			ps = append(ps, b.ConvW, b.NegA, b.DtBias, b.GNorm.Weight)
		} else {
			ps = append(ps, b.QNorm.Weight, b.KNorm.Weight)
		}
		if b.MoE != nil && b.MoE.GateUp != nil {
			ps = append(ps, b.MoE.GateUp, b.MoE.Down)
		}
	}
	return ps
}

// linears lists the model's Linears (the tied head excluded).
func (m *Qwen35) linears() []*nn.Linear {
	var ls []*nn.Linear
	if !m.Cfg.TieEmbed && m.LMHead != nil {
		ls = append(ls, m.LMHead)
	}
	if m.Mixer != nil {
		ls = append(ls, m.Mixer.Down, m.Mixer.Up)
	}
	for _, b := range m.Blocks {
		ls = append(ls, b.Gate, b.Up, b.Down)
		if b.q4 != nil {
			ls = append(ls, b.q4.linears()...)
		}
		if b.linear {
			ls = append(ls, b.InQKV, b.InZ, b.InB, b.InA, b.OutProj)
		} else {
			ls = append(ls, b.QProj, b.KProj, b.VProj, b.OProj)
		}
		if b.MoE != nil {
			ls = append(ls, b.MoE.Gate, b.SharedGate)
		}
	}
	return ls
}

// ParamCount counts weights in any storage (4-bit, streamed and the n-gram
// tables on the host included).
func (m *Qwen35) ParamCount() int {
	n := 0
	for _, p := range m.Parameters() {
		n += p.Shape().NumElements()
	}
	for _, l := range m.linears() {
		if l.W4 != nil {
			n += l.W4.N() * l.W4.K()
		}
	}
	for _, b := range m.Blocks {
		if b.MoE != nil && b.MoE.GateUp == nil {
			n += 3 * m.Cfg.NumExperts * m.Cfg.MoEIntermediate * m.Cfg.HiddenSize
		}
		if b.q4 != nil && b.q4.ple != nil {
			for _, s := range b.q4.ple.table.shards {
				n += s.NumElements()
			}
		}
	}
	return n
}

// ForwardWithCache runs tokens (B, T) I64 and returns F32 logits (B, T, V).
func (m *Qwen35) ForwardWithCache(tokens *tensor.Tensor, cache *KVCache) (*tensor.Tensor, error) {
	if tokens.Rank() != 2 || tokens.DType() != dtype.I64 {
		return nil, fmt.Errorf("Qwen35.Forward: tokens must be (B, T) I64, got %v %v", tokens.Shape(), tokens.DType())
	}
	if m.Cfg.Qwen4 != nil && cache == nil {
		cache = NewKVCache(m.Cfg.NumLayers) // its indexer works on one
	}
	B, T := tokens.Dim(0), tokens.Dim(1)
	dev := tokens.Device()
	prior := 0
	if cache != nil {
		if len(cache.K) != m.Cfg.NumLayers || len(cache.Conv) != m.Cfg.NumLayers {
			return nil, fmt.Errorf("Qwen35.ForwardWithCache: cache has %d layers, model %d", len(cache.K), m.Cfg.NumLayers)
		}
		prior = cache.Len
	}
	if m.Cfg.MaxPosition > 0 && prior+T > m.Cfg.MaxPosition {
		return nil, fmt.Errorf("Qwen35.Forward: sequence length %d > MaxPosition %d", prior+T, m.Cfg.MaxPosition)
	}
	if T == 1 && m.spec == nil {
		if done := profileEager(&m.eagerSteps, dev, cache); done != nil {
			defer done()
		}
		defer region("step")()
	}
	endEmbed := region("embed")
	if m.Cfg.Qwen4 != nil {
		if T == 1 && m.spec == nil && m.qwen4OnDevice(dev, cache) {
			pos, err := cache.position(dev)
			if err != nil {
				return nil, err
			}
			if err := m.beginQwen4Device(tokens, pos, []*tensor.Tensor{pos}, cache); err != nil {
				return nil, err
			}
		} else {
			ids, err := tokenIDs(tokens)
			if err != nil {
				return nil, err
			}
			if err := m.beginQwen4(ids, nil, cache, dev); err != nil {
				return nil, err
			}
		}
		defer func() { m.q4 = nil }()
	}
	if B == 1 && T == 1 && m.spec == nil && (m.q4 == nil || m.q4.device) && m.stepTakes(T, cache) {
		endEmbed()
		pos, err := cache.position(dev)
		if err != nil {
			return nil, err
		}
		h, logits, _, err := m.stepForward(tokens, pos, cache, false)
		if err != nil {
			return nil, err
		}
		if m.onHidden != nil {
			m.onHidden(h)
		}
		if err := cache.stepAdvance(T); err != nil {
			return nil, err
		}
		return logits, cache.advance(T)
	}
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, err
	}
	endEmbed()
	return m.forwardHidden(h, B, T, prior, dev, cache)
}

// forwardHidden runs the decoder on input embeddings h (B, T, D), for Qwen4
// after beginQwen4.
func (m *Qwen35) forwardHidden(h *tensor.Tensor, B, T, prior int, dev device.Device, cache *KVCache) (*tensor.Tensor, error) {
	var err error
	var pos *tensor.Tensor
	if cache != nil && T == 1 {
		pos, err = cache.position(dev) // the device-side position, kept in step with Len
	} else {
		posData := make([]int64, T)
		for i := range posData {
			posData[i] = int64(prior + i)
		}
		pos, err = tensor.New(posData, []int{T}, dev)
	}
	if err != nil {
		return nil, err
	}
	if m.Mixer != nil {
		if h, err = m.spread(h); err != nil {
			return nil, err
		}
	}
	for i, blk := range m.Blocks {
		if m.beforeBlock != nil {
			if h, err = m.beforeBlock(i, h, prior, pos); err != nil {
				return nil, fmt.Errorf("layer %d: %w", i, err)
			}
		}
		if h, err = m.runBlock(blk, h, B, T, prior, pos, dev, cache, i); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		if m.afterBlock != nil {
			if err := m.afterBlock(i, h); err != nil {
				return nil, fmt.Errorf("layer %d: %w", i, err)
			}
		}
		prefillGC(dev, T, i)
	}
	if m.FinalNorm != nil {
		if h, err = m.FinalNorm.Forward(h); err != nil {
			return nil, err
		}
	}
	if m.onHidden != nil {
		m.onHidden(h)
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
	defer region("head")()
	if m.LMHead == nil {
		return nil, fmt.Errorf("Qwen35: this checkpoint has no LM head (a text encoder): use HiddenAfter")
	}
	if m.Mixer != nil {
		if h, _, err = m.mixStreams(m.Mixer, h); err != nil {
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

// runBlock: x + mixer(norm(x)), then x + MLP(norm(x)).
func (m *Qwen35) runBlock(blk *qwen35Block, x *tensor.Tensor, B, T, prior int, pos *tensor.Tensor, dev device.Device, cache *KVCache, layer int) (*tensor.Tensor, error) {
	return m.runBlockMasked(blk, x, B, T, prior, pos, dev, cache, layer, nil)
}

func (m *Qwen35) runBlockMasked(blk *qwen35Block, x *tensor.Tensor, B, T, prior int, pos *tensor.Tensor, dev device.Device, cache *KVCache, layer int, fullMask *tensor.Tensor) (*tensor.Tensor, error) {
	if blk.q4 != nil {
		if m.q4 == nil || cache == nil || fullMask != nil {
			return nil, fmt.Errorf("qwen4: a layer runs on a cache and the token ids, without a mask of the caller's")
		}
		return m.runQwen4Block(blk, x, T, prior, pos, dev, cache, layer)
	}
	h, err := blk.InNorm.Forward(x)
	if err != nil {
		return nil, err
	}
	// A prompt whose attention holds no scores is not split into chunks, so
	// bound the other layers here: each F32 copy of Gated DeltaNet's q, k, v is
	// 12 times the size of the hidden states (0.8B). Its conv and delta-rule
	// states carry from slice to slice in the cache.
	flash := cache != nil && prior == 0 && fullMask == nil && h.DType() == dtype.BF16 && m.wholePrefill(T, dev)
	rows := T
	if flash {
		rows = flashRows
	}
	var o *tensor.Tensor
	var end func()
	if blk.linear {
		end = region("deltanet")
		o, err = byRows(h, rows, func(h *tensor.Tensor) (*tensor.Tensor, error) {
			return m.deltaNet(blk, h, B, h.Dim(1), cache, layer)
		})
	} else {
		end = region("attention")
		o, err = m.attention(blk, h, B, T, pos, dev, cache, layer, fullMask, flash)
	}
	if err != nil {
		return nil, err
	}
	end()
	if x, err = ops.Add(x, o); err != nil {
		return nil, err
	}
	if h, err = blk.PostNorm.Forward(x); err != nil {
		return nil, err
	}
	mlp, err := byRows(h, rows, func(h *tensor.Tensor) (*tensor.Tensor, error) { return m.feedForward(blk, h) })
	if err != nil {
		return nil, err
	}
	return ops.Add(x, mlp)
}

// feedForward is the MLP, or the routed experts plus the gated shared expert.
func (m *Qwen35) feedForward(blk *qwen35Block, h *tensor.Tensor) (*tensor.Tensor, error) {
	if blk.MoE == nil {
		defer region("mlp")()
		return m.mlp(blk, h)
	}
	end := region("shared expert")
	mlp, err := m.mlp(blk, h)
	if err != nil {
		return nil, err
	}
	sg, err := blk.SharedGate.Forward(h)
	if err != nil {
		return nil, err
	}
	if sg, err = ops.Sigmoid(sg); err != nil {
		return nil, err
	}
	if mlp, err = ops.Mul(mlp, sg); err != nil {
		return nil, err
	}
	end()
	defer region("moe")()
	routed, err := blk.MoE.Forward(h)
	if err != nil {
		return nil, err
	}
	return ops.Add(routed, mlp)
}

// mlp is the SwiGLU down(silu(gate(h)) · up(h)).
func (m *Qwen35) mlp(blk *qwen35Block, h *tensor.Tensor) (*tensor.Tensor, error) {
	var gate *tensor.Tensor
	var err error
	if fusedRow(h, blk.Gate, blk.Up) {
		// Decode: gate, up, SiLU and the product in one launch.
		if gate, err = ops.GatedLinear(h, blk.Gate.W, blk.Up.W, false); err != nil {
			return nil, err
		}
	} else {
		if gate, err = blk.Gate.Forward(h); err != nil {
			return nil, err
		}
		if gate, err = ops.SiLU(gate); err != nil {
			return nil, err
		}
		up, err := blk.Up.Forward(h)
		if err != nil {
			return nil, err
		}
		if gate, err = ops.Mul(gate, up); err != nil {
			return nil, err
		}
	}
	return blk.Down.Forward(gate)
}

// attention is gated full attention (transformers' Qwen3NextAttention):
// q_proj yields [query | gate] per head; QK-norm; partial RoPE; causal
// SDPA over the cached K/V (flash: on an empty cache, without materialised
// scores); output × sigmoid(gate); o_proj.
func (m *Qwen35) attention(blk *qwen35Block, h *tensor.Tensor, B, T int, pos *tensor.Tensor, dev device.Device, cache *KVCache, layer int, fullMask *tensor.Tensor, flash bool) (*tensor.Tensor, error) {
	cfg := m.Cfg
	NH, KH, HD := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	var qg, k, v *tensor.Tensor
	var err error
	var index *tensor.Tensor // Qwen4: the indexer's queries
	onDevice := blk.q4 != nil && m.q4 != nil && m.q4.device
	if blk.q4 != nil && !onDevice {
		end := region("attention.indexer")
		if index, err = m.index(blk, h, pos, layer); err != nil {
			return nil, err
		}
		end()
	}
	if fusedRow(h, blk.QProj, blk.KProj, blk.VProj) {
		// Decode: the three projections in one launch.
		outs, err := ops.LinearMulti(h, []*tensor.Tensor{blk.QProj.W, blk.KProj.W, blk.VProj.W}, dtype.BF16)
		if err != nil {
			return nil, err
		}
		qg, k, v = outs[0], outs[1], outs[2]
	} else {
		if qg, err = blk.QProj.Forward(h); err != nil {
			return nil, err
		}
		if k, err = blk.KProj.Forward(h); err != nil {
			return nil, err
		}
		if v, err = blk.VProj.Forward(h); err != nil {
			return nil, err
		}
	}
	q := qg
	var gate *tensor.Tensor
	if cfg.AttnOutputGate {
		if qg, err = autograd.Reshape(qg, B, T, NH, 2*HD); err != nil {
			return nil, err
		}
		if q, err = narrowContig(qg, 3, 0, HD); err != nil {
			return nil, err
		}
		if gate, err = narrowContig(qg, 3, HD, HD); err != nil {
			return nil, err
		}
		if q, err = autograd.Reshape(q, B, T, NH*HD); err != nil {
			return nil, err
		}
		if gate, err = autograd.Reshape(gate, B, T, NH*HD); err != nil {
			return nil, err
		}
	}
	if q, err = headsForward(q, B, T, NH, HD); err != nil {
		return nil, err
	}
	if k, err = headsForward(k, B, T, KH, HD); err != nil {
		return nil, err
	}
	if v, err = headsForward(v, B, T, KH, HD); err != nil {
		return nil, err
	}
	if q, err = blk.QNorm.Forward(q); err != nil {
		return nil, err
	}
	if k, err = blk.KNorm.Forward(k); err != nil {
		return nil, err
	}
	if q, err = m.rope(q, pos); err != nil {
		return nil, err
	}
	if m.keepQuery {
		m.keptQuery = q // the normalized, rotated query (ACE Music's refiner reads it)
	}
	if k, err = m.rope(k, pos); err != nil {
		return nil, err
	}
	if onDevice {
		// The device step: the indexer writes at positions read on the
		// device, into buffers as long as the key / value ones.
		kbuf, _, _, err := cache.ensureBuf(layer, k, T)
		if err != nil {
			return nil, err
		}
		end := region("attention.indexer")
		if index, err = m.indexDevice(blk, h, layer, kbuf.Dim(2), cache.capturing); err != nil {
			return nil, err
		}
		end()
	}
	kvPrior := 0
	var ctx *tensor.Tensor // (B, NH, T, HD)
	if m.spec != nil {
		if ctx, err = m.spec.attend(cache, layer, q, k, v, m.attnScaleVal, m.specSparse(cache, layer, index)); err != nil {
			return nil, err
		}
	} else if index != nil && T == 1 && m.Cfg.Qwen4.sparse(m.q4.prior+1) && onDevice {
		kbuf, vbuf, prior, err := cache.ensureBuf(layer, k, 1)
		if err != nil {
			return nil, err
		}
		if err := ops.KVAppend(kbuf, vbuf, k, v, pos); err != nil {
			return nil, err
		}
		if err := cache.setView(layer, prior+1); err != nil {
			return nil, err
		}
		end := region("attention.sparse")
		if ctx, err = m.sparseStepDevice(cache, layer, 0, q, index); err != nil {
			return nil, err
		}
		end()
	} else if index != nil && T == 1 && m.Cfg.Qwen4.sparse(m.q4.prior+1) {
		if _, _, err = cache.appendKV(layer, k, v); err != nil {
			return nil, err
		}
		if ctx, err = m.sparseStep(cache, layer, m.q4.prior, q, index); err != nil {
			return nil, err
		}
	} else if cache != nil && T == 1 {
		// Decode step: append and attend with the position read on the
		// device, the same launches at every position.
		if ctx, err = cache.decodeAttend(layer, q, k, v, pos, m.attnScaleVal, 0); err != nil {
			return nil, err
		}
	} else {
		if cache != nil {
			// Fixed-capacity cache: in-place append, strided views (see
			// KVCache.appendKV).
			if cache.K[layer] != nil {
				kvPrior = cache.K[layer].Dim(2)
			}
			if k, v, err = cache.appendKV(layer, k, v); err != nil {
				return nil, err
			}
		}
		if flash {
			ctx, err = flashAttend(q, k, v)
		} else if index != nil && m.Cfg.Qwen4.sparse(m.q4.prior+T) && fullMask == nil && m.sparseFlashOK() {
			ctx, err = m.sparseFlash(cache, layer, q, index, pos)
		} else {
			var mask *tensor.Tensor
			if T > 1 {
				if mask = fullMask; index != nil && m.Cfg.Qwen4.sparse(m.q4.prior+T) {
					if mask, err = m.sparseMask(index, layer, q.DType()); err != nil {
						return nil, err
					}
				}
				if mask == nil && !m.bidirectional {
					if mask, err = m.causalMask(T, kvPrior, q.DType(), dev); err != nil {
						return nil, err
					}
				}
			}
			ctx, err = scoredAttend(q, k, v, m.attnScaleVal, mask)
		}
		if err != nil {
			return nil, err
		}
	}
	if ctx, err = autograd.Reshape(ctx, B, NH, T, HD); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Permute(ctx, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Contiguous(ctx); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Reshape(ctx, B, T, NH*HD); err != nil {
		return nil, err
	}
	if gate != nil {
		sg, err := ops.Sigmoid(gate)
		if err != nil {
			return nil, err
		}
		if ctx, err = ops.Mul(ctx, sg); err != nil {
			return nil, err
		}
	}
	return blk.OProj.Forward(ctx)
}

// deltaNet is the Gated DeltaNet mixer (transformers' Qwen3_5GatedDeltaNet).
// The short conv, the delta rule and the gated norm run in F32, as the
// reference does; the projections run at the activation dtype.
func (m *Qwen35) deltaNet(blk *qwen35Block, h *tensor.Tensor, B, T int, cache *KVCache, layer int) (*tensor.Tensor, error) {
	cfg := m.Cfg
	Hk, Hv, dk, dv := cfg.LinearKHeads, cfg.LinearVHeads, cfg.LinearKDim, cfg.LinearVDim
	act := cfg.activationDType()
	toF32 := func(x *tensor.Tensor) (*tensor.Tensor, error) {
		if x.DType() == dtype.F32 {
			return x, nil
		}
		return ops.Cast(x, dtype.F32)
	}
	var qkv, bProj, aProj, z *tensor.Tensor
	var err error
	if fusedRow(h, blk.InQKV, blk.InZ, blk.InB, blk.InA) {
		// Decode: all four projections in one launch (the 16-wide a / b
		// ones cost a launch each otherwise).
		outs, err := ops.LinearMulti(h, []*tensor.Tensor{blk.InQKV.W, blk.InZ.W, blk.InB.W, blk.InA.W}, dtype.BF16)
		if err != nil {
			return nil, err
		}
		qkv, z, bProj, aProj = outs[0], outs[1], outs[2], outs[3]
	} else if qkv, err = blk.InQKV.Forward(h); err != nil {
		return nil, err
	}
	if qkv, err = toF32(qkv); err != nil {
		return nil, err
	}
	// (B, T, C) → (B, C, T) for the conv, and back (free views for one token).
	if qkv, err = transposeContig(qkv, 1, 2); err != nil {
		return nil, err
	}
	var convState, recState *tensor.Tensor
	if cache != nil {
		convState, recState = cache.Conv[layer], cache.Rec[layer]
	}
	// One token with a state already held: update it in place, so decode
	// steps keep their state addresses (no copy-back, graph-stable).
	inPlace := m.spec == nil && cache != nil && T == 1 && convState != nil && recState != nil && convState.IsContiguous() && convState.Offset() == 0
	raw := qkv
	if inPlace {
		qkv, err = ops.CausalConv1dDepthwiseInPlace(qkv, blk.ConvW, convState, true)
	} else {
		qkv, convState, err = ops.CausalConv1dDepthwise(qkv, blk.ConvW, convState, true)
	}
	if err != nil {
		return nil, err
	}
	if qkv, err = transposeContig(qkv, 1, 2); err != nil {
		return nil, err
	}
	if m.keepQuery {
		m.keptQuery = qkv // q, k, v after the short conv, F32 (ACE Music's refiner reads q)
	}
	// The gates from their raw projections: beta = σ(b),
	// g = −exp(A_log) · softplus(a + dt_bias) ≤ 0, computed inside the rule.
	if bProj == nil {
		if bProj, err = blk.InB.Forward(h); err != nil {
			return nil, err
		}
		if aProj, err = blk.InA.Forward(h); err != nil {
			return nil, err
		}
	}
	if act != dtype.BF16 {
		if bProj, err = toF32(bProj); err != nil {
			return nil, err
		}
		if aProj, err = toF32(aProj); err != nil {
			return nil, err
		}
	}
	mode := m.deltaMode
	if m.spec != nil {
		mode = ops.GatedDeltaRecurrent // a decode step's arithmetic, and one launch on CUDA
	}
	out, recState, err := ops.GatedDeltaRuleFused(qkv, aProj, bProj, blk.DtBias, blk.NegA, recState, Hk, dk, Hv, dv, cfg.VHeadsTiled,
		ops.GatedDeltaOptions{Mode: mode, QKL2Norm: true, InPlace: inPlace})
	if err != nil {
		return nil, err
	}
	if m.spec != nil {
		m.spec.delta[layer] = specDelta{raw: raw, qkv: qkv, a: aProj, b: bProj, conv: convState, rec: recState}
	} else if cache != nil {
		// One token: the new state is copied into the buffer held, so its
		// address is stable across decode steps.
		if err := cache.keepState(layer, convState, recState, T == 1); err != nil {
			return nil, err
		}
	}
	// Gated RMSNorm over dv per head: norm(o) · w · silu(z) (Qwen4: sigmoid(z)),
	// back at the activation dtype.
	if z == nil {
		if z, err = blk.InZ.Forward(h); err != nil {
			return nil, err
		}
	}
	if z.DType() != dtype.BF16 {
		if z, err = toF32(z); err != nil {
			return nil, err
		}
	}
	if z, err = autograd.Reshape(z, B, T, Hv, dv); err != nil {
		return nil, err
	}
	if q := cfg.Qwen4; q != nil && q.SigmoidGate {
		o := &iop{}
		out = o.do(func() (*tensor.Tensor, error) { return blk.GNorm.Forward(out) })
		out, err = o.cast(o.mul(out, o.un(ops.Sigmoid, o.f32(z))), act), o.err
	} else {
		out, err = ops.GatedRMSNormSiLU(out, z, blk.GNorm.Weight, blk.GNorm.Eps, act)
	}
	if err != nil {
		return nil, err
	}
	if out, err = autograd.Reshape(out, B, T, Hv*dv); err != nil {
		return nil, err
	}
	return blk.OutProj.Forward(out)
}

// rope rotates the first rotaryDim dims of each head (partial RoPE); for
// text-only input MRoPE's three position streams are identical, so this is
// plain RoPE over those dims.
func (m *Qwen35) rope(x, pos *tensor.Tensor) (*tensor.Tensor, error) {
	return m.ropeWith(x, pos, m.mrope)
}

// ropeWith is rope at the positions pos, or with the cos / sin tables t.
func (m *Qwen35) ropeWith(x, pos *tensor.Tensor, t *[2]*tensor.Tensor) (*tensor.Tensor, error) {
	rot := m.Cfg.rotaryDim()
	if t != nil {
		r, err := narrowContig(x, 3, 0, rot)
		if err != nil {
			return nil, err
		}
		if r, err = rotateHalfLast(r, t[0], t[1]); err != nil {
			return nil, err
		}
		if rot >= x.Dim(3) {
			return r, nil
		}
		pass, err := x.Narrow(3, rot, x.Dim(3)-rot)
		if err != nil {
			return nil, err
		}
		return ops.Concat([]*tensor.Tensor{r, pass}, 3)
	}
	return ops.RoPEPartial(x, pos, m.Cfg.RopeBase, rot)
}

func narrowContig(x *tensor.Tensor, dim, start, n int) (*tensor.Tensor, error) {
	v, err := x.Narrow(dim, start, n)
	if err != nil {
		return nil, err
	}
	return v.Contiguous()
}

func transposeContig(x *tensor.Tensor, i, j int) (*tensor.Tensor, error) {
	v, err := x.Transpose(i, j)
	if err != nil {
		return nil, err
	}
	return v.Contiguous()
}

var _ CausalLM = (*Qwen35)(nil)

// DecodeGraphOK: the text decode step reads its position on the device
// at every layer (full attention and DeltaNet alike); only the
// multimodal forward, with its per-token mRoPE tables, does not. Qwen4
// needs its device step.
func (m *Qwen35) DecodeGraphOK() error {
	if m.mrope != nil {
		return fmt.Errorf("multimodal rope tables in use")
	}
	if m.beforeBlock != nil && !m.hooksGraphSafe || m.afterBlock != nil {
		return fmt.Errorf("a hook between layers reads host state")
	}
	if m.Cfg.Qwen4 != nil {
		// The device step (qwen4_step.go) keeps the n-grams and the sparse
		// attention's blocks on the device.
		if err := m.qwen4DeviceOK(m.device()); err != nil {
			return err
		}
	}
	for i, b := range m.Blocks {
		if b.MoE != nil && (b.MoE.GateUpQ4 != nil || b.MoE.GateUpF8 != nil || b.MoE.Stream != nil) {
			return fmt.Errorf("layer %d routes 4-bit / FP8 / streamed experts on the host", i)
		}
	}
	return nil
}

// attnScaleFor is 1/√hd as the attention applies it: rounded to BF16 when
// the scores are BF16, as the (1,) scale tensor it replaced was.
func attnScaleFor(hd int, act dtype.DType) float64 {
	v := float32(1 / math.Sqrt(float64(hd)))
	if act == dtype.BF16 {
		v = bf16RoundF32(v)
	}
	return float64(v)
}

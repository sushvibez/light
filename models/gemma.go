package models

import (
	"fmt"
	"math"
	"sync"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Gemma3Config describes a Gemma 3 text decoder (Gemma3ForCausalLM). It
// differs from Llama in: embeddings scaled by √D, RMSNorm with (1+w) gain,
// four norms per block (pre/post attention, pre/post MLP), QK-norm over the
// head dim, GELU-tanh gated MLP, per-layer local (sliding window, RoPE base
// 10k) / global (RoPE base 1M) attention in a 5:1 pattern, query scaling by
// query_pre_attn_scalar^-½ and optional logit soft-capping (Gemma 2).
type Gemma3Config struct {
	VocabSize          int
	HiddenSize         int
	IntermediateSize   int
	NumLayers          int
	NumHeads           int
	NumKVHeads         int
	HeadDim            int
	MaxPosition        int
	RopeBase           float64 // global layers (1e6)
	RopeLocalBase      float64 // sliding layers (1e4)
	RopeScale          float64 // linear rope_scaling factor on global layers (Gemma 3 4B+: 8); ≤1 = none
	RmsEps             float64
	QueryPreAttnScalar float64 // attention scale = QueryPreAttnScalar^-½ (HeadDim when 0)
	SlidingWindow      int
	SlidingLayers      []bool  // per layer; nil = all local when SlidingWindow > 0
	FinalLogitSoftcap  float64 // 0 = none (Gemma 3); 30 for Gemma 2
	AttnLogitSoftcap   float64 // 0 = none (Gemma 3); 50 for Gemma 2
	NoQKNorm           bool    // Gemma 2 has no q_norm / k_norm (Gemma 3 does)
	// Gemma1: two norms per block (input_layernorm before attention,
	// post_attention_layernorm before the MLP; PreFFNorm holds the latter),
	// no post-attention / post-MLP norms (Gemma 1, PaliGemma 1).
	Gemma1      bool
	WeightDType dtype.DType

	// Muse Glimmer (meta-models/Muse-Glimmer-30B) runs on this skeleton
	// with the following switches; all zero for Gemma 2 / 3.
	EmbedNorm        bool      // weightless RMSNorm after the lookup instead of the √D scale
	LayerRopeBase    []float64 // per-layer RoPE base, 0 = NoPE; nil = RopeBase / RopeLocalBase
	AttnOutputGate   bool      // ctx ⊙ sigmoid(gate_proj(h)) before o_proj (h = the normed layer input)
	QScale           float64   // q multiplied after its norm (Muse Glimmer qk_scale_factor 3.87); 0 = 1
	SiLUMLP          bool      // SiLU-gated MLP (Gemma: GELU-tanh)
	PostNormEps      float64   // eps of the post-attention / post-FFN norms; 0 = RmsEps
	OutputMultiplier float64   // logits scaled before the softcap; 0 = 1
	UntiedHead       bool      // separate lm_head (Gemma ties it to the embedding)
	// Bidirectional drops the causal mask (T5Gemma's encoder): every token
	// sees every other, sliding layers those within the window either side
	// (|i − j| ≤ SlidingWindow, transformers' bidirectional overlay).
	Bidirectional bool
	// BidiSplitWindow (T5Gemma 2's text encoder, Breeze TTS 2): a
	// bidirectional sliding window W is split around the query, keys from
	// i − ((W+1)/2 − 1) to i + W/2 (flash attention's window_size).
	BidiSplitWindow bool

	// lazyWeights: allocate no Linear or embedding weights (the GGUF loader
	// installs its block-quantized tensors).
	lazyWeights bool
}

type gemmaBlock struct {
	InNorm, PostAttnNorm, PreFFNorm, PostFFNorm *nn.RMSNorm // F32 weights holding (1+w)
	QNorm, KNorm                                *nn.RMSNorm // over HeadDim
	QProj, KProj, VProj, OProj                  *nn.Linear
	AttnGate                                    *nn.Linear // Muse Glimmer output gate; nil otherwise
	GateProj, UpProj, DownProj                  *nn.Linear
	sliding                                     bool
}

// Gemma3 is a Gemma 3 text model. Weights are installed by LoadGemma3FromHF.
type Gemma3 struct {
	Cfg       Gemma3Config
	TokenEmb  *nn.Embedding
	Blocks    []*gemmaBlock
	FinalNorm *nn.RMSNorm
	LMHead    *nn.Linear // tied to TokenEmb

	embScale  *tensor.Tensor // (1,) √D rounded to the activation dtype
	embNorm   *nn.RMSNorm    // weightless (ones) RMSNorm on the embedding, when Cfg.EmbedNorm
	attnScale *tensor.Tensor // (1,) QueryPreAttnScalar^-½
	// attnScaleVal is attnScale's value as the decode kernel takes it (a
	// scalar argument), rounded like the tensor.
	attnScaleVal float64
	masks        map[[4]int]*tensor.Tensor
	masksDev     device.Device
	// prefix > 0 while ForwardEmbeds runs a prefix-LM prefill: positions
	// below it attend each other both ways (PaliGemma's image + prompt).
	prefix  int
	invFreq *tensor.Tensor // (HeadDim/2,) global-layer table with RopeScale applied; nil when RopeScale ≤ 1
}

func (cfg Gemma3Config) activationDType() dtype.DType {
	if cfg.WeightDType == dtype.BF16 {
		return dtype.BF16
	}
	return dtype.F32
}

func (cfg Gemma3Config) isSliding(layer int) bool {
	if cfg.SlidingWindow <= 0 {
		return false
	}
	if cfg.SlidingLayers == nil {
		return true
	}
	return layer < len(cfg.SlidingLayers) && cfg.SlidingLayers[layer]
}

// NewGemma3 allocates an uninitialised model (loaders fill the weights).
func NewGemma3(cfg Gemma3Config, dev device.Device) (*Gemma3, error) {
	if cfg.HeadDim%2 != 0 {
		return nil, fmt.Errorf("gemma3: HeadDim must be even (got %d)", cfg.HeadDim)
	}
	if cfg.NumKVHeads <= 0 || cfg.NumHeads%cfg.NumKVHeads != 0 {
		return nil, fmt.Errorf("gemma3: NumHeads %d not divisible by NumKVHeads %d", cfg.NumHeads, cfg.NumKVHeads)
	}
	if cfg.WeightDType != dtype.BF16 {
		cfg.WeightDType = dtype.F32
	}
	act := cfg.activationDType()
	D, NH, KH, HD, IM := cfg.HiddenSize, cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim, cfg.IntermediateSize
	var emb *nn.Embedding
	var err error
	if !cfg.lazyWeights {
		if emb, err = nn.NewEmbeddingUninit(cfg.VocabSize, D, act, dev); err != nil {
			return nil, err
		}
	}
	norm := func(n int) (*nn.RMSNorm, error) { return nn.NewRMSNormWithDType(n, cfg.RmsEps, dtype.F32, dev) }
	postEps := cfg.RmsEps
	if cfg.PostNormEps > 0 {
		postEps = cfg.PostNormEps
	}
	postNorm := func(n int) (*nn.RMSNorm, error) { return nn.NewRMSNormWithDType(n, postEps, dtype.F32, dev) }
	lin := func(in, out int) (*nn.Linear, error) {
		if cfg.lazyWeights {
			return nn.NewLinearPlaceholder(in, out, false, dev)
		}
		return nn.NewLinearUninit(in, out, false, act, dev)
	}
	blocks := make([]*gemmaBlock, cfg.NumLayers)
	for i := range blocks {
		b := &gemmaBlock{sliding: cfg.isSliding(i)}
		var errs []error
		push := func(err error) {
			if err != nil {
				errs = append(errs, err)
			}
		}
		b.InNorm, err = norm(D)
		push(err)
		b.PreFFNorm, err = norm(D)
		push(err)
		if !cfg.Gemma1 {
			b.PostAttnNorm, err = postNorm(D)
			push(err)
			b.PostFFNorm, err = postNorm(D)
			push(err)
		}
		if !cfg.NoQKNorm {
			b.QNorm, err = norm(HD)
			push(err)
			b.KNorm, err = norm(HD)
			push(err)
		}
		b.QProj, err = lin(D, NH*HD)
		push(err)
		b.KProj, err = lin(D, KH*HD)
		push(err)
		b.VProj, err = lin(D, KH*HD)
		push(err)
		b.OProj, err = lin(NH*HD, D)
		push(err)
		if cfg.AttnOutputGate {
			b.AttnGate, err = lin(D, NH*HD)
			push(err)
		}
		b.GateProj, err = lin(D, IM)
		push(err)
		b.UpProj, err = lin(D, IM)
		push(err)
		b.DownProj, err = lin(IM, D)
		push(err)
		if len(errs) > 0 {
			return nil, fmt.Errorf("gemma3 layer %d: %w", i, errs[0])
		}
		blocks[i] = b
	}
	fn, err := norm(D)
	if err != nil {
		return nil, err
	}
	var head *nn.Linear
	if cfg.UntiedHead || cfg.lazyWeights {
		head, err = lin(D, cfg.VocabSize)
	} else {
		head, err = nn.NewLinearTied(emb.Weight, false, dev)
	}
	if err != nil {
		return nil, err
	}
	var embNorm *nn.RMSNorm
	if cfg.EmbedNorm {
		if embNorm, err = norm(D); err != nil { // ones: weightless
			return nil, err
		}
	}
	scalar := func(v float64) (*tensor.Tensor, error) {
		t, err := tensor.New([]float32{float32(v)}, []int{1}, dev)
		if err != nil {
			return nil, err
		}
		if act != dtype.F32 {
			return ops.Cast(t, act) // rounds exactly as HF's `.to(weight.dtype)` does
		}
		return t, nil
	}
	embScale, err := scalar(math.Sqrt(float64(D)))
	if err != nil {
		return nil, err
	}
	qs := cfg.QueryPreAttnScalar
	if qs == 0 {
		qs = float64(HD)
	}
	attnScale, err := scalar(1 / math.Sqrt(qs))
	if err != nil {
		return nil, err
	}
	attnScaleVal := float32(1 / math.Sqrt(qs))
	if act == dtype.BF16 {
		attnScaleVal = bf16RoundF32(attnScaleVal)
	}
	return &Gemma3{Cfg: cfg, TokenEmb: emb, Blocks: blocks, FinalNorm: fn, LMHead: head,
		embScale: embScale, embNorm: embNorm, attnScale: attnScale, attnScaleVal: float64(attnScaleVal)}, nil
}

// DecodeGraphOK: the single-token step reads its position (and each
// sliding layer's window start) on the device; only Gemma 2's attention
// softcap keeps the concat path.
func (m *Gemma3) DecodeGraphOK() error {
	if m.Cfg.AttnLogitSoftcap > 0 {
		return fmt.Errorf("attention logit softcap %.0f", m.Cfg.AttnLogitSoftcap)
	}
	return nil
}

func (m *Gemma3) NumLayers() int     { return m.Cfg.NumLayers }
func (m *Gemma3) VocabSize() int     { return m.Cfg.VocabSize }
func (m *Gemma3) MaxContext() int    { return m.Cfg.MaxPosition }
func (m *Gemma3) SlidingWindow() int { return m.Cfg.SlidingWindow }

// Parameters lists every weight once (the LM head is tied unless UntiedHead).
func (m *Gemma3) Parameters() []*tensor.Tensor {
	ps := []*tensor.Tensor{m.TokenEmb.Weight}
	for _, b := range m.Blocks {
		for _, n := range []*nn.RMSNorm{b.InNorm, b.PostAttnNorm, b.PreFFNorm, b.PostFFNorm, b.QNorm, b.KNorm} {
			if n != nil {
				ps = append(ps, n.Weight)
			}
		}
		for _, l := range []*nn.Linear{b.QProj, b.KProj, b.VProj, b.OProj, b.AttnGate, b.GateProj, b.UpProj, b.DownProj} {
			if l != nil {
				ps = append(ps, l.W)
			}
		}
	}
	if m.Cfg.UntiedHead {
		ps = append(ps, m.LMHead.W)
	}
	return append(ps, m.FinalNorm.Weight)
}

func (m *Gemma3) ParamCount() int {
	n := 0
	for _, p := range m.Parameters() {
		n += p.NumElements()
	}
	return n
}

// Forward is a stateless ForwardWithCache.
func (m *Gemma3) Forward(tokens *tensor.Tensor) (*tensor.Tensor, error) {
	return m.ForwardWithCache(tokens, nil)
}

// ForwardWithCache runs tokens (B, T) I64 and returns F32 logits (B, T, V).
func (m *Gemma3) ForwardWithCache(tokens *tensor.Tensor, cache *KVCache) (*tensor.Tensor, error) {
	if tokens.Rank() != 2 || tokens.DType() != dtype.I64 {
		return nil, fmt.Errorf("Gemma3.Forward: tokens must be (B, T) I64, got %v %v", tokens.Shape(), tokens.DType())
	}
	T := tokens.Dim(1)
	prior := 0
	if cache != nil {
		if len(cache.K) != m.Cfg.NumLayers {
			return nil, fmt.Errorf("Gemma3.ForwardWithCache: cache has %d layers, model %d", len(cache.K), m.Cfg.NumLayers)
		}
		prior = cache.Len
	}
	if prior+T > m.Cfg.MaxPosition {
		return nil, fmt.Errorf("Gemma3.Forward: sequence length %d > MaxPosition %d", prior+T, m.Cfg.MaxPosition)
	}
	h, err := m.Embed(tokens)
	if err != nil {
		return nil, err
	}
	return m.decoder(h, cache, prior)
}

// Embed is the scaled token embedding the decoder layers take (× √D, or
// Muse Glimmer's weightless norm): transformers' GemmaTextScaledWordEmbedding.
func (m *Gemma3) Embed(tokens *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, err
	}
	if m.embNorm != nil {
		return m.embNorm.Forward(h)
	}
	return ops.Mul(h, m.embScale)
}

// ForwardEmbeds runs input embeddings h (B, T, D), already scaled as Embed
// does (PaliGemma scatters its image rows into them unscaled), and returns
// F32 logits (B, T, V). With prefix > 0 the first prefix positions of the
// sequence attend each other both ways, on sliding layers too, as
// transformers' blockwise overlay for token_type_ids 0: PaliGemma's
// prefix-LM prefill over the image and the prompt; later tokens are causal.
func (m *Gemma3) ForwardEmbeds(h *tensor.Tensor, cache *KVCache, prefix int) (*tensor.Tensor, error) {
	if h.Rank() != 3 || h.Dim(2) != m.Cfg.HiddenSize {
		return nil, fmt.Errorf("Gemma3.ForwardEmbeds: embeddings %v, want (B, T, %d)", h.Shape(), m.Cfg.HiddenSize)
	}
	prior := 0
	if cache != nil {
		if len(cache.K) != m.Cfg.NumLayers {
			return nil, fmt.Errorf("Gemma3.ForwardEmbeds: cache has %d layers, model %d", len(cache.K), m.Cfg.NumLayers)
		}
		prior = cache.Len
	}
	if prior+h.Dim(1) > m.Cfg.MaxPosition {
		return nil, fmt.Errorf("Gemma3.ForwardEmbeds: sequence length %d > MaxPosition %d", prior+h.Dim(1), m.Cfg.MaxPosition)
	}
	m.prefix = prefix
	defer func() { m.prefix = 0 }()
	return m.decoder(h, cache, prior)
}

// decoder runs the layers, the final norm and the LM head on embeddings h.
func (m *Gemma3) decoder(h *tensor.Tensor, cache *KVCache, prior int) (*tensor.Tensor, error) {
	B, T := h.Dim(0), h.Dim(1)
	dev := h.Device()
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
	for i, blk := range m.Blocks {
		if h, err = m.runBlock(blk, h, B, T, pos, dev, cache, i); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
	}
	if h, err = m.FinalNorm.Forward(h); err != nil {
		return nil, err
	}
	if cache != nil {
		if err := cache.advance(T); err != nil {
			return nil, err
		}
	}
	logits, err := m.LMHead.Forward(h)
	if err != nil {
		return nil, err
	}
	if logits.DType() != dtype.F32 {
		if logits, err = ops.Cast(logits, dtype.F32); err != nil {
			return nil, err
		}
	}
	if mult := m.Cfg.OutputMultiplier; mult != 0 && mult != 1 {
		if logits, err = ops.Affine(logits, float64(float32(mult)), 0); err != nil {
			return nil, err
		}
	}
	if c := m.Cfg.FinalLogitSoftcap; c > 0 {
		if logits, err = softcap(logits, c); err != nil {
			return nil, err
		}
	}
	return logits, nil
}

// mulScalarF32 returns x · s with the product formed in F32 and rounded
// once to x's dtype. One launch with the scalar as a kernel argument: a
// (1,) tensor per call would be an upload per step, which a captured
// decode graph cannot contain.
func mulScalarF32(x *tensor.Tensor, s float64) (*tensor.Tensor, error) {
	if x.DType() == dtype.F32 || x.DType() == dtype.BF16 {
		return ops.Affine(x, float64(float32(s)), 0)
	}
	dt := x.DType()
	x32, err := ops.Cast(x, dtype.F32)
	if err != nil {
		return nil, err
	}
	if x32, err = ops.Affine(x32, float64(float32(s)), 0); err != nil {
		return nil, err
	}
	return ops.Cast(x32, dt)
}

// divScalarF32 is x / s computed in F32 and rounded once to x's dtype
// (PyTorch's 16-bit tensor ÷ Python float). The divisor tensor is kept
// per value and device so the step uploads nothing.
func divScalarF32(x *tensor.Tensor, s float64) (*tensor.Tensor, error) {
	st, err := cachedScalar(float32(s), dtype.F32, x.Device())
	if err != nil {
		return nil, err
	}
	if x.DType() == dtype.F32 {
		return ops.Div(x, st)
	}
	dt := x.DType()
	x32, err := ops.Cast(x, dtype.F32)
	if err != nil {
		return nil, err
	}
	if x32, err = ops.Div(x32, st); err != nil {
		return nil, err
	}
	return ops.Cast(x32, dt)
}

// softcap returns c·tanh(x/c), the factors rounded to x's dtype as the
// (1,) tensors they replaced were.
func softcap(x *tensor.Tensor, c float64) (*tensor.Tensor, error) {
	inv, capV := float32(1/c), float32(c)
	if x.DType() == dtype.BF16 {
		inv, capV = bf16RoundF32(inv), bf16RoundF32(capV)
	}
	y, err := ops.Affine(x, float64(inv), 0)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Tanh(y); err != nil {
		return nil, err
	}
	return ops.Affine(y, float64(capV), 0)
}

var scalarCache sync.Map // scalarKey → *tensor.Tensor

type scalarKey struct {
	v   float32
	dt  dtype.DType
	dev string
}

// cachedScalar returns a (1,) tensor holding v, one per value, dtype and
// device for the life of the process.
func cachedScalar(v float32, dt dtype.DType, dev device.Device) (*tensor.Tensor, error) {
	key := scalarKey{v, dt, dev.String()}
	if t, ok := scalarCache.Load(key); ok {
		return t.(*tensor.Tensor), nil
	}
	t, err := tensor.New([]float32{v}, []int{1}, dev)
	if err != nil {
		return nil, err
	}
	if dt != dtype.F32 {
		if t, err = ops.Cast(t, dt); err != nil {
			return nil, err
		}
	}
	scalarCache.Store(key, t)
	return t, nil
}

func (m *Gemma3) runBlock(blk *gemmaBlock, x *tensor.Tensor, B, T int, pos *tensor.Tensor, dev device.Device, cache *KVCache, layer int) (*tensor.Tensor, error) {
	cfg := m.Cfg
	NH, KH, HD := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	g := NH / KH

	h, err := blk.InNorm.Forward(x)
	if err != nil {
		return nil, err
	}
	q, err := blk.QProj.Forward(h)
	if err != nil {
		return nil, err
	}
	k, err := blk.KProj.Forward(h)
	if err != nil {
		return nil, err
	}
	v, err := blk.VProj.Forward(h)
	if err != nil {
		return nil, err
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
	// QK-norm over the head dim, then RoPE with the layer's base.
	if blk.QNorm != nil {
		if q, err = blk.QNorm.Forward(q); err != nil {
			return nil, err
		}
		if k, err = blk.KNorm.Forward(k); err != nil {
			return nil, err
		}
	}
	if s := cfg.QScale; s != 0 && s != 1 {
		// In F32, as transformers' q * qk_scale_factor (a BF16 scalar
		// would round 3.87 to 3.875 and bias every score by 0.13 %).
		if q, err = mulScalarF32(q, s); err != nil {
			return nil, err
		}
	}
	base := cfg.RopeBase
	window := 0
	if blk.sliding {
		base = cfg.RopeLocalBase
		window = cfg.SlidingWindow
	}
	if cfg.LayerRopeBase != nil {
		base = cfg.LayerRopeBase[layer]
	}
	if base != 0 { // 0: NoPE layer (Muse Glimmer's global layers)
		if q, err = m.rope(q, pos, base, blk.sliding); err != nil {
			return nil, err
		}
		if k, err = m.rope(k, pos, base, blk.sliding); err != nil {
			return nil, err
		}
	}

	kvPrior := 0
	totalT := T
	var ctx *tensor.Tensor // (B, NH, T, HD)
	if cache != nil && T == 1 && cfg.AttnLogitSoftcap == 0 {
		// Decode step over the capacity buffers with the position (and
		// the sliding window's start) read on the device: the same
		// launches at every position, so the step captures into a graph.
		// The cache keeps every position; the window is applied in the
		// kernel, as the mask applies it below.
		if ctx, err = cache.decodeAttend(layer, q, k, v, pos, m.attnScaleVal, window); err != nil {
			return nil, err
		}
	} else if cache != nil {
		if cache.capturing {
			return nil, fmt.Errorf("%w: layer %d does not take the decode path", errNotCapturable, layer)
		}
		if cache.K[layer] != nil {
			kvPrior = cache.K[layer].Dim(2)
			if k, err = ops.Concat([]*tensor.Tensor{cache.K[layer], k}, 2); err != nil {
				return nil, err
			}
			if v, err = ops.Concat([]*tensor.Tensor{cache.V[layer], v}, 2); err != nil {
				return nil, err
			}
		}
		totalT = kvPrior + T
		cache.K[layer], cache.V[layer] = k, v
	}
	if ctx == nil {
		if ctx, err = m.attend(q, k, v, B, T, totalT, kvPrior, window, g, dev); err != nil {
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
	if blk.AttnGate != nil {
		gt, err := blk.AttnGate.Forward(h)
		if err != nil {
			return nil, err
		}
		if gt, err = ops.Sigmoid(gt); err != nil {
			return nil, err
		}
		if ctx, err = ops.Mul(ctx, gt); err != nil {
			return nil, err
		}
	}
	o, err := blk.OProj.Forward(ctx)
	if err != nil {
		return nil, err
	}
	if blk.PostAttnNorm != nil {
		if o, err = blk.PostAttnNorm.Forward(o); err != nil {
			return nil, err
		}
	}
	if x, err = ops.Add(x, o); err != nil {
		return nil, err
	}

	// MLP: down(act(gate(h)) ⊙ up(h)) with act GELU-tanh (SiLU for Muse
	// Glimmer), post-normed before the residual.
	if h, err = blk.PreFFNorm.Forward(x); err != nil {
		return nil, err
	}
	gate, err := blk.GateProj.Forward(h)
	if err != nil {
		return nil, err
	}
	if cfg.SiLUMLP {
		gate, err = ops.SiLU(gate)
	} else {
		gate, err = ops.Gelu(gate)
	}
	if err != nil {
		return nil, err
	}
	up, err := blk.UpProj.Forward(h)
	if err != nil {
		return nil, err
	}
	if gate, err = ops.Mul(gate, up); err != nil {
		return nil, err
	}
	mlp, err := blk.DownProj.Forward(gate)
	if err != nil {
		return nil, err
	}
	if blk.PostFFNorm != nil {
		if mlp, err = blk.PostFFNorm.Forward(mlp); err != nil {
			return nil, err
		}
	}
	return ops.Add(x, mlp)
}

// attend is the prefill attention core: q (B, NH, T, HD) against k, v
// (B, KH, totalT, HD) repeated over the GQA group, scaled, softcapped
// (Gemma 2) and masked, as (B·NH, T, HD).
func (m *Gemma3) attend(q, k, v *tensor.Tensor, B, T, totalT, kvPrior, window, g int, dev device.Device) (*tensor.Tensor, error) {
	cfg := m.Cfg
	NH, KH, HD := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	var err error
	if k, err = repeatKV(k, g, B, KH, totalT, HD); err != nil {
		return nil, err
	}
	if v, err = repeatKV(v, g, B, KH, totalT, HD); err != nil {
		return nil, err
	}
	if q, err = autograd.Reshape(q, B*NH, T, HD); err != nil {
		return nil, err
	}
	if k, err = autograd.Reshape(k, B*NH, totalT, HD); err != nil {
		return nil, err
	}
	if v, err = autograd.Reshape(v, B*NH, totalT, HD); err != nil {
		return nil, err
	}
	kT, err := autograd.Transpose(k, 1, 2)
	if err != nil {
		return nil, err
	}
	if kT, err = autograd.Contiguous(kT); err != nil {
		return nil, err
	}
	scores, err := autograd.MatMul(q, kT)
	if err != nil {
		return nil, err
	}
	if scores, err = ops.Mul(scores, m.attnScale); err != nil {
		return nil, err
	}
	if c := cfg.AttnLogitSoftcap; c > 0 {
		if scores, err = softcap(scores, c); err != nil {
			return nil, err
		}
	}
	if T > 1 || (window > 0 && totalT > window) || m.prefix > 0 {
		mask, err := m.mask(T, kvPrior, window, scores.DType(), dev)
		if err != nil {
			return nil, err
		}
		if scores, err = ops.Add(scores, mask); err != nil {
			return nil, err
		}
	}
	attn, err := ops.Softmax(scores, -1)
	if err != nil {
		return nil, err
	}
	return autograd.MatMul(attn, v)
}

// mask returns the cached (T, prior+T) additive causal / sliding-window mask.
func (m *Gemma3) mask(T, prior, window int, dt dtype.DType, dev device.Device) (*tensor.Tensor, error) {
	if m.masks == nil || m.masksDev == nil || !m.masksDev.SameAs(dev) {
		m.masks = map[[4]int]*tensor.Tensor{}
		m.masksDev = dev
	}
	key := [4]int{T, prior, window, m.prefix}
	if t, ok := m.masks[key]; ok && t.DType() == dt {
		return t, nil
	}
	total := prior + T
	negInf := float32(math.Inf(-1))
	data := make([]float32, T*total)
	for i := range T {
		p := prior + i
		if m.Cfg.Bidirectional {
			if window > 0 {
				left, right := window, window
				if m.Cfg.BidiSplitWindow {
					left, right = (window+1)/2-1, window/2
				}
				for j := range total {
					if j < p-left || j > p+right {
						data[i*total+j] = negInf
					}
				}
			}
			continue
		}
		for j := p + 1; j < total; j++ {
			data[i*total+j] = negInf
		}
		if window > 0 {
			for j := 0; j <= p-window; j++ {
				data[i*total+j] = negInf
			}
		}
		if p < m.prefix { // prefix-LM block: both ways, whatever the window
			for j := range min(m.prefix, total) {
				data[i*total+j] = 0
			}
		}
	}
	t, err := tensor.New(data, []int{T, total}, dev)
	if err != nil {
		return nil, err
	}
	if dt != dtype.F32 {
		if t, err = ops.Cast(t, dt); err != nil {
			return nil, err
		}
	}
	if len(m.masks) > 64 {
		m.masks = map[[4]int]*tensor.Tensor{}
	}
	m.masks[key] = t
	return t, nil
}

var _ CausalLM = (*Gemma3)(nil)

// rope rotates x by position. Global layers of the 4B+ checkpoints use
// linear scaling (inv_freq / RopeScale, i.e. positions / 8); local layers
// never scale (transformers' rotary_emb_local drops rope_scaling).
func (m *Gemma3) rope(x, pos *tensor.Tensor, base float64, sliding bool) (*tensor.Tensor, error) {
	if sliding || m.Cfg.RopeScale <= 1 {
		return ops.RoPE(x, pos, base)
	}
	if m.invFreq == nil || !m.invFreq.Device().SameAs(x.Device()) {
		half := m.Cfg.HeadDim / 2
		table := make([]float32, half)
		for i := range table {
			table[i] = float32(math.Pow(base, -2*float64(i)/float64(m.Cfg.HeadDim)) / m.Cfg.RopeScale)
		}
		t, err := tensor.New(table, []int{half}, x.Device())
		if err != nil {
			return nil, err
		}
		m.invFreq = t
	}
	return ops.RoPEWithInvFreq(x, pos, m.invFreq)
}

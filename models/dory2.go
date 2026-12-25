package models

import (
	"fmt"
	"math"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Dory2 is NVIDIA Nemotron Dory2.0 (model_type dory2, Dory2ForCausalLM), a
// looped hybrid of gated delta product (GDP) and attention layers, ported
// from the release's vLLM model (vllm/model_executor/models/dory2.py and
// layers/mamba/gdn/gated_delta_product.py on the branch the model card
// names):
//
//   - one pre-norm residual sublayer per layer_types entry: a GDP mixer
//     (linear_attention), grouped-query attention without positional
//     embedding (full_attention) or a squared-ReLU MLP (mlp);
//   - an input block, a recurrent block run K times ("loops") and an
//     output block. The loop state starts as the input block's output h;
//     each loop runs the recurrent block on state + h (on later loops
//     through a conditioned RMSNorm entry plus a conditioned mix of h),
//     then state += sigmoid(W x + b)·softplus(base_alpha)·(out − state)
//     with x the loop input, then a conditioned exit gate blends from the
//     pre-loop state;
//   - every recurrent- and output-block sublayer is loop-conditioned
//     (AdaLN): its normed input is scaled and shifted, passed through a
//     gated low-rank adapter, and its branch output gated, all functions of
//     a conditioning vector of the loop's progress (t+1)/K (1 for the output
//     block) and budget min(K, max)/max.
//
// The GDP mixer applies m = linear_num_householder delta-rule steps per
// token (decay on the first, the query read after the last), which is the
// gated delta rule over a virtual sequence of m steps per token; it runs on
// ops.GatedDeltaRule that way.
//
// Loops is the loop count, a runtime choice (default n_recurrent_loops; the
// card recommends 1-4). LastLoopKV selects recurrent_kv_cache_mode
// "last_loop": one KV cache per recurrent attention layer holding the last
// loop's keys and values (earlier loops read the earlier tokens' last-loop
// entries), instead of one cache per loop.
type Dory2 struct {
	Cfg        Dory2Config
	Loops      int
	LastLoopKV bool

	Embed  *nn.Embedding
	Layers []*dory2Layer
	NormF  *tensor.Tensor
	LMHead *nn.Linear

	CondIn, CondOut             *nn.Linear // loop_conditioner.mlp.0 / .2
	EntryNorm                   *tensor.Tensor
	EntryGamma, EntryBeta, Exit *nn.Linear
	InputMix                    *nn.Linear // nil without loop_input_mixing
	StateProj                   *nn.Linear
	StateAlpha                  *tensor.Tensor // softplus(base_alpha_raw)

	dev    device.Device
	mu     sync.Mutex
	tables map[int][]*dory2Cond
	ones   map[int]*tensor.Tensor
}

// Dory2Config is the release's config.json.
type Dory2Config struct {
	VocabSize, Hidden, NumLayers           int
	LayerTypes                             []string
	NIn, NRec, NOut, NLoops                int
	KVMode                                 string
	Heads, KVHeads, HeadDim, Intermediate  int
	LinVHeads, LinVDim, LinKHeads, LinKDim int
	ConvK, Householder                     int
	CondHidden, CondMaxLoops, AdapterRank  int
	InputMixing                            bool
	Eps                                    float64
	MaxPos                                 int
	EOS                                    []int
}

type dory2Layer struct {
	Kind string // linear_attention, full_attention, mlp
	Norm *tensor.Tensor

	// GDP: one projection, rows z | v_0..v_{m-1} | k_0..k_{m-1} | q | b_0..b_{m-1} | a.
	InProj       *nn.Linear
	ConvW        *tensor.Tensor // (conv channels, K)
	DtBias, NegA *tensor.Tensor // (HV,)
	GNorm        *tensor.Tensor // (value dim,)
	OutProj      *nn.Linear
	QKV, O       *nn.Linear // attention
	Up, Down     *nn.Linear // MLP
	Gamma, Beta  *nn.Linear // loop conditioning heads (recurrent and output blocks)
	Gate, AGate  *nn.Linear
	AUp, ADown   *nn.Linear
	conditioned  bool
}

// dory2Cond is the conditioning of one loop step t of a K-loop forward
// (t = K: the output block): per conditioned layer its scale, shift, gate
// and adapter gate, and the seam's entry scale / shift, input mix and exit
// gate, each (D,) or (rank,).
type dory2Cond struct {
	scale, shift, gate, agate          []*tensor.Tensor // by layer index (nil before the recurrent block)
	entryScale, entryShift, mix, exitG *tensor.Tensor
}

// Dory2Cache is the decode state: per layer and loop (slot layer + loop·L;
// input- and output-block layers and last-loop attention use loop 0) the
// attention keys / values (B, KV, S, hd) or the GDP convolution state
// (B, C, K−1) and recurrent state (B, HV, dk, dv). A cache serves one loop
// count and KV mode.
type Dory2Cache struct {
	pos, loops int
	lastLoop   bool
	k, v       []*tensor.Tensor
	conv, rec  []*tensor.Tensor
}

// NewCache returns an empty decode cache for the model's current Loops and
// KV mode.
func (m *Dory2) NewCache() *Dory2Cache {
	n := len(m.Layers) * max(m.Loops, 1)
	return &Dory2Cache{loops: m.Loops, lastLoop: m.LastLoopKV, k: make([]*tensor.Tensor, n), v: make([]*tensor.Tensor, n),
		conv: make([]*tensor.Tensor, n), rec: make([]*tensor.Tensor, n)}
}

// Pos is the number of tokens the cache has seen.
func (c *Dory2Cache) Pos() int { return c.pos }

// Forward returns the logits (B, S, V) of tokens (B, S) without a cache.
func (m *Dory2) Forward(tokens *tensor.Tensor) (*tensor.Tensor, error) {
	return m.ForwardWithCache(tokens, nil)
}

// ForwardWithCache returns the logits (B, S, V) of tokens (B, S) following
// the cache's (nil: none), and extends the cache with them.
func (m *Dory2) ForwardWithCache(tokens *tensor.Tensor, c *Dory2Cache) (*tensor.Tensor, error) {
	K := m.Loops
	if K < 1 {
		return nil, fmt.Errorf("dory2: loop count %d, want at least 1", K)
	}
	if c != nil && (c.loops != K || c.lastLoop != m.LastLoopKV) {
		return nil, fmt.Errorf("dory2: cache made for %d loops (last-loop KV %v), model at %d (%v)", c.loops, c.lastLoop, K, m.LastLoopKV)
	}
	conds, err := m.conditioning(K)
	if err != nil {
		return nil, err
	}
	P := 0
	if c != nil {
		P = c.pos
	}
	cfg := m.Cfg
	L := len(m.Layers)
	o := &iop{}
	h := o.do(func() (*tensor.Tensor, error) { return m.Embed.Forward(tokens) })
	for i := 0; i < cfg.NIn; i++ {
		h = m.layer(o, i, h, nil, c, i, P, true)
	}
	inputH, state := h, h
	for t := range K {
		cd := conds[t]
		loopIn := o.add(state, inputH)
		x := loopIn
		if t > 0 {
			x = o.add(o.mul(m.rms(o, loopIn, m.EntryNorm), cd.entryScale), cd.entryShift)
			if cd.mix != nil {
				x = o.add(x, o.mul(cd.mix, inputH))
			}
		}
		for i := cfg.NIn; i < cfg.NIn+cfg.NRec; i++ {
			slot, commit := i+t*L, true
			if m.LastLoopKV && m.Layers[i].Kind == "full_attention" {
				slot, commit = i, t == K-1
			}
			x = m.layer(o, i, x, cd, c, slot, P, commit)
		}
		beta := o.mul(o.un(ops.Sigmoid, o.lin(m.StateProj, loopIn)), m.StateAlpha)
		next := o.add(state, o.mul(beta, o.sub(x, state)))
		state = o.add(state, o.mul(cd.exitG, o.sub(next, state)))
	}
	h = state
	for i := cfg.NIn + cfg.NRec; i < L; i++ {
		h = m.layer(o, i, h, conds[K], c, i, P, true)
	}
	logits := o.lin(m.LMHead, m.rms(o, h, m.NormF))
	if o.err != nil {
		return nil, o.err
	}
	if c != nil {
		c.pos += tokens.Dim(1)
	}
	return logits, nil
}

// rms is RMSNorm at the config's eps.
func (m *Dory2) rms(o *iop, x, w *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, w, m.Cfg.Eps) })
}

// layer runs sublayer i on x: residual + gate·mixer(modulate(norm(x))).
// slot is its cache slot; commit (attention) keeps this call's keys and
// values in the cache.
func (m *Dory2) layer(o *iop, i int, x *tensor.Tensor, cd *dory2Cond, c *Dory2Cache, slot, P int, commit bool) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	ly := m.Layers[i]
	y := m.rms(o, x, ly.Norm)
	if cd != nil {
		y = o.add(o.mul(y, cd.scale[i]), cd.shift[i])
		if ly.AUp != nil {
			y = o.add(y, o.lin(ly.AUp, o.mul(o.lin(ly.ADown, y), cd.agate[i])))
		}
	}
	switch ly.Kind {
	case "mlp":
		r := o.un(ops.Relu, o.lin(ly.Up, y))
		y = o.lin(ly.Down, o.mul(r, r))
	case "full_attention":
		y = m.attention(o, ly, y, c, slot, P, commit)
	default:
		y = m.gdp(o, ly, y, c, slot)
	}
	if cd != nil {
		y = o.mul(y, cd.gate[i])
	}
	return o.add(x, y)
}

// attention is grouped-query attention without positional embedding over
// the cache slot's keys and values plus this call's (positions P..).
func (m *Dory2) attention(o *iop, ly *dory2Layer, x *tensor.Tensor, c *Dory2Cache, slot, P int, commit bool) *tensor.Tensor {
	cfg := m.Cfg
	B, S := x.Dim(0), x.Dim(1)
	H, KV, hd := cfg.Heads, cfg.KVHeads, cfg.HeadDim
	qkv := o.lin(ly.QKV, x)
	q := o.reshape(o.narrow(qkv, 2, 0, H*hd), B, S, H, hd)
	k := o.reshape(o.narrow(qkv, 2, H*hd, KV*hd), B, S, KV, hd)
	v := o.reshape(o.narrow(qkv, 2, (H+KV)*hd, KV*hd), B, S, KV, hd)
	kh := o.cont(o.perm(k, 0, 2, 1, 3)) // (B, KV, S, hd)
	vh := o.cont(o.perm(v, 0, 2, 1, 3))
	if c != nil && c.k[slot] != nil {
		kh, vh = o.cat(2, c.k[slot], kh), o.cat(2, c.v[slot], vh)
	}
	if c != nil && commit {
		c.k[slot], c.v[slot] = kh, vh
	}
	if o.err != nil {
		return nil
	}
	T, G := kh.Dim(2), H/KV
	qg := o.reshape(o.perm(q, 0, 2, 1, 3), B*KV, G*S, hd) // head kv·G + g
	kT := o.reshape(o.perm(kh, 0, 1, 3, 2), B*KV, hd, T)
	sc := o.affine(o.reshape(o.matmul(qg, kT), B, H, S, T), 1/math.Sqrt(float64(hd)), 0)
	if S > 1 {
		// Query s (position P0+s, P0 = T−S) sees keys up to P0+s.
		P0 := T - S
		mask := make([]float32, S*T)
		for s := range S {
			for j := P0 + s + 1; j < T; j++ {
				mask[s*T+j] = float32(math.Inf(-1))
			}
		}
		mt := o.do(func() (*tensor.Tensor, error) { return tensor.New(mask, []int{1, 1, S, T}, m.dev) })
		sc = o.add(sc, mt)
	}
	p := o.do(func() (*tensor.Tensor, error) { return ops.Softmax(sc, -1) })
	y := o.matmul(o.reshape(p, B*KV, G*S, T), o.reshape(vh, B*KV, T, hd)) // (B·KV, G·S, hd)
	y = o.reshape(o.perm(o.reshape(y, B, H, S, hd), 0, 2, 1, 3), B, S, H*hd)
	return o.lin(ly.O, y)
}

// gdp is the gated delta product mixer: projections; causal depthwise conv
// (SiLU) over v_0..v_{m-1}, k_0..k_{m-1}, q; the m-step delta rule per
// token as the gated delta rule over T·m virtual steps (keys and values
// of step s, the decay on step 0, the query on step m−1, zero elsewhere);
// the gated group RMSNorm rms(o·silu(z))·w over groups of value_dim / key
// heads channels; the output projection.
func (m *Dory2) gdp(o *iop, ly *dory2Layer, x *tensor.Tensor, c *Dory2Cache, slot int) *tensor.Tensor {
	cfg := m.Cfg
	B, T := x.Dim(0), x.Dim(1)
	M, HV, dv, H, dk := cfg.Householder, cfg.LinVHeads, cfg.LinVDim, cfg.LinKHeads, cfg.LinKDim
	VD, KD := HV*dv, H*dk
	C := M*VD + (M+1)*KD
	proj := o.lin(ly.InProj, x)
	z := o.narrow(proj, 2, 0, VD)
	n := o.narrowC(proj, 2, VD, C)
	mixed := o.do(func() (*tensor.Tensor, error) { return transposeContig(n, 1, 2) }) // (B, C, T)
	bp := o.narrowC(proj, 2, VD+C, M*HV)
	ap := o.narrowC(proj, 2, VD+C+M*HV, HV)
	var convState, recState *tensor.Tensor
	if c != nil {
		convState, recState = c.conv[slot], c.rec[slot]
	}
	var conv *tensor.Tensor
	if o.err == nil {
		conv, convState, o.err = ops.CausalConv1dDepthwise(mixed, ly.ConvW, convState, true)
	}
	conv = o.do(func() (*tensor.Tensor, error) { return transposeContig(conv, 1, 2) }) // (B, T, C)
	r := HV / H
	heads := func(t *tensor.Tensor) *tensor.Tensor { // (B, T·M, H, dk) → (B, T·M, HV, dk), head hv uses group hv / r
		if r == 1 {
			return t
		}
		t5 := o.reshape(t, B, T*M, H, 1, dk)
		e := o.do(func() (*tensor.Tensor, error) { return t5.Expand(B, T*M, H, r, dk) })
		return o.reshape(o.cont(e), B, T*M, HV, dk)
	}
	v := o.reshape(o.narrow(conv, 2, 0, M*VD), B, T*M, HV, dv)
	k := heads(o.reshape(o.narrow(conv, 2, M*VD, M*KD), B, T*M, H, dk))
	q := o.reshape(o.narrow(conv, 2, M*VD+M*KD, KD), B, T, 1, H, dk)
	g := o.reshape(o.mul(o.un(ops.Softplus, o.add(ap, ly.DtBias)), ly.NegA), B, T, 1, HV)
	if M > 1 {
		zq := o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, []int{B, T, M - 1, H, dk}, m.dev) })
		zg := o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, []int{B, T, M - 1, HV}, m.dev) })
		q, g = o.cat(2, zq, q), o.cat(2, g, zg)
	}
	q = heads(o.reshape(q, B, T*M, H, dk))
	g = o.reshape(g, B, T*M, HV)
	beta := o.reshape(o.un(ops.Sigmoid, bp), B, T*M, HV)
	var out *tensor.Tensor
	if o.err == nil {
		out, recState, o.err = ops.GatedDeltaRule(q, k, v, g, beta, recState, ops.GatedDeltaOptions{QKL2Norm: true})
	}
	if c != nil && o.err == nil {
		c.conv[slot], c.rec[slot] = convState, recState
	}
	out = o.narrowC(o.reshape(out, B, T, M, VD), 2, M-1, 1) // the reads after each token's last step
	y := o.mul(o.reshape(out, B, T, VD), o.un(ops.SiLU, o.cont(z)))
	y = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(o.reshape(y, B, T, H, VD/H), m.one(VD/H), cfg.Eps) })
	y = o.mul(o.reshape(y, B, T, VD), ly.GNorm)
	return o.lin(ly.OutProj, y)
}

func (m *Dory2) one(d int) *tensor.Tensor {
	m.mu.Lock()
	defer m.mu.Unlock()
	if t := m.ones[d]; t != nil {
		return t
	}
	v := make([]float32, d)
	for i := range v {
		v[i] = 1
	}
	t, err := tensor.New(v, []int{d}, m.dev)
	if err != nil {
		return nil
	}
	m.ones[d] = t
	return t
}

// dory2Sinusoid is the release's _sinusoidal_embedding in float32:
// [cos(100·value·f), sin(100·value·f)] with f_i = exp(−ln(100)·i/half).
func dory2Sinusoid(value float64, dim int) []float32 {
	half := dim / 2
	out := make([]float32, dim)
	nl := float32(-math.Log(100))
	for i := range half {
		f := float32(math.Exp(float64(nl * float32(i) / float32(half))))
		a := float32(value) * f * 100
		out[i] = float32(math.Cos(float64(a)))
		out[half+i] = float32(math.Sin(float64(a)))
	}
	return out
}

// conditioning returns (building once per loop count) the K+1 steps'
// conditioning of a K-loop forward, as the release's build_loop_tables.
func (m *Dory2) conditioning(K int) ([]*dory2Cond, error) {
	m.mu.Lock()
	if t := m.tables[K]; t != nil {
		m.mu.Unlock()
		return t, nil
	}
	m.mu.Unlock()
	cfg := m.Cfg
	kmax := cfg.CondMaxLoops
	budget := float64(min(K, kmax)) / float64(kmax)
	conds := make([]*dory2Cond, K+1)
	o := &iop{}
	for t := 0; t <= K; t++ {
		progress := 1.0
		if t < K {
			progress = float64(t+1) / float64(K)
		}
		emb := append(dory2Sinusoid(progress, cfg.CondHidden), dory2Sinusoid(budget, cfg.CondHidden)...)
		e := o.do(func() (*tensor.Tensor, error) { return tensor.New(emb, []int{1, 2 * cfg.CondHidden}, m.dev) })
		cv := o.lin(m.CondOut, o.un(ops.SiLU, o.lin(m.CondIn, e)))
		row := func(l *nn.Linear, add float64) *tensor.Tensor {
			y := o.lin(l, cv)
			if add != 0 {
				y = o.affine(y, 1, add)
			}
			return o.reshape(y, y.Dim(-1))
		}
		cd := &dory2Cond{scale: make([]*tensor.Tensor, len(m.Layers)), shift: make([]*tensor.Tensor, len(m.Layers)),
			gate: make([]*tensor.Tensor, len(m.Layers)), agate: make([]*tensor.Tensor, len(m.Layers))}
		for i, ly := range m.Layers {
			if !ly.conditioned || o.err != nil {
				continue
			}
			cd.scale[i], cd.shift[i], cd.gate[i] = row(ly.Gamma, 1), row(ly.Beta, 0), row(ly.Gate, 1)
			if ly.AGate != nil {
				cd.agate[i] = row(ly.AGate, 0)
			}
		}
		prior := 0.0
		if t == 0 {
			prior = 1 // the first loop's exit starts open
		}
		if o.err == nil {
			cd.entryScale, cd.entryShift = row(m.EntryGamma, 1), row(m.EntryBeta, 0)
			cd.exitG = o.reshape(o.affine(o.lin(m.Exit, cv), 1, prior), cfg.Hidden)
			if m.InputMix != nil {
				cd.mix = row(m.InputMix, 0)
			}
		}
		conds[t] = cd
	}
	if o.err != nil {
		return nil, o.err
	}
	m.mu.Lock()
	m.tables[K] = conds
	m.mu.Unlock()
	return conds, nil
}

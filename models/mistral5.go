package models

import (
	"fmt"
	"math"
	"runtime"
	"sort"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Mistral5 is the text decoder of Mistral 5 (NemoChonk; vLLM's
// MistralLarge5ForCausalLM), ported from the release's vLLM model
// (vllm/models/mistral/mistral_large5/nvidia: model.py, wide_residual.py,
// gdp.py, sparse_mqa.py, indexer.py, moe.py, mlp.py):
//
//   - three residual streams (wide residual), each block's input the
//     RMSNorm of a sigmoid-weighted read of the streams, its output written
//     back as streams·(1 − max_forget·sigmoid(−retention)) +
//     update·2·sigmoid(write); the embedding starts all three, a final
//     read + RMSNorm feeds the head (logits in F32);
//   - a mixer per block: Gated DeltaProduct (num_householder delta-rule
//     steps per token over q / k / v with a causal depthwise SiLU conv, the
//     decay on the first step, the query read after the last, a gated
//     RMSNorm per value head) or multi-query attention without positional
//     embedding, sparse past index_topk keys picked by a DSA indexer
//     (ReLU scores of a LayerNormed query against LayerNormed keys, per-head
//     weights);
//   - at most one feed-forward per block: a clamped squared-ReLU MLP
//     (relu(c·tanh(x/c))², no gate), or the latent shortcut MoE: the router
//     and the routed experts read the streams before the mixer (their own
//     read and RMSNorm), the experts run in a 768-wide latent (down
//     projection, MXFP4 experts, RMSNorm, up projection), sigmoid routing
//     with a load-balancing bias on the scores, top-k renormalised and
//     scaled; a clamped squared-ReLU shared expert reads the block's
//     feed-forward input; both sum into the feed-forward write.
//
// The trunk projections stored with qscale_weight are MXFP8: each BF16
// weight is rounded to E4M3 under its 1×32 power-of-two block scale, as
// vLLM's loader does, and kept at one byte per weight. The rest stays BF16
// (mapped from the checkpoint). Routed experts are widened from MXFP4 to
// BF16 (exact) when the router first picks them (LIGHT_EXPERT_SLOTS
// bounds how many stay per layer, default 32).
type Mistral5 struct {
	Cfg    *Mistral5Config
	Embed  *tensor.Tensor // (V, D) BF16, on the host
	Blocks []*m5Block
	ReadF  []float32 // final readout's read factors
	NormF  *tensor.Tensor
	Output *nn.Linear

	// Trace, when set, is called after each block of a forward with the
	// block index and its residual streams (B, S, D) each.
	Trace func(block int, streams []*tensor.Tensor)
	// Probe, when set, is called with a block's mixer output ("mixer"),
	// its dense MLP or shared expert output ("ffn") and its routed experts'
	// output ("routed"), each (1, S, D).
	Probe func(block int, name string, t *tensor.Tensor)

	dev  device.Device
	mu   sync.Mutex
	ones map[int]*tensor.Tensor
}

// m5Conn is one wide-residual connection's per-stream factors: the read
// weights sigmoid(read_logit) (rounded to BF16, as the fused kernel reads
// them), the write weights 2·sigmoid(write_logit) and the retentions
// 1 − max_forget·sigmoid(−retention_logit).
type m5Conn struct {
	Read, Write, Retain []float32
}

type m5Expert struct{ W1, W2 *nn.Linear }

type m5Indexer struct {
	QNormW, QNormB, KNormW, KNormB *tensor.Tensor
	WqB, Wk, Weights               *nn.Linear
}

type m5Block struct {
	Spec     Mistral5Block
	AttnNorm *tensor.Tensor
	AttnConn m5Conn

	// Gated DeltaProduct.
	Wq, Wk, Wv, WoGate, WDecay, WBeta *nn.Linear
	ConvW                             *tensor.Tensor // (q + k + v channels, K)
	DtBias, NegA                      *tensor.Tensor // (H,)
	ONorm                             *tensor.Tensor // (H·dv,)
	// Attention (Wq / Wk / Wv shared with GDP's fields) and both mixers' output.
	Wo  *nn.Linear
	Idx *m5Indexer

	// Feed-forward: dense MLP or the MoE's shared expert.
	FFNNorm *tensor.Tensor
	FFNConn m5Conn
	W1, W2  *nn.Linear

	// Latent shortcut MoE.
	ShortRead  []float32
	ShortNorm  *tensor.Tensor
	Gate       *nn.Linear
	RouterBias []float32
	Down, Up   *nn.Linear
	LatNorm    *tensor.Tensor
	Experts    *nn.ExpertCache[*m5Expert]
}

// Mistral5Cache is the decode state: per block the GDP convolution state
// (B, C, K−1) and recurrent state (B, H, dk, dv), or the attention keys and
// values (B, T, head_dim) and indexer keys (B, T, index_head_dim).
type Mistral5Cache struct {
	pos          int
	conv, rec    []*tensor.Tensor
	k, v, indexK []*tensor.Tensor
}

// NewCache returns an empty decode cache.
func (m *Mistral5) NewCache() *Mistral5Cache {
	n := len(m.Blocks)
	return &Mistral5Cache{conv: make([]*tensor.Tensor, n), rec: make([]*tensor.Tensor, n), k: make([]*tensor.Tensor, n),
		v: make([]*tensor.Tensor, n), indexK: make([]*tensor.Tensor, n)}
}

// Pos is the number of tokens the cache has seen.
func (c *Mistral5Cache) Pos() int { return c.pos }

// Forward returns the logits (B, S, V) of tokens (1, S) without a cache.
func (m *Mistral5) Forward(tokens *tensor.Tensor) (*tensor.Tensor, error) {
	return m.ForwardWithCache(tokens, nil)
}

// ForwardWithCache returns the logits (1, S, V) of tokens (1, S) following
// the cache's (nil: none), and extends the cache with them.
func (m *Mistral5) ForwardWithCache(tokens *tensor.Tensor, c *Mistral5Cache) (*tensor.Tensor, error) {
	h, err := m.Hidden(tokens, c)
	if err != nil {
		return nil, err
	}
	return m.Output.Forward(h)
}

// Hidden returns the final normed hidden states (1, S, D) of tokens (1, S)
// after the cache's, extending the cache.
func (m *Mistral5) Hidden(tokens *tensor.Tensor, c *Mistral5Cache) (*tensor.Tensor, error) {
	ids, err := tokenIDs(tokens)
	if err != nil {
		return nil, err
	}
	x, err := m.EmbedIDs(ids)
	if err != nil {
		return nil, err
	}
	streams := []*tensor.Tensor{x, x, x}
	P := 0
	if c != nil {
		P = c.pos
	}
	st := &Mistral5State{}
	for i := range m.Blocks {
		if streams, err = m.Block(i, streams, c, P, st); err != nil {
			return nil, err
		}
		if m.Trace != nil {
			m.Trace(i, streams)
		}
	}
	o := &iop{}
	h := m.rms(o, m.read(o, streams, m.ReadF), m.NormF)
	if o.err != nil {
		return nil, o.err
	}
	if c != nil {
		c.pos += len(ids)
	}
	return h, nil
}

// EmbedIDs gathers the embedding rows of ids as (1, S, D) F32.
func (m *Mistral5) EmbedIDs(ids []int64) (*tensor.Tensor, error) {
	D := m.Cfg.Hidden
	V := m.Embed.Dim(0)
	e, err := m.Embed.Contiguous()
	if err != nil {
		return nil, err
	}
	raw := e.Storage().CPUBytes()[e.Offset()*2:]
	out := make([]float32, len(ids)*D)
	for i, id := range ids {
		if id < 0 || int(id) >= V {
			return nil, fmt.Errorf("mistral5: token %d outside the vocabulary (%d)", id, V)
		}
		row := raw[int(id)*D*2:]
		for j := range D {
			out[i*D+j] = math.Float32frombits(uint32(row[2*j])<<16 | uint32(row[2*j+1])<<24)
		}
	}
	runtime.KeepAlive(e) // raw may be a file mapping e's storage releases
	return tensor.New(out, []int{1, len(ids), D}, m.dev)
}

func (m *Mistral5) rms(o *iop, x, w *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, w, m.Cfg.NormEps) })
}

// read is Σ_s f_s · streams_s.
func (m *Mistral5) read(o *iop, streams []*tensor.Tensor, f []float32) *tensor.Tensor {
	var acc *tensor.Tensor
	for s, x := range streams {
		t := o.affine(x, float64(f[s]), 0)
		if acc == nil {
			acc = t
		} else {
			acc = o.add(acc, t)
		}
	}
	return acc
}

// write is streams_s · retain_s + update · write_s.
func (m *Mistral5) write(o *iop, streams []*tensor.Tensor, c m5Conn, update *tensor.Tensor) []*tensor.Tensor {
	out := make([]*tensor.Tensor, len(streams))
	for s, x := range streams {
		out[s] = o.add(o.affine(x, float64(c.Retain[s]), 0), o.affine(update, float64(c.Write[s]), 0))
	}
	return out
}

// Mistral5State carries one forward's state across blocks: the last
// indexer's picks, which "shared" sparse blocks reuse.
type Mistral5State struct{ sel [][]int }

// Block runs block i on the residual streams (three (1, S, D) tensors) of
// the tokens after P earlier ones (c: their state, or nil) and returns the
// streams after it. st carries the forward's indexer picks from block to
// block.
func (m *Mistral5) Block(i int, streams []*tensor.Tensor, c *Mistral5Cache, P int, st *Mistral5State) ([]*tensor.Tensor, error) {
	b := m.Blocks[i]
	o := &iop{}
	x := m.rms(o, m.read(o, streams, b.AttnConn.Read), b.AttnNorm)
	var short *tensor.Tensor
	if b.Spec.FFN == "moe" {
		short = m.rms(o, m.read(o, streams, b.ShortRead), b.ShortNorm)
	}
	var y *tensor.Tensor
	if b.Spec.Linear {
		y = m.gdp(o, b, i, x, c)
	} else {
		y = m.attention(o, b, i, x, c, P, st)
	}
	m.probe(o, i, "mixer", y)
	streams = m.write(o, streams, b.AttnConn, y)
	if b.Spec.FFN != "none" {
		f := m.rms(o, m.read(o, streams, b.FFNConn.Read), b.FFNNorm)
		u := m.relu2MLP(o, b.W1, b.W2, f)
		m.probe(o, i, "ffn", u)
		if b.Spec.FFN == "moe" {
			r := m.moe(o, b, short)
			m.probe(o, i, "routed", r)
			u = o.add(r, u)
		}
		streams = m.write(o, streams, b.FFNConn, u)
	}
	if o.err != nil {
		return nil, fmt.Errorf("mistral5 block %d: %w", i, o.err)
	}
	return streams, nil
}

func (m *Mistral5) probe(o *iop, i int, name string, t *tensor.Tensor) {
	if m.Probe != nil && o.err == nil {
		m.Probe(i, name, t)
	}
}

// relu2 is the clamped squared ReLU relu(c·tanh(x/c))².
func (m *Mistral5) relu2(o *iop, x *tensor.Tensor) *tensor.Tensor {
	cs := m.Cfg.ClampScale
	r := o.un(ops.Relu, o.affine(o.un(ops.Tanh, o.affine(x, 1/cs, 0)), cs, 0))
	return o.mul(r, r)
}

func (m *Mistral5) relu2MLP(o *iop, w1, w2 *nn.Linear, x *tensor.Tensor) *tensor.Tensor {
	return o.lin(w2, m.relu2(o, o.lin(w1, x)))
}

func (m *Mistral5) one(d int) *tensor.Tensor {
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

// gdp is the Gated DeltaProduct mixer on the normed block input x (1, T, D).
func (m *Mistral5) gdp(o *iop, b *m5Block, i int, x *tensor.Tensor, c *Mistral5Cache) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	g := m.Cfg.GDP
	B, T := x.Dim(0), x.Dim(1)
	M, H, dk, dv := g.Householder, g.QKHeads, g.QKHeadDim, g.VHeadDim
	QD, KD, VD := H*dk, H*M*dk, H*M*dv
	mixed := o.cat(2, o.lin(b.Wq, x), o.lin(b.Wk, x), o.lin(b.Wv, x))
	mixed = o.do(func() (*tensor.Tensor, error) { return transposeContig(mixed, 1, 2) }) // (B, C, T)
	var convState, recState *tensor.Tensor
	if c != nil {
		convState, recState = c.conv[i], c.rec[i]
	}
	var conv *tensor.Tensor
	if o.err == nil {
		conv, convState, o.err = ops.CausalConv1dDepthwise(mixed, b.ConvW, convState, true)
	}
	conv = o.do(func() (*tensor.Tensor, error) { return transposeContig(conv, 1, 2) }) // (B, T, C)
	// k and v are (head, step, dim) per token: steps become the time axis.
	steps := func(t *tensor.Tensor, d int) *tensor.Tensor {
		return o.reshape(o.cont(o.perm(o.reshape(t, B, T, H, M, d), 0, 1, 3, 2, 4)), B, T*M, H, d)
	}
	q := o.reshape(o.narrowC(conv, 2, 0, QD), B, T, 1, H, dk)
	k := steps(o.narrowC(conv, 2, QD, KD), dk)
	v := steps(o.narrowC(conv, 2, QD+KD, VD), dv)
	decay := o.mul(o.un(ops.Softplus, o.add(o.lin(b.WDecay, x), b.DtBias)), b.NegA) // (B, T, H)
	gl := o.reshape(decay, B, T, 1, H)
	if M > 1 {
		zq := o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, []int{B, T, M - 1, H, dk}, m.dev) })
		zg := o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, []int{B, T, M - 1, H}, m.dev) })
		q, gl = o.cat(2, zq, q), o.cat(2, gl, zg)
	}
	q = o.reshape(q, B, T*M, H, dk)
	gl = o.reshape(gl, B, T*M, H)
	beta := o.un(ops.Sigmoid, o.reshape(o.cont(o.perm(o.reshape(o.lin(b.WBeta, x), B, T, H, M), 0, 1, 3, 2)), B, T*M, H))
	var out *tensor.Tensor
	if o.err == nil {
		out, recState, o.err = ops.GatedDeltaRule(q, k, v, gl, beta, recState, ops.GatedDeltaOptions{QKL2Norm: true})
	}
	if c != nil && o.err == nil {
		c.conv[i], c.rec[i] = convState, recState
	}
	out = o.narrowC(o.reshape(out, B, T, M, H*dv), 2, M-1, 1) // the reads after each token's last step
	y := o.mul(o.reshape(out, B, T, H*dv), o.un(ops.SiLU, o.lin(b.WoGate, x)))
	y = o.do(func() (*tensor.Tensor, error) {
		return ops.RMSNorm(o.reshape(y, B, T, H, dv), m.one(dv), m.Cfg.NormEps)
	})
	y = o.mul(o.reshape(y, B, T, H*dv), b.ONorm)
	return o.lin(b.Wo, y)
}

// attention is NoPE multi-query attention on the normed block input x
// (1, S, D) after P cached tokens; past index_topk visible keys a query
// attends only to the ones its block's indexer (or the last indexer before
// it) scores best.
func (m *Mistral5) attention(o *iop, b *m5Block, i int, x *tensor.Tensor, c *Mistral5Cache, P int, st *Mistral5State) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	cfg := m.Cfg
	B, S := x.Dim(0), x.Dim(1)
	H, hd := cfg.Heads, cfg.HeadDim
	q := o.lin(b.Wq, x)
	k, v := o.lin(b.Wk, x), o.lin(b.Wv, x) // (B, S, hd): one KV head
	if c != nil && c.k[i] != nil {
		k, v = o.cat(1, c.k[i], k), o.cat(1, c.v[i], v)
	}
	if c != nil {
		c.k[i], c.v[i] = k, v
	}
	var sel [][]int
	if b.Spec.Sparse {
		sel = m.indexer(o, b, i, x, c, P, st)
	}
	if o.err != nil {
		return nil
	}
	T := k.Dim(1)
	kT := o.do(func() (*tensor.Tensor, error) { return transposeContig(k, 1, 2) }) // (B, hd, T)
	sc := o.affine(o.matmul(o.reshape(q, B, S*H, hd), kT), 1/math.Sqrt(float64(hd)), 0)
	P0 := T - S
	needMask := S > 1 || sel != nil
	if needMask {
		ninf := float32(math.Inf(-1))
		mask := make([]float32, S*T)
		for s := range S {
			row := mask[s*T : (s+1)*T]
			for j := P0 + s + 1; j < T; j++ {
				row[j] = ninf
			}
			if sel != nil && sel[s] != nil {
				keep := make([]bool, T)
				for _, j := range sel[s] {
					keep[j] = true
				}
				for j := range P0 + s + 1 {
					if !keep[j] {
						row[j] = ninf
					}
				}
			}
		}
		// The mask per query row s, repeated over the heads (rows s·H + h).
		full := make([]float32, S*H*T)
		for s := range S {
			for h := range H {
				copy(full[(s*H+h)*T:(s*H+h+1)*T], mask[s*T:(s+1)*T])
			}
		}
		mt := o.do(func() (*tensor.Tensor, error) { return tensor.New(full, []int{1, S * H, T}, m.dev) })
		sc = o.add(sc, mt)
	}
	p := o.do(func() (*tensor.Tensor, error) { return ops.Softmax(sc, -1) })
	y := o.reshape(o.matmul(p, v), B, S, H*hd)
	return o.lin(b.Wo, y)
}

// indexer returns, per query of x (1, S, D) after P cached tokens, the
// index_topk visible keys of best indexer score, or nil (attend to all)
// for queries that see no more than index_topk keys. A block without an
// indexer of its own reuses the last one's picks ("shared"); every block
// with one keeps its keys in the cache.
func (m *Mistral5) indexer(o *iop, b *m5Block, i int, x *tensor.Tensor, c *Mistral5Cache, P int, st *Mistral5State) [][]int {
	dsa := m.Cfg.DSA
	S := x.Dim(1)
	if !b.Spec.Indexer {
		return st.sel
	}
	st.sel = nil
	ix := b.Idx
	eps := dsa.NormEps
	ik := o.ln(o.lin(ix.Wk, x), ix.KNormW, ix.KNormB, eps) // (B, S, dh)
	if c != nil {
		if c.indexK[i] != nil {
			ik = o.cat(1, c.indexK[i], ik)
		}
		c.indexK[i] = ik
	}
	if o.err != nil || P+S <= dsa.TopK {
		return nil
	}
	T, nh, dh := ik.Dim(1), dsa.Heads, dsa.HeadDim
	q := o.reshape(o.lin(ix.WqB, o.ln(x, ix.QNormW, ix.QNormB, eps)), 1, S*nh, dh)
	w := o.affine(o.lin(ix.Weights, x), 1/math.Sqrt(float64(dh))/math.Sqrt(float64(nh)), 0) // (1, S, nh)
	kT := o.do(func() (*tensor.Tensor, error) { return transposeContig(ik, 1, 2) })
	sc := o.reshape(o.un(ops.Relu, o.matmul(q, kT)), 1, S, nh, T)
	sc = o.sum(o.mul(sc, o.reshape(w, 1, S, nh, 1)), 2) // (1, S, T)
	vals := o.toHost(sc)
	if o.err != nil {
		return nil
	}
	out := make([][]int, S)
	order := make([]int, T)
	for s := range S {
		vis := P + s + 1
		if vis <= dsa.TopK {
			continue
		}
		row := vals[s*T : s*T+vis]
		order = order[:vis]
		for j := range order {
			order[j] = j
		}
		sort.SliceStable(order, func(a, b int) bool { return row[order[a]] > row[order[b]] })
		out[s] = append([]int(nil), order[:dsa.TopK]...)
	}
	st.sel = out
	return out
}

// moe is the latent routed experts on the normed shortcut read (1, S, D).
func (m *Mistral5) moe(o *iop, b *m5Block, short *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, S, D := short.Dim(0), short.Dim(1), short.Dim(2)
	flat := o.reshape(short, B*S, D)
	byExpert := m.route(o, b, flat)
	r := o.lin(b.Down, flat)
	acc := moeRun(o, m.dev, r, byExpert, nil, b.Experts, nil, func(e *m5Expert, xs, wt *tensor.Tensor) *tensor.Tensor {
		return o.mul(m.relu2MLP(o, e.W1, e.W2, xs), wt)
	})
	y := o.lin(b.Up, m.rms(o, acc, b.LatNorm))
	return o.reshape(y, B, S, D)
}

// route is the sigmoid routing on flat (N, D): the bias added to the
// scores picks the top k, the unbiased scores renormalised and scaled by
// routed_scale weigh them.
func (m *Mistral5) route(o *iop, b *m5Block, flat *tensor.Tensor) [][]moeHit {
	lv := o.toHost(o.lin(b.Gate, flat))
	if o.err != nil {
		return nil
	}
	cfg := m.Cfg
	E, K := cfg.MoE.Experts, cfg.MoE.TopK
	N := flat.Dim(0)
	byExpert := make([][]moeHit, E)
	sc, idx := make([]float32, E), make([]int, E)
	for t := range N {
		for e, l := range lv[t*E : (t+1)*E] {
			sc[e] = float32(1 / (1 + math.Exp(-float64(l))))
		}
		for e := range idx {
			idx[e] = e
		}
		key := func(e int) float32 {
			if cfg.MoE.RouterBiasSpace == "logit" {
				return lv[t*E+e] + b.RouterBias[e]
			}
			return sc[e] + b.RouterBias[e]
		}
		sort.SliceStable(idx, func(a, c int) bool { return key(idx[a]) > key(idx[c]) })
		var sum float32
		for _, e := range idx[:K] {
			sum += sc[e]
		}
		for _, e := range idx[:K] {
			byExpert[e] = append(byExpert[e], moeHit{t, sc[e] / sum * float32(cfg.MoE.RoutedScale)})
		}
	}
	return byExpert
}

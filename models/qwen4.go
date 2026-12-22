package models

import (
	"cmp"
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen4Config is what qwen4_moe (Qwen/Qwen4-35B-A3B) and its predecessor
// qwen4_exp (Qwen/Qwen3.8-Flash-Next) add to the Qwen3.5 decoder:
//
//   - Hyper-connections. The hidden states are Streams copies of the model
//     width. Each mixer and MLP reads a gated mean of them and adds its output
//     to every stream with a weight of its own (gatedResidual, which also has
//     the norm: there are no layer norms beside it).
//   - Qwen Sparse Attention on the full-attention layers: a small indexer
//     scores blocks of IndexRatio tokens, and a position attends to the
//     IndexBudget tokens of the best blocks and to its own unfinished block.
//     Up to that length it is plain causal attention.
//   - Per-layer embeddings: hashed n-grams of the token ids, looked up in a
//     very large table on the host (qwen4Ngram) and added to the streams
//     before the layers PLELayers.
//   - A sigmoid where Gated DeltaNet's output gate has a SiLU (SigmoidGate).
type Qwen4Config struct {
	Streams, Rank int

	IndexHeads, IndexDim, IndexBudget, IndexRatio int

	PLELayers             []int // from 0
	PLEDim, PLEConv       int
	NgramSize, NgramHeads int
	NgramBase             int64
	NgramParts            int
	Seed, EOS             int64

	SigmoidGate bool
}

// gatedResidual is transformers' Qwen4ExpTextGatedResidual.
type gatedResidual struct {
	Norm     *tensor.Tensor // (streams, D) F32, 1 + weight
	Down, Up *nn.Linear     // the per-value gate of the mean, through a low rank
	Inject   *nn.Linear     // the weight of each stream; nil before the LM head
}

// qwen4Block is what a decoder layer has beside qwen35Block's.
type qwen4Block struct {
	attnHC, mlpHC *gatedResidual

	IndexQK      *nn.Linear // the indexer: queries and the shared key, per head IndexDim
	IndexQ, IndK *nn.RMSNorm

	ple *qwen4PLE
}

// qwen4PLE is transformers' Qwen4ExpTextPLELayer.
type qwen4PLE struct {
	table                        *qwen4Ngram
	Key, Value                   *nn.Linear
	NormKey, NormQuery, NormConv *tensor.Tensor   // (streams, D) F32, 1 + weight
	Conv                         []*tensor.Tensor // per tap, oldest first: (streams * D) F32
}

func (c Qwen35Config) newGatedResidual(inject bool, dev device.Device) (*gatedResidual, error) {
	q := c.Qwen4
	W := q.Streams * c.HiddenSize
	g := &gatedResidual{}
	var err error
	if g.Norm, err = tensor.Ones(dtype.F32, []int{q.Streams, c.HiddenSize}, dev); err != nil {
		return nil, err
	}
	if g.Down, err = c.newLinear(W, q.Rank, dev); err != nil {
		return nil, err
	}
	if g.Up, err = c.newLinear(q.Rank, W, dev); err != nil {
		return nil, err
	}
	if inject {
		g.Inject, err = c.newLinear(W, q.Streams, dev)
	}
	return g, err
}

// newQwen4Block allocates the extra parts of a layer; layer is -1 for the MTP
// head's.
func newQwen4Block(c Qwen35Config, linear bool, layer int, dev device.Device) (*qwen4Block, error) {
	q, b := c.Qwen4, &qwen4Block{}
	var err error
	if b.attnHC, err = c.newGatedResidual(true, dev); err != nil {
		return nil, err
	}
	if b.mlpHC, err = c.newGatedResidual(true, dev); err != nil {
		return nil, err
	}
	if !linear {
		if b.IndexQK, err = c.newLinear(c.HiddenSize, (q.IndexHeads+1)*q.IndexDim, dev); err != nil {
			return nil, err
		}
		if b.IndexQ, err = nn.NewRMSNormWithDType(q.IndexDim, c.RmsEps, c.activationDType(), dev); err != nil {
			return nil, err
		}
		b.IndK, err = nn.NewRMSNormWithDType(q.IndexDim, c.RmsEps, c.activationDType(), dev)
		return b, err
	}
	i := slices.Index(q.PLELayers, layer)
	if i < 0 || layer < 0 {
		return b, nil
	}
	p := &qwen4PLE{table: newQwen4Ngram(q, c.VocabSize, i), Conv: make([]*tensor.Tensor, q.PLEConv)}
	if p.Key, err = c.newLinear(q.PLEDim, q.Streams*c.HiddenSize, dev); err != nil {
		return nil, err
	}
	p.Value, err = c.newLinear(q.PLEDim, c.HiddenSize, dev)
	b.ple = p
	return b, err
}

func (b *qwen4Block) linears() []*nn.Linear {
	ls := []*nn.Linear{b.attnHC.Down, b.attnHC.Up, b.attnHC.Inject, b.mlpHC.Down, b.mlpHC.Up, b.mlpHC.Inject}
	if b.IndexQK != nil {
		ls = append(ls, b.IndexQK)
	}
	if b.ple != nil {
		ls = append(ls, b.ple.Key, b.ple.Value)
	}
	return ls
}

func (b *qwen4Block) parameters() []*tensor.Tensor {
	ps := []*tensor.Tensor{b.attnHC.Norm, b.mlpHC.Norm}
	if b.IndexQK != nil {
		ps = append(ps, b.IndexQ.Weight, b.IndK.Weight)
	}
	if b.ple != nil {
		ps = append(ps, b.ple.NormKey, b.ple.NormQuery, b.ple.NormConv)
		ps = append(ps, b.ple.Conv...)
	}
	return ps
}

// qwen4State is the part of a decode state that KVCache has no place for. All
// but the conv inputs is addressed by position, so rolling back is forgetting.
type qwen4State struct {
	tokens []int64    // every token so far
	blocks [3][]int64 // the (t, h, w) position of each indexer block's first token
	mrope  bool       // and whether any of them differ
	conv   []*tensor.Tensor
	// Per layer (1, 1, capacity, IndexDim): the indexer's raw keys by token, at
	// the activation dtype, and its block keys, F32.
	raw, keys []*tensor.Tensor
	// hist (capacity,) I64 holds the token ids on the device for the device
	// step (qwen4_step.go), the first devN of them correct. Device steps that
	// the host was not told about leave tokens shorter than the cache.
	hist *tensor.Tensor
	devN int
}

// qwen4Pass is one forward's view of the state.
type qwen4Pass struct {
	st       *qwen4State
	prior    int
	newBlock int                // blocks complete before this forward
	blockPos *tensor.Tensor     // positions of the blocks it completes, or
	blockRot *[2]*tensor.Tensor // their cos / sin tables
	convIn   []*tensor.Tensor   // per layer: the PLE conv's inputs (1, T, W), for a specPass
	masks    *qwen4Masks
	ids      []int64

	// The device step (qwen4_step.go): the tokens (1, T) and their positions
	// (T,), one (1,) tensor each in each, on the device.
	device   bool
	tok, pos *tensor.Tensor
	each     []*tensor.Tensor
	steps    []*qwen4Step
}

// beginQwen4 starts a forward over the tokens ids after cache.Len; pos are
// their three position streams, nil for text.
func (m *Qwen35) beginQwen4(ids []int64, pos *[3][]int64, cache *KVCache, dev device.Device) error {
	prior, T, r := cache.Len, len(ids), m.Cfg.Qwen4.IndexRatio
	st, _ := cache.State.(*qwen4State)
	if st == nil {
		if prior > 0 {
			return fmt.Errorf("qwen4: a cache of %d positions without the model's state", prior)
		}
		L := len(cache.K)
		st = &qwen4State{conv: make([]*tensor.Tensor, L), raw: make([]*tensor.Tensor, L), keys: make([]*tensor.Tensor, L)}
		cache.State = st
	}
	if err := st.hostTokens(prior); err != nil {
		return err
	}
	st.tokens = append(st.tokens[:prior], ids...)
	st.devN = min(st.devN, prior)
	for s := range st.blocks {
		// Device steps keep no block positions: theirs are their first tokens'.
		st.blocks[s] = st.blocks[s][:min(len(st.blocks[s]), (prior+r-1)/r)]
		for p := len(st.blocks[s]) * r; p < prior+T; p += r {
			v := int64(p)
			if pos != nil && p >= prior {
				v = pos[s][p-prior]
			}
			st.blocks[s] = append(st.blocks[s], v)
		}
	}
	st.mrope = st.mrope || pos != nil
	q := &qwen4Pass{st: st, prior: prior, newBlock: prior / r, ids: ids, convIn: make([]*tensor.Tensor, len(cache.K))}
	if n := (prior + T) / r; n > q.newBlock {
		var at [3][]int64
		for s := range at {
			at[s] = st.blocks[s][q.newBlock:n]
		}
		var err error
		if st.mrope {
			var c, s *tensor.Tensor
			if c, s, err = m.mropeTables(at, dev); err != nil {
				return err
			}
			q.blockRot = &[2]*tensor.Tensor{c, s}
		} else if q.blockPos, err = tensor.New(at[0], []int{len(at[0])}, dev); err != nil {
			return err
		}
	}
	m.q4 = q
	return nil
}

// tokenIDs is the host copy of a (1, T) batch of token ids.
func tokenIDs(tokens *tensor.Tensor) ([]int64, error) {
	if tokens.Dim(0) != 1 {
		return nil, fmt.Errorf("qwen4: one sequence at a time, got %v", tokens.Shape())
	}
	t, err := tokens.To(device.CPU())
	if err != nil {
		return nil, err
	}
	return tensor.ToSlice[int64](t)
}

// spread is the hidden states h (1, T, D) in every stream: (1, T, streams * D).
func (m *Qwen35) spread(h *tensor.Tensor) (*tensor.Tensor, error) {
	parts := make([]*tensor.Tensor, m.Cfg.Qwen4.Streams)
	for i := range parts {
		parts[i] = h
	}
	return ops.Concat(parts, 2)
}

// streamNorm is the RMSNorm of each stream of x (1, T, W) by itself, in F32,
// as (1, T, streams, D).
func (m *Qwen35) streamNorm(o *iop, x, w *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	S, D := m.Cfg.Qwen4.Streams, m.Cfg.HiddenSize
	x = o.f32(x)
	x = o.reshape(x, 1, x.Dim(1), S, D)
	return o.mul(o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, m.q4Ones, m.Cfg.RmsEps) }), w)
}

func (o *iop) cast(x *tensor.Tensor, dt dtype.DType) *tensor.Tensor {
	if o.err != nil || x.DType() == dt {
		return x
	}
	return o.do(func() (*tensor.Tensor, error) { return ops.Cast(x, dt) })
}

func (o *iop) f32(x *tensor.Tensor) *tensor.Tensor { return o.cast(x, dtype.F32) }

// mixStreams is the input (1, T, D) that g makes of the streams h (1, T, W)
// and, unless it is the one before the LM head, the weights (1, T, streams, 1)
// its block's output is added with.
func (m *Qwen35) mixStreams(g *gatedResidual, h *tensor.Tensor) (x, inject *tensor.Tensor, err error) {
	S, D, act, o := m.Cfg.Qwen4.Streams, m.Cfg.HiddenSize, m.Cfg.activationDType(), &iop{}
	T := h.Dim(1)
	if m.fusedHC(h) {
		// Four launches and the three projections, where the ops below take
		// about twenty (BF16): most of a decode step's launches otherwise.
		n, flat, err := ops.HCNorm(h, g.Norm, S, m.Cfg.RmsEps)
		if err != nil {
			return nil, nil, err
		}
		up := o.lin(g.Up, o.do(func() (*tensor.Tensor, error) { return ops.HCGate(o.lin(g.Down, flat), 1/float64(S)) }))
		var inj *tensor.Tensor
		if g.Inject != nil {
			inj = o.lin(g.Inject, flat)
		}
		if o.err != nil {
			return nil, nil, o.err
		}
		if x, inject, err = ops.HCMix(up, n, inj, S); err != nil {
			return nil, nil, err
		}
		if inject != nil {
			inject = o.reshape(inject, 1, T, S, 1)
		}
		return x, inject, o.err
	}
	n := m.streamNorm(o, h, g.Norm)
	flat := o.reshape(o.cast(n, act), 1, T, S*D)
	w := o.un(ops.SiLU, o.affine(o.lin(g.Down, flat), 1/float64(S), 0))
	w = o.reshape(o.un(ops.Sigmoid, o.lin(g.Up, w)), 1, T, S, D)
	x = o.cast(o.affine(o.sum(o.mul(o.f32(w), n), 2), 1/float64(S), 0), act)
	if g.Inject != nil {
		inject = o.affine(o.un(ops.Sigmoid, o.affine(o.lin(g.Inject, flat), 1/float64(S), 0)), 2, 0)
		inject = o.reshape(inject, 1, T, S, 1)
	}
	return x, inject, o.err
}

// fusedHC reports whether the hyper-connections over the streams h run as
// ops.HCNorm and the rest (CUDA; LIGHT_QWEN4_FUSED_HC=0 or hcUnfused turns
// them off).
func (m *Qwen35) fusedHC(h *tensor.Tensor) bool {
	return !m.hcUnfused && !hcFusedOff && h.DType() == m.Cfg.activationDType() && ops.HCAvailable(h)
}

// hcFusedOff is LIGHT_QWEN4_FUSED_HC=0.
var hcFusedOff = os.Getenv("LIGHT_QWEN4_FUSED_HC") == "0"

// injectStreams adds a block's output x (1, T, D) to the streams.
func (m *Qwen35) injectStreams(h, x, w *tensor.Tensor) (*tensor.Tensor, error) {
	if m.fusedHC(h) && x.DType() == h.DType() && w.DType() == h.DType() {
		return ops.HCInject(h, x, w, m.Cfg.Qwen4.Streams)
	}
	o, T, D := &iop{}, h.Dim(1), m.Cfg.HiddenSize
	return o.add(h, o.reshape(o.mul(o.reshape(x, 1, T, 1, D), w), 1, T, h.Dim(2))), o.err
}

// runQwen4Block is one layer over the streams h (1, T, W).
func (m *Qwen35) runQwen4Block(blk *qwen35Block, h *tensor.Tensor, T, prior int, pos *tensor.Tensor, dev device.Device, cache *KVCache, layer int) (*tensor.Tensor, error) {
	if blk.q4.ple != nil {
		end := region("n-gram embedding")
		e, err := m.perLayerEmbedding(blk.q4.ple, h, layer, dev)
		if err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, e); err != nil {
			return nil, err
		}
		end()
	}
	end := region("hyper-connections")
	x, w, err := m.mixStreams(blk.q4.attnHC, h)
	if err != nil {
		return nil, err
	}
	end()
	if blk.linear {
		end = region("deltanet")
		x, err = m.deltaNet(blk, x, 1, T, cache, layer)
	} else {
		end = region("attention")
		flash := prior == 0 && x.DType() == dtype.BF16 && m.spec == nil && m.wholePrefill(T, dev)
		x, err = m.attention(blk, x, 1, T, pos, dev, cache, layer, nil, flash)
	}
	if err != nil {
		return nil, err
	}
	end()
	end = region("hyper-connections")
	if h, err = m.injectStreams(h, x, w); err != nil {
		return nil, err
	}
	if x, w, err = m.mixStreams(blk.q4.mlpHC, h); err != nil {
		return nil, err
	}
	end()
	if x, err = m.feedForward(blk, x); err != nil {
		return nil, err
	}
	defer region("hyper-connections")()
	return m.injectStreams(h, x, w)
}

// perLayerEmbedding is what the n-grams of this forward's tokens add to the
// streams h (1, T, W): their value, gated in each stream by how well the
// stream matches their key, and a causal convolution over it.
func (m *Qwen35) perLayerEmbedding(p *qwen4PLE, h *tensor.Tensor, layer int, dev device.Device) (*tensor.Tensor, error) {
	q, act, o := m.Cfg.Qwen4, m.Cfg.activationDType(), &iop{}
	S, D, T, W := q.Streams, m.Cfg.HiddenSize, h.Dim(1), h.Dim(2)
	var emb *tensor.Tensor
	var err error
	if m.q4.device {
		emb, err = ops.NgramEmbed(p.table.dev, m.q4.st.hist, m.q4.tok, m.q4.pos, act)
	} else if emb, err = p.table.rows(p.table.ids(m.q4.st.tokens[:m.q4.prior], m.q4.ids), act); err == nil {
		emb, err = emb.To(dev)
	}
	if err != nil {
		return nil, err
	}
	key, query := m.streamNorm(o, o.lin(p.Key, emb), p.NormKey), m.streamNorm(o, h, p.NormQuery)
	g := o.affine(o.sum(o.mul(key, query), 3), 1/math.Sqrt(float64(D)), 0) // (1, T, S)
	g = o.mul(o.un(ops.Sqrt, o.do(func() (*tensor.Tensor, error) { return ops.Clamp(o.un(ops.Abs, g), 1e-6, math.MaxFloat32) })), o.un(ops.Sign, g))
	gate := o.reshape(o.un(ops.Sigmoid, g), 1, T, S, 1)
	v := o.reshape(o.mul(gate, o.reshape(o.f32(o.lin(p.Value, emb)), 1, T, 1, D)), 1, T, W) // F32
	in := o.reshape(m.streamNorm(o, v, p.NormConv), 1, T, W)
	if o.err != nil {
		return nil, o.err
	}
	// The convolution skips NgramSize - 1 tokens between its taps, so its state
	// is the last (taps - 1) * NgramSize inputs.
	m.q4.convIn[layer] = in
	held := (len(p.Conv) - 1) * q.NgramSize
	state := m.q4.st.conv[layer]
	if state == nil {
		if state, err = tensor.Zeros(dtype.F32, []int{1, held, W}, dev); err != nil {
			return nil, err
		}
		m.q4.st.conv[layer] = state
	}
	all := o.cat(1, state, in)
	var sum *tensor.Tensor
	for j, w := range p.Conv {
		x := o.mul(o.reshape(o.narrow(all, 1, j*q.NgramSize, T), 1, T, W), w)
		if sum == nil {
			sum = x
		} else {
			sum = o.add(sum, x)
		}
	}
	out := o.cast(o.add(v, o.un(ops.SiLU, sum)), act)
	if m.spec == nil && o.err == nil {
		o.err = m.q4.keepConv(layer, T, held)
	}
	return out, o.err
}

// keepConv advances a layer's convolution state over the first n tokens of
// the forward.
func (q *qwen4Pass) keepConv(layer, n, held int) error {
	in, err := q.convIn[layer].Narrow(1, 0, n)
	if err != nil {
		return err
	}
	old := q.st.conv[layer]
	all, err := ops.Concat([]*tensor.Tensor{old, in}, 1)
	if err != nil {
		return err
	}
	next, err := narrowContig(all, 1, n, held)
	if err != nil {
		return err
	}
	if old.IsContiguous() && old.Offset() == 0 && old.Shape().Equal(next.Shape()) && old.DType() == next.DType() {
		return old.CopyFrom(next) // in place: a captured step reads the state at its address
	}
	q.st.conv[layer] = next
	return nil
}

// commitQwen4 makes the first n tokens of a specPass part of the state (the
// rest of it goes by cache.Len).
func (m *Qwen35) commitQwen4(p *qwen4Pass, n int) error {
	for i, b := range m.Blocks {
		if b.q4.ple != nil {
			if err := p.keepConv(i, n, (len(b.q4.ple.Conv)-1)*m.Cfg.Qwen4.NgramSize); err != nil {
				return err
			}
		}
	}
	return nil
}

// grown is buf (1, 1, capacity, dim) with room for need rows, the first have
// of them kept.
func grown(buf *tensor.Tensor, have, need, dim int, dt dtype.DType, dev device.Device) (*tensor.Tensor, error) {
	if buf != nil && buf.Dim(2) >= need {
		return buf, nil
	}
	c := (need/kvCapacityStep + 1) * kvCapacityStep
	if buf != nil {
		c = max(c, 2*buf.Dim(2))
	}
	b, err := tensor.Zeros(dt, []int{1, 1, c, dim}, dev) // the device step reads rows not written yet
	if err != nil || have == 0 {
		return b, err
	}
	old, err := buf.Narrow(2, 0, have)
	if err != nil {
		return nil, err
	}
	return b, assignNarrow(b, 0, have, old)
}

// index runs the indexer over x (1, T, D), the attention's input: it stores
// the keys of the blocks that this forward completes and returns the queries
// (1, heads, T, IndexDim) in F32.
func (m *Qwen35) index(blk *qwen35Block, x, pos *tensor.Tensor, layer int) (*tensor.Tensor, error) {
	q, p, act, o := m.Cfg.Qwen4, m.q4, m.Cfg.activationDType(), &iop{}
	H, dim, r, T, dev := q.IndexHeads, q.IndexDim, q.IndexRatio, x.Dim(1), x.Device()
	qk := o.lin(blk.q4.IndexQK, x)
	query := o.reshape(o.narrow(qk, 2, 0, H*dim), 1, T, H, dim)
	query = o.reshape(o.perm(query, 0, 2, 1, 3), 1, H, T, dim)
	query = o.do(func() (*tensor.Tensor, error) { return blk.q4.IndexQ.Forward(query) })
	query = o.f32(o.do(func() (*tensor.Tensor, error) { return m.rope(query, pos) }))
	k := o.reshape(o.narrow(qk, 2, H*dim, dim), 1, 1, T, dim)
	if o.err != nil {
		return nil, o.err
	}
	st, err := p.st, error(nil)
	if st.raw[layer], err = grown(st.raw[layer], p.prior, p.prior+T, dim, act, dev); err != nil {
		return nil, err
	}
	if err = assignNarrow(st.raw[layer], p.prior, T, k); err != nil {
		return nil, err
	}
	n := (p.prior+T)/r - p.newBlock
	if n == 0 {
		return query, nil
	}
	if st.keys[layer], err = grown(st.keys[layer], p.newBlock, p.newBlock+n, dim, dtype.F32, dev); err != nil {
		return nil, err
	}
	raw := o.reshape(o.narrow(st.raw[layer], 2, p.newBlock*r, n*r), 1, n, r, dim)
	k = o.cast(o.affine(o.sum(o.f32(raw), 2), 1/float64(r), 0), act)
	k = o.reshape(o.do(func() (*tensor.Tensor, error) { return blk.q4.IndK.Forward(k) }), 1, 1, n, dim)
	k = o.f32(o.do(func() (*tensor.Tensor, error) { return m.ropeWith(k, p.blockPos, p.blockRot) }))
	if o.err != nil {
		return nil, o.err
	}
	return query, assignNarrow(st.keys[layer], p.newBlock, n, k)
}

// blockScores are the indexer's scores of the first n blocks for the queries
// (1, heads, T, IndexDim), (T, n) F32, without the constant factor (only their
// order is used).
func (m *Qwen35) blockScores(query *tensor.Tensor, n, layer int) (*tensor.Tensor, error) {
	o, H, T, dim := &iop{}, query.Dim(1), query.Dim(2), query.Dim(3)
	k := o.reshape(o.narrow(m.q4.st.keys[layer], 2, 0, n), n, dim)
	k = o.reshape(o.do(func() (*tensor.Tensor, error) { return k.Transpose(0, 1) }), dim, n)
	s := o.do(func() (*tensor.Tensor, error) { return ops.MatMul(o.reshape(query, H*T, dim), k) })
	s = o.un(ops.Relu, s)
	var sum *tensor.Tensor
	for h := range H {
		x := o.reshape(o.narrow(s, 0, h*T, T), T, n)
		if h == 0 {
			sum = x
		} else {
			sum = o.add(sum, x)
		}
	}
	return sum, o.err
}

// bestBlocks are the k highest scores' indices, ascending; of equal scores
// the earlier block's.
func bestBlocks(s []float32, k int) []int64 {
	idx := make([]int32, len(s))
	for i := range idx {
		idx[i] = int32(i)
	}
	better := func(a, b int32) bool { return s[a] > s[b] || s[a] == s[b] && a < b }
	// Quickselect: idx[:k] end up the best.
	for lo, hi := 0, len(idx)-1; lo < hi; {
		mid := lo + (hi-lo)/2
		if better(idx[mid], idx[lo]) {
			idx[mid], idx[lo] = idx[lo], idx[mid]
		}
		if better(idx[hi], idx[lo]) {
			idx[hi], idx[lo] = idx[lo], idx[hi]
		}
		if better(idx[hi], idx[mid]) {
			idx[hi], idx[mid] = idx[mid], idx[hi]
		}
		pivot, i, j := idx[mid], lo, hi
		for i <= j {
			for better(idx[i], pivot) {
				i++
			}
			for better(pivot, idx[j]) {
				j--
			}
			if i <= j {
				idx[i], idx[j] = idx[j], idx[i]
				i++
				j--
			}
		}
		if k-1 <= j {
			hi = j
		} else if k-1 >= i {
			lo = i
		} else {
			break
		}
	}
	out := make([]int64, k)
	for i := range out {
		out[i] = int64(idx[i])
	}
	slices.SortFunc(out, cmp.Compare[int64])
	return out
}

// sparse reports whether a position with n positions up to and including
// itself has more complete blocks than the indexer's budget.
func (c *Qwen4Config) sparse(n int) bool { return n/c.IndexRatio > c.IndexBudget/c.IndexRatio }

// sparseStep attends one query q (1, NH, 1, HD) at position p, whose keys and
// values the cache already holds, to the blocks its indexer query picks: they
// are gathered from the cache, and the fused decode attention runs over them.
func (m *Qwen35) sparseStep(cache *KVCache, layer, p int, q, query *tensor.Tensor) (*tensor.Tensor, error) {
	c := m.Cfg.Qwen4
	r, k, n, tail := c.IndexRatio, c.IndexBudget/c.IndexRatio, (p+1)/c.IndexRatio, (p+1)%c.IndexRatio
	s, err := m.blockScores(query, n, layer)
	if err != nil {
		return nil, err
	}
	if s, err = s.To(device.CPU()); err != nil {
		return nil, err
	}
	host, err := tensor.ToSlice[float32](s)
	if err != nil {
		return nil, err
	}
	pick := bestBlocks(host, k)
	if tail > 0 {
		pick = append(pick, int64(n)) // the unfinished block, cut to its length below
	}
	kbuf, vbuf := cache.kBuf[layer], cache.vBuf[layer]
	KH, capacity, HD, dev := kbuf.Dim(1), kbuf.Dim(2), kbuf.Dim(3), q.Device()
	if capacity%r != 0 {
		return nil, fmt.Errorf("qwen4: a cache of %d positions does not divide into blocks of %d", capacity, r)
	}
	rows := make([]int64, 0, KH*len(pick))
	for h := range KH {
		for _, b := range pick {
			rows = append(rows, int64(h*capacity/r)+b)
		}
	}
	idx, err := tensor.New(rows, []int{len(rows)}, dev)
	if err != nil {
		return nil, err
	}
	last, err := tensor.New([]int64{int64(k*r + tail - 1)}, []int{1}, dev)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	gather := func(b *tensor.Tensor) *tensor.Tensor {
		b = o.reshape(b, KH*capacity/r, r*HD)
		return o.reshape(o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(b, idx) }), 1, KH, len(pick)*r, HD)
	}
	ks, vs := gather(kbuf), gather(vbuf)
	if o.err != nil {
		return nil, o.err
	}
	return ops.DecodeAttention(q, ks, vs, last, m.attnScaleVal, 0)
}

// qwen4Masks are the parts of a forward's sparse masks that its layers share.
type qwen4Masks struct {
	blocks *tensor.Tensor // (T, N) F32: -inf on the blocks a query is too early for
	own    *tensor.Tensor // (T, S - ownAt) F32: 0 on a query's own unfinished block, else -inf
	ownAt  int
}

// sparseMask is the additive mask (T, S) of T queries after prior positions
// over all S = prior + T: the budget's best complete blocks of each query and
// its own unfinished one. query is the indexer's, (1, heads, T, IndexDim).
func (m *Qwen35) sparseMask(query *tensor.Tensor, layer int, dt dtype.DType) (*tensor.Tensor, error) {
	prior, T, dev := m.q4.prior, query.Dim(2), query.Device()
	S := prior + T
	s, err := m.blockScores(query, S/m.Cfg.Qwen4.IndexRatio, layer)
	if err != nil {
		return nil, err
	}
	var mask *tensor.Tensor
	if device.IsCUDA(dev) {
		mask, err = m.sparseMaskOnDevice(s, prior)
	} else {
		mask, err = m.sparseMaskOnHost(s, prior)
	}
	if err != nil || mask.DType() == dt {
		return mask, err
	}
	return ops.Cast(mask, dt)
}

func (m *Qwen35) sparseMaskOnHost(s *tensor.Tensor, prior int) (*tensor.Tensor, error) {
	c, T, N, dev := m.Cfg.Qwen4, s.Dim(0), s.Dim(1), s.Device()
	r, k, S := c.IndexRatio, c.IndexBudget/c.IndexRatio, prior+T
	s, err := s.To(device.CPU())
	if err != nil {
		return nil, err
	}
	scores, err := tensor.ToSlice[float32](s)
	if err != nil {
		return nil, err
	}
	inf := float32(math.Inf(-1))
	data := make([]float32, T*S)
	row := func(t int) {
		dst, n := data[t*S:(t+1)*S], (prior+t+1)/r
		if n > k {
			for i := range n * r {
				dst[i] = inf
			}
			for _, b := range bestBlocks(scores[t*N:t*N+n], k) {
				clear(dst[int(b)*r : (int(b)+1)*r])
			}
		}
		for i := prior + t + 1; i < S; i++ {
			dst[i] = inf
		}
	}
	var wg sync.WaitGroup
	workers := runtime.GOMAXPROCS(0)
	for w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for t := w; t < T; t += workers {
				row(t)
			}
		}()
	}
	wg.Wait()
	return tensor.New(data, []int{T, S}, dev)
}

// sparseMaskOnDevice is sparseMaskOnHost without the trip: only the masks
// every layer shares come from the host. Which of several equal scores make
// the budget is up to the device's sort.
func (m *Qwen35) sparseMaskOnDevice(s *tensor.Tensor, prior int) (*tensor.Tensor, error) {
	c, T, N, dev := m.Cfg.Qwen4, s.Dim(0), s.Dim(1), s.Device()
	r, k, S := c.IndexRatio, min(c.IndexBudget/c.IndexRatio, N), prior+T
	inf := float32(math.Inf(-1))
	if m.q4.masks == nil {
		// Both differ from a constant only in the columns of this forward.
		first := (prior + 1) / r // the fewest complete blocks of any query
		blocks, own := make([]float32, T*(N-first)), make([]float32, T*(S-first*r))
		for t := range T {
			n := (prior + t + 1) / r
			for b := n; b < N; b++ {
				blocks[t*(N-first)+b-first] = inf
			}
			row := own[t*(S-first*r) : (t+1)*(S-first*r)]
			for i := range row {
				if at := first*r + i; at < n*r || at > prior+t {
					row[i] = inf
				}
			}
		}
		q := &qwen4Masks{ownAt: first * r}
		o := &iop{}
		if N > first {
			q.blocks = o.do(func() (*tensor.Tensor, error) { return tensor.New(blocks, []int{T, N - first}, dev) })
		}
		if first > 0 {
			zeros := o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, []int{T, first}, dev) })
			if q.blocks == nil {
				q.blocks = zeros
			} else {
				q.blocks = o.cat(1, zeros, q.blocks)
			}
		}
		q.own = o.do(func() (*tensor.Tensor, error) { return tensor.New(own, []int{T, S - first*r}, dev) })
		if o.err != nil {
			return nil, o.err
		}
		m.q4.masks = q
	}
	q, o := m.q4.masks, &iop{}
	_, idx, err := ops.TopK(o.add(s, q.blocks), k, true)
	if err != nil {
		return nil, err
	}
	none := o.do(func() (*tensor.Tensor, error) { return tensor.Full(inf, []int{T, N}, dev) })
	zeros := o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, []int{T, k}, dev) })
	sel := o.do(func() (*tensor.Tensor, error) { return ops.Scatter(none, idx, zeros, 1) })
	sel = o.reshape(o.add(sel, q.blocks), T, N, 1) // an early query's picks past its own blocks go again
	per := make([]*tensor.Tensor, r)
	for i := range per {
		per[i] = sel
	}
	mask := o.reshape(o.cat(2, per...), T, N*r)
	if S > N*r {
		mask = o.cat(1, mask, o.do(func() (*tensor.Tensor, error) { return tensor.Full(inf, []int{T, S - N*r}, dev) }))
	}
	if q.ownAt == S {
		return mask, o.err
	}
	end := o.do(func() (*tensor.Tensor, error) {
		return ops.Maximum(o.reshape(o.narrow(mask, 1, q.ownAt, S-q.ownAt), T, S-q.ownAt), q.own)
	})
	if q.ownAt == 0 {
		return end, o.err
	}
	return o.cat(1, o.narrow(mask, 1, 0, q.ownAt), end), o.err
}

// specSparse is the sparse attention of a specPass: its result for the j-th
// of the pass's tokens, nil while that token is within the budget. It is nil
// for models without an indexer.
func (m *Qwen35) specSparse(cache *KVCache, layer int, index *tensor.Tensor) func(j int, q *tensor.Tensor) (*tensor.Tensor, error) {
	if index == nil {
		return nil
	}
	prior := m.q4.prior
	return func(j int, q *tensor.Tensor) (*tensor.Tensor, error) {
		if !m.Cfg.Qwen4.sparse(prior + j + 1) {
			return nil, nil
		}
		one, err := narrowContig(index, 2, j, 1)
		if err != nil {
			return nil, err
		}
		if m.q4.device {
			return m.sparseStepDevice(cache, layer, j, q, one)
		}
		return m.sparseStep(cache, layer, prior+j, q, one)
	}
}

// qwen4MTP is what the draft head of Qwen4 has in place of Qwen3.5's one
// projection and last norm: it starts from the main model's streams, the
// projected embedding of the next token added to each, and ends in a mixer of
// its own. That gives one token; the mixer's output has no streams to feed
// back, so a round drafts one.
type qwen4MTP struct {
	Norm     *tensor.Tensor // (streams, D) F32, 1 + weight
	FCHidden *nn.Linear
	Mixer    *gatedResidual
}

// mtpStreams is the input of the head's layer from the main model's streams
// (1, T, W) and the normed embeddings of the tokens after them.
func (m *Qwen35) mtpStreams(hidden, emb *tensor.Tensor) (*tensor.Tensor, error) {
	S, D, T, o, h := m.Cfg.Qwen4.Streams, m.Cfg.HiddenSize, hidden.Dim(1), &iop{}, m.MTP
	x := o.cast(m.streamNorm(o, hidden, h.q4.Norm), m.Cfg.activationDType())
	x = o.reshape(o.lin(h.q4.FCHidden, o.reshape(x, 1, T*S, D)), 1, T, S, D)
	x = o.add(x, o.reshape(o.lin(h.FC, emb), 1, T, 1, D))
	return o.reshape(x, 1, T, S*D), o.err
}

// maxDrafts is the most tokens a round of speculative decoding drafts.
func (m *Qwen35) maxDrafts() int {
	if m.Cfg.Qwen4 != nil {
		return 1
	}
	return MaxSpecDrafts
}

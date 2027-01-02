package models

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// Speculative decoding for Qwen3.5 with its MTP head. A round drafts k
// tokens d1..dk after the last token x, runs the model on [x, d1..dk] in one
// forward (verify), and keeps the drafts the model itself would have chosen
// plus its own next token.
//
// Undoing a rejected draft. Key / value layers only drop positions. A linear
// layer's conv and delta-rule states have absorbed the rejected tokens and
// cannot be un-stepped, so verify does not write them: it leaves the states
// before x in the cache and keeps each linear layer's projections (q, k, v
// before and after the short conv, and the two gates). commit(n) then
// advances the states over the n tokens kept, from those projections: the
// delta rule and the conv shift again, no matmul and no second forward, or a
// plain copy of the new states when everything was kept. On Qwen3.5-0.8B
// that is 18 layers x 1 MB of state, against 1.5 GB of weights read by a
// forward.

// specDelta is what verify keeps of one linear layer.
type specDelta struct {
	raw       *tensor.Tensor // (B, C, T) the short conv's input
	qkv, a, b *tensor.Tensor // (B, T, C), (B, T, Hv): the delta rule's inputs
	conv, rec *tensor.Tensor // the states after all T tokens
}

// specPass makes one forward over T tokens leave the cache's states and
// lengths alone. Full attention runs a decode step per token (append, then
// attend to the positions up to its own), so it needs no mask, issues the
// same launches at every position and adds up what a plain step adds up.
type specPass struct {
	pos   []*tensor.Tensor // the T positions, one element each
	delta []specDelta      // per layer
	q4    *qwen4Pass       // Qwen4
	step  *stepPass        // the fused step ran it: none of the above but q4
}

func newSpecPass(pos *tensor.Tensor, layers int) (*specPass, error) {
	p := &specPass{pos: make([]*tensor.Tensor, pos.Dim(0)), delta: make([]specDelta, layers)}
	for j := range p.pos {
		v, err := pos.Narrow(0, j, 1)
		if err == nil && !device.IsCUDA(pos.Device()) {
			v, err = v.Contiguous()
		}
		if err != nil {
			return nil, err
		}
		p.pos[j] = v
	}
	return p, nil
}

// attend is the attention of the pass's tokens; sparse, if not nil, may take
// a token over once its key and value are in the cache (Qwen35.specSparse).
func (p *specPass) attend(c *KVCache, layer int, q, k, v *tensor.Tensor, scale float64, sparse func(int, *tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	T := q.Dim(2)
	kbuf, vbuf, _, err := c.ensureBuf(layer, k, T)
	if err != nil {
		return nil, err
	}
	out := make([]*tensor.Tensor, T)
	for j, pos := range p.pos {
		var r [3]*tensor.Tensor
		for i, x := range []*tensor.Tensor{q, k, v} {
			if r[i], err = narrowContig(x, 2, j, 1); err != nil {
				return nil, err
			}
		}
		if err := ops.KVAppend(kbuf, vbuf, r[1], r[2], pos); err != nil {
			return nil, err
		}
		if sparse != nil {
			if out[j], err = sparse(j, r[0]); err != nil {
				return nil, err
			}
			if out[j] != nil {
				continue
			}
		}
		if out[j], err = ops.DecodeAttention(r[0], kbuf, vbuf, pos, scale, 0); err != nil {
			return nil, err
		}
	}
	if T == 1 {
		return out[0], nil
	}
	return ops.Concat(out, 2)
}

// extend makes the n positions a specPass wrote after the cached ones part
// of the cache.
func (c *KVCache) extend(n int) error {
	c.Len += n
	c.posSynced = false
	for i, b := range c.kBuf {
		if b != nil {
			if err := c.setView(i, c.Len); err != nil {
				return err
			}
		}
	}
	return nil
}

// specForward runs tokens (1, T) at positions pos (T,) over the cache
// without advancing it, and returns the hidden states after the final norm
// (1, T, D) and the F32 logits (1, T, V).
func (m *Qwen35) specForward(tokens, pos *tensor.Tensor, cache *KVCache) (hidden, logits *tensor.Tensor, pass *specPass, err error) {
	T, dev := tokens.Dim(1), tokens.Device()
	if pass, err = newSpecPass(pos, len(m.Blocks)); err != nil {
		return nil, nil, nil, err
	}
	m.spec = pass
	defer func() { m.spec, m.q4 = nil, nil }()
	if m.stepTakes(T, cache) {
		if m.Cfg.Qwen4 != nil {
			if err := m.beginQwen4Device(tokens, pos, pass.pos, cache); err != nil {
				return nil, nil, nil, err
			}
		}
		hidden, logits, pass.step, err = m.stepForward(tokens, pos, cache, true)
		return hidden, logits, pass, err
	}
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, nil, nil, err
	}
	if m.Cfg.Qwen4 != nil {
		if m.qwen4OnDevice(dev, cache) {
			if err := m.beginQwen4Device(tokens, pos, pass.pos, cache); err != nil {
				return nil, nil, nil, err
			}
		} else {
			ids, err := tokenIDs(tokens)
			if err != nil {
				return nil, nil, nil, err
			}
			if err := m.beginQwen4(ids, nil, cache, dev); err != nil {
				return nil, nil, nil, err
			}
		}
		pass.q4 = m.q4
		if h, err = m.spread(h); err != nil {
			return nil, nil, nil, err
		}
	}
	for i, blk := range m.Blocks {
		if m.beforeBlock != nil {
			if h, err = m.beforeBlock(i, h, cache.Len, pos); err != nil {
				return nil, nil, nil, fmt.Errorf("layer %d: %w", i, err)
			}
		}
		if h, err = m.runBlock(blk, h, 1, T, cache.Len, pos, dev, cache, i); err != nil {
			return nil, nil, nil, fmt.Errorf("layer %d: %w", i, err)
		}
		if m.afterBlock != nil {
			if err := m.afterBlock(i, h); err != nil {
				return nil, nil, nil, fmt.Errorf("layer %d: %w", i, err)
			}
		}
	}
	x := h
	if m.Mixer != nil {
		x, _, err = m.mixStreams(m.Mixer, h)
	} else {
		h, err = m.FinalNorm.Forward(h)
		x = h
	}
	if err != nil {
		return nil, nil, nil, err
	}
	if logits, err = m.LMHead.Forward(x); err != nil {
		return nil, nil, nil, err
	}
	if logits.DType() != dtype.F32 {
		if logits, err = ops.Cast(logits, dtype.F32); err != nil {
			return nil, nil, nil, err
		}
	}
	return h, logits, pass, nil
}

// specCommit advances the cache over the first n of the T tokens pass ran.
func (m *Qwen35) specCommit(pass *specPass, n int, cache *KVCache) error {
	if pass.step != nil {
		if err := pass.step.commit(n); err != nil {
			return err
		}
		return cache.extend(n)
	}
	cfg := m.Cfg
	for i, blk := range m.Blocks {
		if !blk.linear {
			continue
		}
		d := pass.delta[i]
		if n == d.qkv.Dim(1) {
			if err := cache.keepState(i, d.conv, d.rec, true); err != nil {
				return err
			}
			continue
		}
		raw, err := narrowContig(d.raw, 2, 0, n)
		if err != nil {
			return err
		}
		if _, err := ops.CausalConv1dDepthwiseInPlace(raw, blk.ConvW, cache.Conv[i], false); err != nil { // for the state only
			return err
		}
		var in [3]*tensor.Tensor
		for j, x := range []*tensor.Tensor{d.qkv, d.a, d.b} {
			if in[j], err = narrowContig(x, 1, 0, n); err != nil {
				return err
			}
		}
		if _, _, err := ops.GatedDeltaRuleFused(in[0], in[1], in[2], blk.DtBias, blk.NegA, cache.Rec[i],
			cfg.LinearKHeads, cfg.LinearKDim, cfg.LinearVHeads, cfg.LinearVDim, cfg.VHeadsTiled,
			ops.GatedDeltaOptions{Mode: ops.GatedDeltaRecurrent, QKL2Norm: true, InPlace: true}); err != nil {
			return err
		}
	}
	if pass.q4 != nil {
		if err := m.commitQwen4(pass.q4, n); err != nil {
			return err
		}
	}
	return cache.extend(n)
}

// specVerifier runs verify passes, on CUDA as captured graphs, one per
// length.
type specVerifier struct {
	m      *Qwen35
	cache  *KVCache
	dev    device.Device
	graphs map[int]*specGraph
	ran    map[int]bool // lengths that ran eagerly once
	eager  bool         // no graphs: not CUDA, or the pass did not capture
}

type specGraph struct {
	exec           uintptr
	host           uintptr        // pinned: T token ids, then T positions
	tok, pos       *tensor.Tensor // the inputs, on the device
	hidden, logits *tensor.Tensor // rewritten by every launch
	pass           *specPass      // likewise
	keep           []*storage.Storage
}

// run is specForward on token ids after the cached ones. steady is false for
// the passes that also pay a one-off cost. The results live until the next
// run.
func (s *specVerifier) run(tokens []int64) (hidden, logits *tensor.Tensor, pass *specPass, steady bool, err error) {
	T := len(tokens)
	steady = true
	key := s.m.specGraphKey(s.cache, T)
	if !s.eager {
		// The first pass of a kind runs eagerly: it compiles the kernels
		// and uploads the shape tables that a capture may not.
		g := s.graphs[key]
		steady = g != nil
		if g == nil && s.ran[key] {
			if g, err = s.capture(T); err != nil {
				s.eager = true
				graphNote("speculative decoding runs eagerly", err)
			} else {
				s.graphs[key] = g
			}
		}
		if g != nil {
			if err := s.m.decodeGraphPrepare(s.cache, -1); err != nil {
				return nil, nil, nil, false, err
			}
			for i, t := range tokens {
				cudart.StoreHostInt64(g.host+uintptr(8*i), t)
				cudart.StoreHostInt64(g.host+uintptr(8*(T+i)), int64(s.cache.Len+i))
			}
			stream, n := cudart.Stream(), uintptr(8*T)
			if err := cudart.MemcpyHtoDAsyncOn(g.tok.Storage().CUDAPtr(), g.host, n, stream); err != nil {
				return nil, nil, nil, false, err
			}
			if err := cudart.MemcpyHtoDAsyncOn(g.pos.Storage().CUDAPtr(), g.host+n, n, stream); err != nil {
				return nil, nil, nil, false, err
			}
			if err := cudart.GraphLaunch(g.exec, stream); err != nil {
				return nil, nil, nil, false, err
			}
			s.m.specGraphLaunched(s.cache, T)
			return g.hidden, g.logits, g.pass, steady, nil
		}
	}
	s.ran[key] = true
	x, err := tensor.New(tokens, []int{1, T}, s.dev)
	if err != nil {
		return nil, nil, nil, false, err
	}
	pos, err := positions(s.cache.Len, T, s.dev)
	if err != nil {
		return nil, nil, nil, false, err
	}
	hidden, logits, pass, err = s.m.specForward(x, pos, s.cache)
	return hidden, logits, pass, steady, err
}

// capture records the verify pass over T tokens. It reads the token ids and
// positions from device buffers, the states from the cache's (which commit
// updates in place) and appends at the positions it reads.
func (s *specVerifier) capture(T int) (*specGraph, error) {
	if err := s.m.DecodeGraphOK(); err != nil {
		return nil, err
	}
	if cudart.Stream() == 0 {
		stream, err := cudart.StreamCreate()
		if err != nil {
			return nil, err
		}
		cudart.SetStream(stream)
	}
	if err := cudart.DeviceSynchronize(); err != nil {
		return nil, err
	}
	if err := s.m.decodeGraphPrepare(s.cache, -1); err != nil {
		return nil, err
	}
	g := &specGraph{}
	var err error
	if g.tok, err = tensor.Zeros(dtype.I64, []int{1, T}, s.dev); err != nil {
		return nil, err
	}
	if g.pos, err = tensor.Zeros(dtype.I64, []int{T}, s.dev); err != nil {
		return nil, err
	}
	if g.host, err = cudart.MallocHost(uintptr(16 * T)); err != nil {
		return nil, err
	}
	var ferr error
	s.cache.capturing = true
	g.exec, g.keep, _, err = captureGraph(cudart.Stream(), func() error {
		g.hidden, g.logits, g.pass, ferr = s.m.specForward(g.tok, g.pos, s.cache)
		return ferr
	})
	s.cache.capturing = false
	if err != nil {
		g.close()
		return nil, err
	}
	return g, nil
}

func (g *specGraph) close() {
	if g.exec != 0 {
		_ = cudart.GraphExecDestroy(g.exec)
		g.exec = 0
	}
	for _, st := range g.keep {
		st.Release()
	}
	g.keep = nil
	if g.host != 0 {
		_ = cudart.FreeHost(g.host)
		g.host = 0
	}
}

func (s *specVerifier) close() {
	if len(s.graphs) > 0 {
		_ = cudart.DeviceSynchronize()
	}
	for _, g := range s.graphs {
		g.close()
	}
	s.graphs = nil
}

// specDrafter proposes tokens with the MTP head. add queues hidden states of
// the main model with the tokens that follow them, in stream order; draft
// runs the queue through the head first, so its cache only keeps true pairs.
type specDrafter struct {
	m      *Qwen35
	cache  *KVCache
	hidden []*tensor.Tensor
	next   [][]int64
	step   *mtpStepper // the fused head; nil: never
}

func (d *specDrafter) add(hidden *tensor.Tensor, next []int64) {
	d.hidden, d.next = append(d.hidden, hidden), append(d.next, next)
}

func (d *specDrafter) draft(k int) ([]int64, error) {
	var h *tensor.Tensor
	var err error
	tok := int64(-1) // what the fused head drafts after h
	for i := range d.hidden {
		tok = -1
		if n := len(d.next[i]); d.step != nil && n <= mtpStepMax && d.m.mtpStepOK(d.cache) {
			if tok, h, err = d.step.run(d.hidden[i], d.next[i]); err != nil {
				return nil, err
			}
			d.hidden[i] = nil
			continue
		}
		if h, err = d.m.mtpForward(d.hidden[i], d.next[i], d.cache); err != nil {
			return nil, err
		}
		d.hidden[i] = nil
	}
	d.hidden, d.next = d.hidden[:0], d.next[:0]
	if h == nil {
		return nil, errors.New("qwen3.5 MTP head: nothing to draft from")
	}
	known := d.cache.Len
	var out []int64
	for tok >= 0 {
		if out = append(out, tok); len(out) == k {
			return out, d.cache.Truncate(known)
		}
		if tok, h, err = d.step.run(h, out[len(out)-1:]); err != nil {
			return nil, err
		}
	}
	for {
		if h, err = lastPosition(h); err != nil {
			return nil, err
		}
		logits, err := d.m.LMHead.Forward(h)
		if err != nil {
			return nil, err
		}
		if logits.DType() != dtype.F32 {
			if logits, err = ops.Cast(logits, dtype.F32); err != nil {
				return nil, err
			}
		}
		t, err := argmaxTokens(logits)
		if err != nil {
			return nil, err
		}
		out = append(out, t[0])
		if len(out) == k {
			break
		}
		// Further ahead there is no true hidden state yet: the head's own.
		if h, err = d.m.mtpForward(h, t, d.cache); err != nil {
			return nil, err
		}
	}
	return out, d.cache.Truncate(known)
}

// argmaxTokens is the argmax of each row of F32 logits (1, T, V).
func argmaxTokens(logits *tensor.Tensor) ([]int64, error) {
	if !device.IsCUDA(logits.Device()) {
		rs, err := rows(logits)
		if err != nil {
			return nil, err
		}
		out := make([]int64, len(rs))
		for i, r := range rs {
			out[i] = argmaxRow(r)
		}
		return out, nil
	}
	flat, err := logits.Reshape(logits.Dim(1), logits.Dim(2))
	if err != nil {
		return nil, err
	}
	am, err := ops.Argmax(flat, -1, false)
	if err != nil {
		return nil, err
	}
	if am, err = am.To(device.CPU()); err != nil {
		return nil, err
	}
	return tensor.ToSlice[int64](am)
}

// deviceTokens reads token ids back.
func deviceTokens(t *tensor.Tensor) ([]int64, error) {
	t, err := t.To(device.CPU())
	if err != nil {
		return nil, err
	}
	return tensor.ToSlice[int64](t)
}

// MaxSpecDrafts is the most tokens one round drafts.
const MaxSpecDrafts = 3

// SpecOptions are Qwen35.Speculate's settings.
type SpecOptions struct {
	MaxNew int // at most this many tokens
	// Drafts per round, 1 to MaxSpecDrafts, or 0: as many as pay by the
	// acceptance and the timings so far, and none from the moment plain
	// decoding is measured to be faster (until the reply ends).
	Drafts int
	// Sample draws the next token from the last position's logits (1, V);
	// nil is greedy. It is called once per token, in order, as in plain
	// decoding.
	Sample func(row *tensor.Tensor) (int64, error)
	// Emit gets each token; false stops.
	Emit func(int64) bool
	// Prefilled is called when the prompt has run.
	Prefilled func()

	script func(drafts []int64) // tests: overwrites the head's proposals
}

// SpecOK reports whether the model can decode speculatively on its device.
func (m *Qwen35) SpecOK() error {
	if m.MTP == nil {
		return ErrNoMTP
	}
	if dev := m.device(); !device.IsCPU(dev) && !device.IsCUDA(dev) {
		return fmt.Errorf("qwen3.5: speculative decoding runs on CUDA and the CPU, not on %v", dev)
	}
	return nil
}

// Speculate generates after prompt with the MTP head drafting. Every token
// emitted is what Sample (or the argmax) picks from the model's own logits
// after the tokens before it; a draft only decides how many such rows one
// forward gives. So the output distribution is the plain one, for any
// sampler, and with the same Sample state the tokens are the same as long as
// the logits are. They are those of the same model computed for several
// tokens at once: equal to F32 rounding, while at BF16 a product over
// several rows may round differently from one over a single row, so two
// nearly tied tokens can come out the other way round.
func (m *Qwen35) Speculate(prompt []int64, o SpecOptions) (SpecStats, error) {
	var st SpecStats
	if err := m.SpecOK(); err != nil {
		return st, err
	}
	if len(prompt) == 0 || o.MaxNew <= 0 {
		return st, nil
	}
	if o.Drafts < 0 || o.Drafts > MaxSpecDrafts {
		return st, fmt.Errorf("qwen3.5: %d drafts a round, want 1 to %d or 0 (adaptive)", o.Drafts, MaxSpecDrafts)
	}
	if m.Cfg.MaxPosition > 0 {
		o.MaxNew = min(o.MaxNew, m.Cfg.MaxPosition-len(prompt))
	}
	dev := m.device()
	cuda := device.IsCUDA(dev)
	length := len(prompt) + o.MaxNew + MaxSpecDrafts
	cache, drafter := NewKVCache(m.NumLayers()), &specDrafter{m: m, cache: NewKVCache(1)}
	if cuda || len(prompt) > 4096 {
		cache.MinCapacity, drafter.cache.MinCapacity = length, length
	}
	defer func() { cache.Reset(); drafter.cache.Reset() }()
	if cuda && !decodeGraphsOff() {
		drafter.step = &mtpStepper{m: m, cache: drafter.cache, graphs: map[int]*mtpGraph{}}
		defer drafter.step.close()
	}

	var hidden []*tensor.Tensor // of the forwards that go through ForwardWithCache
	m.onHidden = func(h *tensor.Tensor) { hidden = append(hidden, h) }
	defer func() { m.onHidden = nil }()
	row, err := Prefill(m, prompt, cache, dev)
	if err != nil {
		return st, err
	}
	if cuda {
		if err := cudart.DeviceSynchronize(); err != nil {
			return st, err
		}
	}
	if o.Prefilled != nil {
		o.Prefilled()
	}
	if err := cache.Reserve(length); err != nil { // the graphs keep the buffers' addresses
		return st, err
	}
	// Commits update the recurrent states in place, and the graphs read them
	// at their addresses: the prefill may have left views.
	for _, states := range [][]*tensor.Tensor{cache.Conv, cache.Rec} {
		for i, x := range states {
			if x == nil || x.IsContiguous() && x.Offset() == 0 {
				continue
			}
			if states[i], err = x.Contiguous(); err != nil {
				return st, err
			}
		}
	}
	sample := func(logits *tensor.Tensor) (int64, error) { // logits (1, V)
		if o.Sample != nil {
			return o.Sample(logits)
		}
		l, err := logits.Reshape(1, 1, logits.NumElements())
		if err != nil {
			return 0, err
		}
		t, err := argmaxTokens(l)
		if err != nil {
			return 0, err
		}
		return t[0], nil
	}
	x, err := sample(row)
	if err != nil {
		return st, err
	}
	known := append(prompt[1:len(prompt):len(prompt)], x)
	for _, h := range hidden {
		n := h.Dim(1)
		drafter.add(h, known[:n])
		known = known[n:]
	}
	hidden = nil
	if cuda {
		runtime.GC() // the prefill's activations
	}

	ver := &specVerifier{m: m, cache: cache, dev: dev, graphs: map[int]*specGraph{}, ran: map[int]bool{}, eager: !cuda || decodeGraphsOff()}
	defer ver.close()
	plain := &plainStepper{m: m, cache: cache, dev: dev, reserve: length, eager: ver.eager}
	defer plain.close()
	pol := &specPolicy{fixed: o.Drafts}
	defer func() { st.Off = pol.off }()
	for step := 0; ; step++ {
		if !o.Emit(x) {
			return st, nil
		}
		st.Emitted++
		if st.Emitted == o.MaxNew {
			return st, nil
		}
		t0 := time.Now()
		k := min(pol.drafts(), m.maxDrafts(), o.MaxNew-st.Emitted-1) // a round gives up to k+1 tokens
		if k <= 0 {
			row, steady, err := plain.step(x)
			if err != nil {
				return st, err
			}
			last := hidden[len(hidden)-1] // of this step: a graph rewrites the one it captured
			hidden = append(hidden[:0], last)
			if x, err = sample(row); err != nil {
				return st, err
			}
			if !pol.off {
				h, err := tensor.Empty(last.DType(), last.Shape().Dims(), dev)
				if err != nil {
					return st, err
				}
				if err := h.CopyFrom(last); err != nil {
					return st, err
				}
				drafter.add(h, []int64{x})
			} else {
				drafter.hidden, drafter.next = nil, nil
			}
			st.Plain++
			if steady {
				pol.plainStep(time.Since(t0))
			}
		} else {
			drafts, err := drafter.draft(k)
			if err != nil {
				return st, err
			}
			if o.script != nil {
				o.script(drafts)
			}
			tDraft := time.Since(t0)
			h, logits, pass, steady, err := ver.run(append([]int64{x}, drafts...))
			if err != nil {
				return st, err
			}
			got, err := specAccept(logits, pass, drafts, o.Sample)
			if err != nil {
				return st, err
			}
			n := len(got) // x and the accepted drafts
			if err := m.specCommit(pass, n, cache); err != nil {
				return st, err
			}
			st.Rounds++
			st.Drafted += k
			st.Accepted += n - 1
			for _, t := range got[:n-1] {
				if !o.Emit(t) {
					return st, nil
				}
				st.Emitted++
			}
			if h, err = h.Narrow(1, 0, n); err != nil {
				return st, err
			}
			if h, err = h.Contiguous(); err != nil {
				return st, err
			}
			drafter.add(h, got)
			x = got[n-1]
			pol.round(k, n-1, tDraft, time.Since(t0), steady)
		}
		// Release the device buffers of finished steps. Rounds from graphs leave
		// next to none, and a collection costs a millisecond and more.
		graphs := pol.off && plain.graph != nil || !ver.eager && drafter.step != nil && !drafter.step.eager && m.mtpStepOK(drafter.cache)
		if step%8 == 7 && !graphs || step%64 == 63 {
			runtime.GC()
		}
	}
}

// specAccept picks the next token from each row of the verify pass's logits
// (1, k+1, V) for as long as it equals the draft, and returns those tokens
// and the first that differs (or follows the last draft).
func specAccept(logits *tensor.Tensor, pass *specPass, drafts []int64, sample func(*tensor.Tensor) (int64, error)) ([]int64, error) {
	var all []int64
	var flat *tensor.Tensor
	var err error
	if sample == nil && pass.step != nil {
		if all, err = deviceTokens(pass.step.top); err != nil {
			return nil, err
		}
	} else if sample == nil {
		if all, err = argmaxTokens(logits); err != nil {
			return nil, err
		}
	} else if flat, err = logits.Reshape(logits.Dim(1), logits.Dim(2)); err != nil {
		return nil, err
	}
	var got []int64
	for j := 0; ; j++ {
		var t int64
		if sample == nil {
			t = all[j]
		} else {
			row, err := narrowContig(flat, 0, j, 1)
			if err != nil {
				return nil, err
			}
			if t, err = sample(row); err != nil {
				return nil, err
			}
		}
		got = append(got, t)
		if j == len(drafts) || t != drafts[j] {
			return got, nil
		}
	}
}

// plainStepper runs single tokens, on CUDA as a captured graph once there
// are a few to run.
type plainStepper struct {
	m       *Qwen35
	cache   *KVCache
	dev     device.Device
	reserve int
	graph   *DecodeGraph
	steps   int
	eager   bool
}

// step returns the logits (1, V) after tok. steady is false for the steps
// before the graph is in use.
func (p *plainStepper) step(tok int64) (row *tensor.Tensor, steady bool, err error) {
	p.steps++
	steady = p.eager || p.graph != nil
	if !p.eager && p.graph == nil && p.steps > 2 {
		if p.graph, err = NewDecodeGraph(p.m, p.cache, p.dev, p.reserve); err != nil {
			p.eager = true
			graphNote("decoding eagerly", err)
		}
	}
	if p.graph != nil {
		row, err = p.graph.Step(tok)
		return row, steady, err
	}
	x, err := tensor.New([]int64{tok}, []int{1, 1}, p.dev)
	if err != nil {
		return nil, false, err
	}
	logits, err := p.m.ForwardWithCache(x, p.cache)
	if err != nil {
		return nil, false, err
	}
	row, err = logits.Reshape(1, logits.NumElements())
	return row, steady, err
}

func (p *plainStepper) close() {
	if p.graph != nil {
		_ = cudart.DeviceSynchronize()
		p.graph.Close()
	}
}

// specPolicy picks the number of drafts of each round. Adaptive, it first
// times specPlainSteps plain steps, then drafts the k that gives the most
// tokens per second,
//
//	(1 + a + .. + a^k) / (plain + k c)
//
// with a the recent acceptance of a draft and c the measured cost of one (its
// own time and what it adds to the verify pass), and gives up for the rest
// of the reply once no k beats plain decoding.
type specPolicy struct {
	fixed int
	off   bool

	plain       float64 // seconds of a plain step
	plainN      int
	cost        float64 // seconds a draft adds to a round
	costN       int
	accept      float64
	acceptTried int
}

const (
	specPlainSteps = 4  // timed before the first draft
	specTrial      = 12 // timed rounds before giving up
)

func (p *specPolicy) drafts() int {
	switch {
	case p.fixed > 0:
		return p.fixed
	case p.off || p.plainN < specPlainSteps:
		return 0
	case p.costN == 0:
		return 1
	}
	// Giving up is final, so it allows for the acceptance being a few dozen
	// samples: a standard error (at most 0.5 / sqrt(n)) in favour of drafting.
	if p.costN >= specTrial {
		if _, rate := p.best(p.accept + 0.5/math.Sqrt(float64(min(p.acceptTried, 32)))); rate*p.plain < 1 {
			p.off = true
			return 0
		}
	}
	k, _ := p.best(p.accept)
	return k
}

// best is the k with the most tokens per second at acceptance a, and that
// rate.
func (p *specPolicy) best(a float64) (k int, rate float64) {
	tokens, power := 1.0, 1.0
	for i := 1; i <= MaxSpecDrafts; i++ {
		power *= min(a, 1)
		tokens += power
		if r := tokens / (p.plain + float64(i)*p.cost); r > rate {
			k, rate = i, r
		}
	}
	return k, rate
}

func (p *specPolicy) plainStep(d time.Duration) {
	if p.plainN < specPlainSteps {
		p.plain += (d.Seconds() - p.plain) / float64(p.plainN+1)
		p.plainN++
	}
}

func (p *specPolicy) round(k, accepted int, draft, total time.Duration, steady bool) {
	for i := 0; i < min(accepted+1, k); i++ {
		p.acceptTried++
		hit := 0.0
		if i < accepted {
			hit = 1
		}
		p.accept += (hit - p.accept) / float64(min(p.acceptTried, 32))
	}
	if !steady {
		return
	}
	// The verify pass is not worth less than a plain step, whatever the timer
	// says, so a draft costs at least its own time.
	c := (draft.Seconds() + max(0, (total-draft).Seconds()-p.plain)) / float64(k)
	p.costN++
	p.cost += (c - p.cost) / float64(min(p.costN, 16))
}

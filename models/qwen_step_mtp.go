package models

import (
	"errors"
	"fmt"
	"runtime"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// The draft head through the fused step's kernels (qwen_step.go), captured: a
// round of speculative decoding is then two graph launches, the drafts and
// their check. Experts that are not NVFP4 (Qwen4's checkpoints keep the
// head's in BF16) go through the separate ops.

// mtpStepMax is the longest run of pairs the fused head takes: what a round
// can leave to it.
const mtpStepMax = MaxSpecDrafts + 1

// mtpStepOK reports whether the head can take the fused step after the cached
// pairs.
func (m *Qwen35) mtpStepOK(cache *KVCache) bool {
	h := m.MTP
	if h == nil || h.Block == nil || h.Block.linear || cache.Len == 0 || cache.kBuf[0] == nil || m.stepOK() != nil {
		return false
	}
	b := h.Block
	ls := []*nn.Linear{h.FC, b.QProj, b.KProj, b.VProj, b.OProj, b.Gate, b.Up, b.Down, b.SharedGate}
	if m.Cfg.Qwen4 != nil {
		if h.q4 == nil || b.q4 == nil || b.q4.ple != nil || !m.qwen4OnDevice(m.device(), cache) {
			return false
		}
		ls = append(append(ls, h.q4.FCHidden, h.q4.Mixer.Down, h.q4.Mixer.Up), b.q4.linears()...)
	}
	for _, l := range ls {
		if l != nil && m.stepPlain(l) != nil {
			return false
		}
	}
	return true
}

// mtpStepNorms makes the F32 copies of the head's norms, ahead of a capture.
func (m *Qwen35) mtpStepNorms() error {
	h := m.MTP
	for _, n := range []*nn.RMSNorm{h.EmbNorm, h.HiddenNorm, h.Norm, h.Block.InNorm, h.Block.PostNorm} {
		if n == nil {
			continue
		}
		if _, err := m.stepNorm(n.Weight); err != nil {
			return err
		}
	}
	return nil
}

// normRows is step_norm over rows (n, S, D) F32, nothing added, into flat BF16.
func (s *qwenStep) normRows(h uintptr, weight *tensor.Tensor, flat uintptr, n, S int) {
	if s.err != nil {
		return
	}
	w, err := s.m.stepNorm(weight)
	if err != nil {
		s.err = err
		return
	}
	var none uintptr
	wP, step, s32, d, eps := dptr(w), int32(0), int32(S), int32(s.D), float32(s.m.Cfg.RmsEps)
	s.launch("step_norm", [3]int{n * S, 1, 1}, 256, 0, ptrTo(&h), ptrTo(&none), ptrTo(&none), ptrTo(&step), ptrTo(&wP),
		ptrTo(&none), ptrTo(&flat), ptrTo(&s32), ptrTo(&d), ptrTo(&eps))
}

// argmax is the largest token of each row of logits (T, V) F32, I64 (T,).
func (s *qwenStep) argmax(logits *tensor.Tensor, T, V int) *tensor.Tensor {
	const parts = 64
	val, idx, out := s.buf(dtype.F32, T, parts), s.buf(dtype.I32, T, parts), s.buf(dtype.I64, T)
	if s.err != nil {
		return nil
	}
	x, v, vP, iP, n, oP := dptr(logits), int32(V), dptr(val), dptr(idx), int32(parts), dptr(out)
	s.launch("step_argmax", [3]int{parts, T, 1}, 256, 0, ptrTo(&x), ptrTo(&v), ptrTo(&vP), ptrTo(&iP))
	s.launch("step_argmax_merge", [3]int{T, 1, 1}, 32, 0, ptrTo(&vP), ptrTo(&iP), ptrTo(&n), ptrTo(&oP))
	return out
}

// mtpStep runs the head on hidden (1, T, W) F32 and the T tokens (1, T) that
// follow, at the positions pos (T,), without advancing its cache. It returns
// the last pair's token, I64 (1,), and the head's hidden state there,
// (1, 1, D) BF16.
func (m *Qwen35) mtpStep(hidden, tokens, pos *tensor.Tensor, cache *KVCache) (last, top *tensor.Tensor, err error) {
	c, h, b, T := m.Cfg, m.MTP, m.MTP.Block, tokens.NumElements()
	s := &qwenStep{m: m, cache: cache, T: T, S: 1, D: c.HiddenSize, pos: pos, pass: &stepPass{m: m, T: T}}
	if c.Qwen4 != nil {
		s.S = c.Qwen4.Streams
		if err := m.beginQwen4Device(tokens, pos, nil, cache); err != nil {
			return nil, nil, err
		}
		defer func() { m.q4 = nil }()
	}
	s.W = s.S * s.D
	if hidden.DType() != dtype.F32 || !hidden.IsContiguous() || hidden.NumElements() != T*s.W {
		return nil, nil, fmt.Errorf("the draft head's step over %v %v", hidden.DType(), hidden.Shape())
	}
	D := s.D
	s.h, s.flat = s.buf(dtype.F32, 1, T, s.W), s.buf(dtype.BF16, 1, T, s.W)
	s.in, s.out = s.buf(dtype.BF16, 1, T, D), s.buf(dtype.BF16, 1, T, D)
	emb := s.buf(dtype.F32, T, D)
	if c.Qwen4 != nil {
		s.n, s.g = s.buf(dtype.F32, T, s.W), s.buf(dtype.BF16, T, gateStride(c.Qwen4.Rank, s.S))
	}
	if s.err != nil {
		return nil, nil, s.err
	}
	idP, tab, eP, one, d32 := dptr(tokens), dptr(m.TokenEmb.Weight), dptr(emb), int32(1), int32(D)
	s.launch("step_embed", [3]int{T, 1, 1}, 256, 0, ptrTo(&idP), ptrTo(&tab), ptrTo(&eP), ptrTo(&one), ptrTo(&d32))
	if c.Qwen4 != nil {
		// Every stream of a token is a row of the same projection; the
		// embedding's is added to each with the next norm.
		e, f, x := s.buf(dtype.BF16, T, D), s.buf(dtype.BF16, T, s.W), s.buf(dtype.BF16, T, D)
		s.normRows(eP, h.EmbNorm.Weight, s.ptr(e), T, 1)
		s.normRows(dptr(hidden), h.q4.Norm, s.ptr(f), T, s.S)
		s.gemv(s.ptr(e), segs(h.FC), x, D, 0)
		for t := range T {
			if s.err != nil {
				break
			}
			var row *tensor.Tensor
			if row, s.err = s.h.Narrow(1, t, 1); s.err != nil {
				break
			}
			s.T = s.S
			s.gemv(dptr(f)+uintptr(2*t*s.W), segs(h.q4.FCHidden), row, D, 0)
			s.T = T
		}
		s.x = x
	} else {
		cat := s.buf(dtype.BF16, T, 2*D)
		for t := range T {
			at := s.ptr(cat) + uintptr(4*t*D)
			s.normRows(eP+uintptr(4*t*D), h.EmbNorm.Weight, at, 1, 1)
			s.normRows(dptr(hidden)+uintptr(4*t*D), h.HiddenNorm.Weight, at+uintptr(2*D), 1, 1)
		}
		s.gemv(s.ptr(cat), segs(h.FC), s.h, D, 0)
	}
	var attnHC, mlpHC, mixer *gatedResidual
	if c.Qwen4 != nil {
		attnHC, mlpHC, mixer = b.q4.attnHC, b.q4.mlpHC, h.q4.Mixer
	}
	s.attention(b, 0, s.mix(attnHC, b.InNorm))
	s.x = s.out
	in := s.mix(mlpHC, b.PostNorm)
	switch {
	case s.err != nil:
	case b.MoE == nil || b.MoE.GateUpFP4 != nil && b.MoE.DownFP4 != nil:
		s.feedForward(b, in)
		s.x = s.out
	default:
		x := s.flat
		if mlpHC != nil {
			x = s.in
		}
		if s.x, s.err = m.feedForward(b, x); s.err == nil && (s.x.DType() != dtype.BF16 || !s.x.IsContiguous()) {
			s.err = errors.New("the head's experts give no plain BF16 rows")
		}
		s.live = append(s.live, s.x)
	}
	in = s.mix(mixer, h.Norm)
	logits := s.buf(dtype.F32, 1, c.VocabSize)
	x := s.flat
	if mixer != nil {
		x = s.in
	}
	if s.err == nil {
		last, s.err = x.Narrow(1, T-1, 1)
	}
	s.T = 1
	s.gemv(in+uintptr(2*(T-1)*D), segs(m.LMHead), logits, c.VocabSize, 0)
	top = s.argmax(logits, 1, c.VocabSize)
	runtime.KeepAlive(s)
	return last, top, s.err
}

// mtpStepper runs mtpStep, as a captured graph per length from the second
// time on.
type mtpStepper struct {
	m      *Qwen35
	cache  *KVCache
	graphs map[int]*mtpGraph
	eager  bool
}

type mtpGraph struct {
	exec             uintptr
	host             uintptr        // pinned: T token ids, then T positions
	hidden, tok, pos *tensor.Tensor // the inputs
	last, top        *tensor.Tensor // rewritten by every launch
	keep             []*storage.Storage
}

// run takes in the pairs (hidden, next) and returns the token the head drafts
// after the last one. last lives until the next run.
func (p *mtpStepper) run(hidden *tensor.Tensor, next []int64) (tok int64, last *tensor.Tensor, err error) {
	T, dev := len(next), p.m.device()
	if hidden.DType() != dtype.F32 {
		if hidden, err = ops.Cast(hidden, dtype.F32); err != nil {
			return 0, nil, err
		}
	}
	g, seen := p.graphs[T]
	if seen && g == nil && !p.eager {
		if g, err = p.capture(hidden, T); err != nil {
			p.eager = true
			graphNote("drafting runs eagerly", err)
			err = nil
		} else {
			p.graphs[T] = g
		}
	}
	var top *tensor.Tensor
	if g != nil {
		if err := g.hidden.Assign(hidden); err != nil {
			return 0, nil, err
		}
		for i, t := range next {
			cudart.StoreHostInt64(g.host+uintptr(8*i), t)
			cudart.StoreHostInt64(g.host+uintptr(8*(T+i)), int64(p.cache.Len+i))
		}
		stream, n := cudart.Stream(), uintptr(8*T)
		if err := cudart.MemcpyHtoDAsyncOn(g.tok.Storage().CUDAPtr(), g.host, n, stream); err != nil {
			return 0, nil, err
		}
		if err := cudart.MemcpyHtoDAsyncOn(g.pos.Storage().CUDAPtr(), g.host+n, n, stream); err != nil {
			return 0, nil, err
		}
		if err := cudart.GraphLaunch(g.exec, stream); err != nil {
			return 0, nil, err
		}
		p.m.specGraphLaunched(p.cache, T)
		last, top = g.last, g.top
	} else {
		if !seen {
			p.graphs[T] = nil
		}
		x, err := tensor.New(next, []int{1, T}, dev)
		if err != nil {
			return 0, nil, err
		}
		pos, err := positions(p.cache.Len, T, dev)
		if err != nil {
			return 0, nil, err
		}
		if last, top, err = p.m.mtpStep(hidden, x, pos, p.cache); err != nil {
			return 0, nil, err
		}
	}
	// The ids of these pairs, should the head go back to the host's path.
	if st, _ := p.cache.State.(*qwen4State); st != nil && len(st.tokens) == p.cache.Len {
		st.tokens = append(st.tokens, next...)
	}
	if err := p.cache.extend(T); err != nil {
		return 0, nil, err
	}
	ids, err := deviceTokens(top)
	if err != nil {
		return 0, nil, err
	}
	return ids[0], last, nil
}

func (p *mtpStepper) capture(hidden *tensor.Tensor, T int) (*mtpGraph, error) {
	if err := p.m.DecodeGraphOK(); err != nil {
		return nil, err
	}
	if cudart.Stream() == 0 {
		stream, err := cudart.StreamCreate()
		if err != nil {
			return nil, err
		}
		cudart.SetStream(stream)
	}
	if err := p.m.mtpStepNorms(); err != nil {
		return nil, err
	}
	dev, g := p.m.device(), &mtpGraph{}
	if st, _ := p.cache.State.(*qwen4State); st != nil {
		if err := p.m.qwen4History(st, p.cache, p.cache.Len+T); err != nil {
			return nil, err
		}
		if err := p.m.qwen4Buffers(st, 0, p.cache.Capacity(), false); err != nil {
			return nil, err
		}
	}
	if err := cudart.DeviceSynchronize(); err != nil {
		return nil, err
	}
	var err error
	if g.hidden, err = tensor.Zeros(dtype.F32, hidden.Shape().Dims(), dev); err != nil {
		return nil, err
	}
	if g.tok, err = tensor.Zeros(dtype.I64, []int{1, T}, dev); err != nil {
		return nil, err
	}
	if g.pos, err = tensor.Zeros(dtype.I64, []int{T}, dev); err != nil {
		return nil, err
	}
	if g.host, err = cudart.MallocHost(uintptr(16 * T)); err != nil {
		return nil, err
	}
	var ferr error
	p.cache.capturing = true
	g.exec, g.keep, _, err = captureGraph(cudart.Stream(), func() error {
		g.last, g.top, ferr = p.m.mtpStep(g.hidden, g.tok, g.pos, p.cache)
		return ferr
	})
	p.cache.capturing = false
	if err != nil {
		g.close()
		return nil, err
	}
	return g, nil
}

func (g *mtpGraph) close() {
	if g == nil {
		return
	}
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

func (p *mtpStepper) close() {
	if len(p.graphs) > 0 {
		_ = cudart.DeviceSynchronize()
	}
	for _, g := range p.graphs {
		g.close()
	}
	p.graphs = nil
}

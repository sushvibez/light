package models

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/qstep"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The decode step of the Qwen 3.5 / Qwen4 family in fused kernels
// (kernels/cuda/src/step.cu): CUDA, BF16 activations, 1 to stepMaxTokens
// tokens on a prefilled cache. A layer is 13 (Gated DeltaNet) or 17
// (attention) launches, and the same ones at every position, where the
// separate ops take 40 to 50 with copies between them: at one token a kernel
// works for a microsecond or two, so the launches were most of the step.
//
// It computes what the separate ops compute, in the same order and rounded to
// BF16 at the same places (the routed experts' sum is rounded once, not
// twice). A window of several tokens (spec) leaves the cache's recurrent
// states as they were and keeps what stepPass.commit advances them with.
// LIGHT_QWEN_STEP=0 turns it off; tests set noStep. LIGHT_DECODE_INT8=1 reads
// the projections (not the routed experts) as int8 with a scale a row: half
// the bytes, not the same values.

// stepMaxTokens is the longest window of a fused step.
const stepMaxTokens = 8

func qwenStepOff() bool { return os.Getenv("LIGHT_QWEN_STEP") == "0" }

// stepWeight is a projection as the step reads it: int8 rows with their F32
// scales.
type stepWeight struct{ w, scale *tensor.Tensor }

// quantStep makes the int8 copies of the projections ls.
func (m *Qwen35) quantStep(ls []*nn.Linear) error {
	m.step8 = map[*nn.Linear]stepWeight{}
	for _, l := range ls {
		N, K := l.W.Dim(0), l.W.Dim(1)
		if K%16 != 0 {
			m.step8 = nil
			return fmt.Errorf("rows of %d", K)
		}
		w, err := tensor.Empty(dtype.I8, []int{N, K}, m.device())
		if err != nil {
			return err
		}
		scale, err := tensor.Empty(dtype.F32, []int{N}, m.device())
		if err != nil {
			return err
		}
		src, dst, sc, k := dptr(l.W), dptr(w), dptr(scale), int32(K)
		if err := qstep.Launch("step_quant8", [3]int{N, 1, 1}, 256, 0, ptrTo(&src), ptrTo(&dst), ptrTo(&sc), ptrTo(&k)); err != nil {
			return err
		}
		m.step8[l] = stepWeight{w, scale}
	}
	return nil
}

// stepOK reports why the model cannot take the fused step (nil: it can). The
// checks of the weights run once.
func (m *Qwen35) stepOK() error {
	switch {
	case m.noStep || qwenStepOff():
		return errors.New("LIGHT_QWEN_STEP=0")
	case qstep.Launch == nil || !device.IsCUDA(m.device()):
		return errors.New("the fused step needs CUDA")
	case m.mrope != nil:
		return errors.New("multimodal positions")
	case m.beforeBlock != nil || m.afterBlock != nil:
		return errors.New("a hook between layers")
	}
	if !m.stepChecked {
		m.stepChecked, m.stepErr = true, m.checkStep()
	}
	return m.stepErr
}

// stepTakes reports whether a forward over T tokens after the cache takes the
// fused step.
func (m *Qwen35) stepTakes(T int, cache *KVCache) bool {
	if cache == nil || cache.Len == 0 || cache.ring || T < 1 || T > stepMaxTokens || m.stepOK() != nil {
		return false
	}
	return m.Cfg.Qwen4 == nil || m.qwen4OnDevice(m.device(), cache)
}

// stepPlain reports why the kernels cannot take a projection (nil: they can).
func (m *Qwen35) stepPlain(l *nn.Linear) error {
	if l == nil || l.W == nil || l.B != nil || l.W4 != nil || l.WFP4 != nil || l.WBlockScale != nil || l.LoRA != nil {
		return errors.New("a projection that is not a plain weight")
	}
	w := l.W
	if w.DType() != dtype.BF16 || !w.IsContiguous() || !w.Device().SameAs(m.device()) || w.Rank() != 2 || w.Dim(1)%8 != 0 {
		return fmt.Errorf("a projection weight %v %v", w.DType(), w.Shape())
	}
	return nil
}

func (m *Qwen35) checkStep() error {
	c, dev := m.Cfg, m.device()
	if c.activationDType() != dtype.BF16 {
		return fmt.Errorf("activations %v", c.activationDType())
	}
	D, rot := c.HiddenSize, c.rotaryDim()
	switch {
	case D%32 != 0 || D > 3072:
		return fmt.Errorf("width %d", D)
	case c.HeadDim%8 != 0 || c.HeadDim > 256 || c.NumHeads/c.NumKVHeads > 16 || rot%2 != 0:
		return fmt.Errorf("attention heads %d / %d of %d", c.NumHeads, c.NumKVHeads, c.HeadDim)
	case c.LinearKDim > 128 || c.LinearVDim > 256 || 256%c.LinearVDim != 0 || c.ConvKernel < 2 || c.ConvKernel > 4:
		return fmt.Errorf("DeltaNet heads of %d / %d, %d taps", c.LinearKDim, c.LinearVDim, c.ConvKernel)
	}
	plain := m.stepPlain
	if e := m.TokenEmb; e.Packed != nil || e.Weight == nil || e.Weight.DType() != dtype.BF16 || !e.Weight.Device().SameAs(dev) {
		return errors.New("the embedding table is packed")
	}
	if m.LMHead == nil {
		return errors.New("no LM head")
	}
	if err := plain(m.LMHead); err != nil {
		return fmt.Errorf("LM head: %w", err)
	}
	all := []*nn.Linear{m.LMHead}
	if m.Mixer != nil {
		for _, l := range []*nn.Linear{m.Mixer.Down, m.Mixer.Up} {
			if err := plain(l); err != nil {
				return fmt.Errorf("last mixer: %w", err)
			}
			all = append(all, l)
		}
	}
	if q := c.Qwen4; q != nil {
		held := (q.PLEConv - 1) * q.NgramSize
		if q.Streams > 4 || q.Rank%8 != 0 || q.IndexHeads > 8 || q.IndexDim > 128 || q.IndexDim%4 != 0 || rot > q.IndexDim ||
			q.PLEConv > 4 || held > 16 || q.PLEDim%8 != 0 {
			return errors.New("Qwen4 sizes beyond the kernels'")
		}
	}
	for i, b := range m.Blocks {
		ls := []*nn.Linear{b.Gate, b.Up, b.Down}
		if b.linear {
			ls = append(ls, b.InQKV, b.InZ, b.InB, b.InA, b.OutProj)
		} else {
			ls = append(ls, b.QProj, b.KProj, b.VProj, b.OProj)
		}
		if b.q4 != nil {
			ls = append(ls, b.q4.linears()...)
		}
		if b.MoE != nil {
			ls = append(ls, b.SharedGate, b.MoE.Gate)
		}
		for _, l := range ls {
			if err := plain(l); err != nil {
				return fmt.Errorf("layer %d: %w", i, err)
			}
		}
		all = append(all, ls...)
		if e := b.MoE; e != nil {
			if e.GateUpFP4 == nil || e.DownFP4 == nil || e.Stream != nil || e.Router != nil || e.Act != nil || e.RouterF32 {
				return fmt.Errorf("layer %d: the experts are not NVFP4", i)
			}
			E, N, K := e.GateUpFP4.Dims()
			if E > 1024 || K%32 != 0 || N%32 != 0 || e.TopK > 32 {
				return fmt.Errorf("layer %d: %d experts of %d x %d", i, E, N, K)
			}
		}
	}
	if m.stepInt8 || os.Getenv("LIGHT_DECODE_INT8") == "1" {
		return m.quantStep(all)
	}
	return nil
}

// dptr is a contiguous tensor's device address.
func dptr(t *tensor.Tensor) uintptr {
	if t == nil {
		return 0
	}
	return t.Storage().CUDAPtr() + uintptr(t.Offset()*t.DType().Size())
}

// stepNorm is a norm's weight in F32.
func (m *Qwen35) stepNorm(w *tensor.Tensor) (*tensor.Tensor, error) {
	if w.DType() == dtype.F32 {
		return w, nil
	}
	if f := m.stepNorms[w]; f != nil {
		return f, nil
	}
	f, err := ops.Cast(w, dtype.F32)
	if err != nil {
		return nil, err
	}
	if m.stepNorms == nil {
		m.stepNorms = map[*tensor.Tensor]*tensor.Tensor{}
	}
	m.stepNorms[w] = f
	return f, nil
}

// stepPrepare gets the cache ready for a captured step: the recurrent states
// contiguous, at addresses that stay, and the F32 norms made.
func (m *Qwen35) stepPrepare(cache *KVCache) error {
	if m.stepOK() != nil {
		return nil
	}
	for _, states := range [][]*tensor.Tensor{cache.Conv, cache.Rec} {
		for i, x := range states {
			if x == nil || x.IsContiguous() && x.Offset() == 0 {
				continue
			}
			var err error
			if states[i], err = x.Contiguous(); err != nil {
				return err
			}
		}
	}
	norms := []*nn.RMSNorm{m.FinalNorm}
	for _, b := range m.Blocks {
		norms = append(norms, b.InNorm, b.PostNorm)
	}
	for _, n := range norms {
		if n == nil {
			continue
		}
		if _, err := m.stepNorm(n.Weight); err != nil {
			return err
		}
	}
	return nil
}

// qwenStep is one fused forward being issued. Its launches keep the first
// error; later ones do nothing.
type qwenStep struct {
	m     *Qwen35
	cache *KVCache
	T     int
	save  bool // leave the recurrent states, keep what commit needs
	err   error

	S, D, W int
	h       *tensor.Tensor // (T, S, D) the streams, F32
	x       *tensor.Tensor // (T, D) the last block's output, not added yet
	inject  uintptr        // its weights by stream (0: 1), at injStep values a token
	injStep int

	n, flat, g *tensor.Tensor // the mixers' scratch
	in, out    *tensor.Tensor // (T, D) a block's input and output
	pos        *tensor.Tensor // (T,)

	pass *stepPass
	// live holds the scratch until the last launch is queued: after that the
	// stream's order protects it.
	live []*tensor.Tensor
}

// stepPass is what a window's commit needs: the linear layers' arguments and
// the n-gram layers'.
type stepPass struct {
	m      *Qwen35
	T      int
	deltas []qstep.Delta
	ples   []qstep.PLE
	table  *tensor.Tensor // deltas on the device
	top    *tensor.Tensor // (T,) I64, the largest logit after each token
	keep   []*tensor.Tensor
}

func ptrTo[T any](v *T) unsafe.Pointer { return unsafe.Pointer(v) }

func (s *qwenStep) buf(dt dtype.DType, dims ...int) *tensor.Tensor {
	if s.err != nil {
		return nil
	}
	t, err := tensor.Empty(dt, dims, s.m.device())
	s.err = err
	s.live = append(s.live, t)
	return t
}

func (s *qwenStep) ptr(t *tensor.Tensor) uintptr {
	if s.err != nil {
		return 0
	}
	return dptr(t)
}

func (s *qwenStep) launch(name string, grid [3]int, threads, shared int, args ...unsafe.Pointer) {
	if s.err == nil {
		s.err = qstep.Launch(name, grid, threads, shared, args...)
	}
}

// stepSeg is a weight of a fused GEMV and what its rows go through.
type stepSeg struct {
	l  *nn.Linear
	op int32
}

func segs(ls ...*nn.Linear) []stepSeg {
	out := make([]stepSeg, len(ls))
	for i, l := range ls {
		out[i].l = l
	}
	return out
}

// windowName is the suffix of the kernels that hold T tokens.
func windowName(T int) string {
	switch {
	case T == 1:
		return "_t1"
	case T == 2:
		return "_t2"
	}
	return "_t8"
}

// stepBlocks is how many blocks at least a GEMV spreads its rows over: more
// than any GPU has SMs.
const stepBlocks = 170

// gemv multiplies x (T, K) by the weights ws, their outputs side by side in y
// (T, stride) from at on; c is the constant of their ops.
func (s *qwenStep) gemv(x uintptr, ws []stepSeg, y *tensor.Tensor, stride int, c float32) {
	if s.err != nil {
		return
	}
	var sg qstep.Segs
	total := 0
	format := "bf16"
	for i, w := range ws {
		sg[i] = qstep.Seg{W: dptr(w.l.W), N: int32(w.l.W.Dim(0)), Op: w.op}
		if q, ok := s.m.step8[w.l]; ok {
			format, sg[i].W, sg[i].Scale = "i8", dptr(q.w), dptr(q.scale)
		}
		total += w.l.W.Dim(0)
	}
	K := ws[0].l.W.Dim(1)
	// The shape of the work: rows a group of warps computes, warps a group. One
	// row a warp reads the weights at the memory's speed; more tokens are held
	// back by the arithmetic, and four rows then share what they load of x.
	shape, rows, group := "r1", 1, 1
	if total < 4*stepBlocks && K >= 2048 && K%1024 == 0 {
		shape, group = "wide", 8
	} else if s.T > 2 && total >= 4*stepBlocks {
		shape, rows = "r4", 4
	}
	groups := (total + rows - 1) / rows
	per := 8 / group // groups a block
	for per > 1 && groups/per < stepBlocks {
		per /= 2
	}
	f32 := int32(0)
	if y.DType() == dtype.F32 {
		f32 = 1
	}
	xP, n, k, t, tot, st, yP := x, int32(len(ws)), int32(K), int32(s.T), int32(total), int32(stride), dptr(y)
	s.launch(fmt.Sprintf("step_gemv_%s_%s%s", format, shape, windowName(s.T)), [3]int{(groups + per - 1) / per, 1, 1}, 32*per*group, 0,
		ptrTo(&xP), ptrTo(&sg), ptrTo(&n), ptrTo(&k), ptrTo(&t), ptrTo(&tot), ptrTo(&st), ptrTo(&yP), ptrTo(&f32), ptrTo(&c))
}

// norm adds the pending block output to the streams and norms them, into
// s.flat (and s.n with several streams).
func (s *qwenStep) norm(weight *tensor.Tensor) {
	if s.err != nil {
		return
	}
	w, err := s.m.stepNorm(weight)
	if err != nil {
		s.err = err
		return
	}
	h, x, inj, step, wP, n, flat := dptr(s.h), dptr(s.x), s.inject, int32(s.injStep), dptr(w), dptr(s.n), dptr(s.flat)
	S, D, eps := int32(s.S), int32(s.D), float32(s.m.Cfg.RmsEps)
	s.launch("step_norm", [3]int{s.T * s.S, 1, 1}, 256, 0, ptrTo(&h), ptrTo(&x), ptrTo(&inj), ptrTo(&step), ptrTo(&wP),
		ptrTo(&n), ptrTo(&flat), ptrTo(&S), ptrTo(&D), ptrTo(&eps))
	s.x = nil
}

// mix makes a block's input from the streams: Qwen4's gated mean g, or the
// norm w. It returns the input's address.
func (s *qwenStep) mix(g *gatedResidual, w *nn.RMSNorm) uintptr {
	if g == nil {
		s.norm(w.Weight)
		s.inject, s.injStep = 0, 0
		return s.ptr(s.flat)
	}
	s.norm(g.Norm)
	rank := s.m.Cfg.Qwen4.Rank
	ws := []stepSeg{{l: g.Down, op: qstep.OpGate}}
	if g.Inject != nil {
		ws = append(ws, stepSeg{l: g.Inject, op: qstep.OpInject})
	}
	stride := gateStride(rank, s.S)
	s.gemv(s.ptr(s.flat), ws, s.g, stride, 1/float32(s.S))
	if s.err != nil {
		return 0
	}
	gP, gs, up, scale, n, out := dptr(s.g), int32(stride), dptr(g.Up.W), uintptr(0), dptr(s.n), dptr(s.in)
	format := "bf16"
	if q, ok := s.m.step8[g.Up]; ok {
		format, up, scale = "i8", dptr(q.w), dptr(q.scale)
	}
	S, D, K, T := int32(s.S), int32(s.D), int32(rank), int32(s.T)
	s.launch("step_mix_"+format+windowName(s.T), [3]int{(s.D + 7) / 8, 1, 1}, 256, 0, ptrTo(&gP), ptrTo(&gs), ptrTo(&up), ptrTo(&scale),
		ptrTo(&n), ptrTo(&out), ptrTo(&S), ptrTo(&D), ptrTo(&K), ptrTo(&T))
	s.inject, s.injStep = gP+uintptr(2*rank), stride
	return out
}

// gateStride is a token's values in a mixer's low-rank gate and injection
// weights: a multiple of the 8 that the kernels load at once.
func gateStride(rank, streams int) int { return (rank + streams + 7) &^ 7 }

func (s *qwenStep) deltaNet(b *qwen35Block, layer int, in uintptr) {
	c := s.m.Cfg
	Hk, Hv, dk, dv := c.LinearKHeads, c.LinearVHeads, c.LinearKDim, c.LinearVDim
	cols := c.convChannels() + Hv*dv + 2*Hv
	p, o := s.buf(dtype.BF16, s.T, cols), s.buf(dtype.BF16, s.T, Hv*dv)
	s.gemv(in, segs(b.InQKV, b.InZ, b.InB, b.InA), p, cols, 0)
	if s.err != nil {
		return
	}
	conv, rec := s.cache.Conv[layer], s.cache.Rec[layer]
	if conv == nil || rec == nil {
		s.err = errors.New("no recurrent state")
		return
	}
	for i, x := range []*tensor.Tensor{conv, rec} { // a prompt may leave views
		if x.IsContiguous() && x.Offset() == 0 {
			continue
		}
		if s.cache.capturing {
			s.err = fmt.Errorf("a recurrent state is a view: %w", errNotCapturable)
			return
		}
		x, s.err = x.Contiguous()
		if s.err != nil {
			return
		}
		if i == 0 {
			conv, s.cache.Conv[layer] = x, x
		} else {
			rec, s.cache.Rec[layer] = x, x
		}
	}
	if conv.NumElements() != c.convChannels()*(c.ConvKernel-1) || rec.NumElements() != Hv*dk*dv {
		s.err = fmt.Errorf("recurrent states %v and %v", conv.Shape(), rec.Shape())
		return
	}
	a := qstep.Delta{P: dptr(p), ConvW: dptr(b.ConvW), Conv: dptr(conv), Rec: dptr(rec), DtBias: dptr(b.DtBias), NegA: dptr(b.NegA),
		Norm: dptr(b.GNorm.Weight), Out: dptr(o), T: int32(s.T), Cols: int32(cols), Hk: int32(Hk), Hv: int32(Hv), Dk: int32(dk), Dv: int32(dv),
		Taps: int32(c.ConvKernel), Eps: float32(b.GNorm.Eps)}
	if c.VHeadsTiled {
		a.Tiled = 1
	}
	if c.Qwen4 == nil || !c.Qwen4.SigmoidGate {
		a.SiLU = 1
	}
	if s.save {
		save := s.buf(dtype.F32, s.T, Hk*dk+Hv*dv+Hv)
		if s.err != nil {
			return
		}
		a.Save = dptr(save)
		s.pass.keep = append(s.pass.keep, p, save)
		s.pass.deltas = append(s.pass.deltas, a)
	}
	s.launch("step_delta", [3]int{Hk, 1, 1}, 256, 4*2*dk*s.T, ptrTo(&a))
	s.gemv(dptr(o), segs(b.OutProj), s.out, s.D, 0)
}

func (s *qwenStep) attention(b *qwen35Block, layer int, in uintptr) {
	c, q4, T := s.m.Cfg, s.m.Cfg.Qwen4, s.T
	NH, KH, HD := c.NumHeads, c.NumKVHeads, c.HeadDim
	ws := segs(b.QProj, b.KProj, b.VProj)
	cols := b.QProj.W.Dim(0) + 2*KH*HD
	if q4 != nil {
		ws = append(ws, stepSeg{l: b.q4.IndexQK})
		cols += b.q4.IndexQK.W.Dim(0)
	}
	p, q, o := s.buf(dtype.BF16, T, cols), s.buf(dtype.BF16, T, NH, HD), s.buf(dtype.BF16, T, NH*HD)
	if s.err != nil {
		return
	}
	if s.cache.kBuf[layer] == nil {
		s.err = errors.New("no key / value cache")
		return
	}
	kbuf, vbuf, _, err := s.cache.ensureBuf(layer, s.cache.kBuf[layer], T)
	if err != nil {
		s.err = err
		return
	}
	capacity := kbuf.Dim(2)
	a := qstep.Attn{P: dptr(p), Pos: dptr(s.pos), QNorm: dptr(b.QNorm.Weight), KNorm: dptr(b.KNorm.Weight), Q: dptr(q),
		K: dptr(kbuf), V: dptr(vbuf), Out: dptr(o), T: int32(T), Cols: int32(cols), NH: int32(NH), KH: int32(KH), HD: int32(HD),
		Cap: int32(capacity), Rot: int32(c.rotaryDim()), Base: float32(c.RopeBase), Eps: float32(c.RmsEps), Scale: float32(s.m.attnScaleVal)}
	if c.AttnOutputGate {
		a.Gated = 1
	}
	most, heads := capacity, NH+KH // the keys a query attends to, the blocks of step_attn_prep
	if q4 != nil {
		st := s.m.q4.st
		if s.err = s.m.qwen4Buffers(st, layer, capacity, s.cache.capturing); s.err != nil {
			return
		}
		k, nKeys := q4.IndexBudget/q4.IndexRatio, st.keys[layer].Dim(2)
		iq, score, pick, n := s.buf(dtype.F32, T, q4.IndexHeads, q4.IndexDim), s.buf(dtype.F32, T, nKeys), s.buf(dtype.I32, T, k+1), s.buf(dtype.I32, T)
		if s.err != nil {
			return
		}
		a.IQNorm, a.IKNorm, a.IQ, a.Raw, a.Keys = dptr(b.q4.IndexQ.Weight), dptr(b.q4.IndK.Weight), dptr(iq), dptr(st.raw[layer]), dptr(st.keys[layer])
		a.Score, a.Pick, a.Len = dptr(score), dptr(pick), dptr(n)
		a.IH, a.IDim, a.Ratio, a.Budget, a.NKeys = int32(q4.IndexHeads), int32(q4.IndexDim), int32(q4.IndexRatio), int32(k), int32(nKeys)
		most = min(most, (k+1)*q4.IndexRatio)
		heads += q4.IndexHeads + 1
	}
	splits := (most + qstep.SplitKeys - 1) / qstep.SplitKeys
	part := s.buf(dtype.F32, T, NH, splits, HD+2)
	a.Part, a.Splits = s.ptr(part), int32(splits)
	s.gemv(in, ws, p, cols, 0)
	s.launch("step_attn_prep", [3]int{heads, T, 1}, 128, 0, ptrTo(&a))
	if q4 != nil {
		s.launch("step_index_score", [3]int{(int(a.NKeys) + qstep.ScoreKeys - 1) / qstep.ScoreKeys, T, 1}, 256, 0, ptrTo(&a))
		s.launch("step_index_pick", [3]int{T, 1, 1}, 256, 0, ptrTo(&a))
	}
	g := NH / KH
	s.launch("step_attn_partial", [3]int{KH * T, splits, 1}, 256, 4*(3*g*HD+g*qstep.SplitKeys), ptrTo(&a))
	s.launch("step_attn_combine", [3]int{NH, T, 1}, 256, 4*2*splits, ptrTo(&a))
	s.gemv(dptr(o), segs(b.OProj), s.out, s.D, 0)
}

func (s *qwenStep) feedForward(b *qwen35Block, in uintptr) {
	T, I := s.T, b.Gate.W.Dim(0)
	if b.MoE == nil {
		p, hs := s.buf(dtype.BF16, T, 2*I), s.buf(dtype.BF16, T, I)
		s.gemv(in, segs(b.Gate, b.Up), p, 2*I, 0)
		if s.err != nil {
			return
		}
		pP, hP, i, t := dptr(p), dptr(hs), int32(I), int32(T)
		s.launch("step_swiglu", [3]int{(T*I + 255) / 256, 1, 1}, 256, 0, ptrTo(&pP), ptrTo(&hP), ptrTo(&i), ptrTo(&t))
		s.gemv(hP, segs(b.Down), s.out, s.D, 0)
		return
	}
	e := b.MoE
	gu, dn, k := e.GateUpFP4, e.DownFP4, e.TopK
	E, N2, _ := gu.Dims()
	cols := E + 2*I + 1
	p, ids, w, hs := s.buf(dtype.BF16, T, cols), s.buf(dtype.I32, T, k), s.buf(dtype.F32, T, k), s.buf(dtype.BF16, T, I)
	sg, h := s.buf(dtype.F32, T), s.buf(dtype.BF16, T*k, N2/2)
	s.gemv(in, segs(e.Gate, b.Gate, b.Up, b.SharedGate), p, cols, 0)
	if s.err != nil {
		return
	}
	a := qstep.MoE{X: in, P: dptr(p), IDs: dptr(ids), W: dptr(w), HS: dptr(hs), SG: dptr(sg), H: dptr(h), Out: dptr(s.out),
		GUCodes: dptr(gu.Codes), GUScales: dptr(gu.Scales), GURow: dptr(gu.Global), DnCodes: dptr(dn.Codes), DnScales: dptr(dn.Scales), DnRow: dptr(dn.Global),
		SDown: dptr(b.Down.W), T: int32(T), Hidden: int32(s.D), I: int32(N2 / 2), Is: int32(I), E: int32(E), TopK: int32(k)}
	if e.NormTopK {
		a.Norm = 1
	}
	if q, ok := s.m.step8[b.Down]; ok {
		a.SDown, a.SDownScale, a.SDownI8 = dptr(q.w), dptr(q.scale), 1
	}
	s.launch("step_route", [3]int{T, 1, 1}, 256, 0, ptrTo(&a))
	s.launch("step_moe_up", [3]int{(N2/2 + 31) / 32, T * k, 1}, 256, 0, ptrTo(&a))
	s.launch("step_moe_down", [3]int{(s.D + 15) / 16, T, 1}, 256, 0, ptrTo(&a))
}

// ngrams adds a per-layer embedding to the streams.
func (s *qwenStep) ngrams(p *qwen4PLE, layer int, weight *tensor.Tensor) {
	q, S, D, T := s.m.Cfg.Qwen4, s.S, s.D, s.T
	if s.x != nil {
		s.norm(weight) // for the sum: the norm follows again below
	}
	if s.err != nil {
		return
	}
	emb, err := ops.NgramEmbed(p.table.dev, s.m.q4.st.hist, s.m.q4.tok, s.pos, dtype.BF16)
	if err != nil {
		s.err = err
		return
	}
	s.live = append(s.live, emb)
	held := (len(p.Conv) - 1) * q.NgramSize
	state := s.m.q4.st.conv[layer]
	if state == nil || state.NumElements() != held*S*D || !state.IsContiguous() {
		s.err = errors.New("no n-gram convolution state")
		return
	}
	if state.Offset() != 0 {
		if s.cache.capturing {
			s.err = fmt.Errorf("the n-gram state is a view: %w", errNotCapturable)
			return
		}
	}
	proj, v, in := s.buf(dtype.BF16, T, (S+1)*D), s.buf(dtype.F32, T, S*D), s.buf(dtype.F32, T, S*D)
	s.gemv(dptr(emb), segs(p.Key, p.Value), proj, (S+1)*D, 0)
	if s.err != nil {
		return
	}
	a := qstep.PLE{P: dptr(proj), Hid: dptr(s.h), NKey: dptr(p.NormKey), NQuery: dptr(p.NormQuery), NConv: dptr(p.NormConv), V: dptr(v), In: dptr(in),
		State: dptr(state), T: int32(T), S: int32(S), D: int32(D), NTaps: int32(len(p.Conv)), Skip: int32(q.NgramSize), Held: int32(held), Adv: 1,
		Eps: float32(s.m.Cfg.RmsEps)}
	for i, w := range p.Conv {
		a.Taps[i] = dptr(w)
	}
	if s.save {
		a.Adv = 0
		s.pass.keep = append(s.pass.keep, in)
		s.pass.ples = append(s.pass.ples, a)
	}
	s.launch("step_ple_gate", [3]int{T * S, 1, 1}, 256, 0, ptrTo(&a))
	s.launch("step_ple_conv", [3]int{(S*D + 255) / 256, 1, 1}, 256, 0, ptrTo(&a))
}

// stepForward runs tokens (1, T) at the positions pos (T,) through the fused
// step, for Qwen4 after beginQwen4Device. It returns the hidden states
// Qwen35.onHidden gets, (1, T, W), and the F32 logits (1, T, V). With save the
// recurrent states stay, and the pass returned advances them.
func (m *Qwen35) stepForward(tokens, pos *tensor.Tensor, cache *KVCache, save bool) (hidden, logits *tensor.Tensor, pass *stepPass, err error) {
	c := m.Cfg
	T := tokens.NumElements()
	s := &qwenStep{m: m, cache: cache, T: T, save: save, S: 1, D: c.HiddenSize, pos: pos, pass: &stepPass{m: m, T: T}}
	if c.Qwen4 != nil {
		s.S = c.Qwen4.Streams
	}
	s.W = s.S * s.D
	for _, t := range []*tensor.Tensor{tokens, pos} {
		if t.DType() != dtype.I64 || !t.IsContiguous() || t.NumElements() != T {
			return nil, nil, nil, fmt.Errorf("the fused step over tokens %v at %v", tokens.Shape(), pos.Shape())
		}
	}
	s.h, s.flat = s.buf(dtype.F32, 1, T, s.W), s.buf(dtype.BF16, 1, T, s.W)
	s.in, s.out = s.buf(dtype.BF16, T, s.D), s.buf(dtype.BF16, T, s.D)
	if c.Qwen4 != nil {
		s.n, s.g = s.buf(dtype.F32, T, s.W), s.buf(dtype.BF16, T, gateStride(c.Qwen4.Rank, s.S))
	}
	if s.err != nil {
		return nil, nil, nil, s.err
	}
	end := region("embed")
	idP, tab, hP, S, D := dptr(tokens), dptr(m.TokenEmb.Weight), dptr(s.h), int32(s.S), int32(s.D)
	s.launch("step_embed", [3]int{T, 1, 1}, 256, 0, ptrTo(&idP), ptrTo(&tab), ptrTo(&hP), ptrTo(&S), ptrTo(&D))
	end()
	for i, b := range m.Blocks {
		attnHC, mlpHC := (*gatedResidual)(nil), (*gatedResidual)(nil)
		if b.q4 != nil {
			attnHC, mlpHC = b.q4.attnHC, b.q4.mlpHC
			if b.q4.ple != nil {
				end = region("n-gram embedding")
				s.ngrams(b.q4.ple, i, attnHC.Norm)
				end()
			}
		}
		end = region("hyper-connections")
		in := s.mix(attnHC, b.InNorm)
		end()
		if b.linear {
			end = region("deltanet")
			s.deltaNet(b, i, in)
		} else {
			end = region("attention")
			s.attention(b, i, in)
		}
		end()
		s.x = s.out
		end = region("hyper-connections")
		in = s.mix(mlpHC, b.PostNorm)
		end()
		end = region("feed-forward")
		s.feedForward(b, in)
		end()
		s.x = s.out
		if s.err != nil {
			return nil, nil, nil, fmt.Errorf("layer %d: %w", i, s.err)
		}
	}
	defer runtime.KeepAlive(s)
	defer region("head")()
	in := s.mix(m.Mixer, m.FinalNorm)
	logits = s.buf(dtype.F32, 1, T, c.VocabSize)
	if s.err == nil {
		s.gemv(in, segs(m.LMHead), logits, c.VocabSize, 0)
	}
	if save {
		s.pass.top = s.argmax(logits, T, c.VocabSize)
	}
	hidden = s.h
	if m.Mixer == nil {
		hidden = s.flat
	}
	return hidden, logits, s.pass, s.err
}

// commitCount is the host memory through which commit's kernels read how many
// tokens to keep. The kernels of one commit are done before the next one is
// queued: a round reads the model's tokens back in between.
var commitCount = sync.OnceValues(func() (uintptr, error) { return cudart.MallocHost(8) })

// commit advances the recurrent states over the first n tokens of the window.
func (p *stepPass) commit(n int) error {
	if n < 1 || n > p.T {
		return fmt.Errorf("committing %d of %d tokens", n, p.T)
	}
	at, err := commitCount()
	if err != nil {
		return err
	}
	cudart.StoreHostInt64(at, int64(n))
	if len(p.deltas) > 0 {
		if p.table == nil {
			words := unsafe.Slice((*int64)(unsafe.Pointer(&p.deltas[0])), len(p.deltas)*int(unsafe.Sizeof(p.deltas[0]))/8)
			if p.table, err = tensor.New(words, []int{len(words)}, p.m.device()); err != nil {
				return err
			}
		}
		d, L, tab := p.deltas[0], len(p.deltas), dptr(p.table)
		if err := qstep.Launch("step_delta_commit", [3]int{int(d.Hv), L, 1}, int(d.Dv+31)&^31, 0, ptrTo(&tab), ptrTo(&at)); err != nil {
			return err
		}
		C := p.m.Cfg.convChannels()
		if err := qstep.Launch("step_conv_commit", [3]int{(C + 255) / 256, L, 1}, 256, 0, ptrTo(&tab), ptrTo(&at)); err != nil {
			return err
		}
	}
	for i := range p.ples {
		a := p.ples[i]
		if err := qstep.Launch("step_ple_commit", [3]int{int(a.S*a.D+255) / 256, 1, 1}, 256, 0, ptrTo(&a), ptrTo(&at)); err != nil {
			return err
		}
	}
	return nil
}

// stepAdvance makes the T positions a fused step wrote part of the cache (the
// device position is the caller's).
func (c *KVCache) stepAdvance(T int) error {
	for i, b := range c.kBuf {
		if b != nil && c.K[i] != nil {
			if err := c.setView(i, c.Len+T); err != nil {
				return err
			}
		}
	}
	return nil
}

// sparseRows is how many queries of a prompt the sparse attention takes at a
// time: their partial results are about 0.5 MB each.
const sparseRows = 512

// sparseFlashOK reports whether a prompt's sparse attention runs in the fused
// step's kernels.
func (m *Qwen35) sparseFlashOK() bool {
	q, c := m.Cfg.Qwen4, m.Cfg
	return q != nil && !m.noStep && !qwenStepOff() && qstep.Launch != nil && device.IsCUDA(m.device()) && c.activationDType() == dtype.BF16 &&
		c.HeadDim <= 256 && c.HeadDim%8 == 0 && c.NumHeads/c.NumKVHeads <= 16 && q.IndexHeads <= 8 && q.IndexDim <= 128 && q.IndexDim%4 == 0
}

// sparseFlash is the sparse attention of a slice of a prompt, whose keys and
// values the cache already holds: q (1, NH, T, HD) and the indexer's queries
// (1, heads, T, IndexDim) at the positions pos. Every query attends to its own
// blocks as in a decode step, so no T x S scores are held. Returns (1, NH, T,
// HD).
func (m *Qwen35) sparseFlash(cache *KVCache, layer int, q, query, pos *tensor.Tensor) (*tensor.Tensor, error) {
	c, q4 := m.Cfg, m.Cfg.Qwen4
	NH, KH, HD, T := c.NumHeads, c.NumKVHeads, c.HeadDim, q.Dim(2)
	o := &iop{}
	q = o.perm(q, 0, 2, 1, 3)
	query = o.perm(query, 0, 2, 1, 3)
	if o.err != nil {
		return nil, o.err
	}
	for _, x := range []**tensor.Tensor{&q, &query, &pos} {
		var err error
		if *x, err = (*x).Contiguous(); err != nil {
			return nil, err
		}
	}
	kbuf, vbuf, keys := cache.kBuf[layer], cache.vBuf[layer], m.q4.st.keys[layer]
	k, nKeys := q4.IndexBudget/q4.IndexRatio, keys.Dim(2)
	rows := min(T, sparseRows)
	s := &qwenStep{m: m}
	splits := (min(kbuf.Dim(2), (k+1)*q4.IndexRatio) + qstep.SplitKeys - 1) / qstep.SplitKeys
	score, pick, n := s.buf(dtype.F32, rows, nKeys), s.buf(dtype.I32, rows, k+1), s.buf(dtype.I32, rows)
	part, out := s.buf(dtype.F32, rows, NH, splits, HD+2), s.buf(dtype.BF16, 1, T, NH, HD)
	if s.err != nil {
		return nil, s.err
	}
	a := qstep.Attn{K: dptr(kbuf), V: dptr(vbuf), Keys: dptr(keys), Score: dptr(score), Pick: dptr(pick), Len: dptr(n), Part: dptr(part),
		NH: int32(NH), KH: int32(KH), HD: int32(HD), Cap: int32(kbuf.Dim(2)), Splits: int32(splits), IH: int32(q4.IndexHeads), IDim: int32(q4.IndexDim),
		Ratio: int32(q4.IndexRatio), Budget: int32(k), NKeys: int32(nKeys), Scale: float32(m.attnScaleVal)}
	for at := 0; at < T; at += rows {
		t := min(rows, T-at)
		a.T = int32(t)
		a.Pos = dptr(pos) + uintptr(8*at)
		a.Q, a.Out = dptr(q)+uintptr(2*at*NH*HD), dptr(out)+uintptr(2*at*NH*HD)
		a.IQ = dptr(query) + uintptr(4*at*q4.IndexHeads*q4.IndexDim)
		s.launch("step_index_score", [3]int{(nKeys + qstep.ScoreKeys - 1) / qstep.ScoreKeys, t, 1}, 256, 0, ptrTo(&a))
		s.launch("step_index_pick", [3]int{t, 1, 1}, 256, 0, ptrTo(&a))
		g := NH / KH
		s.launch("step_attn_partial", [3]int{KH * t, splits, 1}, 256, 4*(3*g*HD+g*qstep.SplitKeys), ptrTo(&a))
		s.launch("step_attn_combine", [3]int{NH, t, 1}, 256, 4*2*splits, ptrTo(&a))
	}
	runtime.KeepAlive(s)
	runtime.KeepAlive([]*tensor.Tensor{q, query, pos})
	if s.err != nil {
		return nil, s.err
	}
	out, err := out.Permute(0, 2, 1, 3)
	if err != nil {
		return nil, err
	}
	return out.Contiguous()
}

// sparseChunk is the tokens the sparse attention takes of a long prompt at a
// time: without scores to hold, the other layers' activations bound it.
const sparseChunk = 4096

// flashChunk implements flashChunker for Qwen4's sparse attention.
func (m *Qwen35) flashChunk(prior, left int, dev device.Device) int {
	if prefillChunkEnv() > 0 || !m.sparseFlashOK() {
		return 0
	}
	n := sparseChunk
	// About 30 F32 copies of the widest activations live until a collection.
	per := 30 * 4 * (m.Cfg.convChannels() + m.Cfg.HiddenSize*m.Cfg.Qwen4.Streams)
	if avail, total, ok := deviceMemory(dev); ok {
		for n > 256 && n*per > avail-prefillMargin(total) {
			n /= 2
		}
	}
	return min(n, left)
}

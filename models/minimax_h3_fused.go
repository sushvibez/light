package models

import (
	"fmt"
	"os"
	"sync/atomic"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// MiniMax-H3's blocks on CUDA with fused kernels (ops.H3*, kernels/cuda/src/
// h3.cu), for BF16 or weight-only FP8 weights computing at 16 bits: the
// residual stream and norms stay F32, the kernels write the GEMM inputs in
// BF16, the GEMMs accumulate and return F32. The activations between them
// live in one set of buffers reused by every block (h3Scratch), so a block
// allocates nothing. LIGHT_H3_UNFUSED=1 keeps the unfused path.

// h3ScratchPlan is the size of a forward's buffers. The SwiGLU part, whose
// rows are ffn wide and held twice, runs FFRows rows at a time: its two F32
// projections in a (free once the attention is done), its BF16 product in
// q. At S · inner / (2 · ffn) rows, a quarter of the real model's sequence,
// it needs nothing beyond the attention's buffers. Slicing the feed-forward
// by rows follows h3-ncnn-vulkan (nihui, Apache-2.0; 1024 rows at a time
// there).
type h3ScratchPlan struct {
	S, D, H, Dh, F int
	FFRows         int // rows per feed-forward slice, at most S
	A              int // F32 elements: S · inner, or two (FFRows, ffn)
	M              int // BF16 elements of the feed-forward product (0: it fits in q)
	X              int // values of the largest GEMM input, rounded to FP8 or NVFP4 (nn.SetNativeFP)
}

func newH3ScratchPlan(c MiniMaxH3Config, S, ffRows int) h3ScratchPlan {
	p := h3ScratchPlan{S: S, D: c.Hidden, H: c.NumHeads, Dh: c.HeadDim, F: c.FFNDim}
	p.FFRows = min(max(ffRows, 1), S)
	inner := p.H * p.Dh
	p.A = max(S*max(inner, p.D), 2*p.FFRows*p.F)
	if p.FFRows*p.F > S*inner {
		p.M = p.FFRows * p.F
	}
	if nn.NativeFP() {
		p.X = max(S*max(inner, p.D), p.FFRows*p.F)
	}
	return p
}

// Bytes is the buffers' total.
func (p h3ScratchPlan) Bytes() int64 {
	return int64(p.X) + 4*int64(p.A) + 2*int64(p.M) + 2*int64(p.S)*int64(p.D+3*p.H*p.Dh)
}

// h3FreeRows is the largest feed-forward slice that needs no buffer of its
// own, a multiple of 64 rows (0: the sequence is too short for one).
func h3FreeRows(c MiniMaxH3Config, S int) int {
	return S * c.NumHeads * c.HeadDim / (2 * c.FFNDim) / 64 * 64
}

// h3ScratchShare: the feed-forward is sliced when the whole-sequence
// buffers would take more than 1/h3ScratchShare of the device's memory
// (1344x768x124: 7.4 GB, so below 60 GB). The slices are thousands of rows
// each, where a GEMM runs at its full rate, but a card with room for the
// buffers keeps the single pass it was timed with.
const h3ScratchShare = 8

// ffRowsFused picks the fused path's feed-forward slice for S rows on a
// device of total bytes (0: unknown): FFRows when set, else the whole
// sequence, or the buffer-free slice when the device is short of memory.
func (m *MiniMaxH3Transformer) ffRowsFused(S int, total int64) int {
	switch {
	case m.Cfg.FFNDim%4 != 0 || m.FFRows < 0: // the kernels read four values at a time
		return S
	case m.FFRows > 0:
		return min(m.FFRows, S)
	}
	if r := h3FreeRows(m.Cfg, S); r > 0 && newH3ScratchPlan(m.Cfg, S, S).Bytes() > total/h3ScratchShare {
		return r
	}
	return S
}

// h3Scratch holds a forward's buffers.
type h3Scratch struct {
	h3ScratchPlan
	a       *tensor.Tensor   // F32 (A)
	n       *tensor.Tensor   // BF16 (S, D)
	q, k, v *tensor.Tensor   // BF16 (1, S, H, Dh)
	m       *tensor.Tensor   // BF16 (M), or q's elements
	lora    *h3LoRAScratch   // nil: no adapters
	acts    [2]*ops.QuantAct // the input rounded to FP8, NVFP4 (made on first use)
	w8      *tensor.Tensor   // 8-bit attention's scales (made on first use)
}

// h3Attn8: see SetMiniMaxH3Attention8.
var h3Attn8 atomic.Bool

func init() { h3Attn8.Store(os.Getenv("LIGHT_H3_ATTN8") == "1") }

// SetMiniMaxH3Attention8 makes MiniMax-H3's fused blocks run their
// self-attention SageAttention-style (ops.FlashAttention8SeqMajorInPlace:
// INT8 q·kᵀ, F32 softmax, P·V in FP8 on CUDA 8.9 and newer, else F16)
// instead of in BF16, for the whole process (LIGHT_H3_ATTN8=1 starts with
// it on). Off by default: not yet compared with BF16 attention on a real
// clip.
func SetMiniMaxH3Attention8(on bool) { h3Attn8.Store(on) }

// MiniMaxH3Attention8 reports the setting.
func MiniMaxH3Attention8() bool { return h3Attn8.Load() }

// attend8 reports whether the fused blocks use 8-bit attention on x's device.
func (m *MiniMaxH3Transformer) attend8(x *tensor.Tensor) bool {
	return h3Attn8.Load() && m.Cfg.HeadDim == 128 && ops.FlashAttention8On(x.Device())
}

// h3LoRARows is how many rows an adapter's side path runs at a time: its
// product is as wide as the layer's, so this bounds it to 117 MB.
const h3LoRARows = 2048

// h3LoRAScratch are the buffers of the adapters' side paths.
type h3LoRAScratch struct {
	low   *tensor.Tensor // F32 (h3LoRARows, rank)
	low16 *tensor.Tensor // the same in BF16
	out   *tensor.Tensor // F32 (h3LoRARows, the widest layer)
	idx   *tensor.Tensor // I64 zeros: every row's gate is row 0
	gates map[h3GateKey]*tensor.Tensor
}

type h3GateKey struct {
	scale float64
	cols  int
}

func (m *MiniMaxH3Transformer) newLoRAScratch(x *tensor.Tensor) (*h3LoRAScratch, error) {
	rank := 0
	for _, u := range m.loras {
		for _, mod := range u.ad.Modules {
			rank = max(rank, mod.A.Dim(0))
		}
	}
	if rank == 0 {
		return nil, nil
	}
	c, dev := m.Cfg, x.Device()
	rows := min(h3LoRARows, x.Dim(0))
	wide := max(c.FFNDim, c.NumHeads*c.HeadDim, c.Hidden)
	s := &h3LoRAScratch{gates: map[h3GateKey]*tensor.Tensor{}}
	var err error
	if s.low, err = tensor.Empty(dtype.F32, []int{rows * rank}, dev); err != nil {
		return nil, err
	}
	if s.low16, err = tensor.Empty(dtype.BF16, []int{rows * rank}, dev); err != nil {
		return nil, err
	}
	if s.out, err = tensor.Empty(dtype.F32, []int{rows * wide}, dev); err != nil {
		return nil, err
	}
	s.idx, err = tensor.Zeros(dtype.I64, []int{rows * max(h3Split(c.FFNDim), h3Split(c.NumHeads*c.HeadDim), h3Split(c.Hidden))}, dev)
	return s, err
}

// h3Split is how many pieces a row of n values is cut into for H3ResRMS,
// which takes at most H3FusedMaxDim.
func h3Split(n int) int {
	k := 1
	for n/k > ops.H3FusedMaxDim || n%k != 0 {
		k++
	}
	return k
}

// gate is a (1, cols) F32 table of scale.
func (s *h3LoRAScratch) gate(scale float64, cols int) (*tensor.Tensor, error) {
	k := h3GateKey{scale, cols}
	if t := s.gates[k]; t != nil {
		return t, nil
	}
	v := make([]float32, cols)
	for i := range v {
		v[i] = float32(scale)
	}
	t, err := tensor.New(v, []int{1, cols}, s.idx.Device())
	if err == nil {
		s.gates[k] = t
	}
	return t, err
}

// h3In is a GEMM input and which roundings of it s.acts hold, so that the
// layers that share it round it once.
type h3In struct {
	x       *tensor.Tensor
	rounded [2]bool
}

// native is l on in's rounded values on the FP8 / NVFP4 tensor cores, into
// out; false when l does not run there.
func (s *h3Scratch) native(l *nn.Linear, in *h3In, out *tensor.Tensor) (bool, error) {
	nvfp4, ok := l.NativeFormat(in.x.Dim(0))
	if !ok {
		return false, nil
	}
	i := 0
	if nvfp4 {
		i = 1
	}
	if s.acts[i] == nil {
		var err error
		if s.acts[i], err = ops.NewQuantAct(nvfp4, max(s.X, in.x.NumElements()), in.x.Device()); err != nil {
			return false, err
		}
	}
	if !in.rounded[i] {
		if err := s.acts[i].Set(in.x); err != nil {
			return false, err
		}
		in.rounded[i] = true
	}
	return true, l.NativeInto(out, s.acts[i])
}

// gemm is in (R, in features) times l with its adapters, F32 in a after its
// first skip rows of that width.
func (s *h3Scratch) gemm(l *nn.Linear, in *h3In, skip int) (*tensor.Tensor, error) {
	x := in.x
	y, err := h3View(s.a, skip+x.Dim(0), l.OutFeatures())
	if err == nil && skip > 0 {
		y, err = y.Narrow(0, skip, x.Dim(0))
	}
	if err != nil {
		return nil, err
	}
	ok, err := s.native(l, in, y)
	if err == nil && !ok {
		err = h3Gemm(l, x, y)
	}
	if err != nil {
		return nil, err
	}
	for a := l.LoRA; a != nil; a = a.Next {
		if err := s.addLoRA(a, x, skip); err != nil {
			return nil, err
		}
	}
	return y, nil
}

// addLoRA adds scale · (x Aᵀ) Bᵀ to the product in a after its first skip
// rows: BF16 GEMMs with F32 outputs, and H3ResRMS's gated residual for the
// sum, over the rows cut into pieces it takes (every gate the scale).
func (s *h3Scratch) addLoRA(a *nn.LoRA, x *tensor.Tensor, skip int) error {
	ls := s.lora
	if ls == nil {
		return fmt.Errorf("minimax-h3: an adapter without its buffers")
	}
	at, err := a.A16.Transpose(0, 1)
	if err != nil {
		return err
	}
	bt, err := a.B16.Transpose(0, 1)
	if err != nil {
		return err
	}
	r, out := a.A16.Dim(0), a.B16.Dim(0)
	k := h3Split(out)
	cols := out / k
	g, err := ls.gate(a.Scale, cols)
	if err != nil {
		return err
	}
	for i := 0; i < x.Dim(0); i += h3LoRARows {
		n := min(h3LoRARows, x.Dim(0)-i)
		in, err := x.Narrow(0, i, n)
		if err != nil {
			return err
		}
		low, err := h3View(ls.low, n, r)
		if err != nil {
			return err
		}
		if err := ops.MatMulMixedF32OutInto(low, in, at); err != nil {
			return err
		}
		low16, err := h3View(ls.low16, n, r)
		if err != nil {
			return err
		}
		if err := ops.CastInto(low16, low); err != nil {
			return err
		}
		d, err := h3View(ls.out, n, out)
		if err != nil {
			return err
		}
		if err := ops.MatMulMixedF32OutInto(d, low16, bt); err != nil {
			return err
		}
		if d, err = d.Reshape(n*k, cols); err != nil {
			return err
		}
		y, err := h3View(s.a, (skip+i+n)*k, cols)
		if err != nil {
			return err
		}
		if y, err = y.Narrow(0, (skip+i)*k, n*k); err != nil {
			return err
		}
		idx, err := ls.idx.Narrow(0, 0, n*k)
		if err != nil {
			return err
		}
		if err := ops.H3ResRMS(y, d, ops.H3Mod{Table: g, Idx: idx}, 0, nil, nil, ops.H3Mod{}, 0, 0, 0); err != nil {
			return err
		}
	}
	return nil
}

// h3FusedLinear reports whether l runs on the fused path.
func h3FusedLinear(l *nn.Linear) bool {
	if l == nil || (l.W == nil && l.WFP4 == nil) || l.W4 != nil || l.B != nil || l.WBlockScale != nil || !l.Mixed16 {
		return false
	}
	for a := l.LoRA; a != nil; a = a.Next { // h3Scratch.addLoRA runs 16-bit factors only
		if a.A16 == nil {
			return false
		}
	}
	return l.WFP4 != nil || l.W.DType() == dtype.BF16 || (l.W.DType() == dtype.F8E4M3 && l.F8WeightOnly)
}

func h3FusedBlock(b *h3Block) bool {
	for _, l := range []*nn.Linear{b.Attn.Q, b.Attn.K, b.Attn.V, b.Attn.Out, b.FF.Up, b.FF.Gate, b.FF.Down} {
		if !h3FusedLinear(l) {
			return false
		}
	}
	return b.Attn.NormQ != nil && b.Attn.NormK != nil
}

// fusedOK reports whether the blocks run on the fused kernels for x (S, D).
func (m *MiniMaxH3Transformer) fusedOK(x *tensor.Tensor) bool {
	c := m.Cfg
	if os.Getenv("LIGHT_H3_UNFUSED") == "1" || !m.mixed || !ops.H3FusedOK(x) || x.DType() != dtype.F32 || c.HeadDim != 128 ||
		c.Hidden%4 != 0 || c.Hidden > ops.H3FusedMaxDim || 6*c.RopeFreqDim%8 != 0 {
		return false
	}
	for _, b := range m.Blocks {
		if !h3FusedBlock(b) {
			return false
		}
	}
	if s := m.stream; s != nil { // streamed blocks are built alike
		b, err := s.cache.Get(s.first)
		return err == nil && h3FusedBlock(b)
	}
	return true
}

func (m *MiniMaxH3Transformer) newScratch(x *tensor.Tensor) (*h3Scratch, error) {
	S, total := x.Dim(0), uint64(0)
	if device.IsCUDA(x.Device()) {
		_, total, _ = device.CUDAMemInfo(x.Device().Ordinal())
	}
	plan := newH3ScratchPlan(m.Cfg, S, m.ffRowsFused(S, int64(total)))
	if s := m.scratch; s != nil && s.h3ScratchPlan == plan && s.a.Device() == x.Device() {
		return s, nil // a second set beside a dead one until the next collection otherwise
	}
	m.scratch = nil
	s := &h3Scratch{h3ScratchPlan: plan}
	qkv := []int{1, S, s.H, s.Dh}
	var err error
	for _, t := range []struct {
		dst   **tensor.Tensor
		dt    dtype.DType
		shape []int
	}{
		{&s.a, dtype.F32, []int{s.A}}, {&s.n, dtype.BF16, []int{S, s.D}},
		{&s.q, dtype.BF16, qkv}, {&s.k, dtype.BF16, qkv}, {&s.v, dtype.BF16, qkv},
	} {
		if err == nil {
			*t.dst, err = tensor.Empty(t.dt, t.shape, x.Device())
		}
	}
	if err != nil {
		return nil, err
	}
	if s.lora, err = m.newLoRAScratch(x); err != nil {
		return nil, err
	}
	if s.M > 0 {
		s.m, err = tensor.Empty(dtype.BF16, []int{s.M}, x.Device())
	} else {
		s.m, err = s.q.Reshape(s.q.NumElements())
	}
	if err != nil {
		return nil, err
	}
	m.scratch = s
	return s, nil
}

// h3View is the first elements of the 1-D buf as shape.
func h3View(buf *tensor.Tensor, shape ...int) (*tensor.Tensor, error) {
	n := 1
	for _, d := range shape {
		n *= d
	}
	v, err := buf.Narrow(0, 0, n)
	if err != nil {
		return nil, err
	}
	return v.Reshape(shape...)
}

// h3Gemm is x (R, in) BF16 times l's weight into out (R, features) F32, the
// weight widened to BF16 when it is FP8 or NVFP4.
func h3Gemm(l *nn.Linear, x, out *tensor.Tensor) error {
	if l.WFP4 != nil {
		return ops.MatMulNVFP4WInto(out, x, l.WFP4)
	}
	if l.F8WeightOnly {
		return ops.MatMulF8PerTensorMixedF32OutInto(out, x, l.W, l.WScale)
	}
	wT, err := l.W.Transpose(0, 1)
	if err != nil {
		return err
	}
	return ops.MatMulMixedF32OutInto(out, x, wT)
}

// fusedBlock runs one block on x in place; mod holds its six modulation
// chunks (shift, scale, gate of the attention, then of the MLP).
func (m *MiniMaxH3Transformer) fusedBlock(b *h3Block, x *tensor.Tensor, mod ops.H3Mod, cos, sin *tensor.Tensor, s *h3Scratch) error {
	if err := ops.H3ResRMS(x, nil, ops.H3Mod{}, 0, s.n, b.Norm1.Weight, mod, 1, 0, m.Cfg.NormEps); err != nil {
		return err
	}
	n := &h3In{x: s.n}
	for _, p := range []struct {
		l   *nn.Linear
		n   *nn.RMSNorm
		out *tensor.Tensor
	}{{b.Attn.Q, b.Attn.NormQ, s.q}, {b.Attn.K, b.Attn.NormK, s.k}, {b.Attn.V, nil, s.v}} {
		y, err := s.gemm(p.l, n, 0)
		if err != nil {
			return err
		}
		if p.n == nil {
			err = ops.CastInto(p.out, y)
		} else {
			err = ops.H3QKInto(p.out, y, p.n.Weight, cos, sin, m.Cfg.QKNormEps)
		}
		if err != nil {
			return err
		}
	}
	o, err := h3View(s.a, 1, s.S, s.H, s.Dh)
	if err != nil {
		return err
	}
	if m.attend8(x) {
		if s.w8 == nil {
			if s.w8, err = ops.NewAttn8Scratch(s.q); err != nil {
				return err
			}
		}
		// q, k and v are rewritten in place: all three are dead after this.
		if err := ops.FlashAttention8SeqMajorInPlace(o, s.q, s.k, s.v, s.w8, m.attn8PV); err != nil {
			return err
		}
	} else if err := ops.FlashAttentionBF16SeqMajorInto(o, s.q, s.k, s.v); err != nil {
		return err
	}
	if err := ops.CastInto(s.q, o); err != nil { // q is free: the output GEMM's input, which leaves a free
		return err
	}
	in, err := s.q.Reshape(s.S, s.H*s.Dh)
	if err != nil {
		return err
	}
	y, err := s.gemm(b.Attn.Out, &h3In{x: in}, 0)
	if err != nil {
		return err
	}
	if err := ops.H3ResRMS(x, y, mod, 2, s.n, b.Norm2.Weight, mod, 4, 3, m.Cfg.NormEps); err != nil {
		return err
	}
	for r := 0; r < s.S; r += s.FFRows {
		if err := fusedFF(b, x, mod, s, r, min(s.FFRows, s.S-r)); err != nil {
			return err
		}
	}
	return nil
}

// fusedFF adds the gated SwiGLU MLP of rows r..r+n of the norm (s.n) to
// those rows of x.
func fusedFF(b *h3Block, x *tensor.Tensor, mod ops.H3Mod, s *h3Scratch, r, n int) error {
	nr, err := s.n.Narrow(0, r, n)
	if err != nil {
		return err
	}
	in := &h3In{x: nr}
	u, err := s.gemm(b.FF.Up, in, 0)
	if err != nil {
		return err
	}
	g, err := s.gemm(b.FF.Gate, in, n)
	if err != nil {
		return err
	}
	p, err := h3View(s.m, n, s.F)
	if err != nil {
		return err
	}
	if err := ops.SiLUMulBF16Into(p, g, u); err != nil {
		return err
	}
	y, err := s.gemm(b.FF.Down, &h3In{x: p}, 0) // over u, which is used up
	if err != nil {
		return err
	}
	xr, err := x.Narrow(0, r, n)
	if err != nil {
		return err
	}
	idx, err := mod.Idx.Narrow(0, r, n)
	if err != nil {
		return err
	}
	return ops.H3ResRMS(xr, y, ops.H3Mod{Table: mod.Table, Idx: idx}, 5, nil, nil, ops.H3Mod{}, 0, 0, 0)
}

// forwardFused runs the blocks on x (S, D) F32, which it overwrites.
func (m *MiniMaxH3Transformer) forwardFused(x, stemb, cos, sin *tensor.Tensor, l *MiniMaxH3Layout) error {
	S := x.Dim(0)
	rows := make([]int, S)
	for i := range rows {
		rows[i] = l.TimestepIdx[i]*minimaxH3Mods + l.Tags[i]
	}
	idx, err := h3Index(rows, x.Device())
	if err != nil {
		return err
	}
	s, err := m.newScratch(x)
	if err != nil {
		return err
	}
	return m.eachBlock(func(i int, b *h3Block) error {
		p, err := m.adaProj(i, b, stemb, l) // (T, 18·D)
		if err != nil {
			return err
		}
		if p, err = ops.Cast(p, dtype.F32); err != nil {
			return err
		}
		if p, err = p.Contiguous(); err != nil {
			return err
		}
		if p, err = p.Reshape(p.NumElements()/(6*s.D), 6*s.D); err != nil {
			return err
		}
		if err := m.fusedBlock(b, x, ops.H3Mod{Table: p, Idx: idx}, cos, sin, s); err != nil {
			return fmt.Errorf("minimax-h3 block %d: %w", i, err)
		}
		return nil
	})
}

// MiniMaxH3ScratchBytes is the size of the fused path's buffers for S rows
// on a device of total bytes.
func MiniMaxH3ScratchBytes(c MiniMaxH3Config, S int, total int64) int64 {
	m := &MiniMaxH3Transformer{Cfg: c}
	return newH3ScratchPlan(c, S, m.ffRowsFused(S, total)).Bytes()
}

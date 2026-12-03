package models

import (
	"fmt"
	"os"

	"light/device"
	"light/dtype"
	"light/nn"
	"light/ops"
	"light/tensor"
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
}

func newH3ScratchPlan(c MiniMaxH3Config, S, ffRows int) h3ScratchPlan {
	p := h3ScratchPlan{S: S, D: c.Hidden, H: c.NumHeads, Dh: c.HeadDim, F: c.FFNDim}
	p.FFRows = min(max(ffRows, 1), S)
	inner := p.H * p.Dh
	p.A = max(S*max(inner, p.D), 2*p.FFRows*p.F)
	if p.FFRows*p.F > S*inner {
		p.M = p.FFRows * p.F
	}
	return p
}

// Bytes is the buffers' total.
func (p h3ScratchPlan) Bytes() int64 {
	return 4*int64(p.A) + 2*int64(p.M) + 2*int64(p.S)*int64(p.D+3*p.H*p.Dh)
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
	a       *tensor.Tensor // F32 (A)
	n       *tensor.Tensor // BF16 (S, D)
	q, k, v *tensor.Tensor // BF16 (1, S, H, Dh)
	m       *tensor.Tensor // BF16 (M), or q's elements
}

// h3FusedLinear reports whether l runs on the fused path.
func h3FusedLinear(l *nn.Linear) bool {
	if l == nil || l.W == nil || l.W4 != nil || l.LoRA != nil || l.B != nil || l.WBlockScale != nil || !l.Mixed16 {
		return false
	}
	return l.W.DType() == dtype.BF16 || (l.W.DType() == dtype.F8E4M3 && l.F8WeightOnly)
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
	s := &h3Scratch{h3ScratchPlan: newH3ScratchPlan(m.Cfg, S, m.ffRowsFused(S, int64(total)))}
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
	if s.M > 0 {
		s.m, err = tensor.Empty(dtype.BF16, []int{s.M}, x.Device())
	} else {
		s.m, err = s.q.Reshape(s.q.NumElements())
	}
	return s, err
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

// h3Gemm is x (R, in) BF16 times l's weight, F32 (R, out), in buf after its
// first skip rows of that width.
func h3Gemm(l *nn.Linear, x, buf *tensor.Tensor, skip int) (*tensor.Tensor, error) {
	out, err := h3View(buf, skip+x.Dim(0), l.W.Dim(0))
	if err == nil && skip > 0 {
		out, err = out.Narrow(0, skip, x.Dim(0))
	}
	if err != nil {
		return nil, err
	}
	if l.F8WeightOnly {
		return out, ops.MatMulF8PerTensorMixedF32OutInto(out, x, l.W, l.WScale)
	}
	wT, err := l.W.Transpose(0, 1)
	if err != nil {
		return nil, err
	}
	return out, ops.MatMulMixedF32OutInto(out, x, wT)
}

// fusedBlock runs one block on x in place; mod holds its six modulation
// chunks (shift, scale, gate of the attention, then of the MLP).
func (m *MiniMaxH3Transformer) fusedBlock(b *h3Block, x *tensor.Tensor, mod ops.H3Mod, cos, sin *tensor.Tensor, s *h3Scratch) error {
	if err := ops.H3ResRMS(x, nil, ops.H3Mod{}, 0, s.n, b.Norm1.Weight, mod, 1, 0, m.Cfg.NormEps); err != nil {
		return err
	}
	for _, p := range []struct {
		l   *nn.Linear
		n   *nn.RMSNorm
		out *tensor.Tensor
	}{{b.Attn.Q, b.Attn.NormQ, s.q}, {b.Attn.K, b.Attn.NormK, s.k}, {b.Attn.V, nil, s.v}} {
		y, err := h3Gemm(p.l, s.n, s.a, 0)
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
	if err := ops.FlashAttentionBF16SeqMajorInto(o, s.q, s.k, s.v); err != nil {
		return err
	}
	if err := ops.CastInto(s.q, o); err != nil { // q is free: the output GEMM's input, which leaves a free
		return err
	}
	in, err := s.q.Reshape(s.S, s.H*s.Dh)
	if err != nil {
		return err
	}
	y, err := h3Gemm(b.Attn.Out, in, s.a, 0)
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
	in, err := s.n.Narrow(0, r, n)
	if err != nil {
		return err
	}
	u, err := h3Gemm(b.FF.Up, in, s.a, 0)
	if err != nil {
		return err
	}
	g, err := h3Gemm(b.FF.Gate, in, s.a, n)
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
	y, err := h3Gemm(b.FF.Down, p, s.a, 0) // over u, which is used up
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

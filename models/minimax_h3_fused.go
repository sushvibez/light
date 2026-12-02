package models

import (
	"os"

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

// h3Scratch holds a forward's buffers: two F32 of (S, ffn), which the
// projections and the attention output also use, and BF16 GEMM inputs.
type h3Scratch struct {
	a, b       *tensor.Tensor // F32, S · max(ffn, inner) each
	n          *tensor.Tensor // BF16 (S, D)
	q, k, v    *tensor.Tensor // BF16 (1, S, H, Dh)
	m          *tensor.Tensor // BF16 (S, ffn)
	S, D, H, F int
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
	c := m.Cfg
	s := &h3Scratch{S: x.Dim(0), D: c.Hidden, H: c.NumHeads, F: c.FFNDim}
	inner := c.NumHeads * c.HeadDim
	var err error
	for _, t := range []struct {
		dst   **tensor.Tensor
		dt    dtype.DType
		shape []int
	}{
		{&s.a, dtype.F32, []int{s.S * max(s.F, inner)}}, {&s.b, dtype.F32, []int{s.S * max(s.F, s.D)}},
		{&s.n, dtype.BF16, []int{s.S, s.D}}, {&s.m, dtype.BF16, []int{s.S, s.F}},
		{&s.q, dtype.BF16, []int{1, s.S, c.NumHeads, c.HeadDim}}, {&s.k, dtype.BF16, []int{1, s.S, c.NumHeads, c.HeadDim}},
		{&s.v, dtype.BF16, []int{1, s.S, c.NumHeads, c.HeadDim}},
	} {
		if err == nil {
			*t.dst, err = tensor.Empty(t.dt, t.shape, x.Device())
		}
	}
	return s, err
}

// h3View is the first elements of buf as shape.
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

// h3Gemm is x (S, in) BF16 times l's weight, F32 (S, out): in buf, or for
// FP8 weights (widened per GEMM) in a tensor of its own.
func h3Gemm(l *nn.Linear, x, buf *tensor.Tensor) (*tensor.Tensor, error) {
	if l.F8WeightOnly {
		return ops.MatMulF8PerTensorMixedF32Out(x, l.W, l.WScale)
	}
	out, err := h3View(buf, x.Dim(0), l.W.Dim(0))
	if err != nil {
		return nil, err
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
		y, err := h3Gemm(p.l, s.n, s.a)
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
	o, err := h3View(s.a, 1, s.S, s.H, m.Cfg.HeadDim)
	if err != nil {
		return err
	}
	if err := ops.FlashAttentionBF16SeqMajorInto(o, s.q, s.k, s.v); err != nil {
		return err
	}
	if err := ops.CastInto(s.q, o); err != nil { // q is free: the output GEMM's input
		return err
	}
	in, err := s.q.Reshape(s.S, s.H*m.Cfg.HeadDim)
	if err != nil {
		return err
	}
	y, err := h3Gemm(b.Attn.Out, in, s.b)
	if err != nil {
		return err
	}
	if err := ops.H3ResRMS(x, y, mod, 2, s.n, b.Norm2.Weight, mod, 4, 3, m.Cfg.NormEps); err != nil {
		return err
	}
	u, err := h3Gemm(b.FF.Up, s.n, s.a)
	if err != nil {
		return err
	}
	g, err := h3Gemm(b.FF.Gate, s.n, s.b)
	if err != nil {
		return err
	}
	if err := ops.SiLUMulBF16Into(s.m, g, u); err != nil {
		return err
	}
	if y, err = h3Gemm(b.FF.Down, s.m, s.b); err != nil {
		return err
	}
	return ops.H3ResRMS(x, y, mod, 5, nil, nil, ops.H3Mod{}, 0, 0, 0)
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
		return m.fusedBlock(b, x, ops.H3Mod{Table: p, Idx: idx}, cos, sin, s)
	})
}

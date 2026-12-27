package models

import (
	"os"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The fused LTX-2 block on CUDA with 16-bit linears (the default arithmetic):
// the same computation as block, with the F32 passes between the BF16
// GEMMs merged into a few kernels that write the next GEMM's BF16 input
// (ops.H3ResRMS: the gated residual, RMSNorm and modulation; ops.LTXQK:
// q / k norm and RoPE; ops.LTXGate; ops.GeluToBF16) and every attention,
// the cross-attentions too, in the BF16 flash kernel. The hidden states are
// updated in place. LIGHT_LTX2_UNFUSED=1 turns it off.

// ltx2Fused is one Forward's state for the fused blocks: per token its
// modulation row (video: batch element · G + latent frame group; audio: the
// batch element) and its batch element, and the unit tables.
type ltx2Fused struct {
	vIdx, aIdx   *tensor.Tensor // (B·S), (B·A) I64
	vbIdx, abIdx *tensor.Tensor // (B·S), (B·A) I64: the batch element
	unitV, unitA *tensor.Tensor // (1, 3·D), (1, 3·Da): zeros, zeros, ones (no modulation; gate 1)
	zV, zA       *tensor.Tensor // (B·S), (B·A) I64 zeros
}

// ltx2Lin16 reports whether l takes a BF16 input through ForwardMixed16.
func ltx2Lin16(l *nn.Linear) bool {
	return l != nil && l.Mixed16 && l.W != nil && l.W.DType() == dtype.BF16 && l.LoRA == nil && !l.F8WeightOnly &&
		l.WBlockScale == nil && l.W4 == nil && l.WFP4 == nil
}

func ltx2NormF32(n *nn.RMSNorm, d int) bool {
	return n != nil && n.Groups <= 1 && n.Weight != nil && n.Weight.DType() == dtype.F32 && n.Weight.IsContiguous() &&
		n.Weight.NumElements() == d
}

// fusedAttnOK reports whether a runs fused with the rope tables r (q's,
// then k's; nil when none).
func ltx2FusedAttnOK(a *ltx2Attn, q, k [2]*tensor.Tensor) bool {
	if a.f32 || !ltx2Lin16(a.Q) || !ltx2Lin16(a.K) || !ltx2Lin16(a.V) || !ltx2Lin16(a.Out) || (a.Gate != nil && !ltx2Lin16(a.Gate)) {
		return false
	}
	inner := a.Q.OutFeatures()
	if a.heads <= 0 || inner%a.heads != 0 || a.K.OutFeatures() != inner || a.V.OutFeatures() != inner {
		return false
	}
	dh := inner / a.heads
	if dh != 64 && dh != 128 && dh != 256 {
		return false
	}
	if !ltx2NormF32(a.NormQ, inner) || !ltx2NormF32(a.NormK, inner) {
		return false
	}
	for _, r := range [][2]*tensor.Tensor{q, k} {
		if r[0] == nil {
			continue
		}
		if r[0].Rank() != 4 || r[0].Dim(2) != a.heads || r[0].Dim(3) != dh/2 || !r[0].IsContiguous() || !r[1].IsContiguous() ||
			r[0].DType() != dtype.F32 || r[1].DType() != dtype.F32 {
			return false
		}
	}
	return true
}

// fusedOK reports whether block idx runs fused this step.
func (m *LTX2Transformer) fusedOK(idx int, b *ltx2Block, x, ax *tensor.Tensor, st *ltx2StepState) bool {
	if os.Getenv("LIGHT_LTX2_UNFUSED") == "1" || !device.IsCUDA(x.Device()) || !ops.LTXFusedOn(x.Device()) ||
		(st.stg[idx] && m.Cfg.PerturbedAttn) || x.DType() != dtype.F32 || ax.DType() != dtype.F32 {
		return false
	}
	D, Da := x.Dim(2), ax.Dim(2)
	if D%4 != 0 || Da%4 != 0 || D > ops.H3FusedMaxDim || Da > ops.H3FusedMaxDim || (st.runs == nil && x.Dim(1)%st.G != 0) {
		return false
	}
	if !ltx2Lin16(b.FF1) || !ltx2Lin16(b.FF2) || !ltx2Lin16(b.AudioFF1) || !ltx2Lin16(b.AudioFF2) {
		return false
	}
	var none [2]*tensor.Tensor
	return ltx2FusedAttnOK(&b.Attn1, st.vr, st.vr) && ltx2FusedAttnOK(&b.AudioAttn1, st.ar, st.ar) &&
		ltx2FusedAttnOK(&b.Attn2, none, none) && ltx2FusedAttnOK(&b.AudioAttn2, none, none) &&
		(st.isolate || (ltx2FusedAttnOK(&b.A2V, st.vcr, st.acr) && ltx2FusedAttnOK(&b.V2A, st.acr, st.vcr)))
}

// newLTX2Fused builds the per-token tables for B·S video tokens in G
// groups and B·A audio tokens.
func newLTX2Fused(B, S, G, A, D, Da int, runs []int, dev device.Device) (*ltx2Fused, error) {
	f := &ltx2Fused{}
	idx := func(n int, row func(i int) int64) (*tensor.Tensor, error) {
		v := make([]int64, n)
		for i := range v {
			v[i] = row(i)
		}
		b := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(v))), 8*n)
		return tensor.FromBytes(b, dtype.I64, []int{n}, dev)
	}
	per := S / G
	var err error
	set := func(dst **tensor.Tensor, n int, row func(i int) int64) {
		if err == nil {
			*dst, err = idx(n, row)
		}
	}
	rowOf := func(i int) int64 { return int64(i/S*G + i%S/per) }
	if runs != nil { // B = 1: each token its run's row
		rows := make([]int64, 0, S)
		for j, n := range runs {
			for range n {
				rows = append(rows, int64(j))
			}
		}
		rowOf = func(i int) int64 { return rows[i] }
	}
	set(&f.vIdx, B*S, rowOf)
	set(&f.aIdx, B*A, func(i int) int64 { return int64(i / A) })
	set(&f.vbIdx, B*S, func(i int) int64 { return int64(i / S) })
	f.abIdx = f.aIdx
	set(&f.zV, B*S, func(int) int64 { return 0 })
	set(&f.zA, B*A, func(int) int64 { return 0 })
	unit := func(d int) (*tensor.Tensor, error) {
		v := make([]float32, 3*d)
		for i := 2 * d; i < 3*d; i++ {
			v[i] = 1
		}
		return tensor.New(v, []int{1, 3 * d}, dev)
	}
	if err == nil {
		f.unitV, err = unit(D)
	}
	if err == nil {
		f.unitA, err = unit(Da)
	}
	return f, err
}

// ltx2ModTable is table (n, D) + mod (R, n·D) as (R, n·D), contiguous.
func ltx2ModTable(table, mod *tensor.Tensor) (*tensor.Tensor, error) {
	n, D := table.Dim(0), table.Dim(1)
	R := mod.Dim(0)
	m3, err := mod.Reshape(R, n, D)
	if err != nil {
		return nil, err
	}
	t3, err := table.Reshape(1, n, D)
	if err != nil {
		return nil, err
	}
	s, err := ops.Add(m3, t3)
	if err != nil {
		return nil, err
	}
	if s, err = s.Contiguous(); err != nil {
		return nil, err
	}
	return s.Reshape(R, n*D)
}

// attnFused is a.forward on BF16 queries qIn (B·Sq, Dq): the keys and
// values from ctxB (B·Sk, Dk) BF16, else ctx (B, Sk, C) F32, else qIn
// (self-attention); qRope / kRope the split tables (kRope defaults to
// qRope). Returns the output projection (B·Sq, Dq) F32.
func (m *LTX2Transformer) attnFused(a *ltx2Attn, qIn, ctx, ctxB *tensor.Tensor, qRope, kRope [2]*tensor.Tensor, B, Sq int) (*tensor.Tensor, error) {
	q, err := a.Q.ForwardMixed16(qIn)
	if err != nil {
		return nil, err
	}
	kvIn := ctxB
	if kvIn == nil && ctx != nil {
		if kvIn, err = ops.Cast(ctx, dtype.BF16); err != nil {
			return nil, err
		}
		if kvIn, err = kvIn.Reshape(ctx.Dim(0)*ctx.Dim(1), ctx.Dim(2)); err != nil {
			return nil, err
		}
	}
	if kvIn == nil {
		kvIn = qIn
	}
	Sk := kvIn.Dim(0) / B
	k, err := a.K.ForwardMixed16(kvIn)
	if err != nil {
		return nil, err
	}
	v, err := a.V.ForwardMixed16(kvIn)
	if err != nil {
		return nil, err
	}
	H := a.heads
	inner := q.Dim(1)
	Dh := inner / H
	if qRope[0] != nil && kRope[0] == nil {
		kRope = qRope
	}
	qb, err := ops.LTXQK(q, a.NormQ.Weight, qRope[0], qRope[1], H, a.NormQ.Eps)
	if err != nil {
		return nil, err
	}
	kb, err := ops.LTXQK(k, a.NormK.Weight, kRope[0], kRope[1], H, a.NormK.Eps)
	if err != nil {
		return nil, err
	}
	vb, err := ops.Cast(v, dtype.BF16)
	if err != nil {
		return nil, err
	}
	if qb, err = qb.Reshape(B, Sq, H, Dh); err != nil {
		return nil, err
	}
	if kb, err = kb.Reshape(B, Sk, H, Dh); err != nil {
		return nil, err
	}
	if vb, err = vb.Reshape(B, Sk, H, Dh); err != nil {
		return nil, err
	}
	o, err := ops.FlashAttentionBF16SeqMajor(qb, kb, vb, false)
	if err != nil {
		return nil, err
	}
	var ob *tensor.Tensor
	if a.Gate != nil {
		gl, err := a.Gate.ForwardMixed16(qIn)
		if err != nil {
			return nil, err
		}
		if ob, err = ops.LTXGate(o, gl); err != nil {
			return nil, err
		}
	} else if ob, err = ops.Cast(o, dtype.BF16); err != nil {
		return nil, err
	}
	if ob, err = ob.Reshape(B*Sq, inner); err != nil {
		return nil, err
	}
	return a.Out.ForwardMixed16(ob)
}

// ltx2FusedCount counts the fused blocks run (tests).
var ltx2FusedCount int

// blockFused is block (see fusedOK) on f's tables.
func (m *LTX2Transformer) blockFused(b *ltx2Block, x, ax *tensor.Tensor, st *ltx2StepState, f *ltx2Fused) (*tensor.Tensor, *tensor.Tensor, error) {
	ltx2FusedCount++
	B, S, D := x.Dim(0), x.Dim(1), x.Dim(2)
	A, Da := ax.Dim(1), ax.Dim(2)
	eps := m.Cfg.NormEps
	xv, err := x.Contiguous()
	if err != nil {
		return nil, nil, err
	}
	if xv, err = xv.Reshape(B*S, D); err != nil {
		return nil, nil, err
	}
	axv, err := ax.Contiguous()
	if err != nil {
		return nil, nil, err
	}
	if axv, err = axv.Reshape(B*A, Da); err != nil {
		return nil, nil, err
	}
	vt, err := ltx2ModTable(b.Table, st.vmodRaw)
	if err != nil {
		return nil, nil, err
	}
	at, err := ltx2ModTable(b.AudioTable, st.amodRaw)
	if err != nil {
		return nil, nil, err
	}
	VM, AM := ops.H3Mod{Table: vt, Idx: f.vIdx}, ops.H3Mod{Table: at, Idx: f.aIdx}
	UV, UA := ops.H3Mod{Table: f.unitV, Idx: f.zV}, ops.H3Mod{Table: f.unitA, Idx: f.zA}
	vq, aq := b.Table.Dim(0) == 9, b.AudioTable.Dim(0) == 9
	newBuf := func(n, d int) (*tensor.Tensor, error) { return tensor.Empty(dtype.BF16, []int{n, d}, x.Device()) }
	nb, err := newBuf(B*S, D)
	if err != nil {
		return nil, nil, err
	}
	anb, err := newBuf(B*A, Da)
	if err != nil {
		return nil, nil, err
	}
	var none [2]*tensor.Tensor
	var none3 ops.H3Mod

	// 1. self-attention
	if err := ops.H3ResRMS(xv, nil, none3, 0, nb, m.ones, VM, 1, 0, eps); err != nil {
		return nil, nil, err
	}
	a, err := m.attnFused(&b.Attn1, nb, nil, nil, st.vr, none, B, S)
	if err != nil {
		return nil, nil, err
	}
	if err := ops.H3ResRMS(axv, nil, none3, 0, anb, m.aones, AM, 1, 0, eps); err != nil {
		return nil, nil, err
	}
	aa, err := m.attnFused(&b.AudioAttn1, anb, nil, nil, st.ar, none, B, A)
	if err != nil {
		return nil, nil, err
	}
	// 2. prompt cross-attention: the residual above, then the queries' norm
	// (modulated with cross_attn_mod).
	vn, vs, vsh := UV, 0, 1
	if vq {
		vn, vs, vsh = VM, 7, 6
	}
	if err := ops.H3ResRMS(xv, a, VM, 2, nb, m.ones, vn, vs, vsh, eps); err != nil {
		return nil, nil, err
	}
	an, as, ash := UA, 0, 1
	if aq {
		an, as, ash = AM, 7, 6
	}
	if err := ops.H3ResRMS(axv, aa, AM, 2, anb, m.aones, an, as, ash, eps); err != nil {
		return nil, nil, err
	}
	text, atext := st.text, st.atext
	if b.PromptTable != nil {
		if text, err = ltx2PromptKV(text, b.PromptTable, st.vprompt, st.ones); err != nil {
			return nil, nil, err
		}
		if atext, err = ltx2PromptKV(atext, b.AudioPromptTable, st.aprompt, st.aones); err != nil {
			return nil, nil, err
		}
	}
	if a, err = m.attnFused(&b.Attn2, nb, text, nil, none, none, B, S); err != nil {
		return nil, nil, err
	}
	if aa, err = m.attnFused(&b.AudioAttn2, anb, atext, nil, none, none, B, A); err != nil {
		return nil, nil, err
	}
	vg, vgi := UV, 2 // the cross-attention's gate (1 without cross_attn_mod)
	if vq {
		vg, vgi = VM, 8
	}
	ag, agi := UA, 2
	if aq {
		ag, agi = AM, 8
	}
	// 3. audio-to-video and video-to-audio cross-attention
	if !st.isolate {
		vss, err := ltx2ModTable(ltx2Rows(b.VideoCATable, 0, 4), st.vca) // a2v scale, shift, v2a scale, shift
		if err != nil {
			return nil, nil, err
		}
		vgt, err := ltx2ModTable(ltx2Rows(b.VideoCATable, 4, 1), st.vgate)
		if err != nil {
			return nil, nil, err
		}
		ass, err := ltx2ModTable(ltx2Rows(b.AudioCATable, 0, 4), st.aca)
		if err != nil {
			return nil, nil, err
		}
		agt, err := ltx2ModTable(ltx2Rows(b.AudioCATable, 4, 1), st.agate)
		if err != nil {
			return nil, nil, err
		}
		VS, AS := ops.H3Mod{Table: vss, Idx: f.vbIdx}, ops.H3Mod{Table: ass, Idx: f.abIdx}
		qv, kvv := nb, (*tensor.Tensor)(nil)
		if kvv, err = newBuf(B*S, D); err != nil {
			return nil, nil, err
		}
		kva, qa := anb, (*tensor.Tensor)(nil)
		if qa, err = newBuf(B*A, Da); err != nil {
			return nil, nil, err
		}
		if err := ops.H3ResRMS(xv, a, vg, vgi, qv, m.ones, VS, 0, 1, eps); err != nil {
			return nil, nil, err
		}
		if err := ops.H3ResRMS(xv, nil, none3, 0, kvv, m.ones, VS, 2, 3, eps); err != nil {
			return nil, nil, err
		}
		if err := ops.H3ResRMS(axv, aa, ag, agi, kva, m.aones, AS, 0, 1, eps); err != nil {
			return nil, nil, err
		}
		if err := ops.H3ResRMS(axv, nil, none3, 0, qa, m.aones, AS, 2, 3, eps); err != nil {
			return nil, nil, err
		}
		a2v, err := m.attnFused(&b.A2V, qv, nil, kva, st.vcr, st.acr, B, S)
		if err != nil {
			return nil, nil, err
		}
		v2a, err := m.attnFused(&b.V2A, qa, nil, kvv, st.acr, st.vcr, B, A)
		if err != nil {
			return nil, nil, err
		}
		// 4. the gated residuals, then the feed-forward norms
		if err := ops.H3ResRMS(xv, a2v, ops.H3Mod{Table: vgt, Idx: f.vbIdx}, 0, nb, m.ones, VM, 4, 3, eps); err != nil {
			return nil, nil, err
		}
		if err := ops.H3ResRMS(axv, v2a, ops.H3Mod{Table: agt, Idx: f.abIdx}, 0, anb, m.aones, AM, 4, 3, eps); err != nil {
			return nil, nil, err
		}
	} else {
		if err := ops.H3ResRMS(xv, a, vg, vgi, nb, m.ones, VM, 4, 3, eps); err != nil {
			return nil, nil, err
		}
		if err := ops.H3ResRMS(axv, aa, ag, agi, anb, m.aones, AM, 4, 3, eps); err != nil {
			return nil, nil, err
		}
	}
	// 4. feed-forward
	ff := func(l1, l2 *nn.Linear, in *tensor.Tensor) (*tensor.Tensor, error) {
		h, err := l1.ForwardMixed16(in)
		if err != nil {
			return nil, err
		}
		g, err := ops.GeluToBF16(h)
		if err != nil {
			return nil, err
		}
		return l2.ForwardMixed16(g)
	}
	fo, err := ff(b.FF1, b.FF2, nb)
	if err != nil {
		return nil, nil, err
	}
	if err := ops.H3ResRMS(xv, fo, VM, 5, nil, nil, none3, 0, 0, eps); err != nil {
		return nil, nil, err
	}
	afo, err := ff(b.AudioFF1, b.AudioFF2, anb)
	if err != nil {
		return nil, nil, err
	}
	if err := ops.H3ResRMS(axv, afo, AM, 5, nil, nil, none3, 0, 0, eps); err != nil {
		return nil, nil, err
	}
	xo, err := xv.Reshape(B, S, D)
	if err != nil {
		return nil, nil, err
	}
	axo, err := axv.Reshape(B, A, Da)
	if err != nil {
		return nil, nil, err
	}
	return xo, axo, nil
}

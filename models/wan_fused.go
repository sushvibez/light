package models

import (
	"os"
	"slices"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The Wan DiT's blocks on CUDA with fused kernels (ops.Wan*, kernels/cuda/
// src/wan.cu). The GEMMs run without their bias, which the kernel after
// them adds: a block is LN-modulate → q / k / v GEMMs → RMSNorm + RoPE (q,
// k), bias (v) → attention on the projections' (B, S, H, Dh) layout (no
// permute copies) → out GEMM → gated residual + cross-attention norm →
// cross-attention the same way → residual + LN-modulate → FFN GEMM, bias +
// GELU, GEMM → gated residual + the next block's LN-modulate (or the output
// norm). Two precisions:
//
//   - F32 weights: F32 GEMMs and the exact F32 attention (ops.WanAttention,
//     cuBLAS score / value GEMMs per head), the unfused path's arithmetic
//     up to F32 rounding order;
//   - BF16 weights computing at 16 bits (nn.WithWeightStorage16Mixed, as
//     diffusers runs Wan in BF16): the kernels write the GEMM inputs in
//     BF16, the GEMMs accumulate in F32 with F32 outputs, attention on the
//     BF16 flash kernel; the residual stream and norms stay F32.
//
// LIGHT_WAN_UNFUSED=1 keeps the unfused path (for comparisons).

// wanFused holds one forward's settings.
type wanFused struct {
	m   *WanTransformer
	dt  dtype.DType // the GEMM input dtype: F32 or BF16
	cos *tensor.Tensor
	sin *tensor.Tensor
	o   iop
}

// fusedDType reports whether the fused path runs for x and at which GEMM
// input dtype.
func (m *WanTransformer) fusedDType(x *tensor.Tensor) (dtype.DType, bool) {
	if os.Getenv("LIGHT_WAN_UNFUSED") == "1" || !ops.WanFusedOK(x) || m.Cfg.inner() > ops.WanFusedMaxDim || m.Cfg.inner()%4 != 0 {
		return 0, false
	}
	var dt dtype.DType
	first := true
	blocks := m.Blocks
	if s := m.stream; s != nil {
		// Streamed blocks are built alike: the first one stands for them.
		b, err := s.cache.Get(s.first)
		if err != nil {
			return 0, false
		}
		blocks = append(slices.Clone(blocks), b)
	}
	for _, b := range blocks {
		for _, l := range []*nn.Linear{b.Attn1.Q, b.Attn1.K, b.Attn1.V, b.Attn1.Out, b.Attn2.Q, b.Attn2.K, b.Attn2.V, b.Attn2.Out, b.FF1, b.FF2} {
			if l == nil || (l.W == nil && l.WFP4 == nil) || l.W4 != nil || l.B == nil || l.WBlockScale != nil {
				return 0, false
			}
			var d dtype.DType
			switch {
			case l.WFP4 != nil && l.Mixed16:
				d = dtype.BF16
			case l.WFP4 != nil:
				return 0, false
			case l.W.DType() == dtype.F32:
				d = dtype.F32
			case l.W.DType() == dtype.BF16 && l.Mixed16:
				d = dtype.BF16
			case l.W.DType() == dtype.F8E4M3 && l.F8WeightOnly && l.Mixed16:
				d = dtype.BF16 // widened to BF16 per GEMM
			default:
				return 0, false
			}
			if !first && d != dt {
				return 0, false
			}
			dt, first = d, false
		}
		if b.Attn1.NormQ == nil || b.Attn1.NormK == nil || b.Attn2.NormQ == nil || b.Attn2.NormK == nil {
			return 0, false
		}
	}
	if dt == dtype.BF16 && m.Cfg.HeadDim != 64 && m.Cfg.HeadDim != 128 {
		return 0, false
	}
	return dt, true
}

// f32 returns t at F32, cached per tensor (biases, norm weights).
func (m *WanTransformer) f32(o *iop, t *tensor.Tensor) *tensor.Tensor {
	if t == nil || o.err != nil {
		return t
	}
	if t.DType() == dtype.F32 {
		return t
	}
	if v, ok := m.f32Cache[t]; ok {
		return v
	}
	v := o.do(func() (*tensor.Tensor, error) { return ops.Cast(t, dtype.F32) })
	if v != nil {
		if m.f32Cache == nil {
			m.f32Cache = map[*tensor.Tensor]*tensor.Tensor{}
		}
		m.f32Cache[t] = v
	}
	return v
}

// gemm is x (B, S, in) at f.dt times l's weight: F32 (B, S, out), no bias.
func (f *wanFused) gemm(l *nn.Linear, x *tensor.Tensor) *tensor.Tensor {
	return f.o.do(func() (*tensor.Tensor, error) {
		B, S, in := x.Dim(0), x.Dim(1), x.Dim(2)
		flat, err := x.Contiguous()
		if err != nil {
			return nil, err
		}
		if flat, err = flat.Reshape(B*S, in); err != nil {
			return nil, err
		}
		var y *tensor.Tensor
		nvfp4, native := l.NativeFormat(B * S)
		switch {
		case native:
			if y, err = tensor.Empty(dtype.F32, []int{B * S, l.OutFeatures()}, x.Device()); err == nil {
				err = ops.WithSharedAct(nvfp4, flat, func(a *ops.QuantAct) error { return l.NativeInto(y, a) })
			}
		case l.WFP4 != nil:
			if y, err = tensor.Empty(dtype.F32, []int{B * S, l.OutFeatures()}, x.Device()); err == nil {
				err = ops.MatMulNVFP4WInto(y, flat, l.WFP4)
			}
		case l.F8WeightOnly:
			y, err = ops.MatMulF8PerTensorMixedF32Out(flat, l.W, l.WScale)
		default:
			var wT *tensor.Tensor
			if wT, err = l.W.Transpose(0, 1); err != nil {
				return nil, err
			}
			if x.DType() == dtype.F32 {
				y, err = ops.MatMul(flat, wT)
			} else {
				y, err = ops.MatMulMixedF32Out(flat, wT)
			}
		}
		if err != nil {
			return nil, err
		}
		if y, err = l.AddLoRAOutput(flat, y); err != nil { // a side-path adapter, before the bias as in PEFT
			return nil, err
		}
		return y.Reshape(B, S, l.OutFeatures())
	})
}

// heads views (B, S, D) as (B, S, H, Dh).
func (f *wanFused) heads(t *tensor.Tensor) *tensor.Tensor {
	c := f.m.Cfg
	return f.o.do(func() (*tensor.Tensor, error) { return t.Reshape(t.Dim(0), t.Dim(1), c.NumHeads, c.HeadDim) })
}

// attention runs the attention of a (q from x, k / v from kv) with the
// RoPE tables (self-attention) or none, and its output projection: F32
// (B, S, D) without the out bias.
func (f *wanFused) attention(a *wanAttention, x, kv *tensor.Tensor, rope bool) *tensor.Tensor {
	m, o := f.m, &f.o
	eps, Dh := m.Cfg.Eps, m.Cfg.HeadDim
	var cos, sin *tensor.Tensor
	if rope {
		cos, sin = f.cos, f.sin
	}
	qk := func(l *nn.Linear, n *nn.RMSNorm, in *tensor.Tensor) *tensor.Tensor {
		y := f.gemm(l, in)
		b, g := m.f32(o, l.B), m.f32(o, n.Weight)
		return o.do(func() (*tensor.Tensor, error) { return ops.WanQK(y, b, g, cos, sin, Dh, eps, f.dt) })
	}
	q := qk(a.Q, a.NormQ, x)
	k := qk(a.K, a.NormK, kv)
	vy := f.gemm(a.V, kv)
	vb := m.f32(o, a.V.B)
	v := o.do(func() (*tensor.Tensor, error) { return ops.WanBias(vy, vb, false, f.dt) })
	q, k, v = f.heads(q), f.heads(k), f.heads(v)
	attend := func(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
		if f.dt == dtype.F32 {
			if m.Cfg.HeadDim == 128 && os.Getenv("LIGHT_WAN_F32_ATTN") != "gemm" && ops.WanFlashOK(q.Device()) {
				return ops.WanFlashAttention(q, k, v)
			}
			return ops.WanAttention(q, k, v)
		}
		r, err := ops.WanAttentionBF16(q, k, v)
		if err != nil {
			return nil, err
		}
		return ops.WanBias(r, nil, false, dtype.BF16)
	}
	tok := 0
	if rope { // self-attention
		tok = m.causalTok
	}
	at := o.do(func() (*tensor.Tensor, error) { return blockCausal(q, k, v, tok, attend) })
	at = o.do(func() (*tensor.Tensor, error) { return at.Reshape(x.Dim(0), x.Dim(1), m.Cfg.inner()) })
	return f.gemm(a.Out, at)
}

// block runs one block on the residual stream x given n, its first
// LayerNorm-modulated input at f.dt; next is the LayerNorm the block's
// output feeds (the next block's first, or the output norm). Returns the
// new x and that norm.
func (f *wanFused) block(b *wanDiTBlock, x, n, ctx *tensor.Tensor, mod ops.WanMod, next ops.WanLN) (*tensor.Tensor, *tensor.Tensor) {
	m, o := f.m, &f.o
	res := func(x, y *tensor.Tensor, bias *tensor.Tensor, g int, ln ops.WanLN) (*tensor.Tensor, *tensor.Tensor) {
		if o.err != nil {
			return nil, nil
		}
		xo, nn, err := ops.WanResLN(x, y, m.f32(o, bias), mod, g, ln)
		o.err = err
		return xo, nn
	}
	a := f.attention(&b.Attn1, n, n, true)
	var n2 *tensor.Tensor
	if b.Norm2W != nil {
		x, n2 = res(x, a, b.Attn1.Out.B, 2, ops.WanLN{W: b.Norm2W, B: b.Norm2B, Eps: m.Cfg.Eps, Out: f.dt})
	} else { // cross_attn_norm false: the residual itself
		x, _ = res(x, a, b.Attn1.Out.B, 2, ops.WanLN{Eps: m.Cfg.Eps, Out: f.dt})
		n2 = o.do(func() (*tensor.Tensor, error) { return ops.WanBias(x, nil, false, f.dt) })
	}
	c := f.attention(&b.Attn2, n2, ctx, false)
	x, n3 := res(x, c, b.Attn2.Out.B, -1, ops.WanLN{Mod: mod, Scale: 4, Shift: 3, Eps: m.Cfg.Eps, Out: f.dt})
	h := f.gemm(b.FF1, n3)
	b1 := m.f32(o, b.FF1.B)
	g := o.do(func() (*tensor.Tensor, error) { return ops.WanBias(h, b1, true, f.dt) })
	h = f.gemm(b.FF2, g)
	return res(x, h, b.FF2.B, 5, next)
}

// forwardFused runs the blocks and the output norm on the patch tokens x
// (B, S, D) F32: tproj (B, 6, D) the timestep modulations, temb (B, D),
// ctx (B, L, D) the projected text. Returns the normed tokens for proj_out.
func (m *WanTransformer) forwardFused(dt dtype.DType, x, tproj, temb, ctx, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	f := &wanFused{m: m, dt: dt, cos: cos, sin: sin}
	o := &f.o
	D := m.Cfg.inner()
	eps := m.Cfg.Eps
	if dt != dtype.F32 {
		ctx = o.do(func() (*tensor.Tensor, error) { return ops.Cast(ctx, dt) })
	}
	N := m.Cfg.NumLayers
	mods := make([]ops.WanMod, N)
	for i := range N {
		mods[i] = ops.WanMod{Mod: o.do(func() (*tensor.Tensor, error) { return ops.Add(tproj, m.blockTable(i)) })}
	}
	te := o.do(func() (*tensor.Tensor, error) { return temb.Reshape(temb.Dim(0), 1, D) }) // B, or B·frames
	outMod := ops.WanMod{Mod: o.do(func() (*tensor.Tensor, error) { return ops.Add(te, m.OutTable) })}
	if o.err != nil {
		return nil, o.err
	}
	var n *tensor.Tensor
	var err error
	if x, n, err = ops.WanResLN(x, nil, nil, ops.WanMod{}, -1, ops.WanLN{Mod: mods[0], Scale: 1, Shift: 0, Eps: eps, Out: dt}); err != nil {
		return nil, err
	}
	err = m.eachBlock(func(i int, b *wanDiTBlock) error {
		next := ops.WanLN{Mod: outMod, Scale: 1, Shift: 0, Eps: eps, Out: dtype.F32}
		if i+1 < N {
			next = ops.WanLN{Mod: mods[i+1], Scale: 1, Shift: 0, Eps: eps, Out: dt}
		}
		x, n = f.block(b, x, n, ctx, mods[i], next)
		if WanBlockHook != nil && o.err == nil {
			WanBlockHook(i, x)
		}
		return o.err
	})
	if err != nil {
		return nil, err
	}
	return n, nil
}

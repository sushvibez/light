package models

import (
	"fmt"
	"os"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// sdStepTrace brackets a denoising step with the per-kernel CUDA GPU-time
// trace when LIGHT_PROFILE_GPU is set (the second step: the first warms
// plans and allocations), printing the top kernels to stderr; it returns
// the function to call once the step is done.
func sdStepTrace(step, first int, dev device.Device) func() {
	if step != first+1 || os.Getenv("LIGHT_PROFILE_GPU") == "" || !device.IsCUDA(dev) {
		return func() {}
	}
	_ = cudart.DeviceSynchronize()
	t0 := time.Now()
	cudart.StartGPUTrace()
	return func() {
		t, err := cudart.StopGPUTrace()
		if err != nil {
			fmt.Fprintf(os.Stderr, "gpu trace: %v\n", err)
			return
		}
		fmt.Fprintf(os.Stderr, "gpu trace, SD step %d (%.0f ms on the clock):\n%s\n", step, time.Since(t0).Seconds()*1e3, cudart.GPUTraceTop(t, 60))
	}
}

// sdFused is one attention's projections as a single GEMM: W (n·C, in) is
// the Q / K / V (or K / V) weights stacked, and the separate Linears'
// weights are row views of it (so it costs no memory and the module's
// parameters stay as loaded).
type sdFused struct {
	lin *nn.Linear
	ws  []*tensor.Tensor // the views handed to the Linears, to notice a reload
}

// get returns the fused Linear over ls, building it on first use (or after
// any of ls got a new weight); nil when the Linears cannot be fused (bias,
// quantized or mismatched weights). It holds the base weights only: the
// caller adds each Linear's live LoRAs to its slice (sdSlice).
func (f *sdFused) get(ls ...*nn.Linear) (*nn.Linear, error) {
	if f.lin != nil {
		same := true
		for i, l := range ls {
			same = same && l.W == f.ws[i]
		}
		if same {
			return f.lin, nil
		}
	}
	f.lin, f.ws = nil, nil
	ws := make([]*tensor.Tensor, len(ls))
	for i, l := range ls {
		if l.W == nil || l.B != nil || l.W4 != nil || l.W.DType() != ls[0].W.DType() || l.W.DType().IsQuantized() ||
			l.W.Dim(1) != ls[0].W.Dim(1) || !l.W.IsContiguous() {
			return nil, nil
		}
		ws[i] = l.W
	}
	w, err := ops.Concat(ws, 0)
	if err != nil {
		return nil, err
	}
	lin, err := nn.NewLinearTied(w, false, w.Device())
	if err != nil {
		return nil, err
	}
	lin.B = nil
	off := 0
	for i, l := range ls {
		n := ws[i].Dim(0)
		v, err := w.Narrow(0, off, n)
		if err != nil {
			return nil, err
		}
		if err := l.SetWeight(v); err != nil {
			return nil, err
		}
		ws[i] = v
		off += n
	}
	f.lin, f.ws = lin, ws
	return lin, nil
}

// sdSlice is the fused projection out's columns [off, off+n) for l: a view,
// or with l's live LoRAs added for its input x, a new tensor.
func sdSlice(l *nn.Linear, x, out *tensor.Tensor, off int) (*tensor.Tensor, error) {
	v, err := out.Narrow(2, off, l.OutFeatures())
	if err != nil || l.LoRA == nil {
		return v, err
	}
	return l.AddLoRAOutput(x, v)
}

// sdFlashOn reports whether the SD UNet's attention runs on the F32 flash
// kernel for x (LIGHT_SD_ATTN=gemm keeps the unfused path).
func sdFlashOn(x *tensor.Tensor, headDim int) bool {
	return x.DType() == dtype.F32 && os.Getenv("LIGHT_SD_ATTN") != "gemm" && ops.SDFlashOK(headDim, x.Device())
}

// sdAttention is a.Forward(x, ctx) (ctx nil: self-attention) on the F32
// flash kernel: the projections as one GEMM (Q / K / V, or K / V of the
// context), attention on their (B, S, H·D) layout and the output
// projection. ok false when it does not apply (the caller runs a.Forward).
func sdAttention(a *nn.CrossAttention, heads int, x, ctx *tensor.Tensor, fused *sdFused) (*tensor.Tensor, bool, error) {
	C := a.QProj.OutFeatures()
	if x.DType() == dtype.BF16 {
		return sdAttentionBF16(a, heads, x, ctx, fused)
	}
	if !sdFlashOn(x, C/heads) {
		return nil, false, nil
	}
	var q, k, v *tensor.Tensor
	if ctx == nil {
		lin, err := fused.get(a.QProj, a.KProj, a.VProj)
		if err != nil || lin == nil {
			return nil, false, err
		}
		qkv, err := lin.Forward(x)
		if err != nil {
			return nil, false, err
		}
		if q, err = sdSlice(a.QProj, x, qkv, 0); err != nil {
			return nil, false, err
		}
		if k, err = sdSlice(a.KProj, x, qkv, C); err != nil {
			return nil, false, err
		}
		if v, err = sdSlice(a.VProj, x, qkv, 2*C); err != nil {
			return nil, false, err
		}
	} else {
		if ctx.DType() != dtype.F32 {
			return nil, false, nil
		}
		lin, err := fused.get(a.KProj, a.VProj)
		if err != nil || lin == nil {
			return nil, false, err
		}
		if q, err = a.QProj.Forward(x); err != nil {
			return nil, false, err
		}
		kv, err := lin.Forward(ctx)
		if err != nil {
			return nil, false, err
		}
		if k, err = sdSlice(a.KProj, ctx, kv, 0); err != nil {
			return nil, false, err
		}
		if v, err = sdSlice(a.VProj, ctx, kv, C); err != nil {
			return nil, false, err
		}
	}
	o, err := ops.SDFlashAttention(q, k, v, heads)
	if err != nil {
		return nil, false, err
	}
	o, err = a.OProj.Forward(o)
	return o, err == nil, err
}

// sdAttentionBF16 is sdAttention for a UNet running at BF16 (SDXL on
// CUDA): the projections as one GEMM, attention on the BF16 flash kernel in
// the projections' (B, S, heads, D) layout, the result rounded back to BF16
// for the output projection. Without it the BF16 UNet fell back to
// a.Forward, which builds every head's full score matrix (4096 x 4096 at
// 1024²). ok false when the kernel does not take these operands.
func sdAttentionBF16(a *nn.CrossAttention, heads int, x, ctx *tensor.Tensor, fused *sdFused) (*tensor.Tensor, bool, error) {
	C := a.QProj.OutFeatures()
	if os.Getenv("LIGHT_SD_ATTN") == "gemm" || !device.IsCUDA(x.Device()) || x.Rank() != 3 || C%heads != 0 ||
		(ctx != nil && ctx.DType() != dtype.BF16) {
		return nil, false, nil
	}
	B, S, D := x.Dim(0), x.Dim(1), C/heads
	var q, k, v *tensor.Tensor
	// split is t's columns [off, off+C) as (B, S, heads, D), with l's live
	// LoRAs for its input in added (l nil: t has them already).
	split := func(t *tensor.Tensor, off int, l *nn.Linear, in *tensor.Tensor) (*tensor.Tensor, error) {
		var n *tensor.Tensor
		var err error
		if l == nil {
			n, err = t.Narrow(2, off, C)
		} else {
			n, err = sdSlice(l, in, t, off)
		}
		if err != nil {
			return nil, err
		}
		if n, err = n.Contiguous(); err != nil {
			return nil, err
		}
		return n.Reshape(t.Dim(0), t.Dim(1), heads, D)
	}
	var err error
	if ctx == nil {
		lin, err := fused.get(a.QProj, a.KProj, a.VProj)
		if err != nil || lin == nil {
			return nil, false, err
		}
		qkv, err := lin.Forward(x)
		if err != nil {
			return nil, false, err
		}
		if q, err = split(qkv, 0, a.QProj, x); err != nil {
			return nil, false, err
		}
		if k, err = split(qkv, C, a.KProj, x); err != nil {
			return nil, false, err
		}
		if v, err = split(qkv, 2*C, a.VProj, x); err != nil {
			return nil, false, err
		}
	} else {
		lin, err := fused.get(a.KProj, a.VProj)
		if err != nil || lin == nil {
			return nil, false, err
		}
		qf, err := a.QProj.Forward(x)
		if err != nil {
			return nil, false, err
		}
		if q, err = split(qf, 0, nil, nil); err != nil {
			return nil, false, err
		}
		kv, err := lin.Forward(ctx)
		if err != nil {
			return nil, false, err
		}
		if k, err = split(kv, 0, a.KProj, ctx); err != nil {
			return nil, false, err
		}
		if v, err = split(kv, C, a.VProj, ctx); err != nil {
			return nil, false, err
		}
	}
	if q.DType() != dtype.BF16 || !ops.FlashAttentionBF16CrossOK(q, k, v) {
		return nil, false, nil
	}
	o, err := ops.FlashAttentionBF16SeqMajor(q, k, v, false) // (B, S, heads, D) F32
	if err != nil {
		return nil, false, err
	}
	if o, err = o.Reshape(B, S, C); err != nil {
		return nil, false, err
	}
	if o, err = ops.Cast(o, dtype.BF16); err != nil {
		return nil, false, err
	}
	o, err = a.OProj.Forward(o)
	return o, err == nil, err
}

// sdFusedOn reports whether the SD UNet's blocks run on the fused F32 CUDA
// kernels for x (LIGHT_SD_UNFUSED=1 keeps the separate ops).
func sdFusedOn(x *tensor.Tensor) bool {
	return x.IsContiguous() && (x.Rank() != 4 || (x.Dim(2)*x.Dim(3))%4 == 0) && os.Getenv("LIGHT_SD_UNFUSED") != "1" && ops.SDFusedOK(x)
}

// sdConvNoBias is c's convolution without its bias (stride 1, "same"
// padding: the resnet convolutions); the bias goes into the next fused pass.
func sdConvNoBias(c *nn.Conv2d, x *tensor.Tensor) (*tensor.Tensor, error) {
	k := c.Weight.Dim(2)
	x, err := castNil(x, c.Weight.DType())
	if err != nil {
		return nil, err
	}
	y, err := ops.Conv2d(x, c.Weight, nil, [2]int{1, 1}, [2]int{k / 2, k / 2})
	if err != nil || c.LoRA == nil {
		return y, err
	}
	return c.AddLoRAOutput(x, y) // live LoRA side branches
}

// sdLinNoBias is x·Wᵀ for x (..., in), without l's bias, with l's live
// LoRAs.
func sdLinNoBias(l *nn.Linear, x *tensor.Tensor) (*tensor.Tensor, error) {
	dims := x.Shape().Dims()
	in := dims[len(dims)-1]
	flat, err := x.Reshape(x.NumElements()/in, in)
	if err != nil {
		return nil, err
	}
	wT, err := l.W.Transpose(0, 1)
	if err != nil {
		return nil, err
	}
	y, err := ops.MatMul(flat, wT)
	if err != nil {
		return nil, err
	}
	out := append([]int(nil), dims...)
	out[len(out)-1] = l.W.Dim(0)
	if y, err = y.Reshape(out...); err != nil || l.LoRA == nil {
		return y, err
	}
	return l.AddLoRAOutput(x, y)
}

// forwardFused is forward on the fused kernels: GroupNorm + SiLU in one
// pass each, conv1's bias and the time embedding's projection folded into
// GroupNorm 2's input, conv2's bias (and the shortcut's) and the residual
// in one pass. tembAct is SiLU(temb) (nil without a time embedding). With
// 16-bit convolutions the passes hand them 16 bits and take them back; x, the
// sums and the result are F32.
func (r *resnetBlock2D) forwardFused(x, tembAct *tensor.Tensor) (*tensor.Tensor, error) {
	dt := r.Conv1.Weight.DType()
	h, err := ops.SDGroupNormTo(dt, x, nil, r.N1.Gamma, r.N1.Beta, r.N1.Groups, r.N1.Eps, true, false)
	if err != nil {
		return nil, err
	}
	if h, err = sdConvNoBias(r.Conv1, h); err != nil {
		return nil, err
	}
	// cb (N, out) = conv1 bias + time_emb_proj(SiLU(temb)).
	var cb *tensor.Tensor
	N := x.Dim(0)
	if r.TimeEmbProj != nil && tembAct != nil {
		t, err := r.TimeEmbProj.Forward(tembAct)
		if err != nil {
			return nil, err
		}
		if r.Conv1.Bias != nil {
			if t, err = ops.Add(t, r.Conv1.Bias); err != nil {
				return nil, err
			}
		}
		if t.Dim(0) != N {
			if t, err = sdRepeatBatch(t, N); err != nil {
				return nil, err
			}
		}
		cb = t
	} else if r.Conv1.Bias != nil {
		b, err := r.Conv1.Bias.Reshape(1, r.out)
		if err != nil {
			return nil, err
		}
		if cb, err = sdRepeatBatch(b, N); err != nil {
			return nil, err
		}
	}
	if cb != nil && !cb.IsContiguous() {
		if cb, err = cb.Contiguous(); err != nil {
			return nil, err
		}
	}
	if h, err = ops.SDGroupNormTo(dt, h, cb, r.N2.Gamma, r.N2.Beta, r.N2.Groups, r.N2.Eps, true, false); err != nil {
		return nil, err
	}
	if h, err = sdConvNoBias(r.Conv2, h); err != nil {
		return nil, err
	}
	skip, scBias := x, (*tensor.Tensor)(nil)
	if r.ConvShortcut != nil {
		if skip, err = sdConvNoBias(r.ConvShortcut, x); err != nil {
			return nil, err
		}
		scBias = r.ConvShortcut.Bias
	}
	return ops.SDBiasRes(h, r.Conv2.Bias, scBias, skip)
}

// forwardFused is the Transformer2D forward on the fused kernels: the
// GroupNorm writes the token layout, proj_in / proj_out run without their
// biases (added by the next pass), each residual is added together with
// the next LayerNorm, attention runs on the flash kernel, GEGLU takes its
// projection's bias, and proj_out returns to the image layout together
// with its bias and the residual.
func (t *transformer2DModel) forwardFused(x, ctx *tensor.Tensor) (*tensor.Tensor, error) {
	dt := t.ProjIn.W.DType() // what the GEMMs take and give
	h, err := ops.SDGroupNormTo(dt, x, nil, t.GN.Gamma, t.GN.Beta, t.GN.Groups, t.GN.Eps, false, true)
	if err != nil {
		return nil, err
	}
	if ctx, err = castNil(ctx, dt); err != nil {
		return nil, err
	}
	if h, err = sdLinNoBias(t.ProjIn, h); err != nil {
		return nil, err
	}
	// tokens = proj_in + bias; y = LN1(tokens).
	b0 := t.Blocks[0]
	tok, y, err := ops.SDResLN(h, nil, t.ProjIn.B, b0.N1.Gamma, b0.N1.Beta, b0.N1.Eps, true)
	if err != nil {
		return nil, err
	}
	for i, b := range t.Blocks {
		var next *nn.LayerNorm
		if i+1 < len(t.Blocks) {
			next = t.Blocks[i+1].N1
		}
		if tok, y, err = b.forwardFused(tok, y, ctx, next); err != nil {
			return nil, err
		}
	}
	if tok, err = castNil(tok, dt); err != nil {
		return nil, err
	}
	if h, err = sdLinNoBias(t.ProjOut, tok); err != nil {
		return nil, err
	}
	return ops.SDTokRes(h, t.ProjOut.B, x)
}

// sdAttnOut is the attention core of a block on the flash path: the fused
// projections and flash attention, then to_out without its bias.
func sdAttnOut(a *nn.CrossAttention, heads int, y, ctx *tensor.Tensor, fused *sdFused) (*tensor.Tensor, error) {
	if y.DType() != dtype.F32 {
		return sdAttnOut16(a, heads, y, ctx)
	}
	C := a.QProj.OutFeatures()
	var q, k, v *tensor.Tensor
	if ctx == nil {
		lin, err := fused.get(a.QProj, a.KProj, a.VProj)
		if err != nil {
			return nil, err
		}
		if lin == nil {
			return nil, fmt.Errorf("sdAttnOut: q / k / v cannot be fused")
		}
		qkv, err := lin.Forward(y)
		if err != nil {
			return nil, err
		}
		if q, err = sdSlice(a.QProj, y, qkv, 0); err != nil {
			return nil, err
		}
		if k, err = sdSlice(a.KProj, y, qkv, C); err != nil {
			return nil, err
		}
		if v, err = sdSlice(a.VProj, y, qkv, 2*C); err != nil {
			return nil, err
		}
	} else {
		lin, err := fused.get(a.KProj, a.VProj)
		if err != nil {
			return nil, err
		}
		if lin == nil {
			return nil, fmt.Errorf("sdAttnOut: k / v cannot be fused")
		}
		if q, err = a.QProj.Forward(y); err != nil {
			return nil, err
		}
		kv, err := lin.Forward(ctx)
		if err != nil {
			return nil, err
		}
		if k, err = sdSlice(a.KProj, ctx, kv, 0); err != nil {
			return nil, err
		}
		if v, err = sdSlice(a.VProj, ctx, kv, C); err != nil {
			return nil, err
		}
	}
	o, err := ops.SDFlashAttention(q, k, v, heads)
	if err != nil {
		return nil, err
	}
	return sdLinNoBias(a.OProj, o)
}

// sdAttnOut16 is sdAttnOut for BF16 or F16 projections and y: the 16-bit
// flash kernel for head dim 64 (BF16: and 128), the F32 one for the others.
// The result, before to_out's bias, is in y's type.
func sdAttnOut16(a *nn.CrossAttention, heads int, y, ctx *tensor.Tensor) (*tensor.Tensor, error) {
	if ctx == nil {
		ctx = y
	}
	B, S, C := y.Dim(0), y.Dim(1), a.QProj.OutFeatures()
	D, dt := C/heads, y.DType()
	var qkv [3]*tensor.Tensor
	for i, l := range []*nn.Linear{a.QProj, a.KProj, a.VProj} {
		x := ctx
		if i == 0 {
			x = y
		}
		var err error
		if qkv[i], err = sdLinNoBias(l, x); err != nil {
			return nil, err
		}
	}
	var o *tensor.Tensor
	if D == 64 || (D == 128 && dt == dtype.BF16) {
		for i, t := range qkv {
			var err error
			if qkv[i], err = t.Reshape(t.Dim(0), t.Dim(1), heads, D); err != nil {
				return nil, err
			}
		}
		flash := ops.FlashAttentionBF16SeqMajor // F32 out
		if dt == dtype.F16 {
			flash = ops.FlashAttentionF16SeqMajor // F16 out
		}
		h, err := flash(qkv[0], qkv[1], qkv[2], false)
		if err != nil {
			return nil, err
		}
		if o, err = h.Reshape(B, S, C); err != nil {
			return nil, err
		}
	} else {
		for i, t := range qkv {
			var err error
			if qkv[i], err = ops.Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
		var err error
		if o, err = ops.SDFlashAttention(qkv[0], qkv[1], qkv[2], heads); err != nil {
			return nil, err
		}
	}
	o, err := castNil(o, dt)
	if err != nil {
		return nil, err
	}
	return sdLinNoBias(a.OProj, o)
}

// forwardFused runs the block on tok (the residual stream, updated in
// place) given y = N1(tok); it returns the stream and next(stream) (nil
// next: y nil).
func (b *basicTransformerBlock) forwardFused(tok, y, ctx *tensor.Tensor, next *nn.LayerNorm) (*tensor.Tensor, *tensor.Tensor, error) {
	o, err := sdAttnOut(b.Attn1, b.heads, y, nil, &b.qkv)
	if err != nil {
		return nil, nil, err
	}
	if tok, y, err = ops.SDResLN(tok, o, b.Attn1.OProj.B, b.N2.Gamma, b.N2.Beta, b.N2.Eps, true); err != nil {
		return nil, nil, err
	}
	if o, err = sdAttnOut(b.Attn2, b.heads, y, ctx, &b.kv); err != nil {
		return nil, nil, err
	}
	if tok, y, err = ops.SDResLN(tok, o, b.Attn2.OProj.B, b.N3.Gamma, b.N3.Beta, b.N3.Eps, true); err != nil {
		return nil, nil, err
	}
	g, err := sdLinNoBias(b.FF.GEGLU.Proj, y)
	if err != nil {
		return nil, nil, err
	}
	if g, err = ops.SDGeGLU(g, b.FF.GEGLU.Proj.B); err != nil {
		return nil, nil, err
	}
	f, err := sdLinNoBias(b.FF.Out, g)
	if err != nil {
		return nil, nil, err
	}
	var w, bb *tensor.Tensor
	eps := 1e-5
	if next != nil {
		w, bb, eps = next.Gamma, next.Beta, next.Eps
	}
	return ops.SDResLN(tok, f, b.FF.Out.B, w, bb, eps, true)
}

// fusedOK reports whether t runs on the fused path for x.
func (t *transformer2DModel) fusedOK(x, ctx *tensor.Tensor) bool {
	if len(t.Blocks) == 0 || !sdFusedOn(x) || ctx == nil || ctx.DType() != dtype.F32 || !ctx.IsContiguous() || t.c > 1280 {
		return false
	}
	if t.ProjIn.W == nil || t.ProjIn.W.Dim(0) != t.c || t.GN.Gamma.DType() != dtype.F32 {
		return false
	}
	dt := t.ProjIn.W.DType()
	if !sdPlain(dt, t.ProjIn, t.ProjOut) {
		return false
	}
	for _, b := range t.Blocks {
		if b.ip.active() || b.ref != nil || b.ootd != nil { // the fused path has no IP-Adapter, reference-attention or OOTDiffusion branch
			return false
		}
		if !sdFlashOn(x, t.c/b.heads) || b.FF.GEGLU.Proj.B == nil || b.FF.Out.B == nil || b.Attn1.OProj.B == nil || b.Attn2.OProj.B == nil ||
			!sdPlain(dt, b.Attn1.QProj, b.Attn1.KProj, b.Attn1.VProj, b.Attn1.OProj, b.Attn2.QProj, b.Attn2.KProj, b.Attn2.VProj,
				b.Attn2.OProj, b.FF.GEGLU.Proj, b.FF.Out) {
			return false
		}
	}
	return true
}

// sdPlain reports whether each Linear is a plain weight of type dt, F32, BF16
// or F16 (no quantized storage; live LoRAs run beside it), with an F32 bias
// if any, as the fused path's bias-free GEMMs need.
func sdPlain(dt dtype.DType, ls ...*nn.Linear) bool {
	if dt != dtype.F32 && dt != dtype.BF16 && dt != dtype.F16 {
		return false
	}
	for _, l := range ls {
		if l.W == nil || l.W.DType() != dt || l.W4 != nil || (l.B != nil && l.B.DType() != dtype.F32) {
			return false
		}
	}
	return true
}

// resnetFusedOK reports whether r runs on the fused path for x.
func (r *resnetBlock2D) fusedOK(x, temb *tensor.Tensor) bool {
	return sdFusedOn(x) && (temb == nil || temb.DType() == dtype.F32) && r.N1.Gamma.DType() == dtype.F32 &&
		r.N1.Groups > 0 && r.in%r.N1.Groups == 0 && r.out%r.N2.Groups == 0 && r.convsOK()
}

// convsOK reports whether the convolutions are all F32, or all BF16 or all F16
// with F32 biases (live LoRAs run beside them).
func (r *resnetBlock2D) convsOK() bool {
	dt := r.Conv1.Weight.DType()
	for _, c := range []*nn.Conv2d{r.Conv1, r.Conv2, r.ConvShortcut} {
		if c == nil {
			continue
		}
		if c.Weight.DType() != dt || (c.Bias != nil && c.Bias.DType() != dtype.F32) {
			return false
		}
	}
	return dt == dtype.F32 || dt == dtype.BF16 || dt == dtype.F16
}

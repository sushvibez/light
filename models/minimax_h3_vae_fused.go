package models

import (
	"os"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The ViT decoder block on CUDA with BF16 GEMMs (Mixed16 linears) in the
// fused kernels of ops/h3vae.go: each GEMM's input is rounded once (q / k /
// v share one, as the MLP's up / gate do), and the bias adds, q / k norms,
// RoPE, SwiGLU and scaled residuals run as four kernels instead of about
// thirty. The output is vitBlock's, bit for bit (TestMiniMaxH3VAEFusedBlock
// checks it on the GPU). LIGHT_H3VAE_FUSED=0 runs the unfused block.

// vitFusedOK reports whether vitBlockFused runs b on x.
func (v *MiniMaxH3VAE) vitFusedOK(b *h3ViTBlock, x *tensor.Tensor) bool {
	if v.noFused || os.Getenv("LIGHT_H3VAE_FUSED") == "0" || v.Cfg.DecHeadDim != 64 || x.DType() != dtype.F32 || !ops.H3VAEFusedOn(x.Device()) {
		return false
	}
	D := v.Cfg.DecHeads * v.Cfg.DecHeadDim
	for _, l := range []*nn.Linear{b.Q, b.K, b.V, b.Out, b.Up, b.Gate, b.Down} {
		if l == nil || l.W == nil || l.W.DType() != dtype.BF16 || !l.Mixed16 || l.LoRA != nil || l.W4 != nil || l.WFP4 != nil ||
			l.B == nil || l.B.DType() != dtype.F32 || !l.B.IsContiguous() {
			return false
		}
	}
	for _, s := range []*tensor.Tensor{b.Scale1, b.Scale2, v.ones} {
		if s == nil || s.DType() != dtype.F32 || !s.IsContiguous() {
			return false
		}
	}
	return b.Scale1.NumElements() == D && b.Scale2.NumElements() == D
}

// vitMM is l's product without the bias for xb rounded to l's dtype: the
// GEMM nn.Linear.Forward runs for the F32 input xb was rounded from.
func vitMM(l *nn.Linear, xb *tensor.Tensor) (*tensor.Tensor, error) {
	wT, err := l.W.Transpose(0, 1)
	if err != nil {
		return nil, err
	}
	return ops.MatMulMixedF32Out(xb, wT)
}

// vitBlockFused is vitBlock for vitFusedOK; ok false (and nothing done)
// when the flash attention does not take the shapes.
func (v *MiniMaxH3VAE) vitBlockFused(b *h3ViTBlock, x, cos, sin *tensor.Tensor) (_ *tensor.Tensor, ok bool, err error) {
	H, Dh := v.Cfg.DecHeads, v.Cfg.DecHeadDim
	N, eps := x.Dim(0), v.Cfg.DecNormEps
	n, err := ops.RMSNorm(x, b.Norm1, eps)
	if err != nil {
		return nil, false, err
	}
	nb, err := ops.Cast(n, dtype.BF16)
	if err != nil {
		return nil, false, err
	}
	qk := func(l *nn.Linear) (*tensor.Tensor, error) {
		y, err := vitMM(l, nb)
		if err != nil {
			return nil, err
		}
		if y, err = ops.H3VAEQKBF16(y, l.B, v.ones, cos, sin, eps); err != nil {
			return nil, err
		}
		return y.Reshape(1, N, H, Dh)
	}
	q, err := qk(b.Q)
	if err != nil {
		return nil, false, err
	}
	k, err := qk(b.K)
	if err != nil {
		return nil, false, err
	}
	vy, err := vitMM(b.V, nb)
	if err != nil {
		return nil, false, err
	}
	if vy, err = ops.H3VAEBiasBF16(vy, b.V.B); err != nil {
		return nil, false, err
	}
	vv, err := vy.Reshape(1, N, H, Dh)
	if err != nil {
		return nil, false, err
	}
	var hm [3]*tensor.Tensor
	for i, t := range []*tensor.Tensor{q, k, vv} {
		if hm[i], err = t.Permute(0, 2, 1, 3); err != nil {
			return nil, false, err
		}
	}
	if !ops.FlashAttentionBF16OK(hm[0], hm[1], hm[2]) {
		v.noFused = true // (e.g. no BF16 flash attention below compute 8.0): not tried again
		return nil, false, nil
	}
	o, err := ops.FlashAttentionBF16SeqMajor(q, k, vv, false) // h3Attend's BF16 path, its inputs already rounded
	if err != nil {
		return nil, false, err
	}
	if o, err = o.Reshape(N, H*Dh); err != nil {
		return nil, false, err
	}
	if o, err = ops.Cast(o, dtype.BF16); err != nil {
		return nil, false, err
	}
	if o, err = vitMM(b.Out, o); err != nil {
		return nil, false, err
	}
	if x, err = ops.H3VAERes(x, o, b.Out.B, b.Scale1); err != nil {
		return nil, false, err
	}
	if n, err = ops.RMSNorm(x, b.Norm2, eps); err != nil {
		return nil, false, err
	}
	if nb, err = ops.Cast(n, dtype.BF16); err != nil {
		return nil, false, err
	}
	u, err := vitMM(b.Up, nb)
	if err != nil {
		return nil, false, err
	}
	g, err := vitMM(b.Gate, nb)
	if err != nil {
		return nil, false, err
	}
	hb, err := ops.H3VAESwiGLUBF16(g, b.Gate.B, u, b.Up.B)
	if err != nil {
		return nil, false, err
	}
	d, err := vitMM(b.Down, hb)
	if err != nil {
		return nil, false, err
	}
	if x, err = ops.H3VAERes(x, d, b.Down.B, b.Scale2); err != nil {
		return nil, false, err
	}
	return x, true, nil
}

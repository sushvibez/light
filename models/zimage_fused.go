package models

import (
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The Z-Image block on CUDA with BF16 GEMMs (Mixed16 linears, BF16 or
// weight-only FP8 weights) in the fused kernels of ops/zimage.go: the
// RMSNorms before the GEMMs write BF16 directly (each GEMM's input rounded
// once, q / k / v and w1 / w3 sharing one), q / k norm + RoPE + cast are one
// kernel each, and each normed residual branch is one kernel; about forty
// kernels a block become fourteen, and the F32 intermediates between them
// are never stored. The output is block's, bit for bit
// (TestZImageFusedBlock checks it on the GPU). LIGHT_ZIMAGE_FUSED=0 runs
// the unfused block.

// fusedOK reports whether blockFused runs b on x.
func (m *ZImageTransformer) fusedOK(b *zImageBlock, x *tensor.Tensor) bool {
	if m.noFused || x.DType() != dtype.F32 || x.Rank() != 3 || x.Dim(0) != 1 || !device.IsCUDA(x.Device()) ||
		os.Getenv("LIGHT_ZIMAGE_FUSED") == "0" || !ops.ZImageFusedOn(x.Device()) {
		return false
	}
	for _, l := range []*nn.Linear{b.Attn.Q, b.Attn.K, b.Attn.V, b.Out, b.W1, b.W2, b.W3} {
		if !zImageFusedLinear(l, x.Dim(1)) {
			return false
		}
	}
	for _, n := range []*nn.RMSNorm{b.Attn.NormQ, b.Attn.NormK, b.AttnNorm1, b.AttnNorm2, b.FFNNorm1, b.FFNNorm2} {
		if n == nil || n.Groups > 1 || n.Weight.DType() != dtype.F32 || n.Weight.RequiresGrad() {
			return false
		}
	}
	return !x.RequiresGrad()
}

// zImageFusedLinear reports whether zImageMM gives l's Forward for the BF16
// rounding of its F32 input (M rows): a Mixed16 BF16 weight, or a
// weight-only FP8 one (per-tensor scale; -fp8) with no bias, adapter or
// native FP8 GEMM.
func zImageFusedLinear(l *nn.Linear, M int) bool {
	if l == nil || l.W == nil || !l.Mixed16 || l.W4 != nil || l.WFP4 != nil {
		return false
	}
	switch l.W.DType() {
	case dtype.BF16:
		return true
	case dtype.F8E4M3:
		_, native := l.NativeFormat(M)
		// Past 8 rows, where ops.MatMulF8W's GEMV stops: the dequantize + GEMM.
		return l.F8WeightOnly && l.WBlockScale == nil && l.B == nil && l.LoRA == nil && !native && M > 8
	}
	return false
}

// zImageMM is l's product for xb (..., in) BF16, the rounding of the F32
// input l.Forward would round inside its GEMM: F32 out.
func zImageMM(l *nn.Linear, xb *tensor.Tensor) (*tensor.Tensor, error) {
	if l.W.DType() == dtype.BF16 {
		return l.ForwardMixed16(xb)
	}
	dims := xb.Shape().Dims()
	flat, err := xb.Contiguous()
	if err != nil {
		return nil, err
	}
	if flat, err = flat.Reshape(xb.NumElements()/l.InFeatures(), l.InFeatures()); err != nil {
		return nil, err
	}
	y, err := ops.MatMulF8PerTensorMixedF32Out(flat, l.W, l.WScale)
	if err != nil {
		return nil, err
	}
	dims[len(dims)-1] = l.OutFeatures()
	return y.Reshape(dims...)
}

// scaledNormWeight is the weight normScaled folds s into: w ⊙ s, or w for
// a nil s. ok is false when s is not one (D) row.
func scaledNormWeight(norm *nn.RMSNorm, s *tensor.Tensor) (*tensor.Tensor, bool, error) {
	if s == nil {
		return norm.Weight, true, nil
	}
	D := norm.Weight.NumElements()
	if s.NumElements() != D || s.RequiresGrad() {
		return nil, false, nil
	}
	sv, err := s.Reshape(D)
	if err != nil {
		return nil, false, err
	}
	w, err := ops.Mul(norm.Weight, sv)
	return w, err == nil, err
}

// blockFused is block for fusedOK; ok false (and nothing done to x) when a
// shape falls outside the fused kernels or the flash attention.
func (m *ZImageTransformer) blockFused(b *zImageBlock, x, scaleA, gateA, scaleM, gateM, cos, sin *tensor.Tensor) (_ *tensor.Tensor, ok bool, err error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.headDim()
	B, S := x.Dim(0), x.Dim(1)
	var w [4]*tensor.Tensor
	for i, c := range []struct {
		n *nn.RMSNorm
		s *tensor.Tensor
	}{{b.AttnNorm1, scaleA}, {b.AttnNorm2, gateA}, {b.FFNNorm1, scaleM}, {b.FFNNorm2, gateM}} {
		if w[i], ok, err = scaledNormWeight(c.n, c.s); !ok || err != nil {
			return nil, false, err
		}
	}
	if Dh%32 != 0 || Dh > 256 || cos.NumElements() != S*Dh || sin.NumElements() != S*Dh {
		return nil, false, nil
	}
	nb, err := ops.ZImageRMSNormBF16(x, w[0], b.AttnNorm1.Eps)
	if err != nil {
		return nil, false, err
	}
	proj := func(l *nn.Linear) (*tensor.Tensor, error) {
		y, err := zImageMM(l, nb)
		if err != nil {
			return nil, err
		}
		return y.Reshape(B, S, H, Dh)
	}
	var qkv [3]*tensor.Tensor
	for i, c := range []struct {
		l *nn.Linear
		n *nn.RMSNorm
	}{{b.Attn.Q, b.Attn.NormQ}, {b.Attn.K, b.Attn.NormK}, {b.Attn.V, nil}} {
		y, err := proj(c.l)
		if err != nil {
			return nil, false, err
		}
		if c.n == nil {
			qkv[i], err = ops.Cast(y, dtype.BF16)
		} else {
			qkv[i], err = ops.ZImageQKBF16(y, c.n.Weight, cos, sin, c.n.Eps)
		}
		if err != nil {
			return nil, false, err
		}
	}
	var hm [3]*tensor.Tensor
	for i, t := range qkv {
		if hm[i], err = t.Permute(0, 2, 1, 3); err != nil {
			return nil, false, err
		}
	}
	if !ops.FlashAttentionBF16OK(hm[0], hm[1], hm[2]) {
		return nil, false, nil
	}
	a, err := ops.FlashAttentionBF16SeqMajor(qkv[0], qkv[1], qkv[2], false)
	if err != nil {
		return nil, false, err
	}
	if a, err = a.Reshape(B, S, H*Dh); err != nil {
		return nil, false, err
	}
	if a, err = b.Out.Forward(a); err != nil {
		return nil, false, err
	}
	if x, err = ops.ZImageRMSNormResidual(x, a, w[1], b.AttnNorm2.Eps); err != nil {
		return nil, false, err
	}
	if nb, err = ops.ZImageRMSNormBF16(x, w[2], b.FFNNorm1.Eps); err != nil {
		return nil, false, err
	}
	g, err := zImageMM(b.W1, nb)
	if err != nil {
		return nil, false, err
	}
	u, err := zImageMM(b.W3, nb)
	if err != nil {
		return nil, false, err
	}
	h, err := ops.SiLUMulBF16(g, u)
	if err != nil {
		return nil, false, err
	}
	f, err := zImageMM(b.W2, h)
	if err != nil {
		return nil, false, err
	}
	x, err = ops.ZImageRMSNormResidual(x, f, w[3], b.FFNNorm2.Eps)
	return x, err == nil, err
}

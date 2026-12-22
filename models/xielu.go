package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// xielu is the xIELU activation of Apertus' MLP (arXiv 2411.13010, as
// transformers' XIELUActivation computes it):
//
//	x > 0:  AlphaP·x² + Beta·x
//	x <= 0: AlphaN·(expm1(min(x, Eps)) − x) + Beta·x
//
// AlphaP and AlphaN are the effective values, softplus(alpha_p) and
// Beta + softplus(alpha_n) of the checkpoint's per-layer parameters.
type xielu struct {
	AlphaP, AlphaN, Beta, Eps float64
}

// newXIELU builds the activation from the checkpoint's raw scalars
// (mlp.act_fn.alpha_p / alpha_n, and the beta / eps buffers).
func newXIELU(alphaP, alphaN, beta, eps float64) *xielu {
	return &xielu{AlphaP: softplus64(alphaP), AlphaN: beta + softplus64(alphaN), Beta: beta, Eps: eps}
}

func softplus64(x float64) float64 {
	if x > 20 { // torch's threshold: softplus(x) = x
		return x
	}
	return math.Log1p(math.Exp(x))
}

// forward applies the activation elementwise, in F32 (16-bit inputs are
// cast up and the result rounded back once). Branch-free: the positive
// part comes from relu(x), and the negative part is zeroed where x > 0 by
// 1 − sign(relu(x)), so x == 0 takes the negative branch as in torch.
func (a *xielu) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	dt := x.DType()
	var err error
	if dt != dtype.F32 {
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			return nil, err
		}
	}
	r, err := ops.Relu(x)
	if err != nil {
		return nil, err
	}
	pos, err := ops.Sqr(r)
	if err != nil {
		return nil, err
	}
	if pos, err = ops.Affine(pos, a.AlphaP, 0); err != nil { // AlphaP·relu(x)²
		return nil, err
	}
	notPos, err := ops.Sign(r)
	if err != nil {
		return nil, err
	}
	if notPos, err = ops.Affine(notPos, -1, 1); err != nil { // 1 where x <= 0, else 0
		return nil, err
	}
	c, err := ops.Clamp(x, math.Inf(-1), a.Eps)
	if err != nil {
		return nil, err
	}
	if c, err = ops.Exp(c); err != nil {
		return nil, err
	}
	if c, err = ops.Affine(c, a.AlphaN, -a.AlphaN); err != nil { // AlphaN·expm1(min(x, Eps))
		return nil, err
	}
	ax, err := ops.Affine(x, a.AlphaN, 0)
	if err != nil {
		return nil, err
	}
	neg, err := ops.Sub(c, ax)
	if err != nil {
		return nil, err
	}
	if neg, err = ops.Mul(neg, notPos); err != nil {
		return nil, err
	}
	bx, err := ops.Affine(x, a.Beta, 0)
	if err != nil {
		return nil, err
	}
	out, err := ops.Add(bx, pos)
	if err != nil {
		return nil, err
	}
	if out, err = ops.Add(out, neg); err != nil {
		return nil, err
	}
	if dt != dtype.F32 {
		return ops.Cast(out, dt)
	}
	return out, nil
}

// scalarOf reads a one-element tensor (any float dtype) as a float64.
func scalarOf(t *tensor.Tensor, name string) (float64, error) {
	if t.NumElements() != 1 {
		return 0, fmt.Errorf("%s: want one element, got shape %v", name, t.Shape())
	}
	f, err := ops.Cast(t, dtype.F32)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", name, err)
	}
	v, err := tensor.ToSlice[float32](f)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", name, err)
	}
	return float64(v[0]), nil
}

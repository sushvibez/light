package models

import (
	"math"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Pieces of the Llama forward used only by the families ported from
// Candle's list (LlamaConfig.QKLayerNorm, .Alibi).

// headLayerNorm is LayerNorm over the head dim of x (B, H, T, HD), times
// the per-head weights w (1, H, 1, HD) when given (StableLM's
// StableLmLayerNormPerHead: one bias-free LayerNorm per head).
func headLayerNorm(x *tensor.Tensor, ln *nn.LayerNorm, w *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := ln.Forward(x)
	if err != nil || w == nil {
		return y, err
	}
	return ops.Mul(y, w)
}

// mptAlibiSlopes are MPT's ALiBi slopes (transformers
// build_mpt_alibi_tensor): 2^(−(i+1)·biasMax/n2) for the next power of two
// n2 ≥ n heads; when n is not a power of two, the odd entries then the even
// ones, cut to n.
func mptAlibiSlopes(n int, biasMax float64) []float64 {
	if biasMax == 0 {
		biasMax = 8
	}
	n2 := 1
	for n2 < n {
		n2 *= 2
	}
	s := make([]float64, n2)
	for i := range s {
		s[i] = 1 / math.Pow(2, float64(i+1)*biasMax/float64(n2))
	}
	if n2 == n {
		return s
	}
	out := make([]float64, 0, n2)
	for i := 1; i < n2; i += 2 {
		out = append(out, s[i])
	}
	for i := 0; i < n2; i += 2 {
		out = append(out, s[i])
	}
	return out[:n]
}

// addAlibi adds the ALiBi bias slope_h · (j − (totalT − 1)) to scores
// (B·NH, T, totalT) for every query; key j is the absolute position (the
// cache keeps every key: ALiBi models have no sliding window). The shift by
// the last key is transformers' layout; softmax does not see it.
func (m *Llama) addAlibi(scores *tensor.Tensor, B, T, totalT int, dev device.Device) (*tensor.Tensor, error) {
	NH := m.Cfg.NumHeads
	if m.alibi == nil || m.alibiT != totalT || m.alibiDev == nil || !m.alibiDev.SameAs(dev) || m.alibi.DType() != scores.DType() {
		slopes := mptAlibiSlopes(NH, m.Cfg.AlibiBiasMax)
		data := make([]float32, NH*totalT)
		for h, s := range slopes {
			for j := range totalT {
				data[h*totalT+j] = float32(float64(j-(totalT-1)) * s)
			}
		}
		t, err := tensor.New(data, []int{NH, 1, totalT}, dev)
		if err != nil {
			return nil, err
		}
		if scores.DType() != dtype.F32 {
			if t, err = ops.Cast(t, scores.DType()); err != nil {
				return nil, err
			}
		}
		m.alibi, m.alibiT, m.alibiDev = t, totalT, dev
	}
	s4, err := autograd.Reshape(scores, B, NH, T, totalT)
	if err != nil {
		return nil, err
	}
	if s4, err = ops.Add(s4, m.alibi); err != nil {
		return nil, err
	}
	return autograd.Reshape(s4, B*NH, T, totalT)
}

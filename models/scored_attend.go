package models

import (
	"math"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// scoredAttend is grouped-query attention through materialised scores: T
// queries q (B, NH, T, HD) over S keys and values k, v (B, KH, S, HD), the
// scores scaled by scale with mask (T, S) added unless nil, as (B*NH, T, HD).
func scoredAttend(q, k, v *tensor.Tensor, scale float64, mask *tensor.Tensor) (*tensor.Tensor, error) {
	B, NH, T, HD := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	KH, S := k.Dim(1), k.Dim(2)
	var err error
	// GQA folded into the row axis (see Llama's attention): one batched
	// matmul per KV head serves its g query heads, no repeated K / V.
	g := NH / KH
	if q, err = autograd.Reshape(q, B*KH, g*T, HD); err != nil {
		return nil, err
	}
	if k, err = foldBatchHeads(k); err != nil {
		return nil, err
	}
	if v, err = foldBatchHeads(v); err != nil {
		return nil, err
	}
	kT, err := autograd.Transpose(k, 1, 2)
	if err != nil {
		return nil, err
	}
	if !device.IsCUDA(q.Device()) { // CUDA's batched GEMM reads the view in place
		if kT, err = autograd.Contiguous(kT); err != nil {
			return nil, err
		}
	}
	scores, err := autograd.MatMul(q, kT) // (B*KH, g*T, S) == (B*NH, T, S)
	if err != nil {
		return nil, err
	}
	if scores, err = autograd.Reshape(scores, B*NH, T, S); err != nil {
		return nil, err
	}
	if scores, err = ops.Affine(scores, scale, 0); err != nil {
		return nil, err
	}
	if mask != nil {
		if scores, err = ops.Add(scores, mask); err != nil {
			return nil, err
		}
	}
	attn, err := ops.Softmax(scores, -1)
	if err != nil {
		return nil, err
	}
	if attn, err = autograd.Reshape(attn, B*KH, g*T, S); err != nil {
		return nil, err
	}
	return autograd.MatMul(attn, v) // (B*KH, g*T, HD) == (B*NH, T, HD)
}

// causalMasks holds the masks a model's forwards reuse.
type causalMasks struct {
	masks    map[[2]int]*tensor.Tensor
	masksDev device.Device
}

// causalMask returns the cached (T, prior+T) additive causal mask.
func (m *causalMasks) causalMask(T, prior int, dt dtype.DType, dev device.Device) (*tensor.Tensor, error) {
	if m.masks == nil || m.masksDev == nil || !m.masksDev.SameAs(dev) {
		m.masks = map[[2]int]*tensor.Tensor{}
		m.masksDev = dev
	}
	key := [2]int{T, prior}
	if t, ok := m.masks[key]; ok && t.DType() == dt {
		return t, nil
	}
	if prior > 0 {
		// Zeros before the (T, T) mask. Only the newest such mask is kept:
		// one forward's layers share it, and a long prefill makes a larger
		// one per chunk.
		causal, err := m.causalMask(T, 0, dt, dev)
		if err != nil {
			return nil, err
		}
		for k := range m.masks {
			if k[1] > 0 {
				delete(m.masks, k)
			}
		}
		t, err := chunkMask(causal, prior)
		if err != nil {
			return nil, err
		}
		m.masks[key] = t
		return t, nil
	}
	total := prior + T
	negInf := float32(math.Inf(-1))
	data := make([]float32, T*total)
	for i := range T {
		for j := prior + i + 1; j < total; j++ {
			data[i*total+j] = negInf
		}
	}
	t, err := tensor.New(data, []int{T, total}, dev)
	if err != nil {
		return nil, err
	}
	if dt != dtype.F32 {
		if t, err = ops.Cast(t, dt); err != nil {
			return nil, err
		}
	}
	if len(m.masks) > 64 {
		m.masks = map[[2]int]*tensor.Tensor{}
	}
	m.masks[key] = t
	return t, nil
}

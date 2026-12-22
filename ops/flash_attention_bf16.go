package ops

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// FlashAttentionBF16 is FlashAttention on BF16 tensor cores: q, k, v are
// (B, NH, S, D) BF16 (self-attention, same length), the result is F32
// (B, NH, S, D), softmax(q·kᵀ/√D)·v with F32 accumulation. CUDA only, head
// dim 64, 128 or 256; FlashAttentionBF16OK says when it applies, so callers
// can keep their F32 path otherwise.
func FlashAttentionBF16(q, k, v *tensor.Tensor, causal bool) (*tensor.Tensor, error) {
	if !FlashAttentionBF16OK(q, k, v) {
		return nil, fmt.Errorf("FlashAttentionBF16: want (B, NH, S, 64, 128 or 256) BF16 q, k, v on one CUDA device, got %v %v %v %v / %v / %v",
			q.Shape(), q.DType(), q.Device(), k.Shape(), v.Shape(), k.DType())
	}
	B, NH, S, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	flat := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		c, err := ensureContig(t)
		if err != nil {
			return nil, err
		}
		return c.Reshape(B*NH, S, D)
	}
	q3, err := flat(q)
	if err != nil {
		return nil, err
	}
	k3, err := flat(k)
	if err != nil {
		return nil, err
	}
	v3, err := flat(v)
	if err != nil {
		return nil, err
	}
	out, err := tensor.Empty(dtype.F32, []int{B * NH, S, D}, q.Device()) // every element is written
	if err != nil {
		return nil, err
	}
	kern, err := registry.Lookup(registry.Key{Op: "flash_attention_bf16", Dev: q.Device().Kind(), DType: dtype.BF16})
	if err != nil {
		return nil, err
	}
	if err := kern(&registry.Context{
		Inputs: []*tensor.Tensor{q3, k3, v3},
		Output: out,
		Attrs:  map[string]any{"scale": 1.0 / math.Sqrt(float64(D)), "causal": causal},
	}); err != nil {
		return nil, err
	}
	return out.Reshape(B, NH, S, D)
}

// FlashAttentionBF16Prior is FlashAttentionBF16's causal attention for S
// queries that follow P cached positions: q (B, NH, S, 128), k and v (B, NH, P
// + S, 128), all BF16, and query i sees the keys up to P + i. Where
// FlashAttentionBF16 runs at head dim 128.
func FlashAttentionBF16Prior(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	if q.Rank() != 4 || k.Rank() != 4 || !k.Shape().Equal(v.Shape()) || q.Dim(0) != k.Dim(0) || q.Dim(1) != k.Dim(1) ||
		q.Dim(3) != 128 || k.Dim(3) != 128 || k.Dim(2) < q.Dim(2) || q.DType() != dtype.BF16 || k.DType() != dtype.BF16 || v.DType() != dtype.BF16 {
		return nil, fmt.Errorf("FlashAttentionBF16Prior: want BF16 q (B, NH, S, 128) and k, v (B, NH, P+S, 128), got %v %v / %v %v / %v %v",
			q.Shape(), q.DType(), k.Shape(), k.DType(), v.Shape(), v.DType())
	}
	prior := k.Dim(2) - q.Dim(2)
	if prior == 0 {
		return FlashAttentionBF16(q, k, v, true)
	}
	kern, err := registry.Lookup(registry.Key{Op: "flash_attention_bf16", Dev: q.Device().Kind(), DType: dtype.BF16})
	if err != nil {
		return nil, err
	}
	in := []*tensor.Tensor{q, k, v}
	for i, t := range in {
		if !t.Device().SameAs(q.Device()) {
			return nil, fmt.Errorf("FlashAttentionBF16Prior: operand %d on %v, want %v", i, t.Device(), q.Device())
		}
		if t, err = ensureContig(t); err != nil {
			return nil, err
		}
		if in[i], err = t.Reshape(t.Dim(0)*t.Dim(1), t.Dim(2), 128); err != nil {
			return nil, err
		}
	}
	out, err := tensor.Empty(dtype.F32, in[0].Shape().Dims(), q.Device())
	if err != nil {
		return nil, err
	}
	if err := kern(&registry.Context{Inputs: in, Output: out,
		Attrs: map[string]any{"scale": 1.0 / math.Sqrt(128), "causal": true, "prior": prior}}); err != nil {
		return nil, err
	}
	return out.Reshape(q.Shape().Dims()...)
}

// FlashAttentionBF16SeqMajor is FlashAttentionBF16 on the projections'
// layout: q, k, v are (B, S, NH, D) BF16 and the result is (B, S, NH, D)
// F32, with no permute copies (the kernel strides over the heads). Without a
// causal mask k and v may be (B, Sk, NH, D) (FlashAttentionBF16CrossOK).
func FlashAttentionBF16SeqMajor(q, k, v *tensor.Tensor, causal bool) (*tensor.Tensor, error) {
	return flashBF16SeqMajor(q, k, v, causal, dtype.BF16, dtype.F32)
}

// FlashAttentionF16SeqMajor is FlashAttentionBF16SeqMajor on FP16 tensor
// cores: F16 q (B, S, NH, 64) and k, v (B, Sk, NH, 64) (Sk may differ:
// cross attention), the result (B, S, NH, 64) rounded to F16 (for an F16
// GEMM next). FP16 keeps 3 more mantissa bits than BF16 for operands of a
// known range (normalised q / k, probabilities).
func FlashAttentionF16SeqMajor(q, k, v *tensor.Tensor, causal bool) (*tensor.Tensor, error) {
	if !FlashAttentionF16OK(q, k, v) || (causal && q.Dim(1) != k.Dim(1)) {
		return nil, fmt.Errorf("FlashAttentionF16SeqMajor: want F16 q (B, S, NH, 64), k, v (B, Sk, NH, 64) on one CUDA device, got %v %v / %v %v / %v %v",
			q.Shape(), q.DType(), k.Shape(), k.DType(), v.Shape(), v.DType())
	}
	return flashBF16SeqMajor(q, k, v, causal, dtype.F16, dtype.F16)
}

// FlashAttentionF16OK reports whether FlashAttentionF16SeqMajor runs on
// these operands.
func FlashAttentionF16OK(q, k, v *tensor.Tensor) bool {
	if q.Rank() != 4 || k.Rank() != 4 || !k.Shape().Equal(v.Shape()) || q.Dim(3) != 64 || k.Dim(3) != 64 ||
		q.Dim(0) != k.Dim(0) || q.Dim(2) != k.Dim(2) {
		return false
	}
	if q.DType() != dtype.F16 || k.DType() != dtype.F16 || v.DType() != dtype.F16 ||
		!q.Device().SameAs(k.Device()) || !q.Device().SameAs(v.Device()) {
		return false
	}
	_, err := registry.Lookup(registry.Key{Op: "flash_attention_bf16", Dev: q.Device().Kind(), DType: dtype.F16})
	return err == nil
}

func flashBF16SeqMajor(q, k, v *tensor.Tensor, causal bool, inDT, outDT dtype.DType) (*tensor.Tensor, error) {
	if q.Rank() != 4 {
		return nil, fmt.Errorf("FlashAttentionBF16SeqMajor: want (B, S, NH, D), got %v", q.Shape())
	}
	// The head-major check on the permuted views: same shapes, dtype, device, kernel.
	pq, err := q.Permute(0, 2, 1, 3)
	if err != nil {
		return nil, err
	}
	pk, err := k.Permute(0, 2, 1, 3)
	if err != nil {
		return nil, err
	}
	pv, err := v.Permute(0, 2, 1, 3)
	if err != nil {
		return nil, err
	}
	if inDT == dtype.BF16 && !flashOK(pq, pk, pv, inDT) && (causal || !FlashAttentionBF16CrossOK(q, k, v)) {
		return nil, fmt.Errorf("FlashAttentionBF16SeqMajor: want (B, S, NH, 64, 128 or 256) %v q, k, v on one CUDA device, got %v %v %v, k %v", inDT, q.Shape(), q.DType(), q.Device(), k.Shape())
	}
	var in [3]*tensor.Tensor
	for i, t := range []*tensor.Tensor{q, k, v} {
		if in[i], err = ensureContig(t); err != nil {
			return nil, err
		}
	}
	out, err := tensor.Empty(outDT, q.Shape().Dims(), q.Device())
	if err != nil {
		return nil, err
	}
	kern, err := registry.Lookup(registry.Key{Op: "flash_attention_bf16", Dev: q.Device().Kind(), DType: inDT})
	if err != nil {
		return nil, err
	}
	if err := kern(&registry.Context{
		Inputs: in[:],
		Output: out,
		Attrs:  map[string]any{"scale": 1.0 / math.Sqrt(float64(q.Dim(3))), "causal": causal, "seq_major": true},
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// FlashAttentionBF16OK reports whether FlashAttentionBF16 runs on these
// operands: rank-4 BF16 tensors of one shape with head dim 64, 128 or 256, on a device
// with the kernel.
func FlashAttentionBF16OK(q, k, v *tensor.Tensor) bool { return flashOK(q, k, v, dtype.BF16) }

// FlashAttentionBF16CrossOK reports whether FlashAttentionBF16SeqMajor takes
// these (B, S, NH, D) operands without a causal mask, where k and v may have
// another number of rows than q (a cached prefix in front of q's own).
func FlashAttentionBF16CrossOK(q, k, v *tensor.Tensor) bool {
	if q.Rank() != 4 || k.Rank() != 4 || !k.Shape().Equal(v.Shape()) || q.Dim(0) != k.Dim(0) || k.Dim(1) == 0 {
		return false
	}
	kq, err := k.Narrow(1, 0, 1)
	if err != nil {
		return false
	}
	q1, err := q.Narrow(1, 0, min(1, q.Dim(1)))
	return err == nil && flashOK(q1, kq, kq, dtype.BF16) && v.DType() == dtype.BF16 && v.Device().SameAs(q.Device())
}

func flashOK(q, k, v *tensor.Tensor, dt dtype.DType) bool {
	if q.Rank() != 4 || !q.Shape().Equal(k.Shape()) || !q.Shape().Equal(v.Shape()) || (q.Dim(3) != 64 && q.Dim(3) != 128 && q.Dim(3) != 256) {
		return false
	}
	if q.DType() != dt || k.DType() != dt || v.DType() != dt {
		return false
	}
	if !q.Device().SameAs(k.Device()) || !q.Device().SameAs(v.Device()) {
		return false
	}
	_, err := registry.Lookup(registry.Key{Op: "flash_attention_bf16", Dev: q.Device().Kind(), DType: dt})
	return err == nil
}

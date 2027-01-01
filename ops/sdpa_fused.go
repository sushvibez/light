package ops

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/simd"
	"github.com/sushvibez/light/tensor"
)

// SDPAFusedOK reports whether SDPAFused applies: F32 (B, NH, Sq, D) q and
// (B, NH, Sk, D) k, v on the CPU with the AVX2 or NEON kernels, D and Sk
// at least 8 (where it gives the bits of the materialised path, see
// SDPAFused).
func SDPAFusedOK(q, k, v *tensor.Tensor) bool {
	if q.Rank() != 4 || k.Rank() != 4 || !k.Shape().Equal(v.Shape()) {
		return false
	}
	if q.Device().Kind() != device.KindCPU || !q.Device().SameAs(k.Device()) || !q.Device().SameAs(v.Device()) {
		return false
	}
	if q.DType() != dtype.F32 || k.DType() != dtype.F32 || v.DType() != dtype.F32 || !(simd.Accelerated() || simd.NEON()) {
		return false
	}
	if q.Dim(0) != k.Dim(0) || q.Dim(1) != k.Dim(1) || q.Dim(3) != k.Dim(3) || q.Dim(3) < 8 || k.Dim(2) < 8 {
		return false
	}
	_, err := registry.Lookup(registry.Key{Op: "sdpa_fused", Dev: device.KindCPU, DType: dtype.F32})
	return err == nil
}

// SDPAFused is softmax(scale·q·kᵀ + mask)·v on the CPU (mul false skips the
// scale) in query blocks that stay in cache, without the (B·NH, Sq, Sk)
// score tensor. mask (nil for none) is F32 and broadcasts to (B, NH, Sq,
// Sk). The result, (B, NH, Sq, D), has the bits of the materialised
// MatMul / Mul / Add / Softmax / MatMul chain (nn.SDPA's generic path).
// Inference only (no autograd).
func SDPAFused(q, k, v, mask *tensor.Tensor, scale float32, mul bool) (*tensor.Tensor, error) {
	if !SDPAFusedOK(q, k, v) {
		return nil, fmt.Errorf("SDPAFused: want F32 (B, NH, S, D >= 8) CPU q, k, v with AVX2 or NEON, got %v %v %v", q.Shape(), k.Shape(), v.Shape())
	}
	B, NH, Sq, D, Sk := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3), k.Dim(2)
	flat := func(t *tensor.Tensor, S int) (*tensor.Tensor, error) {
		c, err := ensureContig(t)
		if err != nil {
			return nil, err
		}
		return c.Reshape(B*NH, S, D)
	}
	q3, err := flat(q, Sq)
	if err != nil {
		return nil, err
	}
	k3, err := flat(k, Sk)
	if err != nil {
		return nil, err
	}
	v3, err := flat(v, Sk)
	if err != nil {
		return nil, err
	}
	in := []*tensor.Tensor{q3, k3, v3}
	if mask != nil {
		if mask.DType() != dtype.F32 || !mask.Device().SameAs(q.Device()) || mask.Rank() > 4 {
			return nil, fmt.Errorf("SDPAFused: mask %v %v on %v", mask.Shape(), mask.DType(), mask.Device())
		}
		m, err := ensureContig(mask)
		if err != nil {
			return nil, err
		}
		dims := m.Shape().Dims()
		for len(dims) < 4 {
			dims = append([]int{1}, dims...)
		}
		if m, err = m.Reshape(dims...); err != nil {
			return nil, err
		}
		if m, err = m.Expand(B, NH, Sq, Sk); err != nil {
			return nil, fmt.Errorf("SDPAFused: mask %v not broadcastable to (%d, %d, %d, %d): %w", mask.Shape(), B, NH, Sq, Sk, err)
		}
		in = append(in, m)
	}
	out, err := tensor.Empty(dtype.F32, []int{B * NH, Sq, D}, q.Device())
	if err != nil {
		return nil, err
	}
	kern, err := registry.Lookup(registry.Key{Op: "sdpa_fused", Dev: device.KindCPU, DType: dtype.F32})
	if err != nil {
		return nil, err
	}
	if err := kern(&registry.Context{Inputs: in, Output: out, Attrs: map[string]any{"heads": NH, "scale": scale, "mul": mul}}); err != nil {
		return nil, err
	}
	return out.Reshape(B, NH, Sq, D)
}

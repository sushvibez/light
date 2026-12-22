package ops

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// RowLN is a LayerNorm (Gamma, Beta of K) RowLinearF32 applies to its input.
type RowLN struct {
	Gamma, Beta *tensor.Tensor
	Eps         float64
}

// RowLinearF32 runs one row of a decode step through up to four linears at
// F32 in a single launch (CUDA; the same ops one by one elsewhere): h = x +
// r (r may be nil), y_i = LN(h) · w_iᵀ (ln may be nil; w_i (N_i, K), no
// bias), each through erf-GELU with gelu set. x and r hold K values;
// returns h (x itself without r) and the y_i, each (1, N_i).
func RowLinearF32(x, r *tensor.Tensor, ln *RowLN, ws []*tensor.Tensor, gelu bool) (*tensor.Tensor, []*tensor.Tensor, error) {
	return RowLinearF32Into(nil, nil, x, r, ln, ws, gelu)
}

// RowLinearF32Into is RowLinearF32 with the fused kernel writing h and the
// y_i into the caller's contiguous F32 buffers of K and N_i values, none of
// them x or r (nil: new tensors). Use what it returns: h is x without r, and
// the composed path returns tensors of its own.
func RowLinearF32Into(hb *tensor.Tensor, ybs []*tensor.Tensor, x, r *tensor.Tensor, ln *RowLN, ws []*tensor.Tensor, gelu bool) (*tensor.Tensor, []*tensor.Tensor, error) {
	K := x.NumElements()
	if ybs != nil && len(ybs) != len(ws) {
		return nil, nil, fmt.Errorf("RowLinearF32Into: %d outputs for %d weights", len(ybs), len(ws))
	}
	buf := func(b *tensor.Tensor, n int) (*tensor.Tensor, error) {
		if b == nil {
			return tensor.Empty(dtype.F32, []int{1, n}, x.Device())
		}
		if b.DType() != dtype.F32 || !b.IsContiguous() || b.NumElements() != n || b.Storage() == x.Storage() ||
			(r != nil && b.Storage() == r.Storage()) {
			return nil, fmt.Errorf("RowLinearF32Into: output %v %v, want %d contiguous F32 values apart from the inputs", b.DType(), b.Shape(), n)
		}
		return b, nil
	}
	in := []*tensor.Tensor{x, r, nil, nil}
	eps := 0.0
	if ln != nil {
		in[2], in[3], eps = ln.Gamma, ln.Beta, ln.Eps
	}
	for i, t := range in {
		if t == nil {
			continue
		}
		if t.DType() != dtype.F32 || t.NumElements() != K || !t.IsContiguous() || !t.Device().SameAs(x.Device()) {
			return nil, nil, fmt.Errorf("RowLinearF32: input %d is %v %v, want %d contiguous F32 values", i, t.DType(), t.Shape(), K)
		}
	}
	if len(ws) == 0 {
		return nil, nil, fmt.Errorf("RowLinearF32: no weights")
	}
	for i, w := range ws {
		if w.Rank() != 2 || w.Dim(1) != K || w.DType() != dtype.F32 || !w.IsContiguous() || !w.Device().SameAs(x.Device()) {
			return nil, nil, fmt.Errorf("RowLinearF32: weight %d is %v %v, want contiguous F32 (N, %d)", i, w.DType(), w.Shape(), K)
		}
	}
	outs := make([]*tensor.Tensor, len(ws))
	kern, lerr := registry.Lookup(registry.Key{Op: "row_gemv", Dev: x.Device().Kind(), DType: dtype.F32})
	if lerr == nil && rowKernelOK(K, len(ws)) {
		var err error
		h := x
		at := map[string]any{"outs": outs, "eps": eps, "gelu": gelu}
		if r != nil {
			if h, err = buf(hb, K); err != nil {
				return nil, nil, err
			}
			at["xout"] = h
		}
		for i, w := range ws {
			var b *tensor.Tensor
			if ybs != nil {
				b = ybs[i]
			}
			if outs[i], err = buf(b, w.Dim(0)); err != nil {
				return nil, nil, err
			}
		}
		return h, outs, kern(&registry.Context{Inputs: append(in, ws...), Attrs: at})
	}
	h, err := x.Reshape(1, K)
	if err != nil {
		return nil, nil, err
	}
	if r != nil {
		if r, err = r.Reshape(1, K); err != nil {
			return nil, nil, err
		}
		if h, err = Add(h, r); err != nil {
			return nil, nil, err
		}
	}
	n := h
	if ln != nil {
		if n, err = LayerNorm(h, ln.Gamma, ln.Beta, ln.Eps); err != nil {
			return nil, nil, err
		}
	}
	for i, w := range ws {
		wT, err := w.Transpose(0, 1)
		if err != nil {
			return nil, nil, err
		}
		if outs[i], err = MatMul(n, wT); err != nil {
			return nil, nil, err
		}
		if gelu {
			if outs[i], err = GeluErf(outs[i]); err != nil {
				return nil, nil, err
			}
		}
	}
	return h, outs, nil
}

// rowKernelOK mirrors row_gemv_f32's limits: K a multiple of 4 within 48 KB
// of shared memory, at most four weights.
func rowKernelOK(K, nseg int) bool { return K%4 == 0 && (K+8)*4 <= 48*1024 && nseg <= 4 }

// RowLinearF32OK reports whether the fused kernel runs on dev for rows of K.
func RowLinearF32OK(dev device.Device, K int) bool {
	_, err := registry.Lookup(registry.Key{Op: "row_gemv", Dev: dev.Kind(), DType: dtype.F32})
	return err == nil && rowKernelOK(K, 1)
}

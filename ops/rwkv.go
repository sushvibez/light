package ops

import (
	"fmt"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// WKV is the RWKV v5 (Eagle) / v6 (Finch) time-mix operator, multi-head
// linear attention with a per-channel decay. Per batch and head, with the
// state s (HeadSize x HeadSize, rows indexed by the key channel j, columns
// by the value channel i) and for each token t:
//
//	y_t[i] = sum_j r_t[j] (u[j] k_t[j] v_t[i] + s[j, i])
//	s[j, i] <- exp(-exp(w_t[j])) s[j, i] + k_t[j] v_t[i]
//
// which is BlinkDL's wkv5 / wkv6 CUDA kernels (and ChatRWKV's RNN mode).
// v6 passes w per token (time_decay plus its LoRA, (B, T, C)); v5 passes
// the static time_decay (C,). Everything is F32; the state carries between
// calls, so a sequence can be fed in pieces.
type WKV struct {
	Heads, HeadSize int
}

// Forward runs the recurrence. r, k, v (B, T, C) with C = Heads·HeadSize;
// w (B, T, C) or (C,); u (C,) is time_first (time_faaaa); state
// (B, Heads, HeadSize, HeadSize) or nil for zeros. It returns y (B, T, C)
// and the final state; inPlace (one token) writes it over state.
func (o WKV) Forward(r, k, v, w, u, state *tensor.Tensor, inPlace bool) (y, final *tensor.Tensor, err error) {
	const op = "WKV"
	H, N := o.Heads, o.HeadSize
	if H <= 0 || N <= 0 {
		return nil, nil, fmt.Errorf("%s: invalid shape %+v", op, o)
	}
	if r == nil || r.Rank() != 3 || r.Dim(2) != H*N {
		return nil, nil, fmt.Errorf("%s: r must be (B, T, %d)", op, H*N)
	}
	B, T, C, dev := r.Dim(0), r.Dim(1), H*N, r.Device()
	in := func(name string, t *tensor.Tensor, dims ...int) (*tensor.Tensor, error) {
		if t != nil && t.DType() != dtype.F32 {
			var err error
			if t, err = Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
		return mamba2In(op, name, t, dev, dims...)
	}
	ins := make([]*tensor.Tensor, 5)
	for i, t := range []*tensor.Tensor{r, k, v} {
		if ins[i], err = in([]string{"r", "k", "v"}[i], t, B, T, C); err != nil {
			return nil, nil, err
		}
	}
	static := w != nil && w.Rank() == 1
	if static {
		ins[3], err = in("w", w, C)
	} else {
		ins[3], err = in("w", w, B, T, C)
	}
	if err != nil {
		return nil, nil, err
	}
	if ins[4], err = in("u", u, C); err != nil {
		return nil, nil, err
	}
	kern, err := registry.Lookup(registry.Key{Op: "rwkv_wkv", Dev: dev.Kind(), DType: dtype.F32})
	if err != nil {
		return nil, nil, err
	}
	inPlace = inPlace && T == 1
	st, final, err := mamba2State(op, state, dev, inPlace, B, H, N, N)
	if err != nil {
		return nil, nil, err
	}
	if y, err = tensor.Empty(dtype.F32, []int{B, T, C}, dev); err != nil {
		return nil, nil, err
	}
	if err := kern(&registry.Context{Inputs: append(ins, st, final), Output: y, Attrs: map[string]any{"heads": H, "static": static}}); err != nil {
		return nil, nil, err
	}
	final, err = keepInPlace(state, final, inPlace)
	return y, final, err
}

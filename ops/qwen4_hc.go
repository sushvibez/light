package ops

import (
	"fmt"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Qwen4's hyper-connections in a few launches (models/qwen4.go mixStreams and
// injectStreams; CUDA only, src/qwen4_hc.cu). Activations are F32 or BF16,
// and every value is rounded to their dtype where the separate ops round it.

// HCAvailable reports whether HCNorm, HCGate, HCMix and HCInject run on x's
// device at its dtype.
func HCAvailable(x *tensor.Tensor) bool {
	if x.DType() != dtype.F32 && x.DType() != dtype.BF16 {
		return false
	}
	_, err := registry.Lookup(registry.Key{Op: "hc_inject", Dev: x.Device().Kind(), DType: x.DType()})
	return err == nil
}

func hcKernel(op string, x *tensor.Tensor) (registry.Kernel, error) {
	k, err := registry.Lookup(registry.Key{Op: op, Dev: x.Device().Kind(), DType: x.DType()})
	if err != nil {
		return nil, fmt.Errorf("%s: no kernel for %v on %v", op, x.DType(), x.Device())
	}
	return k, nil
}

// HCNorm is the RMSNorm of each of the S streams of x (…, S·D) by itself, in
// F32, times w (S, D) F32: n (…, S, D) F32, and flat, n at x's dtype as (…,
// S·D).
func HCNorm(x, w *tensor.Tensor, S int, eps float64) (n, flat *tensor.Tensor, err error) {
	W := x.Dim(-1)
	if S <= 0 || W%S != 0 || w.DType() != dtype.F32 || w.NumElements() != W {
		return nil, nil, fmt.Errorf("HCNorm: x %v in %d streams, w %v %v", x.Shape(), S, w.DType(), w.Shape())
	}
	k, err := hcKernel("hc_norm", x)
	if err != nil {
		return nil, nil, err
	}
	if x, err = ensureContig(x); err != nil {
		return nil, nil, err
	}
	if w, err = ensureContig(w); err != nil {
		return nil, nil, err
	}
	lead := x.Shape().Dims()[:x.Rank()-1]
	if n, err = tensor.Empty(dtype.F32, append(append([]int{}, lead...), S, W/S), x.Device()); err != nil {
		return nil, nil, err
	}
	if flat, err = tensor.Empty(x.DType(), x.Shape().Dims(), x.Device()); err != nil {
		return nil, nil, err
	}
	err = k(&registry.Context{Inputs: []*tensor.Tensor{x, w, n}, Output: flat, Attrs: map[string]any{"S": S, "D": W / S, "eps": eps}})
	return n, flat, err
}

// HCGate is silu(x · scale), x · scale rounded to x's dtype first.
func HCGate(x *tensor.Tensor, scale float64) (*tensor.Tensor, error) {
	k, err := hcKernel("hc_gate", x)
	if err != nil {
		return nil, err
	}
	if x, err = ensureContig(x); err != nil {
		return nil, err
	}
	y, err := tensor.Empty(x.DType(), x.Shape().Dims(), x.Device())
	if err != nil {
		return nil, err
	}
	return y, k(&registry.Context{Inputs: []*tensor.Tensor{x}, Output: y, Attrs: map[string]any{"scale": scale}})
}

// HCMix is the mean over the S streams of sigmoid(up) · n, up (…, S·D) at the
// activation dtype and n (…, S, D) F32, as (…, D) at up's dtype; with inj (…,
// S) also the streams' weights 2 · sigmoid(inj · scale), (…, S) (nil without
// inj). scale is 1/S, as the mean's.
func HCMix(up, n, inj *tensor.Tensor, S int) (out, w *tensor.Tensor, err error) {
	W := up.Dim(-1)
	if S <= 0 || W%S != 0 || n.DType() != dtype.F32 || n.NumElements() != up.NumElements() ||
		inj != nil && (inj.DType() != up.DType() || inj.NumElements()*W != up.NumElements()*S) {
		return nil, nil, fmt.Errorf("HCMix: up %v %v, n %v %v in %d streams", up.DType(), up.Shape(), n.DType(), n.Shape(), S)
	}
	k, err := hcKernel("hc_mix", up)
	if err != nil {
		return nil, nil, err
	}
	if up, err = ensureContig(up); err != nil {
		return nil, nil, err
	}
	if n, err = ensureContig(n); err != nil {
		return nil, nil, err
	}
	lead := up.Shape().Dims()[:up.Rank()-1]
	if out, err = tensor.Empty(up.DType(), append(append([]int{}, lead...), W/S), up.Device()); err != nil {
		return nil, nil, err
	}
	in := []*tensor.Tensor{up, n}
	if inj != nil {
		if inj, err = ensureContig(inj); err != nil {
			return nil, nil, err
		}
		if w, err = tensor.Empty(up.DType(), append(append([]int{}, lead...), S), up.Device()); err != nil {
			return nil, nil, err
		}
		in = append(in, inj, w)
	}
	err = k(&registry.Context{Inputs: in, Output: out, Attrs: map[string]any{"S": S, "D": W / S, "scale": 1 / float64(S)}})
	return out, w, err
}

// HCInject is the streams h (…, S·D) plus x (…, D) times each stream's weight
// w (…, S), the product rounded to h's dtype first; all three at one dtype.
func HCInject(h, x, w *tensor.Tensor, S int) (*tensor.Tensor, error) {
	W := h.Dim(-1)
	if S <= 0 || W%S != 0 || x.DType() != h.DType() || w.DType() != h.DType() ||
		x.NumElements()*S != h.NumElements() || w.NumElements()*W != h.NumElements()*S {
		return nil, fmt.Errorf("HCInject: h %v %v, x %v %v, w %v %v in %d streams", h.DType(), h.Shape(), x.DType(), x.Shape(), w.DType(), w.Shape(), S)
	}
	k, err := hcKernel("hc_inject", h)
	if err != nil {
		return nil, err
	}
	ts := []*tensor.Tensor{h, x, w}
	for i := range ts {
		if ts[i], err = ensureContig(ts[i]); err != nil {
			return nil, err
		}
	}
	out, err := tensor.Empty(h.DType(), h.Shape().Dims(), h.Device())
	if err != nil {
		return nil, err
	}
	return out, k(&registry.Context{Inputs: ts, Output: out, Attrs: map[string]any{"S": S, "D": W / S}})
}

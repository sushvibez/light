package ops

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Fused kernels for LTX-2's DiT blocks on CUDA (kernels/cuda/src/ltx.cu);
// the gated residual, RMSNorm and modulation are H3ResRMS.

// LTXFusedOn reports whether the fused LTX-2 kernels (and H3ResRMS) are
// registered for dev.
func LTXFusedOn(dev device.Device) bool {
	_, err := registry.Lookup(registry.Key{Op: "ltx_qk", Dev: dev.Kind(), DType: dtype.BF16})
	return err == nil && H3FusedOn(dev)
}

// LTXQK is q or k from its projection y (rows, H·Dh) F32: RMSNorm over the
// whole row (eps) times w (H·Dh, F32), then with tables cos / sin (S, H,
// Dh/2 values, F32; row r takes table row r mod S) LTX's split RoPE per
// head: halves (a, b) → (a·cos − b·sin, b·cos + a·sin). Returns (rows, H·Dh)
// BF16.
func LTXQK(y, w, cos, sin *tensor.Tensor, heads int, eps float64) (*tensor.Tensor, error) {
	if y.Rank() != 2 || heads <= 0 || y.Dim(1)%heads != 0 || (y.Dim(1)/heads)%2 != 0 {
		return nil, fmt.Errorf("LTXQK: y %v with %d heads", y.Shape(), heads)
	}
	rows, cols := y.Dim(0), y.Dim(1)
	dh := cols / heads
	if !packed(y, dtype.F32, rows*cols) || !packed(w, dtype.F32, cols) {
		return nil, fmt.Errorf("LTXQK: want contiguous F32 y and w (%d), got %v %v, %v %v", cols, y.DType(), y.Shape(), w.DType(), w.Shape())
	}
	S := 0
	if cos != nil {
		S = cos.NumElements() / (cols / 2)
		if S == 0 || S*cols/2 != cos.NumElements() || !packed(cos, dtype.F32, cos.NumElements()) ||
			!packed(sin, dtype.F32, cos.NumElements()) || rows%S != 0 {
			return nil, fmt.Errorf("LTXQK: tables %v / %v for %d rows of %d", cos.Shape(), sin.Shape(), rows, cols)
		}
	}
	out, err := tensor.Empty(dtype.BF16, []int{rows, cols}, y.Device())
	if err != nil {
		return nil, err
	}
	k, err := registry.Lookup(registry.Key{Op: "ltx_qk", Dev: y.Device().Kind(), DType: dtype.BF16})
	if err != nil {
		return nil, err
	}
	return out, k(&registry.Context{Inputs: []*tensor.Tensor{y, w, cos, sin}, Output: out,
		Attrs: map[string]any{"heads": heads, "dh": dh, "s": S, "eps": eps}})
}

// LTXGate is o (rows, H, Dh) F32 times its per-head gate 2·sigmoid(l), l
// (rows, H) F32, rounded to BF16 (rows, H·Dh).
func LTXGate(o, l *tensor.Tensor) (*tensor.Tensor, error) {
	n := o.NumElements()
	if l.NumElements() == 0 || n%l.NumElements() != 0 || !packed(o, dtype.F32, n) || !packed(l, dtype.F32, l.NumElements()) {
		return nil, fmt.Errorf("LTXGate: o %v %v, logits %v %v", o.DType(), o.Shape(), l.DType(), l.Shape())
	}
	out, err := tensor.Empty(dtype.BF16, o.Shape().Dims(), o.Device())
	if err != nil {
		return nil, err
	}
	k, err := registry.Lookup(registry.Key{Op: "ltx_gate", Dev: o.Device().Kind(), DType: dtype.BF16})
	if err != nil {
		return nil, err
	}
	return out, k(&registry.Context{Inputs: []*tensor.Tensor{o, l}, Output: out, Attrs: map[string]any{"dh": n / l.NumElements()}})
}

// GeluToBF16 is the tanh-approximation GELU of x (F32) rounded to BF16.
func GeluToBF16(x *tensor.Tensor) (*tensor.Tensor, error) {
	if !packed(x, dtype.F32, x.NumElements()) {
		return nil, fmt.Errorf("GeluToBF16: want contiguous F32, got %v %v", x.DType(), x.Shape())
	}
	out, err := tensor.Empty(dtype.BF16, x.Shape().Dims(), x.Device())
	if err != nil {
		return nil, err
	}
	k, err := registry.Lookup(registry.Key{Op: "gelu_to_bf16", Dev: x.Device().Kind(), DType: dtype.BF16})
	if err != nil {
		return nil, err
	}
	return out, k(&registry.Context{Inputs: []*tensor.Tensor{x}, Output: out})
}

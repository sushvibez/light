package ops

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// NAOptions configure NeighborhoodAttention3D per axis (T, H, W), with
// NATTEN's semantics (na3d):
//
//   - Kernel: the window length along the axis (1 = the query's own
//     position only).
//   - Dilation: the window takes every Dilation-th position, staying inside
//     the query's residue class (positions ≡ i mod Dilation); 0 means 1.
//   - Causal: the window is the query and up to Kernel−1 positions before
//     it (fewer at the start). Otherwise the window is centred on the query
//     where it fits and shifted inward at the borders — not truncated — so
//     it always holds Kernel positions; that needs at least Kernel positions
//     in each residue class (length ≥ Kernel·Dilation).
//
// Scale multiplies q·k (0 means 1/√head_dim).
type NAOptions struct {
	Kernel   [3]int
	Dilation [3]int
	Causal   [3]bool
	Scale    float32
}

// NAWindow is the window along one axis of length n for query position i:
// the first position, the count and the stride (NATTEN's window start for
// the non-causal case: clamp(i' − ⌊K/2⌋, 0, n' − K) in the query's residue
// class, i' = ⌊i/d⌋, n' its size; causal: max(i' − K + 1, 0) through i').
func NAWindow(i, n, kernel, dilation int, causal bool) (start, count, stride int) {
	d := max(dilation, 1)
	g, ig := i%d, i/d
	ng := (n - g + d - 1) / d // positions in the residue class
	var s int
	if causal {
		s = max(ig-kernel+1, 0)
		return g + s*d, ig - s + 1, d
	}
	s = min(max(ig-kernel/2, 0), ng-kernel)
	return g + s*d, kernel, d
}

// NeighborhoodAttention3D is NATTEN's na3d: each query of q (B, T, H, W,
// heads, head_dim) attends to the keys of k and values of v (same shape) in
// its 3-D neighbourhood (see NAOptions), softmax over the window. F32 in
// and out (other dtypes are cast); the CPU and WebGPU have kernels, other
// devices run it on the CPU.
func NeighborhoodAttention3D(q, k, v *tensor.Tensor, o NAOptions) (*tensor.Tensor, error) {
	const op = "NeighborhoodAttention3D"
	if q.Rank() != 6 || !q.Shape().Equal(k.Shape()) || !q.Shape().Equal(v.Shape()) {
		return nil, fmt.Errorf("%s: q, k, v must be (B, T, H, W, heads, head_dim) alike, got %v %v %v", op, q.Shape(), k.Shape(), v.Shape())
	}
	dims := [3]int{q.Dim(1), q.Dim(2), q.Dim(3)}
	for a := range 3 {
		if o.Dilation[a] <= 0 {
			o.Dilation[a] = 1
		}
		K, d := o.Kernel[a], o.Dilation[a]
		if K < 1 {
			return nil, fmt.Errorf("%s: kernel %v", op, o.Kernel)
		}
		if !o.Causal[a] && K%2 == 0 {
			return nil, fmt.Errorf("%s: kernel %v: a non-causal axis needs an odd kernel (as NATTEN's window rule)", op, o.Kernel)
		}
		if !o.Causal[a] && K*d > dims[a] {
			return nil, fmt.Errorf("%s: axis %d of length %d is shorter than kernel %d x dilation %d", op, a, dims[a], K, d)
		}
	}
	if o.Scale == 0 {
		o.Scale = float32(1 / math.Sqrt(float64(q.Dim(5))))
	}
	dev := q.Device()
	kern, err := registry.Lookup(registry.Key{Op: "neighborhood_attn3d", Dev: dev.Kind(), DType: dtype.F32})
	run := dev
	if err != nil {
		if kern, err = registry.Lookup(registry.Key{Op: "neighborhood_attn3d", Dev: device.KindCPU, DType: dtype.F32}); err != nil {
			return nil, err
		}
		run = device.CPU()
	}
	ins := []*tensor.Tensor{q, k, v}
	for i, t := range ins {
		if t.DType() != dtype.F32 {
			if t, err = Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
		if !t.Device().SameAs(run) {
			if t, err = t.To(run); err != nil {
				return nil, err
			}
		}
		if ins[i], err = ensureContig(t); err != nil {
			return nil, err
		}
	}
	out, err := tensor.Empty(dtype.F32, q.Shape().Dims(), run)
	if err != nil {
		return nil, err
	}
	attrs := map[string]any{"kernel": o.Kernel, "dilation": o.Dilation, "causal": o.Causal, "scale": o.Scale}
	if err := kern(&registry.Context{Inputs: ins, Output: out, Attrs: attrs}); err != nil {
		return nil, err
	}
	if !run.SameAs(dev) {
		return out.To(dev)
	}
	return out, nil
}

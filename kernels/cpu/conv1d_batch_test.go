package cpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// conv1dF32 over a batch of short items (the batched matmul) gives the bits
// of the items run one at a time, with and without bias, padded and strided.
func TestConv1dBatchedMatchesItems(t *testing.T) {
	rng := rand.New(rand.NewPCG(15, 16))
	mk := func(dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		x, err := tensor.New(v, dims, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	for _, c := range []struct{ N, Cin, L, Cout, k, stride, pad int }{{7, 40, 50, 96, 3, 1, 1}, {5, 33, 61, 70, 4, 2, 0}, {3, 64, 30, 64, 1, 1, 0}} {
		x, w, b := mk(c.N, c.Cin, c.L), mk(c.Cout, c.Cin, c.k), mk(c.Cout)
		Lout := (c.L+2*c.pad-c.k)/c.stride + 1
		attrs := map[string]any{"stride": c.stride, "padding": c.pad}
		for _, bias := range []*tensor.Tensor{nil, b} {
			ins := []*tensor.Tensor{x, w}
			if bias != nil {
				ins = append(ins, bias)
			}
			out, _ := tensor.Empty(x.DType(), []int{c.N, c.Cout, Lout}, device.CPU())
			if err := conv1dF32(&registry.Context{Inputs: ins, Output: out, Attrs: attrs}); err != nil {
				t.Fatal(err)
			}
			got := tensor.MustSlice[float32](out)
			for n := range c.N {
				xn, _ := x.Narrow(0, n, 1)
				xn, _ = xn.Contiguous()
				one, _ := tensor.Empty(x.DType(), []int{1, c.Cout, Lout}, device.CPU())
				ins1 := append([]*tensor.Tensor{xn}, ins[1:]...)
				if err := conv1dF32(&registry.Context{Inputs: ins1, Output: one, Attrs: attrs}); err != nil {
					t.Fatal(err)
				}
				want := tensor.MustSlice[float32](one)
				for i, v := range want {
					if g := got[n*c.Cout*Lout+i]; math.Float32bits(g) != math.Float32bits(v) {
						t.Fatalf("%+v bias=%v item %d [%d]: batched %g, alone %g", c, bias != nil, n, i, g, v)
					}
				}
			}
		}
	}
}

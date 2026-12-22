package ops_test

import (
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Im2Col1d = the k dilated taps of x zero-padded by pad, gathered with
// Pad + Narrow + Concat (exactly, CPU and WebGPU), for odd shapes, a
// column window that starts inside the input and one that reaches the
// padding on both sides.
func TestIm2Col1d(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, c := range []struct{ C, L, k, dil, pad, start, n int }{
		{3, 17, 3, 1, 1, 0, 17}, {5, 40, 7, 3, 9, 4, 20}, {2, 9, 11, 1, 5, 0, 9}, {4, 33, 3, 5, 5, 30, 3},
	} {
		v := make([]float32, c.C*c.L)
		for i := range v {
			v[i] = rng.Float32()*2 - 1
		}
		for _, dev := range devs {
			x, err := tensor.New(v, []int{1, c.C, c.L}, dev)
			if err != nil {
				t.Fatal(err)
			}
			got, err := ops.Im2Col1d(x, c.k, c.dil, c.pad, c.start, c.n)
			if err != nil {
				t.Fatal(err)
			}
			xp, err := ops.Pad(x, 2, c.pad, c.pad)
			if err != nil {
				t.Fatal(err)
			}
			parts := make([]*tensor.Tensor, c.k)
			for j := range parts {
				if parts[j], err = xp.Narrow(2, c.start+j*c.dil, c.n); err != nil {
					t.Fatal(err)
				}
			}
			want, err := ops.Concat(parts, 1)
			if err != nil {
				t.Fatal(err)
			}
			g, _ := got.To(device.CPU())
			w, _ := want.To(device.CPU())
			w, _ = w.Contiguous()
			gs, ws := tensor.MustSlice[float32](g), tensor.MustSlice[float32](w)
			if len(gs) != len(ws) {
				t.Fatalf("%v %+v: %d values, want %d", dev, c, len(gs), len(ws))
			}
			for i := range gs {
				if gs[i] != ws[i] {
					t.Fatalf("%v %+v: element %d: %g, want %g", dev, c, i, gs[i], ws[i])
				}
			}
		}
	}
}

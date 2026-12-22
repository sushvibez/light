//go:build !nocuda && cgo

package ops_test

import (
	"testing"

	"github.com/sushvibez/light/device"
	_ "github.com/sushvibez/light/kernels/cuda"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestCUDAIm2Col1dParity: ops.Im2Col1d on CUDA equals the CPU kernel
// exactly (a gather), for (C, L) and (1, C, L) inputs, with dilation,
// padding on both sides and a start offset.
func TestCUDAIm2Col1dParity(t *testing.T) {
	gpu, err := device.CUDA(0)
	if err != nil {
		t.Skipf("no CUDA: %v", err)
	}
	for _, c := range []struct {
		shape                 []int
		k, dil, pad, start, n int
	}{
		{[]int{3, 17}, 3, 1, 1, 0, 17},
		{[]int{1, 5, 40}, 4, 2, 3, 2, 30},
		{[]int{7, 9}, 5, 3, 6, 0, 12},
		{[]int{2, 300}, 1, 1, 0, 5, 250},
	} {
		size := 1
		for _, d := range c.shape {
			size *= d
		}
		data := make([]float32, size)
		for i := range data {
			data[i] = float32(i%23) - 11.5
		}
		x, err := tensor.New(data, c.shape, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		want, err := ops.Im2Col1d(x, c.k, c.dil, c.pad, c.start, c.n)
		if err != nil {
			t.Fatal(err)
		}
		xg, err := x.To(gpu)
		if err != nil {
			t.Fatal(err)
		}
		got, err := ops.Im2Col1d(xg, c.k, c.dil, c.pad, c.start, c.n)
		if err != nil {
			t.Fatal(err)
		}
		gc, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		w, g := tensor.MustSlice[float32](want), tensor.MustSlice[float32](gc)
		if len(w) != len(g) {
			t.Fatalf("%v: %d values, want %d", c.shape, len(g), len(w))
		}
		for i := range w {
			if w[i] != g[i] {
				t.Fatalf("%v k %d dil %d pad %d start %d: [%d] = %g, want %g", c.shape, c.k, c.dil, c.pad, c.start, i, g[i], w[i])
			}
		}
	}
}

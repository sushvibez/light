//go:build !nocuda && cgo

package ops_test

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/kernels/cuda"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestCUDAConvTransposeTiledEqualsNaive: the tiled F32 transposed
// convolution gives the one-thread-per-output kernel's result bit for bit,
// on ACE Music's decoder strides and kernels (and output padding, a channel
// count that is not a multiple of the chunk, no bias, two images, tiles cut
// at the edges).
func TestCUDAConvTransposeTiledEqualsNaive(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	gpu, err := device.CUDA(0)
	if err != nil {
		t.Skip(err)
	}
	rng := rand.New(rand.NewPCG(5, 6))
	rnd := func(dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		x, err := tensor.New(v, dims, gpu)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	for _, c := range []struct {
		n, cin, cout, h, w, kh, kw, sh, sw, ph, pw, oph, opw int
		bias                                                 bool
	}{
		{1, 64, 64, 16, 8, 4, 4, 2, 2, 1, 1, 0, 0, true},   // decoder_stream.0
		{1, 96, 48, 20, 12, 3, 4, 1, 2, 1, 1, 0, 0, true},  // stride (1, 2)
		{2, 37, 130, 9, 11, 3, 8, 1, 4, 1, 2, 0, 0, false}, // stride (1, 4), ragged
		{1, 20, 20, 7, 5, 3, 3, 1, 1, 1, 1, 0, 0, true},    // pre_split_block
		{1, 5, 3, 6, 7, 3, 3, 2, 2, 1, 1, 1, 1, true},      // output padding
	} {
		x := rnd(c.n, c.cin, c.h, c.w)
		w := rnd(c.cin, c.cout, c.kh, c.kw)
		var b *tensor.Tensor
		if c.bias {
			b = rnd(c.cout)
		}
		o := ops.ConvTranspose2dOpts{Stride: [2]int{c.sh, c.sw}, Padding: [2]int{c.ph, c.pw}, OutputPadding: [2]int{c.oph, c.opw}}
		run := func(naive bool) []float32 {
			cuda.SetConvTransposeNaive(naive)
			defer cuda.SetConvTransposeNaive(false)
			y, err := ops.ConvTranspose2d(x, w, b, o)
			if err != nil {
				t.Fatal(err)
			}
			if y, err = y.To(device.CPU()); err != nil {
				t.Fatal(err)
			}
			return tensor.MustSlice[float32](y)
		}
		want, got := run(true), run(false)
		if !slices.Equal(got, want) {
			diff := 0
			for i := range got {
				if got[i] != want[i] {
					diff++
				}
			}
			t.Errorf("%+v: %d of %d outputs differ from the naive kernel", c, diff, len(got))
		}
	}
}

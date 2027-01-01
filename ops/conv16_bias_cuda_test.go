//go:build !nocuda && cgo

package ops_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestCUDAConv16BiasF32 checks the 16-bit convolutions with an F32 bias,
// which ops.Conv2d accepts with a BF16 / F16 input (the kernels read the
// bias as the output's dtype, so it has to be converted first), on every
// path: Light's tensor-core kernels (64 and 128 tiles, the Conv2dFused
// fallback, groups, the small-Cout kernel), cuDNN (LIGHT_CONV_IMPL=cudnn,
// and the 5 to 15 output channels Light's kernels leave to it), and the
// transposed convolution
// and Conv1d, which cast a bias of another dtype to the input's. Light's
// kernels with an F32 bias: every value within one unit in the last place
// of the F32 convolution of the rounded operands and the unrounded bias,
// rounded once; cuDNN: bit for bit its result with the bias rounded to
// 16 bits, and within the 16-bit bar of the F32 result.
func TestCUDAConv16BiasF32(t *testing.T) {
	gpu := gpuOrSkip(t)
	cc80OrSkip(t, "Light's 16-bit convolutions")
	rng := rand.New(rand.NewPCG(23, 29))
	cases := []conv2dCase{
		{1, 64, 27, 48, 64, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},  // TecoGAN block, 64 tile
		{1, 64, 21, 31, 256, 2, 2, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true}, // 128 tile
		{1, 33, 15, 21, 96, 3, 3, [2]int{2, 2}, [2]int{1, 1}, [2]int{1, 1}, true},  // stride 2, 96 tile
		{1, 32, 19, 23, 8, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},   // 8 channels: cuDNN
		{1, 32, 19, 23, 3, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},   // RGB head: small-Cout kernel
	}
	eq := func(a, b *tensor.Tensor) bool {
		return maxAbsDiff(t, cast16(t, a, dtype.F32), cast16(t, b, dtype.F32)) == 0
	}
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		for _, c := range cases {
			x := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cin, c.h, c.w))[0]
			w := toGPU(t, gpu, conv3dRand(t, rng, 1/math.Sqrt(float64(c.cin*c.kh*c.kw)), c.cout, c.cin, c.kh, c.kw))[0]
			b := toGPU(t, gpu, conv3dRand(t, rng, 0.5, c.cout))[0]
			x16, w16, b16 := cast16(t, x, dt), cast16(t, w, dt), cast16(t, b, dt)
			xr, wr := round16(t, x, dt), round16(t, w, dt)
			exact, err := ops.Conv2d(x, w, b, c.stride, c.pad)
			if err != nil {
				t.Fatal(err)
			}
			want, err := ops.Conv2d(xr, wr, b, c.stride, c.pad) // F32 bias unrounded
			if err != nil {
				t.Fatal(err)
			}
			scale := conv3dMaxAbs(t, exact)
			for _, impl := range []string{"", "cudnn"} {
				var got, got16 *tensor.Tensor
				withConvImpl(impl, func() {
					if got, err = ops.Conv2d(x16, w16, b, c.stride, c.pad); err != nil {
						return
					}
					got16, err = ops.Conv2d(x16, w16, b16, c.stride, c.pad)
				})
				if err != nil {
					t.Fatalf("%v %v impl %q: %v", dt, c, impl, err)
				}
				if got.DType() != dt {
					t.Fatalf("%v %v impl %q: output %v", dt, c, impl, got.DType())
				}
				d := maxAbsDiff(t, exact, cast16(t, got, dtype.F32)) / scale
				d16 := maxAbsDiff(t, cast16(t, got16, dtype.F32), cast16(t, got, dtype.F32)) / scale
				t.Logf("%v %v impl %q F32 bias: rel max diff %.3g to F32, %.3g to the 16-bit bias", dt, c, impl, d, d16)
				if bar := conv16Bar[dt]; d > bar || d16 > bar {
					t.Errorf("%v %v impl %q F32 bias: rel max diff %.3g to F32, %.3g to the 16-bit bias > %g", dt, c, impl, d, d16, bar)
				}
				// Light's kernels: 16 or more channels, and with the F32
				// output the F32 bias runs on, the small-Cout kernel.
				if impl == "" && (light16(c.cout) || c.cout <= 4) {
					if n := offRounded(t, got, want, dt); n != 0 {
						t.Errorf("%v %v F32 bias: %d of %d values off the F32 result rounded once", dt, c, n, got.NumElements())
					}
				} else if !eq(got, got16) {
					t.Errorf("%v %v impl %q: F32 bias not the bias rounded to %v", dt, c, impl, dt)
				}
			}
			// Conv2dFused without OutF32 declines an F32 bias and takes
			// the separate ops: the same as Conv2d.
			fused, err := ops.Conv2dFused(x16, w16, b, c.stride, c.pad, ops.ConvFusion{})
			if err != nil {
				t.Fatal(err)
			}
			plain, err := ops.Conv2d(x16, w16, b, c.stride, c.pad)
			if err != nil {
				t.Fatal(err)
			}
			if !eq(fused, plain) {
				t.Errorf("%v %v: Conv2dFused with an F32 bias differs from Conv2d", dt, c)
			}
		}

		// Groups: the bias split per group.
		x := toGPU(t, gpu, conv3dRand(t, rng, 1, 1, 64, 17, 19))[0]
		w := toGPU(t, gpu, conv3dRand(t, rng, 0.2, 64, 32, 3, 3))[0]
		b := toGPU(t, gpu, conv3dRand(t, rng, 0.5, 64))[0]
		want, err := ops.Conv2dDilated(round16(t, x, dt), round16(t, w, dt), b, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, 2)
		if err != nil {
			t.Fatal(err)
		}
		got, err := ops.Conv2dDilated(cast16(t, x, dt), cast16(t, w, dt), b, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, 2)
		if err != nil {
			t.Fatal(err)
		}
		if n := offRounded(t, got, want, dt); n != 0 {
			t.Errorf("%v groups 2 F32 bias: %d of %d values off the F32 result rounded once", dt, n, got.NumElements())
		}

		// Conv3d takes the bias only in the output's dtype.
		x3 := toGPU(t, gpu, conv3dRand(t, rng, 1, 1, 32, 3, 9, 11))[0]
		w3 := toGPU(t, gpu, conv3dRand(t, rng, 0.1, 32, 32, 3, 3, 3))[0]
		b3 := toGPU(t, gpu, conv3dRand(t, rng, 0.5, 32))[0]
		if _, err := ops.Conv3d(cast16(t, x3, dt), cast16(t, w3, dt), b3, [3]int{1, 1, 1}, [3]int{1, 1, 1}); err == nil {
			t.Errorf("%v Conv3d took an F32 bias", dt)
		}
	}

	// ConvTranspose2d (BF16 on CUDA) and Conv1d (F32) with a bias of
	// another dtype: the bias cast to the input's.
	x := toGPU(t, gpu, conv3dRand(t, rng, 1, 1, 32, 13, 15))[0]
	w := toGPU(t, gpu, conv3dRand(t, rng, 0.1, 32, 48, 4, 4))[0]
	b := toGPU(t, gpu, conv3dRand(t, rng, 0.5, 48))[0]
	opts := ops.ConvTranspose2dOpts{Stride: [2]int{2, 2}, Padding: [2]int{1, 1}}
	exact, err := ops.ConvTranspose2d(x, w, b, opts)
	if err != nil {
		t.Fatal(err)
	}
	x16, w16 := cast16(t, x, dtype.BF16), cast16(t, w, dtype.BF16)
	got, err := ops.ConvTranspose2d(x16, w16, b, opts)
	if err != nil {
		t.Fatal(err)
	}
	got16, err := ops.ConvTranspose2d(x16, w16, cast16(t, b, dtype.BF16), opts)
	if err != nil {
		t.Fatal(err)
	}
	d := maxAbsDiff(t, exact, cast16(t, got, dtype.F32)) / conv3dMaxAbs(t, exact)
	t.Logf("BF16 ConvTranspose2d F32 bias: rel max diff %.3g to F32", d)
	if d > conv16Bar[dtype.BF16] || !eq(got, got16) {
		t.Errorf("BF16 ConvTranspose2d F32 bias: rel max diff %.3g to F32 (bar %g), same as the BF16 bias %v", d, conv16Bar[dtype.BF16], eq(got, got16))
	}

	x1 := toGPU(t, gpu, conv3dRand(t, rng, 1, 2, 16, 40))[0]
	w1 := toGPU(t, gpu, conv3dRand(t, rng, 0.2, 24, 16, 5))[0]
	b1 := toGPU(t, gpu, conv3dRand(t, rng, 0.5, 24))[0]
	want1, err := ops.Conv1d(x1, w1, round16(t, b1, dtype.BF16), 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	got1, err := ops.Conv1d(x1, w1, cast16(t, b1, dtype.BF16), 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !eq(got1, want1) {
		t.Errorf("F32 Conv1d with a BF16 bias: %g from the bias widened", maxAbsDiff(t, got1, want1))
	}
}

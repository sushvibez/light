//go:build !nocuda && cgo

package ops_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	cudak "github.com/sushvibez/light/kernels/cuda"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

type conv3dCase struct {
	n, cin, d, h, w  int
	cout, kd, kh, kw int
	stride, pad      [3]int
	bias             bool
}

func (c conv3dCase) String() string {
	return fmt.Sprintf("(%d,%d,%d,%d,%d)->%d k%dx%dx%d s%v p%v", c.n, c.cin, c.d, c.h, c.w, c.cout, c.kd, c.kh, c.kw, c.stride, c.pad)
}

func conv3dRand(t testing.TB, rng *rand.Rand, scale float64, shape ...int) *tensor.Tensor {
	n := 1
	for _, d := range shape {
		n *= d
	}
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64() * scale)
	}
	x, err := tensor.New(v, shape, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func conv3dMaxAbs(t *testing.T, x *tensor.Tensor) float64 {
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	var m float64
	for _, v := range tensor.MustSlice[float32](c) {
		m = max(m, math.Abs(float64(v)))
	}
	return m
}

// TestCUDAConv3dCudnn checks the cuDNN 3-D convolution (F32, BF16, F16)
// and Light's kernels (F32, BF16, F16) against the CPU on the Wan VAE's layer kinds (causal k3 with the time
// padding already applied outside the op, so pD = 0; the (3, 1, 1) time
// convs; the (1, 3, 3) stride-(1, 2, 2) downsamplers after their outside
// right / bottom pad; 1x1x1 shortcuts) plus random shapes, strides and
// paddings, and repeats them interleaved so a stale cached plan shows.
// Also the old naive kernel against cuDNN on one Wan-sized layer.
func TestCUDAConv3dCudnn(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(3, 11))
	cases := []conv3dCase{
		{1, 32, 6, 20, 24, 32, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}, // causal conv, chunk of 4 + 2 cached
		{1, 16, 3, 18, 22, 24, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}, // first chunk: 1 frame + 2 zero frames
		{1, 48, 3, 16, 16, 96, 3, 1, 1, [3]int{1, 1, 1}, [3]int{0, 0, 0}, true}, // up3d time conv (doubles channels)
		{1, 32, 6, 16, 16, 32, 3, 1, 1, [3]int{2, 1, 1}, [3]int{0, 0, 0}, true}, // down3d time conv, stride 2
		{1, 24, 4, 33, 41, 24, 1, 3, 3, [3]int{1, 2, 2}, [3]int{0, 0, 0}, true}, // down2d after the outside pad
		{1, 32, 4, 12, 14, 64, 1, 1, 1, [3]int{1, 1, 1}, [3]int{0, 0, 0}, true}, // shortcut
		{1, 16, 5, 9, 11, 3, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, false},  // conv_out, odd sizes, no bias
		{2, 5, 7, 9, 8, 7, 2, 3, 2, [3]int{2, 1, 3}, [3]int{1, 0, 1}, true},     // random strides / padding
		{1, 3, 5, 13, 10, 8, 3, 2, 3, [3]int{1, 3, 2}, [3]int{2, 1, 0}, false},
	}
	for range 4 {
		c := conv3dCase{n: 1 + rng.IntN(2), cin: 1 + rng.IntN(20), d: 2 + rng.IntN(6), h: 3 + rng.IntN(20), w: 3 + rng.IntN(20),
			cout: 1 + rng.IntN(20), kd: 1 + rng.IntN(3), kh: 1 + rng.IntN(3), kw: 1 + rng.IntN(3), bias: rng.IntN(2) == 0}
		for i := range 3 {
			c.stride[i] = 1 + rng.IntN(2)
			c.pad[i] = rng.IntN(2)
		}
		c.d = max(c.d, c.kd)
		cases = append(cases, c)
	}
	to := func(x *tensor.Tensor, dt dtype.DType) *tensor.Tensor {
		g := toGPU(t, gpu, x)[0]
		if dt != dtype.F32 {
			var err error
			if g, err = ops.Cast(g, dt); err != nil {
				t.Fatal(err)
			}
		}
		return g
	}
	for round := range 2 {
		for _, c := range cases {
			x := conv3dRand(t, rng, 1, c.n, c.cin, c.d, c.h, c.w)
			wScale := 1 / math.Sqrt(float64(c.cin*c.kd*c.kh*c.kw))
			w := conv3dRand(t, rng, wScale, c.cout, c.cin, c.kd, c.kh, c.kw)
			var b *tensor.Tensor
			if c.bias {
				b = conv3dRand(t, rng, 0.5, c.cout)
			}
			want, err := ops.Conv3d(x, w, b, c.stride, c.pad)
			if err != nil {
				t.Fatal(err)
			}
			scale := conv3dMaxAbs(t, want)
			for k, dt := range []dtype.DType{dtype.F32, dtype.F32, dtype.BF16, dtype.BF16, dtype.F16, dtype.F16} {
				var bg *tensor.Tensor
				if b != nil {
					bg = to(b, dt)
				}
				var got *tensor.Tensor
				var err error
				impl := ""
				if k%2 == 1 {
					impl = "cudnn" // on cuDNN; even k on Light's kernels (16-bit: compute capability 8.0+)
				}
				withConvImpl(impl, func() { got, err = ops.Conv3d(to(x, dt), to(w, dt), bg, c.stride, c.pad) })
				if err != nil {
					t.Fatalf("%v %v: %v", c, dt, err)
				}
				if got, err = ops.Cast(got, dtype.F32); err != nil {
					t.Fatal(err)
				}
				// Relative to the output's max: BF16 / F16 round inputs and
				// output (8 / 11-bit mantissas), accumulation is F32.
				tol := map[dtype.DType]float64{dtype.F32: 2e-6, dtype.BF16: 2e-2, dtype.F16: 3e-3}[dt]
				d := maxAbsDiff(t, want, got) / scale
				if d > tol {
					t.Errorf("round %d %v %v %q: rel max diff %.3g > %g", round, c, dt, impl, d, tol)
				} else if round == 0 {
					t.Logf("%v %v %q: rel max diff %.3g (|y| <= %.3g)", c, dt, impl, d, scale)
				}
			}
		}
	}

	// A Wan2.1 decoder layer at 480x832 / 4 (the 192-channel stage): naive
	// kernel vs cuDNN, both on the GPU.
	c := conv3dCase{1, 192, 6, 120, 208, 192, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}
	x := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cin, c.d, c.h, c.w))[0]
	w := toGPU(t, gpu, conv3dRand(t, rng, 1/math.Sqrt(192*27), c.cout, c.cin, c.kd, c.kh, c.kw))[0]
	b := toGPU(t, gpu, conv3dRand(t, rng, 0.5, c.cout))[0]
	cudak.Conv3dNaive = true
	naive, err := ops.Conv3d(x, w, b, c.stride, c.pad)
	cudak.Conv3dNaive = false
	if err != nil {
		t.Fatal(err)
	}
	fast, err := ops.Conv3d(x, w, b, c.stride, c.pad)
	if err != nil {
		t.Fatal(err)
	}
	d := maxAbsDiff(t, naive, fast) / conv3dMaxAbs(t, naive)
	t.Logf("%v naive vs Light's F32 kernel: rel max diff %.3g", c, d)
	if d > 1e-5 { // 5184-term F32 sums in different orders
		t.Errorf("naive vs Light's kernel rel max diff %.3g", d)
	}
}

// TestCUDAConv3dBench times the naive kernel against cuDNN (F32, BF16,
// F16) on Wan2.1 VAE decoder layers at 480x832 with a 4-frame chunk (+2
// cached frames). LIGHT_CONV3D_BENCH=1 go test ./ops -run TestCUDAConv3dBench -v
func TestCUDAConv3dBench(t *testing.T) {
	if os.Getenv("LIGHT_CONV3D_BENCH") != "1" {
		t.Skip("LIGHT_CONV3D_BENCH=1 to run")
	}
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(5, 6))
	layers := []conv3dCase{
		{1, 384, 6, 60, 104, 384, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true},  // mid / up0 at latent size
		{1, 192, 6, 240, 416, 192, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}, // up2
		{1, 96, 6, 480, 832, 96, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true},   // up3 (full size)
		{1, 384, 3, 60, 104, 768, 3, 1, 1, [3]int{1, 1, 1}, [3]int{0, 0, 0}, true},  // up3d time conv
	}
	for _, c := range layers {
		xc := conv3dRand(t, rng, 1, c.n, c.cin, c.d, c.h, c.w)
		wc := conv3dRand(t, rng, 0.02, c.cout, c.cin, c.kd, c.kh, c.kw)
		bc := conv3dRand(t, rng, 0.5, c.cout)
		for _, mode := range []string{"naive F32", "cuDNN F32", "cuDNN BF16", "cuDNN F16"} {
			dt := map[string]dtype.DType{"naive F32": dtype.F32, "cuDNN F32": dtype.F32, "cuDNN BF16": dtype.BF16, "cuDNN F16": dtype.F16}[mode]
			g := toGPU(t, gpu, xc, wc, bc)
			for i := range g {
				if dt != dtype.F32 {
					var err error
					if g[i], err = ops.Cast(g[i], dt); err != nil {
						t.Fatal(err)
					}
				}
			}
			cudak.Conv3dNaive = mode == "naive F32"
			iters := 5
			if cudak.Conv3dNaive {
				iters = 2
			}
			var best time.Duration
			for i := range iters + 1 {
				runtime.GC() // earlier outputs back to the pool, outside the timed call
				if err := cudart.DeviceSynchronize(); err != nil {
					t.Fatal(err)
				}
				t0 := time.Now()
				y, err := ops.Conv3d(g[0], g[1], g[2], c.stride, c.pad)
				if err != nil {
					t.Fatalf("%v %s: %v", c, mode, err)
				}
				if err := cudart.DeviceSynchronize(); err != nil {
					t.Fatal(err)
				}
				el := time.Since(t0)
				_ = y
				if i > 0 && (best == 0 || el < best) {
					best = el
				}
			}
			cudak.Conv3dNaive = false
			flops := 2 * float64(c.cout*c.cin*c.kd*c.kh*c.kw) * float64(c.n*(c.d-c.kd+1)*c.h*c.w)
			t.Logf("%v %-10s %9.2f ms  %6.1f TFLOP/s", c, mode, float64(best.Microseconds())/1000, flops/best.Seconds()/1e12)
		}
	}
}

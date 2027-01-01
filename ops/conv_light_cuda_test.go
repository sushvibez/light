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
	"github.com/sushvibez/light/internal/cudart"
	cudak "github.com/sushvibez/light/kernels/cuda"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

type conv2dCase struct {
	n, cin, h, w, cout, kh, kw int
	stride, pad, dil           [2]int
	bias                       bool
}

func (c conv2dCase) String() string {
	return fmt.Sprintf("(%d,%d,%d,%d)->%d k%dx%d s%v p%v d%v", c.n, c.cin, c.h, c.w, c.cout, c.kh, c.kw, c.stride, c.pad, c.dil)
}

// withConvImpl runs f with cudak.ConvImpl set to impl.
func withConvImpl(impl string, f func()) {
	old := cudak.ConvImpl
	cudak.ConvImpl = impl
	defer func() { cudak.ConvImpl = old }()
	f()
}

// bitsEqual reports the number of elements of a and b that differ in any bit.
func bitsDiffer(t *testing.T, a, b *tensor.Tensor) int {
	ac, err := a.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	bc, err := b.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	x, y := tensor.MustSlice[float32](ac), tensor.MustSlice[float32](bc)
	if len(x) != len(y) {
		t.Fatalf("lengths %d vs %d", len(x), len(y))
	}
	n := 0
	for i := range x {
		if math.Float32bits(x[i]) != math.Float32bits(y[i]) {
			n++
		}
	}
	return n
}

// TestCUDAConvLight checks Light's F32 convolution kernels (implicit GEMM,
// both tiles, and the small-Cout one) against the CPU on 2-D shapes with
// strides, padding, dilation and channel counts off the tile sizes, and
// the fused epilogues (bias, ReLU / leaky / PReLU / SiLU, pixel shuffle,
// residual, end padding; 3-D residual, activation and causal padding)
// against the separate ops bit for bit, on Light's kernels and on cuDNN's
// path.
func TestCUDAConvLight(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(7, 13))
	cases := []conv2dCase{
		{1, 64, 27, 48, 64, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},   // TecoGAN residual block
		{1, 51, 20, 30, 64, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},   // conv_in: Cin off the K step
		{1, 64, 41, 61, 256, 2, 2, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true},  // subpixel 2x2, 128 tile
		{1, 64, 50, 70, 3, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},    // conv_out: small-Cout kernel
		{1, 6, 21, 37, 2, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},     // small Cout 3x3, Cin off the 4-channel step
		{2, 7, 19, 23, 2, 5, 3, [2]int{1, 1}, [2]int{2, 1}, [2]int{1, 1}, false},    // small Cout, odd kernel
		{1, 96, 17, 29, 96, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},   // 96 channels
		{1, 33, 15, 21, 192, 3, 3, [2]int{2, 2}, [2]int{1, 1}, [2]int{1, 1}, true},  // stride 2, 64 tile x3
		{2, 20, 22, 18, 40, 3, 3, [2]int{1, 2}, [2]int{2, 2}, [2]int{2, 2}, true},   // dilation 2
		{1, 130, 9, 11, 129, 1, 1, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false}, // 1x1, Cout one past a tile
		{3, 16, 5, 300, 17, 3, 1, [2]int{1, 3}, [2]int{1, 0}, [2]int{1, 1}, true},   // pixels off BN, batch 3
	}
	for _, c := range cases {
		x := conv3dRand(t, rng, 1, c.n, c.cin, c.h, c.w)
		w := conv3dRand(t, rng, 1/math.Sqrt(float64(c.cin*c.kh*c.kw)), c.cout, c.cin, c.kh, c.kw)
		var b *tensor.Tensor
		if c.bias {
			b = conv3dRand(t, rng, 0.5, c.cout)
		}
		want, err := ops.Conv2dDilated(x, w, b, c.stride, c.pad, c.dil, 1)
		if err != nil {
			t.Fatal(err)
		}
		g := toGPU(t, gpu, x, w)
		var bg *tensor.Tensor
		if b != nil {
			bg = toGPU(t, gpu, b)[0]
		}
		got, err := ops.Conv2dDilated(g[0], g[1], bg, c.stride, c.pad, c.dil, 1)
		if err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		d := maxAbsDiff(t, want, got) / conv3dMaxAbs(t, want)
		t.Logf("%v: rel max diff %.3g", c, d)
		if d > 2e-6 {
			t.Errorf("%v: rel max diff %.3g against the CPU", c, d)
		}
	}

	// Fused epilogues: Conv2dFused against Conv2d and the separate ops.
	type fcase struct {
		c conv2dCase
		f ops.ConvFusion
	}
	slope := toGPU(t, gpu, conv3dRand(t, rng, 0.3, 64))[0]
	slope1 := toGPU(t, gpu, conv3dRand(t, rng, 0.3, 1))[0]
	base := conv2dCase{1, 32, 21, 37, 64, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true}
	small := conv2dCase{1, 32, 21, 37, 3, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true}
	sub := conv2dCase{1, 32, 21, 37, 64, 2, 2, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true}
	res := func(n, c, h, w int) *tensor.Tensor { return toGPU(t, gpu, conv3dRand(t, rng, 1, n, c, h, w))[0] }
	fcases := []fcase{
		{base, ops.ConvFusion{Act: "relu"}},
		{base, ops.ConvFusion{Act: "leaky", Alpha: 0.2}},
		{base, ops.ConvFusion{Act: "prelu", Slope: slope}},
		{base, ops.ConvFusion{Act: "prelu", Slope: slope1}},
		{base, ops.ConvFusion{Act: "silu"}},
		{base, ops.ConvFusion{Residual: res(1, 64, 21, 37)}},
		{base, ops.ConvFusion{Act: "relu", Residual: res(1, 64, 21, 37)}},
		{small, ops.ConvFusion{Residual: res(1, 3, 21, 37)}},
		{small, ops.ConvFusion{Act: "leaky", Alpha: 0.1}},
		{sub, ops.ConvFusion{Act: "relu", Shuffle: 2}},
		{sub, ops.ConvFusion{Act: "leaky", Alpha: 0.2, Shuffle: 2, Residual: res(1, 16, 20, 36)}},
		{sub, ops.ConvFusion{Shuffle: 4, Residual: res(1, 4, 20, 36)}},
		{sub, ops.ConvFusion{PadEnd: [2]int{1, 1}, Act: "relu", Shuffle: 2}}, // TecoGAN's sub-pixel conv
		{base, ops.ConvFusion{PadEnd: [2]int{2, 0}, Residual: res(1, 64, 23, 37)}},
	}
	for _, fc := range fcases {
		c := fc.c
		g := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cin, c.h, c.w),
			conv3dRand(t, rng, 1/math.Sqrt(float64(c.cin*c.kh*c.kw)), c.cout, c.cin, c.kh, c.kw),
			conv3dRand(t, rng, 0.5, c.cout))
		for _, impl := range []string{"", "cudnn"} {
			withConvImpl(impl, func() {
				fused, err := ops.Conv2dFused(g[0], g[1], g[2], c.stride, c.pad, fc.f)
				if err != nil {
					t.Fatalf("%v %+v: %v", c, fc.f, err)
				}
				// The separate ops (Conv2dFused's own fallback path).
				x := g[0]
				if pe := fc.f.PadEnd; pe != [2]int{} {
					var err error
					if x, err = ops.Pad(x, 3, 0, pe[1]); err == nil {
						x, err = ops.Pad(x, 2, 0, pe[0])
					}
					if err != nil {
						t.Fatal(err)
					}
				}
				y, err := ops.Conv2d(x, g[1], g[2], c.stride, c.pad)
				if err != nil {
					t.Fatal(err)
				}
				switch fc.f.Act {
				case "relu":
					y, err = ops.Relu(y)
				case "leaky":
					y, err = ops.LeakyReLU(y, fc.f.Alpha)
				case "prelu":
					y, err = ops.PReLU(y, fc.f.Slope)
				case "silu":
					y, err = ops.SiLU(y)
				}
				if err == nil && fc.f.Shuffle > 1 {
					y, err = ops.PixelShuffle(y, fc.f.Shuffle)
				}
				if err == nil && fc.f.Residual != nil {
					r := fc.f.Residual
					if fc.f.Shuffle > 1 {
						if r, err = ops.UpsampleNearest(r, [2]int{fc.f.Shuffle, fc.f.Shuffle}); err != nil {
							t.Fatal(err)
						}
					}
					y, err = ops.Add(y, r)
				}
				if err != nil {
					t.Fatal(err)
				}
				if n := bitsDiffer(t, fused, y); n != 0 {
					t.Errorf("impl %q %v act %q shuffle %d residual %v: %d of %d values differ from the separate ops",
						impl, c, fc.f.Act, fc.f.Shuffle, fc.f.Residual != nil, n, y.NumElements())
				}
			})
		}
	}

	// 3-D: Conv3dFused (residual, activation) against Conv3d + the ops.
	for _, c := range []conv3dCase{
		{1, 32, 6, 20, 24, 32, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true},
		{1, 16, 5, 9, 11, 3, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true},
	} {
		g := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cin, c.d, c.h, c.w),
			conv3dRand(t, rng, 1/math.Sqrt(float64(c.cin*c.kd*c.kh*c.kw)), c.cout, c.cin, c.kd, c.kh, c.kw),
			conv3dRand(t, rng, 0.5, c.cout))
		r := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cout, c.d-c.kd+1, c.h, c.w))[0]
		r2 := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cout, c.d-c.kd+3, c.h, c.w))[0]
		for _, impl := range []string{"", "cudnn"} {
			withConvImpl(impl, func() {
				for _, f := range []ops.ConvFusion{{Residual: r}, {Act: "silu", Residual: r}, {Act: "leaky", Alpha: 0.2},
					{CausalPad: 2, Residual: r2}, {CausalPad: 1}} {
					fused, err := ops.Conv3dFused(g[0], g[1], g[2], c.stride, c.pad, f)
					if err != nil {
						t.Fatal(err)
					}
					x := g[0]
					if f.CausalPad > 0 {
						if x, err = ops.Pad(x, 2, f.CausalPad, 0); err != nil {
							t.Fatal(err)
						}
					}
					y, err := ops.Conv3d(x, g[1], g[2], c.stride, c.pad)
					if err != nil {
						t.Fatal(err)
					}
					switch f.Act {
					case "silu":
						y, err = ops.SiLU(y)
					case "leaky":
						y, err = ops.LeakyReLU(y, f.Alpha)
					}
					if err == nil && f.Residual != nil {
						y, err = ops.Add(y, f.Residual)
					}
					if err != nil {
						t.Fatal(err)
					}
					if n := bitsDiffer(t, fused, y); n != 0 {
						t.Errorf("impl %q %v act %q causal pad %d: %d values differ from the separate ops", impl, c, f.Act, f.CausalPad, n)
					}
				}
			})
		}
	}
}

// TestCUDAConvLightBench times Light's F32 convolution kernels against
// cuDNN's (F32, and TF32 for reference) on the TecoGAN and video-VAE layers
// that dominate those models. LIGHT_CONV_BENCH=1 go test ./ops -run
// TestCUDAConvLightBench -v
func TestCUDAConvLightBench(t *testing.T) {
	if os.Getenv("LIGHT_CONV_BENCH") != "1" {
		t.Skip("LIGHT_CONV_BENCH=1 to run")
	}
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(5, 7))
	type layer struct {
		name string
		c3   conv3dCase
	}
	two := func(cin, h, w, cout, k, pad int) conv3dCase {
		return conv3dCase{1, cin, 1, h, w, cout, 1, k, k, [3]int{1, 1, 1}, [3]int{0, pad, pad}, true}
	}
	layers := []layer{
		{"teco res 3x3 64", two(64, 270, 480, 64, 3, 1)},
		{"teco conv_out 64->3 1080p", two(64, 1080, 1920, 3, 3, 1)},
		{"teco subpixel 2x2 64->256", two(64, 541, 961, 256, 2, 0)},
		{"sd vae 3x3 128 512x512", two(128, 512, 512, 128, 3, 1)},
		{"sd vae 3x3 512 128x128", two(512, 128, 128, 512, 3, 1)},
		{"wan 384 @60x104", conv3dCase{1, 384, 6, 60, 104, 384, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}},
		{"wan 192 @240x416", conv3dCase{1, 192, 6, 240, 416, 192, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}},
		{"wan 96 @480x832", conv3dCase{1, 96, 6, 480, 832, 96, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}},
		{"wan conv_out 96->3", conv3dCase{1, 96, 6, 480, 832, 3, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}},
	}
	for _, l := range layers {
		c := l.c3
		g := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cin, c.d, c.h, c.w),
			conv3dRand(t, rng, 0.02, c.cout, c.cin, c.kd, c.kh, c.kw), conv3dRand(t, rng, 0.5, c.cout))
		x, w := g[0], g[1]
		twoD := c.d == 1 && c.kd == 1
		if twoD {
			var err error
			if x, err = x.Reshape(c.n, c.cin, c.h, c.w); err != nil {
				t.Fatal(err)
			}
			if w, err = w.Reshape(c.cout, c.cin, c.kh, c.kw); err != nil {
				t.Fatal(err)
			}
		}
		run := func() (*tensor.Tensor, error) {
			if twoD {
				return ops.Conv2d(x, w, g[2], [2]int{c.stride[1], c.stride[2]}, [2]int{c.pad[1], c.pad[2]})
			}
			return ops.Conv3d(x, w, g[2], c.stride, c.pad)
		}
		var ref *tensor.Tensor
		for _, impl := range []string{"cudnn", "", "tile64", "tile96", "tile128"} {
			old := cudak.ConvTile
			cudak.ConvTile = map[string]string{"tile64": "64", "tile96": "96", "tile128": "128"}[impl]
			mode := impl
			if cudak.ConvTile != "" {
				mode = ""
			}
			withConvImpl(mode, func() {
				var best time.Duration
				var y *tensor.Tensor
				for i := range 4 {
					runtime.GC()
					if err := cudart.DeviceSynchronize(); err != nil {
						t.Fatal(err)
					}
					t0 := time.Now()
					var err error
					if y, err = run(); err != nil {
						t.Fatalf("%s %s: %v", l.name, impl, err)
					}
					if err := cudart.DeviceSynchronize(); err != nil {
						t.Fatal(err)
					}
					if el := time.Since(t0); i > 0 && (best == 0 || el < best) {
						best = el
					}
				}
				do := c.d + 2*c.pad[0] - c.kd + 1
				ho, wo := c.h+2*c.pad[1]-c.kh+1, c.w+2*c.pad[2]-c.kw+1
				flops := 2 * float64(c.cout*c.cin*c.kd*c.kh*c.kw) * float64(c.n*do*ho*wo)
				diff := ""
				if ref == nil {
					ref = y
				} else {
					diff = fmt.Sprintf("  rel diff to cuDNN %.2g", maxAbsDiff(t, ref, y)/conv3dMaxAbs(t, ref))
				}
				name := impl
				if name == "" {
					name = "light"
				}
				t.Logf("%-28s %-8s %8.3f ms %6.1f TFLOP/s%s", l.name, name, float64(best.Microseconds())/1000, flops/best.Seconds()/1e12, diff)
			})
			cudak.ConvTile = old
		}
	}
}

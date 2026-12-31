package ops_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// gapDevices are the accelerators built in and present: the CPU is the
// reference for each.
func gapDevices() []device.Device {
	var devs []device.Device
	if d, err := device.CUDA(0); err == nil {
		devs = append(devs, d)
	}
	if d, err := device.WebGPU(0); err == nil {
		devs = append(devs, d)
	}
	return devs
}

// gapClose fails unless got is within tol of want relative to want's
// largest magnitude.
func gapClose(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	worst, size := 0.0, 0.0
	for i, w := range want {
		worst, size = max(worst, math.Abs(float64(got[i]-w))), max(size, math.Abs(float64(w)))
	}
	t.Logf("%s: max diff %.3g (relative %.3g)", name, worst, worst/max(size, 1e-30))
	if !(worst <= tol*max(size, 1e-30)) {
		t.Errorf("%s: max diff %g at size %g (tolerance %g relative)", name, worst, size, tol)
	}
}

func gapTo(t *testing.T, x *tensor.Tensor, dev device.Device) *tensor.Tensor {
	t.Helper()
	y, err := x.To(dev)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

// The real-time nets' PReLU and ReflectionPad2d, torchvision's RoIAlign,
// 3-D neighbourhood attention and dilated convolution on each accelerator
// against the CPU, over odd sizes (and head sizes 80 and 16).
func TestBackendGapsVision(t *testing.T) {
	devs := gapDevices()
	if len(devs) == 0 {
		t.Skip("no CUDA or WebGPU device")
	}
	cpu := device.CPU()
	rng := rand.New(rand.NewPCG(11, 3))
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			// PReLU, per-channel and shared slopes.
			x := randTensor(t, rng, []int{2, 5, 7, 3}, 1, cpu, dtype.F32)
			for _, C := range []int{5, 1} {
				w := randTensor(t, rng, []int{C}, 0.5, cpu, dtype.F32)
				want, err := ops.PReLU(x, w)
				if err != nil {
					t.Fatal(err)
				}
				got, err := ops.PReLU(gapTo(t, x, dev), gapTo(t, w, dev))
				if err != nil {
					t.Fatal(err)
				}
				gapClose(t, fmt.Sprintf("prelu C%d", C), f32(t, got), f32(t, want), 0)
			}

			// ReflectionPad2d.
			xp := randTensor(t, rng, []int{2, 3, 7, 9}, 1, cpu, dtype.F32)
			want, err := ops.ReflectionPad2d(xp, 2, 3, 1, 4)
			if err != nil {
				t.Fatal(err)
			}
			got, err := ops.ReflectionPad2d(gapTo(t, xp, dev), 2, 3, 1, 4)
			if err != nil {
				t.Fatal(err)
			}
			gapClose(t, "reflection_pad2d", f32(t, got), f32(t, want), 0)

			// RoIAlign: boxes inside, across and beyond the edges.
			feat := randTensor(t, rng, []int{2, 6, 13, 17}, 1, cpu, dtype.F32)
			rois := []float32{
				0, 1, 2, 20, 18,
				1, 0, 0, 33, 25,
				1, 10.5, 3.25, 12, 4,
				0, -4, -3, 6, 40,
				1, 30, 20, 40, 30,
			}
			roisT, err := tensor.New(rois, []int{5, 5}, cpu)
			if err != nil {
				t.Fatal(err)
			}
			for _, sampling := range []int{0, 2} {
				for _, aligned := range []bool{false, true} {
					want, err := ops.RoIAlign(feat, roisT, 7, 5, 0.5, sampling, aligned)
					if err != nil {
						t.Fatal(err)
					}
					got, err := ops.RoIAlign(gapTo(t, feat, dev), gapTo(t, roisT, dev), 7, 5, 0.5, sampling, aligned)
					if err != nil {
						t.Fatal(err)
					}
					gapClose(t, fmt.Sprintf("roi_align sampling %d aligned %v", sampling, aligned), f32(t, got), f32(t, want), 1e-5)
				}
			}

			// Neighbourhood attention 3-D, causal in time, dilated in height.
			for _, D := range []int{80, 16} {
				dims := []int{1, 4, 6, 7, 2, D}
				q := randTensor(t, rng, dims, 1, cpu, dtype.F32)
				k := randTensor(t, rng, dims, 1, cpu, dtype.F32)
				v := randTensor(t, rng, dims, 1, cpu, dtype.F32)
				o := ops.NAOptions{Kernel: [3]int{3, 3, 5}, Dilation: [3]int{1, 2, 1}, Causal: [3]bool{true, false, false}}
				want, err := ops.NeighborhoodAttention3D(q, k, v, o)
				if err != nil {
					t.Fatal(err)
				}
				got, err := ops.NeighborhoodAttention3D(gapTo(t, q, dev), gapTo(t, k, dev), gapTo(t, v, dev), o)
				if err != nil {
					t.Fatal(err)
				}
				if !got.Device().SameAs(dev) {
					t.Errorf("neighborhood_attn3d D%d: result on %v", D, got.Device())
				}
				gapClose(t, fmt.Sprintf("neighborhood_attn3d D%d", D), f32(t, got), f32(t, want), 1e-5)
			}

			// Dilated convolution (DeepLab's atrous stages), with groups.
			xc := randTensor(t, rng, []int{1, 6, 11, 13}, 1, cpu, dtype.F32)
			for _, groups := range []int{1, 2} {
				wc := randTensor(t, rng, []int{4, 6 / groups, 3, 3}, 0.3, cpu, dtype.F32)
				bc := randTensor(t, rng, []int{4}, 0.3, cpu, dtype.F32)
				want, err := ops.Conv2dDilated(xc, wc, bc, [2]int{1, 1}, [2]int{2, 3}, [2]int{2, 3}, groups)
				if err != nil {
					t.Fatal(err)
				}
				got, err := ops.Conv2dDilated(gapTo(t, xc, dev), gapTo(t, wc, dev), gapTo(t, bc, dev), [2]int{1, 1}, [2]int{2, 3}, [2]int{2, 3}, groups)
				if err != nil {
					t.Fatal(err)
				}
				gapClose(t, fmt.Sprintf("conv2d dilated groups %d", groups), f32(t, got), f32(t, want), 1e-5)
			}
		})
	}
}

// ops.WarpBilinear (the temporal upscaler's reprojection) on each
// accelerator against the CPU: odd sizes, motion of several pixels that
// runs off every edge, and zero motion. CUDA rounds each product and sum as
// the CPU kernel does, so it must match exactly; WebGPU within 1e-6.
func TestBackendGapsWarpBilinear(t *testing.T) {
	devs := gapDevices()
	if len(devs) == 0 {
		t.Skip("no CUDA or WebGPU device")
	}
	cpu := device.CPU()
	rng := rand.New(rand.NewPCG(12, 5))
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			tol := 0.0
			if dev.Kind() == device.KindWebGPU {
				tol = 1e-6
			}
			for _, dims := range [][]int{{2, 3, 9, 13}, {1, 5, 17, 6}, {3, 1, 1, 7}} {
				x := randTensor(t, rng, dims, 1, cpu, dtype.F32)
				fd := []int{dims[0], 2, dims[2], dims[3]}
				for _, motion := range []float32{6, 0.7, 0} {
					flow := randTensor(t, rng, fd, motion, cpu, dtype.F32)
					want, err := ops.WarpBilinear(x, flow)
					if err != nil {
						t.Fatal(err)
					}
					got, err := ops.WarpBilinear(gapTo(t, x, dev), gapTo(t, flow, dev))
					if err != nil {
						t.Fatal(err)
					}
					if !got.Device().SameAs(dev) {
						t.Errorf("warp_bilinear %v: result on %v", dims, got.Device())
					}
					gapClose(t, fmt.Sprintf("warp_bilinear %v motion %g", dims, motion), f32(t, got), f32(t, want), tol)
				}
			}
		})
	}
}

// The F16 ops of a half-precision Stable Diffusion VAE on CUDA (conv2d,
// GroupNorm, softmax, nearest upsampling, the zero pad, clamp) against the
// CPU in F32 on the same F16-rounded inputs, and unary ops on strided
// views (a Narrow, a Transpose) in F32 and F16.
func TestBackendGapsCUDAHalf(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	cpu := device.CPU()
	rng := rand.New(rand.NewPCG(13, 5))
	// half returns x rounded to F16 on dev and the same values in F32 on the CPU.
	half := func(dims []int, scale float32) (*tensor.Tensor, *tensor.Tensor) {
		h := randTensor(t, rng, dims, scale, cpu, dtype.F16)
		r, err := tensor.New(append([]float32(nil), f32(t, h)...), dims, cpu)
		if err != nil {
			t.Fatal(err)
		}
		return gapTo(t, h, dev), r
	}
	const tol = 2e-3 // F16 output rounding plus F32 accumulation order

	x, xr := half([]int{2, 8, 9, 11}, 1)
	w, wr := half([]int{6, 8, 3, 3}, 0.2)
	b, br := half([]int{6}, 0.2)
	got, err := ops.Conv2d(x, w, b, [2]int{1, 1}, [2]int{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	want, err := ops.Conv2d(xr, wr, br, [2]int{1, 1}, [2]int{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	gapClose(t, "conv2d f16", f32(t, got), f32(t, want), tol)

	g, gr := half([]int{64, 5, 7}, 2)
	g, err = g.Reshape(1, 64, 5, 7)
	if err != nil {
		t.Fatal(err)
	}
	if gr, err = gr.Reshape(1, 64, 5, 7); err != nil {
		t.Fatal(err)
	}
	gamma, gammaR := half([]int{64}, 1)
	beta, betaR := half([]int{64}, 1)
	if got, err = ops.GroupNorm(g, gamma, beta, 32, 1e-6); err != nil {
		t.Fatal(err)
	}
	if want, err = ops.GroupNorm(gr, gammaR, betaR, 32, 1e-6); err != nil {
		t.Fatal(err)
	}
	gapClose(t, "groupnorm f16", f32(t, got), f32(t, want), tol)

	s, sr := half([]int{3, 4097}, 4)
	if got, err = ops.Softmax(s, -1); err != nil {
		t.Fatal(err)
	}
	if want, err = ops.Softmax(sr, -1); err != nil {
		t.Fatal(err)
	}
	gapClose(t, "softmax f16", f32(t, got), f32(t, want), tol)

	if got, err = ops.UpsampleNearest(x, [2]int{2, 2}); err != nil {
		t.Fatal(err)
	}
	if want, err = ops.UpsampleNearest(xr, [2]int{2, 2}); err != nil {
		t.Fatal(err)
	}
	gapClose(t, "upsample_nearest f16", f32(t, got), f32(t, want), 0)

	for _, dt := range []dtype.DType{dtype.F16, dtype.BF16} {
		xd, err := ops.Cast(x, dt)
		if err != nil {
			t.Fatal(err)
		}
		if got, err = ops.Pad(xd, 3, 0, 1); err != nil {
			t.Fatal(err)
		}
		if want, err = ops.Pad(xr, 3, 0, 1); err != nil {
			t.Fatal(err)
		}
		tolP := 0.0
		if dt == dtype.BF16 {
			tolP = 8e-3
		}
		gapClose(t, fmt.Sprintf("pad %v", dt), f32(t, got), f32(t, want), tolP)
	}

	if got, err = ops.Clamp(x, -0.5, 0.75); err != nil {
		t.Fatal(err)
	}
	if want, err = ops.Clamp(xr, -0.5, 0.75); err != nil {
		t.Fatal(err)
	}
	gapClose(t, "clamp f16", f32(t, got), f32(t, want), 0)

	// Unary ops on views: a Narrow along an inner axis (strided), a Narrow
	// along the outer axis (contiguous at an offset) and a Transpose.
	for _, dt := range []dtype.DType{dtype.F32, dtype.F16} {
		base := randTensor(t, rng, []int{6, 10}, 2, cpu, dtype.F32)
		if dt == dtype.F16 {
			if base, err = ops.Cast(base, dt); err != nil {
				t.Fatal(err)
			}
		}
		onDev := gapTo(t, base, dev)
		views := map[string]func(*tensor.Tensor) (*tensor.Tensor, error){
			"narrow inner": func(x *tensor.Tensor) (*tensor.Tensor, error) { return x.Narrow(1, 3, 5) },
			"narrow outer": func(x *tensor.Tensor) (*tensor.Tensor, error) { return x.Narrow(0, 2, 3) },
			"transpose":    func(x *tensor.Tensor) (*tensor.Tensor, error) { return x.Transpose(0, 1) },
		}
		for name, view := range views {
			vd, err := view(onDev)
			if err != nil {
				t.Fatal(err)
			}
			vc, err := view(base)
			if err == nil { // the reference from a dense copy
				vc, err = vc.Contiguous()
			}
			if err != nil {
				t.Fatal(err)
			}
			if got, err = ops.SiLU(vd); err != nil {
				t.Fatalf("silu %v %s: %v", dt, name, err)
			}
			if want, err = ops.SiLU(vc); err != nil {
				t.Fatal(err)
			}
			gapClose(t, fmt.Sprintf("silu %v %s", dt, name), f32(t, got), f32(t, want), 2e-3)
			if got, err = ops.Clamp(vd, -1, 1); err != nil {
				t.Fatalf("clamp %v %s: %v", dt, name, err)
			}
			if want, err = ops.Clamp(vc, -1, 1); err != nil {
				t.Fatal(err)
			}
			gapClose(t, fmt.Sprintf("clamp %v %s", dt, name), f32(t, got), f32(t, want), 0)
		}
	}
}

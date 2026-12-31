//go:build !nowebgpu

package webgpu_test

import (
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// convCase is one conv2d shape: weight (Cout, Cin/groups, kH, kW).
type convCase struct {
	N, Cin, H, W, Cout int
	k, s, p, d         [2]int
	groups             int
}

func (c convCase) String() string {
	return fmt.Sprintf("n%d_c%d_%dx%d_o%d_k%dx%d_s%dx%d_p%dx%d_d%dx%d_g%d",
		c.N, c.Cin, c.H, c.W, c.Cout, c.k[0], c.k[1], c.s[0], c.s[1], c.p[0], c.p[1], c.d[0], c.d[1], c.groups)
}

func sq(v int) [2]int { return [2]int{v, v} }

// relClose checks got against an F64 reference: |got - want| <= tol * scale
// per element, where scale is max(|want|, rms(want)) (an output near zero
// from cancellation is judged against the output's typical size).
func relClose(t *testing.T, name string, want []float64, got []float32, tol float64) float64 {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: length %d, want %d", name, len(got), len(want))
	}
	rms := 0.0
	for _, w := range want {
		rms += w * w
	}
	rms = math.Sqrt(rms / float64(max(len(want), 1)))
	worst, bad := 0.0, 0
	for i, w := range want {
		e := math.Abs(float64(got[i])-w) / max(math.Abs(w), rms, 1e-30)
		if math.IsNaN(e) || e > tol {
			if bad++; bad <= 5 {
				t.Errorf("%s[%d]: got %v want %v (rel %.3g)", name, i, got[i], w, e)
			}
		}
		worst = max(worst, e)
	}
	if bad > 5 {
		t.Errorf("%s: %d of %d elements off", name, bad, len(want))
	}
	return worst
}

func f64Of(t *testing.T, x *tensor.Tensor) []float64 {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if c.DType() != dtype.F64 {
		if c, err = ops.Cast(c, dtype.F64); err != nil {
			t.Fatal(err)
		}
	}
	if c, err = c.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float64](c)
}

func f64Tensor(t *testing.T, v []float32, dims []int) *tensor.Tensor {
	t.Helper()
	x := mustNew(t, v, dims, device.CPU())
	y, err := ops.Cast(x, dtype.F64)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

// TestConv2dTiledParity runs the tiled WebGPU conv (and the naive one it
// falls back to) on many shapes against an F64 CPU reference.
func TestConv2dTiledParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	cases := []convCase{
		{1, 3, 17, 23, 5, sq(3), sq(1), sq(1), sq(1), 1},
		{2, 7, 9, 13, 12, sq(3), sq(2), sq(1), sq(1), 1},
		{1, 5, 11, 10, 3, sq(5), sq(1), sq(2), sq(1), 1},
		{1, 6, 15, 19, 10, sq(3), sq(1), sq(2), sq(2), 1},
		{1, 13, 8, 9, 37, sq(1), sq(1), sq(0), sq(1), 1},
		{1, 64, 20, 33, 64, sq(3), sq(1), sq(1), sq(1), 1},
		{1, 1, 21, 30, 56, sq(5), sq(1), sq(2), sq(1), 1},
		{1, 32, 12, 14, 3, sq(9), sq(1), sq(0), sq(1), 1},
		{2, 9, 7, 6, 70, sq(3), sq(2), sq(0), sq(1), 1},
		{1, 4, 10, 12, 8, [2]int{3, 5}, [2]int{2, 1}, [2]int{1, 2}, sq(1), 1},
		{1, 8, 9, 9, 6, sq(3), sq(1), sq(1), sq(1), 2},
		{1, 6, 7, 7, 6, sq(3), sq(1), sq(1), sq(1), 6},
		{1, 16, 1, 1, 8, sq(1), sq(1), sq(0), sq(1), 1},
		{1, 300, 6, 7, 20, sq(3), sq(1), sq(1), sq(1), 1},
		{1, 4, 14, 14, 6, sq(3), sq(3), sq(0), sq(1), 1},
		{1, 3, 31, 29, 33, sq(7), sq(2), sq(3), sq(1), 1},
		{1, 128, 18, 30, 128, sq(3), sq(1), sq(1), sq(1), 1},
		{1, 12, 40, 70, 12, sq(3), sq(1), sq(1), sq(1), 1},
		{1, 2, 5, 5, 4, sq(3), sq(1), sq(4), sq(1), 1},
		{1, 5, 9, 11, 4, [2]int{1, 3}, sq(1), [2]int{0, 1}, [2]int{1, 3}, 1},
		{2, 3, 9, 7, 4, sq(3), [2]int{2, 1}, [2]int{1, 2}, sq(1), 1},
		{1, 3, 9, 7, 4, sq(3), [2]int{2, 1}, [2]int{1, 2}, sq(1), 1},
		{1, 3, 9, 7, 4, sq(3), [2]int{2, 1}, [2]int{1, 1}, sq(1), 1},
	}
	for i, c := range cases {
		t.Run(c.String(), func(t *testing.T) {
			xs := randF32(c.N*c.Cin*c.H*c.W, uint64(1000+i))
			ws := randF32(c.Cout*c.Cin/c.groups*c.k[0]*c.k[1], uint64(2000+i))
			bs := randF32(c.Cout, uint64(3000+i))
			xd := []int{c.N, c.Cin, c.H, c.W}
			wd := []int{c.Cout, c.Cin / c.groups, c.k[0], c.k[1]}
			ref, err := ops.Conv2dDilated(f64Tensor(t, xs, xd), f64Tensor(t, ws, wd), f64Tensor(t, bs, []int{c.Cout}), c.s, c.p, c.d, c.groups)
			if err != nil {
				t.Fatal(err)
			}
			got, err := ops.Conv2dDilated(mustNew(t, xs, xd, gpu), mustNew(t, ws, wd, gpu), mustNew(t, bs, []int{c.Cout}, gpu), c.s, c.p, c.d, c.groups)
			if err != nil {
				t.Fatal(err)
			}
			if !got.Shape().Equal(ref.Shape()) {
				t.Fatalf("shape %v, want %v", got.Shape(), ref.Shape())
			}
			worst := relClose(t, "conv2d", f64Of(t, ref), toCPUF32(t, got), 1e-5)
			t.Logf("max rel error %.2g", worst)
		})
	}
}

// TestConv2dFusedParity checks the fused epilogues (bias, ReLU, PReLU,
// LeakyReLU, pixel shuffle) against the separate CPU ops.
func TestConv2dFusedParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	for i, tc := range []struct {
		Cin, H, W, Cout, k int
		ep                 ops.ConvFusion
		slopes             int
		bias, resid        bool
	}{
		{12, 19, 23, 12, 3, ops.ConvFusion{Act: "prelu"}, 12, true, false},
		{1, 17, 21, 56, 5, ops.ConvFusion{Act: "prelu"}, 1, true, false},
		{8, 9, 10, 20, 3, ops.ConvFusion{Act: "relu"}, 0, false, false},
		{8, 9, 10, 20, 1, ops.ConvFusion{Act: "leaky", Alpha: 0.2}, 0, true, false},
		{16, 11, 13, 12, 3, ops.ConvFusion{Shuffle: 2}, 0, true, false},
		{16, 11, 13, 27, 3, ops.ConvFusion{Shuffle: 3}, 0, true, false},
		{16, 11, 13, 48, 3, ops.ConvFusion{Act: "prelu", Shuffle: 4}, 48, true, false},
		{16, 11, 13, 12, 3, ops.ConvFusion{Shuffle: 2}, 0, true, true},
		{7, 9, 10, 5, 3, ops.ConvFusion{Act: "relu"}, 0, false, true},
	} {
		name := fmt.Sprintf("%s_r%d_o%d_res%v", tc.ep.Act, tc.ep.Shuffle, tc.Cout, tc.resid)
		t.Run(name, func(t *testing.T) {
			xd := []int{1, tc.Cin, tc.H, tc.W}
			wd := []int{tc.Cout, tc.Cin, tc.k, tc.k}
			xs := randF32(tc.Cin*tc.H*tc.W, uint64(10+i))
			ws := randF32(tc.Cout*tc.Cin*tc.k*tc.k, uint64(20+i))
			bs := randF32(tc.Cout, uint64(30+i))
			ss := randF32(max(tc.slopes, 1), uint64(40+i))
			mk := func(dev device.Device) (*tensor.Tensor, error) {
				x := mustNew(t, xs, xd, dev)
				w := mustNew(t, ws, wd, dev)
				var b *tensor.Tensor
				if tc.bias {
					b = mustNew(t, bs, []int{tc.Cout}, dev)
				}
				ep := tc.ep
				if tc.slopes > 0 {
					ep.Slope = mustNew(t, ss, []int{tc.slopes}, dev)
				}
				if tc.resid {
					r := max(ep.Shuffle, 1)
					ep.Residual = mustNew(t, randF32(tc.Cout/(r*r)*tc.H*tc.W, uint64(90+i)), []int{1, tc.Cout / (r * r), tc.H, tc.W}, dev)
				}
				return ops.Conv2dFused(x, w, b, sq(1), sq(tc.k/2), ep)
			}
			ref, err := mk(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			got, err := mk(gpu)
			if err != nil {
				t.Fatal(err)
			}
			if !got.Shape().Equal(ref.Shape()) {
				t.Fatalf("shape %v, want %v", got.Shape(), ref.Shape())
			}
			worst := relClose(t, "conv2d_fused", f64Of(t, ref), toCPUF32(t, got), 1e-5)
			t.Logf("max rel error %.2g", worst)
		})
	}
}

// TestConvTranspose2dTiledParity covers the phase-decomposed transposed
// conv against an F64 CPU reference.
func TestConvTranspose2dTiledParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	for i, tc := range []struct {
		Cin, H, W, Cout, k int
		o                  ops.ConvTranspose2dOpts
	}{
		{56, 13, 17, 1, 9, ops.ConvTranspose2dOpts{Stride: sq(2), Padding: sq(4), OutputPadding: sq(1)}},
		{56, 9, 11, 1, 9, ops.ConvTranspose2dOpts{Stride: sq(3), Padding: sq(4), OutputPadding: sq(2)}},
		{8, 7, 9, 6, 4, ops.ConvTranspose2dOpts{Stride: sq(2), Padding: sq(1)}},
		{5, 6, 7, 3, 3, ops.ConvTranspose2dOpts{Stride: sq(1), Padding: sq(1)}},
		{4, 5, 6, 10, 2, ops.ConvTranspose2dOpts{Stride: sq(2)}},
		{6, 8, 5, 4, 3, ops.ConvTranspose2dOpts{Stride: [2]int{2, 1}, Padding: [2]int{1, 0}, OutputPadding: [2]int{1, 0}}},
		{3, 4, 4, 2, 5, ops.ConvTranspose2dOpts{Stride: sq(2), Padding: sq(1)}},
	} {
		t.Run(fmt.Sprintf("c%d_k%d_s%v_p%v", tc.Cin, tc.k, tc.o.Stride, tc.o.Padding), func(t *testing.T) {
			xd := []int{2, tc.Cin, tc.H, tc.W}
			wd := []int{tc.Cin, tc.Cout, tc.k, tc.k}
			xs := randF32(2*tc.Cin*tc.H*tc.W, uint64(50+i))
			ws := randF32(tc.Cin*tc.Cout*tc.k*tc.k, uint64(60+i))
			bs := randF32(tc.Cout, uint64(70+i))
			ref, err := ops.ConvTranspose2d(f64Tensor(t, xs, xd), f64Tensor(t, ws, wd), f64Tensor(t, bs, []int{tc.Cout}), tc.o)
			if err != nil {
				t.Fatal(err)
			}
			got, err := ops.ConvTranspose2d(mustNew(t, xs, xd, gpu), mustNew(t, ws, wd, gpu), mustNew(t, bs, []int{tc.Cout}, gpu), tc.o)
			if err != nil {
				t.Fatal(err)
			}
			if !got.Shape().Equal(ref.Shape()) {
				t.Fatalf("shape %v, want %v", got.Shape(), ref.Shape())
			}
			worst := relClose(t, "conv_transpose2d", f64Of(t, ref), toCPUF32(t, got), 1e-5)
			t.Logf("max rel error %.2g", worst)
		})
	}
}

// TestConv2dRemapParity checks the input remap (nearest upsample, then
// reflection pad) against the separate CPU ops.
func TestConv2dRemapParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	for i, tc := range []struct {
		Cin, H, W, Cout, k, s, up, rp int
	}{
		{5, 9, 11, 8, 3, 1, 2, 1},
		{3, 13, 17, 32, 9, 1, 1, 4},
		{6, 10, 9, 12, 3, 2, 1, 1},
		{4, 7, 6, 3, 9, 1, 2, 4},
		{7, 5, 8, 9, 3, 1, 3, 2},
	} {
		t.Run(fmt.Sprintf("up%d_rp%d_k%d_s%d", tc.up, tc.rp, tc.k, tc.s), func(t *testing.T) {
			xd := []int{2, tc.Cin, tc.H, tc.W}
			wd := []int{tc.Cout, tc.Cin, tc.k, tc.k}
			xs := randF32(2*tc.Cin*tc.H*tc.W, uint64(110+i))
			ws := randF32(tc.Cout*tc.Cin*tc.k*tc.k, uint64(120+i))
			bs := randF32(tc.Cout, uint64(130+i))
			f := ops.ConvFusion{Upsample: tc.up, ReflectPad: tc.rp, Act: "relu"}
			ref, err := ops.Conv2dFused(f64Tensor(t, xs, xd), f64Tensor(t, ws, wd), f64Tensor(t, bs, []int{tc.Cout}), sq(tc.s), sq(0), f)
			if err != nil {
				t.Fatal(err)
			}
			got, err := ops.Conv2dFused(mustNew(t, xs, xd, gpu), mustNew(t, ws, wd, gpu), mustNew(t, bs, []int{tc.Cout}, gpu), sq(tc.s), sq(0), f)
			if err != nil {
				t.Fatal(err)
			}
			if !got.Shape().Equal(ref.Shape()) {
				t.Fatalf("shape %v, want %v", got.Shape(), ref.Shape())
			}
			worst := relClose(t, "conv2d_remap", f64Of(t, ref), toCPUF32(t, got), 1e-5)
			t.Logf("max rel error %.2g", worst)
		})
	}
}

// TestConvBench times the real-time networks' conv layers at their sizes
// (LIGHT_CONV_BENCH=1; LIGHT_CONV_TILE=PX,CO,TX,TY,TC,CK forces a tile).
func TestConvBench(t *testing.T) {
	if os.Getenv("LIGHT_CONV_BENCH") == "" {
		t.Skip("set LIGHT_CONV_BENCH=1")
	}
	gpu := gpuOrSkip(t)
	d, err := wgpudev.Get()
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name string
		convCase
	}{
		{"fsrcnn first 5x5 1-56 1080p", convCase{1, 1, 1080, 1920, 56, sq(5), sq(1), sq(2), sq(1), 1}},
		{"fsrcnn shrink 1x1 56-12 1080p", convCase{1, 56, 1080, 1920, 12, sq(1), sq(1), sq(0), sq(1), 1}},
		{"fsrcnn map 3x3 12-12 1080p", convCase{1, 12, 1080, 1920, 12, sq(3), sq(1), sq(1), sq(1), 1}},
		{"fsrcnn expand 1x1 12-56 1080p", convCase{1, 12, 1080, 1920, 56, sq(1), sq(1), sq(0), sq(1), 1}},
		{"srvgg 3x3 64-64 540p", convCase{1, 64, 540, 960, 64, sq(3), sq(1), sq(1), sq(1), 1}},
		{"style res 3x3 128-128 270x480", convCase{1, 128, 272, 482, 128, sq(3), sq(1), sq(0), sq(1), 1}},
		{"style conv1 9x9 3-32 1080p", convCase{1, 3, 1088, 1928, 32, sq(9), sq(1), sq(0), sq(1), 1}},
		{"style deconv2 3x3 64-32 1080p", convCase{1, 64, 1082, 1922, 32, sq(3), sq(1), sq(0), sq(1), 1}},
		{"style deconv3 9x9 32-3 1080p", convCase{1, 32, 1088, 1928, 3, sq(9), sq(1), sq(0), sq(1), 1}},
		{"fsrcnn convT 9x9 s2 56-1 1080p", convCase{1, 56, 1080, 1920, 1, sq(9), sq(2), sq(4), sq(1), 1}},
	} {
		if f := os.Getenv("LIGHT_CONV_BENCH"); f != "1" && !strings.Contains(c.name, f) {
			continue
		}
		x := mustNew(t, randF32(c.N*c.Cin*c.H*c.W, 1), []int{c.N, c.Cin, c.H, c.W}, gpu)
		w := mustNew(t, randF32(c.Cout*c.Cin*c.k[0]*c.k[1], 2), []int{c.Cout, c.Cin, c.k[0], c.k[1]}, gpu)
		b := mustNew(t, randF32(c.Cout, 3), []int{c.Cout}, gpu)
		// Recorded once and replayed: the time is the GPU's, without
		// allocation or zero fills.
		if err := d.BeginRecord(); err != nil {
			t.Fatal(err)
		}
		var y *tensor.Tensor
		if strings.Contains(c.name, "convT") {
			wt, _ := w.Reshape(c.Cin, c.Cout, c.k[0], c.k[1])
			y, err = ops.ConvTranspose2d(x, wt, b, ops.ConvTranspose2dOpts{Stride: c.s, Padding: c.p, OutputPadding: [2]int{c.s[0] - 1, c.s[1] - 1}})
		} else {
			y, err = ops.Conv2d(x, w, b, c.s, c.p)
		}
		if err != nil {
			d.AbortRecord()
			t.Fatal(err)
		}
		plan, err := d.EndRecord()
		if err != nil {
			t.Fatal(err)
		}
		if err := plan.Run(); err != nil {
			t.Fatal(err)
		}
		syncOK(t, d, c.name+" warm-up")
		// Best of three batches: an iGPU's clocks wander.
		const iters = 5
		ms := math.Inf(1)
		for range 3 {
			t0 := time.Now()
			for range iters {
				if err := plan.Run(); err != nil {
					t.Fatal(err)
				}
			}
			syncOK(t, d, c.name)
			ms = min(ms, float64(time.Since(t0).Microseconds())/1000/iters)
		}
		plan.Release()
		_ = y
		Ho := (c.H+2*c.p[0]-c.k[0])/c.s[0] + 1
		Wo := (c.W+2*c.p[1]-c.k[1])/c.s[1] + 1
		if strings.Contains(c.name, "convT") { // useful taps only
			Ho, Wo = c.H, c.W
		}
		gflop := 2 * float64(Ho*Wo*c.Cout*c.Cin*c.k[0]*c.k[1]) / 1e9
		t.Logf("%-32s %8.2f ms  %6.0f GFLOP/s", c.name, ms, gflop/ms*1000)
	}
}

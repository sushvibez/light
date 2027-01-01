package models

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// tecoConv16Bar is the 16-bit path's bar against the reference frames, of
// their max: F16 keeps 11 significant bits, BF16 8.
var tecoConv16Bar = map[dtype.DType]float64{dtype.F16: 3e-3, dtype.BF16: 2e-2}

// TestTemporalUpscaler16MatchesReference runs the tiny FRNets of
// TestTemporalUpscalerMatchesReference with SetConv16 (F16 and BF16) on
// CUDA: FNet's motion and every output frame of the recurrence within
// tecoConv16Bar of the reference's max. The tiny nets' 8 features are too
// few for the tensor-core kernels, so this runs the separate 16-bit ops
// (cuDNN's convolutions); the full-size shapes are checked against F32 by
// TestTemporalUpscaler16Bench.
func TestTemporalUpscaler16MatchesReference(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	ref, _, err := safetensors.LoadFiles([]string{"testdata/temporal-sr-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	lr := ref["lr"]
	frame := func(i int) *tensor.Tensor {
		f, err := lr.Narrow(0, i, 1)
		if err == nil {
			f, err = f.Contiguous()
		}
		if err == nil {
			f, err = f.To(dev)
		}
		if err != nil {
			t.Fatal(err)
		}
		return f
	}
	for _, dt := range []dtype.DType{dtype.F16, dtype.BF16} {
		for _, c := range []struct{ key, name string }{{"bd4", "tecogan-bd"}, {"bi2", "frvsr-bi"}} {
			u, err := newTemporalUpscaler(c.name, tecoTinyWeights(t, c.key), dev)
			if err != nil {
				t.Fatal(err)
			}
			if err := u.SetConv16(dt); err != nil {
				t.Fatal(err)
			}
			fl, err := u.Flow(frame(1), frame(0))
			if err != nil {
				t.Fatal(err)
			}
			tecoRel(t, fmt.Sprintf("%v %s flow", dt, c.key), fl, ref[c.key+"_flow"], tecoConv16Bar[dt])
			var outs []*tensor.Tensor
			for i := range lr.Dim(0) {
				hr, err := u.Next(frame(i))
				if err != nil {
					t.Fatal(err)
				}
				if hr.DType() != dtype.F32 {
					t.Fatalf("%v: output %v, want F32", dt, hr.DType())
				}
				outs = append(outs, hr)
			}
			all, err := ops.Concat(outs, 0)
			if err != nil {
				t.Fatal(err)
			}
			tecoRel(t, fmt.Sprintf("%v %s frames", dt, c.key), all, ref[c.key+"_hr"], tecoConv16Bar[dt])
			if err := u.SetConv16(dtype.F32); err != nil || u.use16 {
				t.Fatalf("SetConv16(F32): %v, still 16-bit", err)
			}
		}
	}
}

// tecoRel logs and checks got's max difference to want (F32, CPU) against
// bar times want's max.
func tecoRel(t *testing.T, name string, got, want *tensor.Tensor, bar float64) float64 {
	t.Helper()
	g, w := tecoHost(t, got), tensor.MustSlice[float32](want)
	if len(g) != len(w) {
		t.Fatalf("%s: %d values, want %d", name, len(g), len(w))
	}
	var d, m float64
	for i := range w {
		d, m = max(d, math.Abs(float64(g[i]-w[i]))), max(m, math.Abs(float64(w[i])))
	}
	t.Logf("%s: max diff %.3g of max %.3g (%.2g, bar %.2g)", name, d, m, d/m, bar)
	if d > bar*m {
		t.Errorf("%s: max diff %.3g > %.2g of the max %.3g", name, d, bar, m)
	}
	return d / m
}

func tecoHost(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	y, err := ops.Cast(x, dtype.F32)
	if err == nil {
		y, err = y.To(device.CPU())
	}
	if err == nil {
		y, err = y.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](y)
}

// tecoFullRandom is a full-size FRNet state dict (64 features, 10 blocks,
// 4x) with random weights N(0, 0.5 / fan_in), biases small.
func tecoFullRandom(rng *rand.Rand) map[string]*tensor.Tensor {
	sd := map[string]*tensor.Tensor{}
	conv := func(name string, out, in, k int) {
		sd[name+".weight"] = randTensor(rng, 0, math.Sqrt(0.5/float64(in*k*k)), out, in, k, k)
		sd[name+".bias"] = randTensor(rng, 0, 0.01, out)
	}
	ch := [][2]int{{6, 32}, {32, 64}, {64, 128}, {128, 256}, {256, 128}, {128, 64}, {64, 32}}
	for i, blk := range []string{"encoder1", "encoder2", "encoder3", "decoder1", "decoder2", "decoder3", "flow"} {
		in, out := ch[i][0], ch[i][1]
		conv("fnet."+blk+".0", out, in, 3)
		if blk == "flow" {
			conv("fnet.flow.2", 2, out, 3)
		} else {
			conv("fnet."+blk+".2", out, out, 3)
		}
	}
	conv("srnet.conv_in.0", 64, 3*17, 3)
	for i := range 10 {
		conv(fmt.Sprintf("srnet.resblocks.%d.conv.0", i), 64, 64, 3)
		conv(fmt.Sprintf("srnet.resblocks.%d.conv.2", i), 64, 64, 3)
	}
	for _, k := range []string{"srnet.conv_up.0", "srnet.conv_up.2"} {
		// ConvTranspose2d weights are (Cin, Cout, 3, 3).
		sd[k+".weight"] = randTensor(rng, 0, math.Sqrt(0.5/float64(64*9)), 64, 64, 3, 3)
		sd[k+".bias"] = randTensor(rng, 0, 0.01, 64)
	}
	conv("srnet.conv_out", 3, 64, 3)
	return sd
}

// tecoSynthFrames are n frames (1, 3, h, w) in [0, 1] of a smooth pattern
// moving by about a pixel a frame, on dev.
func tecoSynthFrames(t *testing.T, n, h, w int, dev device.Device) []*tensor.Tensor {
	var out []*tensor.Tensor
	for k := range n {
		v := make([]float32, 3*h*w)
		for c := range 3 {
			for y := range h {
				for x := range w {
					fx, fy := float64(x)+1.3*float64(k), float64(y)+0.7*float64(k)
					s := math.Sin(fx*0.11+float64(c)) * math.Cos(fy*0.07-0.5*float64(c))
					s += 0.5 * math.Sin((fx+fy)*0.31)
					v[(c*h+y)*w+x] = float32(0.5 + 0.3*s)
				}
			}
		}
		x, err := tensor.New(v, []int{1, 3, h, w}, device.CPU())
		if err == nil {
			x, err = x.To(dev)
		}
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, x)
	}
	return out
}

// TestTemporalUpscaler16Bench times a full-size FRNet (random weights)
// frame on CUDA in F32 and with SetConv16 (F16, BF16) at 480x270 -> 1080p
// (LIGHT_TECO_SIZES, e.g. "160x96,320x180,480x270", picks others), and
// compares each 16-bit run's frames of a moving pattern to F32's: max
// difference and 8-bit PSNR. LIGHT_PROFILE_GPU=1 adds the per-kernel GPU
// time of one frame. LIGHT_TECO_BENCH=1 to run.
func TestTemporalUpscaler16Bench(t *testing.T) {
	if os.Getenv("LIGHT_TECO_BENCH") != "1" {
		t.Skip("LIGHT_TECO_BENCH=1 to run")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	u, err := newTemporalUpscaler("tecogan-bd", tecoFullRandom(rand.New(rand.NewPCG(11, 12))), dev)
	if err != nil {
		t.Fatal(err)
	}
	sizes := "480x270"
	if s := os.Getenv("LIGHT_TECO_SIZES"); s != "" {
		sizes = s
	}
	for _, size := range strings.Split(sizes, ",") {
		var w, h int
		if _, err := fmt.Sscanf(size, "%dx%d", &w, &h); err != nil {
			t.Fatal(err)
		}
		frames := tecoSynthFrames(t, 8, h, w, dev)
		var ref [][]float32
		for _, dt := range []dtype.DType{dtype.F32, dtype.F16, dtype.BF16} {
			if err := u.SetConv16(dt); err != nil {
				t.Fatal(err)
			}
			// Quality: the recurrence over the moving frames.
			u.Reset()
			var outs [][]float32
			for _, f := range frames {
				y, err := u.Next(f)
				if err != nil {
					t.Fatal(err)
				}
				outs = append(outs, tecoHost(t, y))
			}
			if dt == dtype.F32 {
				ref = outs
			} else {
				worst, md := math.Inf(1), 0.0
				var sq, cnt float64
				for i := range outs {
					var fsq float64
					for j, v := range outs[i] {
						md = max(md, math.Abs(float64(v-ref[i][j])))
						d := float64(tecoU8(v)) - float64(tecoU8(ref[i][j]))
						fsq += d * d
					}
					worst = min(worst, tecoPSNR(fsq/float64(len(outs[i]))))
					sq, cnt = sq+fsq, cnt+float64(len(outs[i]))
				}
				t.Logf("%s %v vs F32 over %d frames: max diff %.3g, 8-bit PSNR %.2f dB over all, worst frame %.2f dB",
					size, dt, len(outs), md, tecoPSNR(sq/cnt), worst)
			}
			// Speed: the same frame again and again (recurrent).
			x := frames[0]
			var times []float64
			for i := range 23 {
				if err := cudart.DeviceSynchronize(); err != nil {
					t.Fatal(err)
				}
				t0 := time.Now()
				if _, err := u.Next(x); err != nil {
					t.Fatal(err)
				}
				if err := cudart.DeviceSynchronize(); err != nil {
					t.Fatal(err)
				}
				if i >= 3 {
					times = append(times, float64(time.Since(t0).Microseconds())/1000)
				}
			}
			sort.Float64s(times)
			t.Logf("%s -> %dx%d %v: median %.2f ms a frame, min %.2f, max %.2f",
				size, 4*w, 4*h, dt, times[len(times)/2], times[0], times[len(times)-1])
			if os.Getenv("LIGHT_PROFILE_GPU") != "" {
				cudart.StartGPUTrace()
				if _, err := u.Next(x); err != nil {
					t.Fatal(err)
				}
				gt, err := cudart.StopGPUTrace()
				if err != nil {
					t.Fatal(err)
				}
				var sum float64
				for _, v := range gt {
					sum += v.Micros
				}
				t.Logf("%s %v GPU time by kernel (%.2f ms traced):%s", size, dt, sum/1000, cudart.GPUTraceTop(gt, 20))
			}
		}
	}
	if err := u.SetConv16(dtype.F32); err != nil {
		t.Fatal(err)
	}

	// conv_out at 1080p from 16-bit features: the one-kernel small-Cout
	// path (OutF32) against cuDNN's 16-bit convolution, a cast and the
	// bias and residual added in F32.
	rng := rand.New(rand.NewPCG(1, 1))
	gpu := func(x *tensor.Tensor) *tensor.Tensor {
		y, err := x.To(dev)
		if err != nil {
			t.Fatal(err)
		}
		return y
	}
	x32 := gpu(randTensor(rng, 0, 1, 1, 64, 1080, 1920))
	w32 := gpu(randTensor(rng, 0, 0.04, 3, 64, 3, 3))
	b := gpu(randTensor(rng, 0, 0.1, 3))
	res := gpu(randTensor(rng, 0.5, 0.2, 1, 3, 1080, 1920))
	for _, dt := range []dtype.DType{dtype.F16, dtype.BF16} {
		x, err := ops.Cast(x32, dt)
		if err != nil {
			t.Fatal(err)
		}
		w, err := ops.Cast(w32, dt)
		if err != nil {
			t.Fatal(err)
		}
		best := func(f func() (*tensor.Tensor, error)) (float64, *tensor.Tensor) {
			var ms float64
			var y *tensor.Tensor
			for i := range 6 {
				if err := cudart.DeviceSynchronize(); err != nil {
					t.Fatal(err)
				}
				t0 := time.Now()
				var err error
				if y, err = f(); err != nil {
					t.Fatal(err)
				}
				if err := cudart.DeviceSynchronize(); err != nil {
					t.Fatal(err)
				}
				if el := float64(time.Since(t0).Microseconds()) / 1000; i > 0 && (ms == 0 || el < ms) {
					ms = el
				}
			}
			return ms, y
		}
		one, yf := best(func() (*tensor.Tensor, error) {
			return ops.Conv2dFused(x, w, b, [2]int{1, 1}, [2]int{1, 1}, ops.ConvFusion{Residual: res, OutF32: true})
		})
		sep, ys := best(func() (*tensor.Tensor, error) {
			y, err := ops.Conv2d(x, w, nil, [2]int{1, 1}, [2]int{1, 1})
			if err == nil {
				y, err = ops.Cast(y, dtype.F32)
			}
			if err == nil {
				var bb *tensor.Tensor
				if bb, err = b.Reshape(1, 3, 1, 1); err == nil {
					y, err = ops.Add(y, bb)
				}
			}
			if err == nil {
				y, err = ops.Add(y, res)
			}
			return y, err
		})
		a, c := tecoHost(t, yf), tecoHost(t, ys)
		var d float64
		for i := range a {
			d = max(d, math.Abs(float64(a[i]-c[i])))
		}
		t.Logf("conv_out 64->3 at 1080p, %v in, F32 out: one kernel %.3f ms, cuDNN + cast + bias + residual %.3f ms (max diff %.3g)", dt, one, sep, d)
	}
}

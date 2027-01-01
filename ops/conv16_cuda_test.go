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
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// conv16Bar is the 16-bit convolutions' bar (TestCUDAConv3dCudnn's): the
// max abs difference to the F32 result over the output's max, BF16 / F16
// rounding inputs and output with F32 accumulation.
var conv16Bar = map[dtype.DType]float64{dtype.BF16: 2e-2, dtype.F16: 3e-3}

// conv16Mant is the explicit mantissa bits of BF16 / F16.
var conv16Mant = map[dtype.DType]int{dtype.BF16: 7, dtype.F16: 10}

// cc80OrSkip skips t below compute capability 8.0, where what (the
// tensor-core kernels under test) does not run.
func cc80OrSkip(t *testing.T, what string) {
	p, err := cudart.GetDeviceProperties(0)
	if err != nil {
		t.Fatal(err)
	}
	if cc := p.ComputeMajor*10 + p.ComputeMinor; cc < 80 {
		t.Skipf("%s need compute capability 8.0 (have %d.%d)", what, p.ComputeMajor, p.ComputeMinor)
	}
}

// cast16 is x cast to dt (x itself when it is dt); round16 x rounded to
// dt and widened back to F32.
func cast16(t *testing.T, x *tensor.Tensor, dt dtype.DType) *tensor.Tensor {
	t.Helper()
	if x.DType() == dt {
		return x
	}
	y, err := ops.Cast(x, dt)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

func round16(t *testing.T, x *tensor.Tensor, dt dtype.DType) *tensor.Tensor {
	return cast16(t, cast16(t, x, dt), dtype.F32)
}

func cpuF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	if x.DType() != dtype.F32 {
		x = cast16(t, x, dtype.F32)
	}
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](c)
}

// conv32Bar is the max abs difference, over the output's max, between two
// F32 sums of the same 16-bit products in different orders (tensor cores
// against Light's F32 FMA chains).
const conv32Bar = 2e-5

// offRounded counts the values of got (16-bit) further from want (F32)
// rounded to dt than one unit in the last place of dt plus conv32Bar of
// want's max: got is the F32 result rounded once, up to the sums' order.
func offRounded(t *testing.T, got, want *tensor.Tensor, dt dtype.DType) int {
	g, w := cpuF32(t, got), cpuF32(t, round16(t, want, dt))
	if len(g) != len(w) {
		t.Fatalf("lengths %d vs %d", len(g), len(w))
	}
	order := conv32Bar * conv3dMaxAbs(t, want)
	n := 0
	for i := range g {
		ulp := math.Abs(float64(w[i])) * math.Ldexp(1, -conv16Mant[dt])
		if math.Abs(float64(g[i]-w[i])) > ulp+order {
			n++
		}
	}
	return n
}

// light16 reports whether Light's 16-bit kernels take cout output
// channels (fewer go to cuDNN, the fused ops to the separate ones).
func light16(cout int) bool { return cout >= 16 }

// TestCUDAConvLight16 checks Light's BF16 / F16 tensor-core convolutions:
// against the F32 convolution of the same rounded operands (every value
// within one unit in the last place of the F32 result rounded once; with
// an F32 output, near the F32 result), against cuDNN's 16-bit convolution
// and the unrounded F32 one within the 16-bit bars, and the fused
// epilogues (bias, ReLU / leaky / PReLU / SiLU, pixel shuffle, residual,
// end padding; 3-D causal padding) against the separate 16-bit ops: bit for
// bit where rounding once and twice agree (no activation or ReLU, shuffle,
// no residual), else within the bars, the fused result within one unit of
// the rounded F32 one.
func TestCUDAConvLight16(t *testing.T) {
	gpu := gpuOrSkip(t)
	cc80OrSkip(t, "Light's 16-bit convolutions")
	rng := rand.New(rand.NewPCG(17, 19))
	cases := []conv2dCase{
		{1, 64, 27, 48, 64, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},   // TecoGAN residual block
		{1, 51, 20, 30, 64, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},   // Cin off the K step
		{1, 64, 41, 61, 256, 2, 2, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true},  // subpixel 2x2, 128 tile
		{1, 64, 50, 70, 3, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},    // conv_out: small-Cout kernel
		{1, 6, 21, 37, 2, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},     // small Cout 3x3, Cin off the 4-channel step
		{2, 7, 19, 23, 2, 5, 3, [2]int{1, 1}, [2]int{2, 1}, [2]int{1, 1}, false},    // small Cout, odd kernel
		{1, 96, 17, 29, 96, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},   // 96 channels
		{1, 33, 15, 21, 192, 3, 3, [2]int{2, 2}, [2]int{1, 1}, [2]int{1, 1}, true},  // stride 2
		{2, 20, 22, 18, 40, 3, 3, [2]int{1, 2}, [2]int{2, 2}, [2]int{2, 2}, true},   // dilation 2
		{1, 130, 9, 11, 129, 1, 1, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false}, // 1x1, Cout one past a tile
		{3, 16, 5, 300, 17, 3, 1, [2]int{1, 3}, [2]int{1, 0}, [2]int{1, 1}, true},   // pixels off BN, batch 3
		{1, 4, 33, 35, 512, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},   // VAE conv_in: 4 latent channels
	}
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		for _, c := range cases {
			x := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cin, c.h, c.w))[0]
			w := toGPU(t, gpu, conv3dRand(t, rng, 1/math.Sqrt(float64(c.cin*c.kh*c.kw)), c.cout, c.cin, c.kh, c.kw))[0]
			var b, b16, br *tensor.Tensor
			if c.bias {
				b = toGPU(t, gpu, conv3dRand(t, rng, 0.5, c.cout))[0]
				b16, br = cast16(t, b, dt), round16(t, b, dt)
			}
			x16, w16 := cast16(t, x, dt), cast16(t, w, dt)
			exact, err := ops.Conv2dDilated(x, w, b, c.stride, c.pad, c.dil, 1) // unrounded F32
			if err != nil {
				t.Fatal(err)
			}
			want, err := ops.Conv2dDilated(round16(t, x, dt), round16(t, w, dt), br, c.stride, c.pad, c.dil, 1)
			if err != nil {
				t.Fatal(err)
			}
			scale := conv3dMaxAbs(t, exact)
			var light, dnn *tensor.Tensor
			withConvImpl("", func() { light, err = ops.Conv2dDilated(x16, w16, b16, c.stride, c.pad, c.dil, 1) })
			if err != nil {
				t.Fatalf("%v %v: %v", dt, c, err)
			}
			withConvImpl("cudnn", func() { dnn, err = ops.Conv2dDilated(x16, w16, b16, c.stride, c.pad, c.dil, 1) })
			if err != nil {
				t.Fatalf("%v %v cuDNN: %v", dt, c, err)
			}
			if n := offRounded(t, light, want, dt); light16(c.cout) && n != 0 {
				t.Errorf("%v %v: %d of %d values off the F32 result rounded once", dt, c, n, light.NumElements())
			}
			dL := maxAbsDiff(t, exact, cast16(t, light, dtype.F32)) / scale
			dC := maxAbsDiff(t, exact, cast16(t, dnn, dtype.F32)) / scale
			dLC := maxAbsDiff(t, cast16(t, dnn, dtype.F32), cast16(t, light, dtype.F32)) / scale
			t.Logf("%v %v: rel max diff to F32 Light %.3g cuDNN %.3g, Light to cuDNN %.3g", dt, c, dL, dC, dLC)
			if bar := conv16Bar[dt]; dL > bar || dLC > bar {
				t.Errorf("%v %v: rel max diff %.3g to F32, %.3g to cuDNN > %g", dt, c, dL, dLC, bar)
			}
			// The F32 output: the same sums, not rounded (the bias F32).
			if c.dil == [2]int{1, 1} && light16(c.cout) {
				got, err := ops.Conv2dFused(x16, w16, b, c.stride, c.pad, ops.ConvFusion{OutF32: true})
				if err != nil {
					t.Fatal(err)
				}
				want32, err := ops.Conv2d(round16(t, x, dt), round16(t, w, dt), b, c.stride, c.pad)
				if err != nil {
					t.Fatal(err)
				}
				d := maxAbsDiff(t, want32, got) / scale
				t.Logf("%v %v F32 out: rel max diff %.3g to the F32 conv of the rounded operands", dt, c, d)
				if d > conv32Bar {
					t.Errorf("%v %v F32 out: rel max diff %.3g to the F32 conv of the rounded operands", dt, c, d)
				}
			}
		}
	}

	// Fused epilogues: Conv2dFused in 16-bit against the separate ops.
	type fcase struct {
		c conv2dCase
		f ops.ConvFusion
	}
	base := conv2dCase{1, 32, 21, 37, 64, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true}
	small := conv2dCase{1, 32, 21, 37, 3, 3, 3, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true}
	sub := conv2dCase{1, 32, 21, 37, 64, 2, 2, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true}
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		for _, out32 := range []bool{false, false, true} {
			odt := dt
			if out32 {
				odt = dtype.F32
			}
			at := func(x *tensor.Tensor) *tensor.Tensor { return cast16(t, x, odt) }
			slope := at(toGPU(t, gpu, conv3dRand(t, rng, 0.3, 64))[0])
			slope1 := at(toGPU(t, gpu, conv3dRand(t, rng, 0.3, 1))[0])
			res := func(n, c, h, w int) *tensor.Tensor { return at(toGPU(t, gpu, conv3dRand(t, rng, 1, n, c, h, w))[0]) }
			fcases := []fcase{
				{base, ops.ConvFusion{}},
				{base, ops.ConvFusion{Act: "relu"}},
				{base, ops.ConvFusion{Act: "leaky", Alpha: 0.2}},
				{base, ops.ConvFusion{Act: "prelu", Slope: slope}},
				{base, ops.ConvFusion{Act: "prelu", Slope: slope1}},
				{base, ops.ConvFusion{Act: "silu"}},
				{base, ops.ConvFusion{Residual: res(1, 64, 21, 37)}},
				{base, ops.ConvFusion{Act: "relu", Residual: res(1, 64, 21, 37)}},
				{small, ops.ConvFusion{Residual: res(1, 3, 21, 37)}},
				{small, ops.ConvFusion{Act: "relu"}},
				{small, ops.ConvFusion{Act: "leaky", Alpha: 0.1}},
				{sub, ops.ConvFusion{Act: "relu", Shuffle: 2}},
				{sub, ops.ConvFusion{Act: "leaky", Alpha: 0.2, Shuffle: 2, Residual: res(1, 16, 20, 36)}},
				{sub, ops.ConvFusion{Shuffle: 4, Residual: res(1, 4, 20, 36)}},
				{sub, ops.ConvFusion{PadEnd: [2]int{1, 1}, Act: "relu", Shuffle: 2}}, // TecoGAN's sub-pixel conv
				{base, ops.ConvFusion{PadEnd: [2]int{2, 0}, Residual: res(1, 64, 23, 37)}},
			}
			for _, fc := range fcases {
				c, f := fc.c, fc.f
				f.OutF32 = out32
				x := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cin, c.h, c.w))[0]
				w := toGPU(t, gpu, conv3dRand(t, rng, 1/math.Sqrt(float64(c.cin*c.kh*c.kw)), c.cout, c.cin, c.kh, c.kw))[0]
				b := at(toGPU(t, gpu, conv3dRand(t, rng, 0.5, c.cout))[0])
				x16, w16 := cast16(t, x, dt), cast16(t, w, dt)
				fused, err := ops.Conv2dFused(x16, w16, b, c.stride, c.pad, f)
				if err != nil {
					t.Fatalf("%v %v %+v: %v", dt, c, f, err)
				}
				if fused.DType() != odt {
					t.Fatalf("%v %v: output %v, want %v", dt, c, fused.DType(), odt)
				}
				// The F32 fused op on the rounded operands (Light's F32
				// kernel; the bias, slopes and residual as given).
				f32 := f
				f32.OutF32 = false
				f32.Slope, f32.Residual = nil, nil
				if f.Slope != nil {
					f32.Slope = cast16(t, f.Slope, dtype.F32)
				}
				if f.Residual != nil {
					f32.Residual = cast16(t, f.Residual, dtype.F32)
				}
				want, err := ops.Conv2dFused(round16(t, x, dt), round16(t, w, dt), cast16(t, b, dtype.F32), c.stride, c.pad, f32)
				if err != nil {
					t.Fatal(err)
				}
				scale := conv3dMaxAbs(t, want)
				switch {
				case !light16(c.cout): // the separate ops on cuDNN, checked below
				case out32:
					if d := maxAbsDiff(t, want, fused) / scale; d > conv32Bar {
						t.Errorf("%v %v %+v F32 out: rel max diff %.3g to the F32 fused op", dt, c, f, d)
					}
				default:
					if n := offRounded(t, fused, want, dt); n != 0 {
						t.Errorf("%v %v act %q shuffle %d residual %v: %d of %d values off the F32 result rounded once",
							dt, c, f.Act, f.Shuffle, f.Residual != nil, n, fused.NumElements())
					}
				}
				// The separate ops, on Light's 16-bit conv and on cuDNN's.
				for _, impl := range []string{"", "cudnn"} {
					var y *tensor.Tensor
					withConvImpl(impl, func() {
						xs := x16
						if pe := f.PadEnd; pe != [2]int{} {
							if xs, err = ops.Pad(xs, 3, 0, pe[1]); err == nil {
								xs, err = ops.Pad(xs, 2, 0, pe[0])
							}
							if err != nil {
								t.Fatal(err)
							}
						}
						if out32 {
							if y, err = ops.Conv2d(xs, w16, nil, c.stride, c.pad); err == nil {
								if y, err = ops.Cast(y, dtype.F32); err == nil {
									var br *tensor.Tensor
									if br, err = b.Reshape(1, c.cout, 1, 1); err == nil {
										y, err = ops.Add(y, br)
									}
								}
							}
						} else {
							y, err = ops.Conv2d(xs, w16, b, c.stride, c.pad)
						}
						if err != nil {
							t.Fatal(err)
						}
						switch f.Act {
						case "relu":
							y, err = ops.Relu(y)
						case "leaky":
							y, err = ops.LeakyReLU(y, f.Alpha)
						case "prelu":
							y, err = ops.PReLU(y, f.Slope)
						case "silu":
							y, err = ops.SiLU(y)
						}
						if err == nil && f.Shuffle > 1 {
							y, err = ops.PixelShuffle(y, f.Shuffle)
						}
						if err == nil && f.Residual != nil {
							r := f.Residual
							if f.Shuffle > 1 {
								if r, err = ops.UpsampleNearest(r, [2]int{f.Shuffle, f.Shuffle}); err != nil {
									t.Fatal(err)
								}
							}
							y, err = ops.Add(y, r)
						}
						if err != nil {
							t.Fatal(err)
						}
						if impl == "cudnn" {
							// Conv2dFused's own fallback: these ops.
							fb, err := ops.Conv2dFused(x16, w16, b, c.stride, c.pad, f)
							if err != nil {
								t.Fatal(err)
							}
							if n := bitsDiffer(t, cast16(t, fb, dtype.F32), cast16(t, y, dtype.F32)); n != 0 {
								t.Errorf("cuDNN %v %v %+v: Conv2dFused's fallback: %d values differ from the separate ops", dt, c, f, n)
							}
						}
					})
					once := (f.Act == "" || f.Act == "relu") && f.Residual == nil
					if impl == "" && once && !out32 {
						if n := bitsDiffer(t, cast16(t, fused, dtype.F32), cast16(t, y, dtype.F32)); n != 0 {
							t.Errorf("%v %v act %q shuffle %d: %d of %d values differ from the separate ops", dt, c, f.Act, f.Shuffle, n, y.NumElements())
						}
						continue
					}
					// (With an F32 output the separate ops round the
					// convolution to 16 bits, the fused kernel does not.)
					if d := maxAbsDiff(t, cast16(t, fused, dtype.F32), cast16(t, y, dtype.F32)) / scale; d > conv16Bar[dt] {
						t.Errorf("impl %q %v %v act %q shuffle %d residual %v: rel max diff %.3g to the separate ops > %g",
							impl, dt, c, f.Act, f.Shuffle, f.Residual != nil, d, conv16Bar[dt])
					}
				}
			}
		}
	}

	// 3-D: Conv3d and Conv3dFused (residual, activation, causal padding) in
	// 16-bit against the F32 ones and the separate ops.
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		for _, c := range []conv3dCase{
			{1, 32, 6, 20, 24, 32, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true},
			{1, 48, 3, 16, 16, 96, 3, 1, 1, [3]int{1, 1, 1}, [3]int{0, 0, 0}, true}, // up3d time conv
			{1, 24, 4, 33, 41, 24, 1, 3, 3, [3]int{1, 2, 2}, [3]int{0, 0, 0}, true}, // down2d
			{1, 16, 5, 9, 11, 3, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true},   // conv_out
			{2, 5, 7, 9, 8, 17, 2, 3, 2, [3]int{2, 1, 3}, [3]int{1, 0, 1}, true},    // odd strides / padding
		} {
			x := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cin, c.d, c.h, c.w))[0]
			w := toGPU(t, gpu, conv3dRand(t, rng, 1/math.Sqrt(float64(c.cin*c.kd*c.kh*c.kw)), c.cout, c.cin, c.kd, c.kh, c.kw))[0]
			b := toGPU(t, gpu, conv3dRand(t, rng, 0.5, c.cout))[0]
			x16, w16, b16 := cast16(t, x, dt), cast16(t, w, dt), cast16(t, b, dt)
			xr, wr, br := round16(t, x, dt), round16(t, w, dt), round16(t, b, dt)
			od := func(front int) []int {
				o := []int{c.n, c.cout, 0, 0, 0}
				for i, v := range []int{c.d + front, c.h, c.w} {
					k := []int{c.kd, c.kh, c.kw}[i]
					o[2+i] = (v+2*c.pad[i]-k)/c.stride[i] + 1
				}
				return o
			}
			for _, cp := range []int{0, 2} {
				for _, out32 := range []bool{false, true} {
					odt, bb := dt, b16
					if out32 {
						odt, bb = dtype.F32, b
					}
					r := cast16(t, toGPU(t, gpu, conv3dRand(t, rng, 1, od(cp)...))[0], odt)
					for _, f := range []ops.ConvFusion{{}, {Residual: r}, {Act: "silu", Residual: r}, {Act: "leaky", Alpha: 0.2}, {Act: "relu"}} {
						f.CausalPad, f.OutF32 = cp, out32
						fused, err := ops.Conv3dFused(x16, w16, bb, c.stride, c.pad, f)
						if err != nil {
							t.Fatalf("%v %v %+v: %v", dt, c, f, err)
						}
						f32 := f
						f32.OutF32 = false
						if f.Residual != nil {
							f32.Residual = cast16(t, f.Residual, dtype.F32)
						}
						bw := br
						if out32 {
							bw = b
						}
						want, err := ops.Conv3dFused(xr, wr, bw, c.stride, c.pad, f32)
						if err != nil {
							t.Fatal(err)
						}
						scale := conv3dMaxAbs(t, want)
						if !light16(c.cout) {
							// The separate ops on cuDNN, checked below.
						} else if out32 {
							if d := maxAbsDiff(t, want, fused) / scale; d > conv32Bar {
								t.Errorf("%v %v %+v F32 out: rel max diff %.3g to the F32 fused op", dt, c, f, d)
							}
						} else if n := offRounded(t, fused, want, dt); n != 0 {
							t.Errorf("%v %v act %q causal %d residual %v: %d of %d values off the F32 result rounded once",
								dt, c, f.Act, cp, f.Residual != nil, n, fused.NumElements())
						}
						// Separate ops on cuDNN's 16-bit convolution.
						var y *tensor.Tensor
						withConvImpl("cudnn", func() {
							xs := x16
							if cp > 0 {
								if xs, err = ops.Pad(xs, 2, cp, 0); err != nil {
									t.Fatal(err)
								}
							}
							if out32 {
								if y, err = ops.Conv3d(xs, w16, nil, c.stride, c.pad); err == nil {
									if y, err = ops.Cast(y, dtype.F32); err == nil {
										var b5 *tensor.Tensor
										if b5, err = b.Reshape(1, c.cout, 1, 1, 1); err == nil {
											y, err = ops.Add(y, b5)
										}
									}
								}
							} else {
								y, err = ops.Conv3d(xs, w16, b16, c.stride, c.pad)
							}
							switch {
							case err != nil:
							case f.Act == "silu":
								y, err = ops.SiLU(y)
							case f.Act == "leaky":
								y, err = ops.LeakyReLU(y, f.Alpha)
							case f.Act == "relu":
								y, err = ops.Relu(y)
							}
							if err == nil && f.Residual != nil {
								y, err = ops.Add(y, f.Residual)
							}
							if err != nil {
								t.Fatal(err)
							}
							// Conv3dFused's own fallback: these ops.
							fb, err := ops.Conv3dFused(x16, w16, bb, c.stride, c.pad, f)
							if err != nil {
								t.Fatal(err)
							}
							if n := bitsDiffer(t, cast16(t, fb, dtype.F32), cast16(t, y, dtype.F32)); n != 0 {
								t.Errorf("cuDNN %v %v %+v: Conv3dFused's fallback: %d values differ from the separate ops", dt, c, f, n)
							}
						})
						if d := maxAbsDiff(t, cast16(t, fused, dtype.F32), cast16(t, y, dtype.F32)) / scale; d > conv16Bar[dt] {
							t.Errorf("%v %v act %q causal %d: rel max diff %.3g to cuDNN's separate ops > %g", dt, c, f.Act, cp, d, conv16Bar[dt])
						}
					}
				}
			}
		}
	}
}

// TestCUDAConvLight16Bench times Light's 16-bit convolutions against
// cuDNN's 16-bit ones and Light's F32 on the TecoGAN and VAE layers.
// LIGHT_CONV_BENCH=1 go test ./ops -run TestCUDAConvLight16Bench -v
func TestCUDAConvLight16Bench(t *testing.T) {
	if os.Getenv("LIGHT_CONV_BENCH") != "1" {
		t.Skip("LIGHT_CONV_BENCH=1 to run")
	}
	gpu := gpuOrSkip(t)
	cc80OrSkip(t, "Light's 16-bit convolutions")
	rng := rand.New(rand.NewPCG(5, 7))
	two := func(cin, h, w, cout, k, pad int) conv3dCase {
		return conv3dCase{1, cin, 1, h, w, cout, 1, k, k, [3]int{1, 1, 1}, [3]int{0, pad, pad}, true}
	}
	layers := []struct {
		name string
		c    conv3dCase
	}{
		{"teco res 3x3 64", two(64, 270, 480, 64, 3, 1)},
		{"teco conv_out 64->3 1080p", two(64, 1080, 1920, 3, 3, 1)},
		{"teco subpixel 2x2 64->256", two(64, 541, 961, 256, 2, 0)},
		{"sd vae 3x3 512 128x128", two(512, 128, 128, 512, 3, 1)},
		{"sd vae 3x3 512 256x256", two(512, 256, 256, 512, 3, 1)},
		{"sd vae 3x3 256 512x512", two(256, 512, 512, 256, 3, 1)},
		{"sd vae 3x3 128 1024x1024", two(128, 1024, 1024, 128, 3, 1)},
		{"sd vae conv_out 128->3 1024", two(128, 1024, 1024, 3, 3, 1)},
		{"wan 384 @60x104", conv3dCase{1, 384, 6, 60, 104, 384, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}},
		{"wan 192 @240x416", conv3dCase{1, 192, 6, 240, 416, 192, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}},
		{"wan 96 @480x832", conv3dCase{1, 96, 6, 480, 832, 96, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}},
		{"wan conv_out 96->3", conv3dCase{1, 96, 6, 480, 832, 3, 3, 3, 3, [3]int{1, 1, 1}, [3]int{0, 1, 1}, true}},
	}
	for _, l := range layers {
		c := l.c
		g := toGPU(t, gpu, conv3dRand(t, rng, 1, c.n, c.cin, c.d, c.h, c.w),
			conv3dRand(t, rng, 0.02, c.cout, c.cin, c.kd, c.kh, c.kw), conv3dRand(t, rng, 0.5, c.cout))
		twoD := c.d == 1 && c.kd == 1
		var ref *tensor.Tensor
		for _, mode := range []string{"light F32", "cudnn BF16", "light BF16", "cudnn F16", "light F16"} {
			dt := map[string]dtype.DType{"light F32": dtype.F32, "cudnn BF16": dtype.BF16, "light BF16": dtype.BF16,
				"cudnn F16": dtype.F16, "light F16": dtype.F16}[mode]
			x, w, b := g[0], g[1], g[2]
			if dt != dtype.F32 {
				x, w, b = cast16(t, x, dt), cast16(t, w, dt), cast16(t, b, dt)
			}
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
					return ops.Conv2d(x, w, b, [2]int{c.stride[1], c.stride[2]}, [2]int{c.pad[1], c.pad[2]})
				}
				return ops.Conv3d(x, w, b, c.stride, c.pad)
			}
			impl := ""
			if mode[:5] == "cudnn" {
				impl = "cudnn"
			}
			withConvImpl(impl, func() {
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
						t.Fatalf("%s %s: %v", l.name, mode, err)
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
				y32 := y
				if dt != dtype.F32 {
					y32 = cast16(t, y, dtype.F32)
				}
				diff := ""
				if ref == nil {
					ref = y32
				} else {
					diff = fmt.Sprintf("  rel diff to F32 %.2g", maxAbsDiff(t, ref, y32)/conv3dMaxAbs(t, ref))
				}
				t.Logf("%-28s %-10s %8.3f ms %6.1f TFLOP/s%s", l.name, mode, float64(best.Microseconds())/1000, flops/best.Seconds()/1e12, diff)
			})
		}
	}
}

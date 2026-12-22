package ops_test

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// f8Case is one FP8 weight: codes (N, K) and a scale per (bR × bC) block.
type f8Case struct {
	name         string
	N, K, bR, bC int
	codes, scale []float32
}

func newF8Case(rng *rand.Rand, name string, N, K, bR, bC int, s float32) f8Case {
	c := f8Case{name: name, N: N, K: K, bR: bR, bC: bC, codes: make([]float32, N*K), scale: make([]float32, (N/bR)*(K/bC))}
	for i := range c.codes {
		c.codes[i] = dtype.F8FromF32(float32(rng.NormFloat64() * 60)).ToF32()
	}
	for i := range c.scale {
		c.scale[i] = s
		if s == 0 {
			c.scale[i] = float32(rng.Float64()*2e-3 + 1e-4)
		}
	}
	return c
}

// f8Devices: the CPU, plus CUDA / WebGPU when present.
func f8Devices(t *testing.T) []device.Device {
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	} else {
		t.Logf("no WebGPU: %v", err)
	}
	return devs
}

// MatMulF8W / MatMulF8PerTensor against x · dequant(W)ᵀ in F64: per-tensor
// (scale 1 and a non-trivial one) and block-scaled weights, odd shapes
// (K not a multiple of 4 or 8, a single row), M from 1 (GEMV) to 67 (tiled).
// On the CPU the result also matches the F32 GEMM of DequantizeF8Block's
// output up to summation order.
func TestMatMulF8W(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	cases := []f8Case{
		newF8Case(rng, "tensor-scale1", 96, 160, 96, 160, 1),
		newF8Case(rng, "tensor-scale", 37, 52, 37, 52, 0.0123),
		newF8Case(rng, "tensor-oddK", 5, 37, 5, 37, 0.5),
		newF8Case(rng, "block16", 48, 80, 16, 16, 0),
		newF8Case(rng, "block128", 256, 384, 128, 128, 0),
		newF8Case(rng, "one-row", 1, 64, 1, 32, 0),
	}
	for _, dev := range f8Devices(t) {
		for _, c := range cases {
			wf, _ := tensor.New(c.codes, []int{c.N, c.K}, device.CPU())
			w, err := ops.Cast(wf, dtype.F8E4M3)
			if err != nil {
				t.Fatal(err)
			}
			if w, err = w.To(dev); err != nil {
				t.Fatal(err)
			}
			s, _ := tensor.New(c.scale, []int{c.N / c.bR, c.K / c.bC}, dev)
			for _, M := range []int{1, 3, 8, 9, 67} {
				xs := make([]float32, M*c.K)
				for i := range xs {
					xs[i] = dtype.BF16FromF32(float32(rng.NormFloat64())).ToF32()
				}
				want := make([]float64, M*c.N)
				for m := range M {
					for n := range c.N {
						var acc float64
						for k := range c.K {
							acc += float64(xs[m*c.K+k]) * float64(c.codes[n*c.K+k]) * float64(c.scale[(n/c.bR)*(c.K/c.bC)+k/c.bC])
						}
						want[m*c.N+n] = acc
					}
				}
				for _, mixed := range []bool{false, true} {
					tag := fmt.Sprintf("%v %s M=%d mixed=%v", dev, c.name, M, mixed)
					x, _ := tensor.New(xs, []int{M, c.K}, dev)
					var y *tensor.Tensor
					if c.bR == c.N && c.bC == c.K {
						y, err = ops.MatMulF8PerTensor(x, w, c.scale[0], mixed)
					} else {
						y, err = ops.MatMulF8W(x, w, s, c.bR, c.bC, mixed)
					}
					if err != nil {
						t.Fatalf("%s: %v", tag, err)
					}
					if y.DType() != dtype.F32 || y.Dim(0) != M || y.Dim(1) != c.N {
						t.Fatalf("%s: got %v %v", tag, y.DType(), y.Shape())
					}
					yh, _ := y.To(device.CPU())
					got := tensor.MustSlice[float32](yh)
					// Mixed on CUDA rounds x and the weight to BF16 for the
					// GEMM (the fused GEMV, M ≤ 8 with K and bC multiples of
					// 16, does not).
					tol := 1e-5
					if mixed && device.IsCUDA(dev) && (M > 8 || c.K%16 != 0 || c.bC%16 != 0) {
						tol = 3e-2
					}
					scale := 0.0
					for _, v := range want {
						scale = max(scale, abs64(v))
					}
					var worst float64
					for i := range want {
						worst = max(worst, abs64(float64(got[i])-want[i])/scale)
					}
					if worst > tol {
						t.Errorf("%s: max error %.2e of max |y| %.3g (tol %g)", tag, worst, scale, tol)
					}
					if dev.Kind() == device.KindCPU && !mixed {
						dq, err := ops.DequantizeF8Block(w, s, c.bR, c.bC, dtype.F32)
						if err != nil {
							t.Fatal(err)
						}
						wT, _ := dq.Transpose(0, 1)
						ref, err := ops.MatMul(x, wT)
						if err != nil {
							t.Fatal(err)
						}
						r := tensor.MustSlice[float32](ref)
						var d float64
						for i := range r {
							d = max(d, abs64(float64(got[i]-r[i]))/scale)
						}
						if d > 1e-6 {
							t.Errorf("%s: %.2e from the dequantize + F32 GEMM path", tag, d)
						}
					}
				}
			}
		}
	}
}

// Benchmarks: ops.MatMulF8W (CPU / WebGPU: matmul_w8) against the
// dequantize + GEMM path it replaces and, for reference, a BF16 weight
// (MatMulW16); per-tensor scale, M in {1, 32, 512}.
func BenchmarkMatMulF8W(b *testing.B) {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	}
	rng := rand.New(rand.NewSource(1))
	for _, dev := range devs {
		for _, sh := range [][2]int{{2048, 2048}, {4096, 4096}, {8192, 2048}} {
			N, K := sh[0], sh[1]
			codes := make([]float32, N*K)
			for i := range codes {
				codes[i] = float32(rng.NormFloat64())
			}
			wf, _ := tensor.New(codes, []int{N, K}, device.CPU())
			w, _ := ops.Cast(wf, dtype.F8E4M3)
			w, _ = w.To(dev)
			w16, _ := ops.Cast(wf, dtype.BF16) // reference: the same shape with 16-bit storage
			w16, _ = w16.To(dev)
			s, _ := tensor.New([]float32{0.01}, []int{1, 1}, dev)
			for _, M := range []int{1, 32, 512} {
				xs := make([]float32, M*K)
				for i := range xs {
					xs[i] = float32(rng.NormFloat64())
				}
				x, _ := tensor.New(xs, []int{M, K}, dev)
				flops := 2 * float64(M) * float64(N) * float64(K)
				sync := func(y *tensor.Tensor) {
					if dev.Kind() != device.KindCPU {
						if _, err := y.To(device.CPU()); err != nil {
							b.Fatal(err)
						}
					}
				}
				b.Run(fmt.Sprintf("%v/N%d_K%d/M%d/w8", dev.Kind(), N, K, M), func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						y, err := ops.MatMulF8W(x, w, s, N, K, false)
						if err != nil {
							b.Fatal(err)
						}
						sync(y)
					}
					b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
				})
				if device.IsCUDA(dev) {
					// Weight-only FP8 with Mixed16 before MatMulF8W: a BF16
					// copy of the weight per call, then the tensor-core GEMM.
					b.Run(fmt.Sprintf("%v/N%d_K%d/M%d/w8-mixed", dev.Kind(), N, K, M), func(b *testing.B) {
						b.ReportAllocs()
						for b.Loop() {
							y, err := ops.MatMulF8W(x, w, s, N, K, true)
							if err != nil {
								b.Fatal(err)
							}
							sync(y)
						}
						b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
					})
					b.Run(fmt.Sprintf("%v/N%d_K%d/M%d/cast-bf16-mixed", dev.Kind(), N, K, M), func(b *testing.B) {
						b.ReportAllocs()
						for b.Loop() {
							wb, err := ops.Cast(w, dtype.BF16)
							if err != nil {
								b.Fatal(err)
							}
							wT, _ := wb.Transpose(0, 1)
							y, err := ops.MatMulMixed(x, wT)
							if err != nil {
								b.Fatal(err)
							}
							sync(y)
						}
						b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
					})
				}
				b.Run(fmt.Sprintf("%v/N%d_K%d/M%d/bf16-w16", dev.Kind(), N, K, M), func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						y, err := ops.MatMulW16(x, w16)
						if err != nil {
							b.Fatal(err)
						}
						sync(y)
					}
					b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
				})
				b.Run(fmt.Sprintf("%v/N%d_K%d/M%d/dequant", dev.Kind(), N, K, M), func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						dq, err := ops.DequantizeF8Block(w, s, N, K, dtype.F32)
						if err != nil {
							b.Skip(err) // no FP8 cast here (WebGPU)
						}
						wT, _ := dq.Transpose(0, 1)
						y, err := ops.MatMul(x, wT)
						if err != nil {
							b.Fatal(err)
						}
						sync(y)
					}
					b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
				})
			}
		}
	}
}

//go:build darwin && arm64 && !nometal

package metal_test

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Parity of the BF16 / F16 and FP8 kernels (half.go, mmx.go, conv16.go,
// fp8.go) against the CPU. Each Metal call must run without any CPU
// fallback, so a test cannot pass on the CPU's kernels.

// tol16 is one-to-two ulps of dt relative, plus as much absolute: both
// sides form the same F32 value up to F32 rounding and round it once, so
// they differ by at most one ulp where that value sits near a rounding
// boundary.
func tol16(dt dtype.DType) float64 {
	if dt == dtype.F16 {
		return 2e-3
	}
	return 1e-2
}

// castCPU is x (on the CPU) cast to dt.
func castCPU(t *testing.T, x *tensor.Tensor, dt dtype.DType) *tensor.Tensor {
	t.Helper()
	y, err := ops.Cast(x, dt)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

// anyToF32 is x's values on the CPU as F32.
func anyToF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if c.DType() != dtype.F32 {
		c = castCPU(t, c, dtype.F32)
	}
	return toCPUF32(t, c)
}

// refMode picks parity16's reference.
type refMode int

const (
	// viaF32: fn on the CPU over the inputs widened to F32, the result
	// rounded to the Metal output's dtype (the 16-bit contract, also for
	// ops the CPU has no 16-bit kernel for).
	viaF32 refMode = iota
	// cpuSame: fn on the CPU over the same inputs (the CPU's own kernel).
	cpuSame
)

// parity16 runs fn on ins (CPU tensors in their final dtypes) on the CPU
// reference and on Metal copies, requires no CPU fallback on Metal, and
// compares the outputs as F32.
func parity16(t *testing.T, name string, ins []*tensor.Tensor, fn func(xs ...*tensor.Tensor) (*tensor.Tensor, error), tol float64, mode refMode) {
	t.Helper()
	g := metalOrSkip(t)
	gins := make([]*tensor.Tensor, len(ins))
	for i, x := range ins {
		if x != nil {
			gins[i] = toGPU(t, x, g)
		}
	}
	registry.FallbackCounts(device.KindMetal, true)
	got, err := fn(gins...)
	if err != nil {
		t.Fatalf("%s Metal: %v", name, err)
	}
	if fb := registry.FallbackCounts(device.KindMetal, true); len(fb) > 0 {
		t.Errorf("%s: %s", name, devtest.FallbackSummary(fb))
	}
	if got.Device().Kind() != device.KindMetal {
		t.Fatalf("%s: output on %v, want Metal", name, got.Device())
	}
	refIns := ins
	if mode == viaF32 {
		refIns = make([]*tensor.Tensor, len(ins))
		for i, x := range ins {
			if x != nil && (x.DType() == dtype.BF16 || x.DType() == dtype.F16) {
				x = castCPU(t, x, dtype.F32)
			}
			refIns[i] = x
		}
	}
	want, err := fn(refIns...)
	if err != nil {
		t.Fatalf("%s CPU: %v", name, err)
	}
	if mode == viaF32 && want.DType() != got.DType() {
		want = castCPU(t, want, got.DType())
	}
	if want.DType() != got.DType() || !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: CPU %v %v, Metal %v %v", name, want.DType(), want.Shape(), got.DType(), got.Shape())
	}
	assertClose(t, name, anyToF32(t, want), anyToF32(t, got), tol)
}

// rand16 is n random values in [-2, 2) rounded to dt, on the CPU.
func rand16(t *testing.T, dt dtype.DType, dims []int, seed uint64) *tensor.Tensor {
	t.Helper()
	n := 1
	for _, d := range dims {
		n *= d
	}
	return castCPU(t, mustNew(t, randF32(n, seed), dims, device.CPU()), dt)
}

func TestHalfBinaryParity(t *testing.T) {
	cpu := device.CPU()
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		tol := tol16(dt)
		a := rand16(t, dt, []int{7, 111}, 1)
		b := rand16(t, dt, []int{7, 111}, 2)
		pos := make([]float32, 7*111)
		for i, v := range randF32(len(pos), 3) {
			pos[i] = float32(math.Abs(float64(v))) + 0.25
		}
		ap := castCPU(t, mustNew(t, pos, []int{7, 111}, cpu), dt)
		bp := castCPU(t, mustNew(t, randF32(7*111, 4), []int{7, 111}, cpu), dt)
		for name, fn := range map[string]func(a, b *tensor.Tensor) (*tensor.Tensor, error){
			"add": ops.Add, "sub": ops.Sub, "mul": ops.Mul, "div": ops.Div, "maximum": ops.Maximum, "minimum": ops.Minimum,
		} {
			t.Run(dt.String()+"/"+name, func(t *testing.T) {
				parity16(t, name, []*tensor.Tensor{a, b}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return fn(xs[0], xs[1]) }, tol, viaF32)
			})
		}
		t.Run(dt.String()+"/pow", func(t *testing.T) {
			parity16(t, "pow", []*tensor.Tensor{ap, bp}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Pow(xs[0], xs[1]) }, tol, viaF32)
		})
		x3 := rand16(t, dt, []int{2, 3, 4}, 5)
		row := rand16(t, dt, []int{4}, 6)
		col := rand16(t, dt, []int{3, 1}, 7)
		t.Run(dt.String()+"/add(row)", func(t *testing.T) {
			parity16(t, "add(row)", []*tensor.Tensor{x3, row}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Add(xs[0], xs[1]) }, tol, viaF32)
		})
		t.Run(dt.String()+"/mul(col)", func(t *testing.T) {
			parity16(t, "mul(col)", []*tensor.Tensor{x3, col}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Mul(xs[0], xs[1]) }, tol, viaF32)
		})
		m := rand16(t, dt, []int{6, 7}, 8)
		o := rand16(t, dt, []int{7, 6}, 9)
		t.Run(dt.String()+"/add(T)", func(t *testing.T) {
			parity16(t, "add(T)", []*tensor.Tensor{m, o}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				mT, err := xs[0].Transpose(0, 1)
				if err != nil {
					return nil, err
				}
				return ops.Add(mT, xs[1])
			}, tol, viaF32)
		})
		if dt == dtype.BF16 { // the CPU's own BF16 kernel agrees too
			t.Run("BF16/add(cpu)", func(t *testing.T) {
				parity16(t, "add", []*tensor.Tensor{a, b}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Add(xs[0], xs[1]) }, tol, cpuSame)
			})
		}
	}
}

func TestHalfUnaryParity(t *testing.T) {
	cpu := device.CPU()
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		tol := tol16(dt)
		a := rand16(t, dt, []int{7, 111}, 20)
		for name, fn := range map[string]func(*tensor.Tensor) (*tensor.Tensor, error){
			"neg": ops.Neg, "exp": ops.Exp, "relu": ops.Relu, "sigmoid": ops.Sigmoid,
			"tanh": ops.Tanh, "silu": ops.SiLU, "gelu": ops.Gelu, "gelu_erf": ops.GeluErf, "abs": ops.Abs,
			"sin": ops.Sin, "cos": ops.Cos, "floor": ops.Floor, "ceil": ops.Ceil, "round": ops.Round,
			"erf":        ops.Erf,
			"leaky_relu": func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.LeakyReLU(x, 0.2) },
			"clamp":      func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.Clamp(x, -0.5, 0.75) },
			"affine":     func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.Affine(x, 1.5, -0.25) },
			"elu":        func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.ELU(x, 1.0) },
		} {
			t.Run(dt.String()+"/"+name, func(t *testing.T) {
				parity16(t, name, []*tensor.Tensor{a}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return fn(xs[0]) }, tol, viaF32)
			})
		}
		pos := make([]float32, 7*111)
		for i, v := range randF32(len(pos), 21) {
			pos[i] = float32(math.Abs(float64(v))) + 0.05
		}
		ap := castCPU(t, mustNew(t, pos, []int{7, 111}, cpu), dt)
		for name, fn := range map[string]func(*tensor.Tensor) (*tensor.Tensor, error){"log": ops.Log, "sqrt": ops.Sqrt} {
			t.Run(dt.String()+"/"+name, func(t *testing.T) {
				parity16(t, name, []*tensor.Tensor{ap}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return fn(xs[0]) }, tol, viaF32)
			})
		}
		// A strided (transposed) input is made contiguous on the device first.
		t.Run(dt.String()+"/silu(T)", func(t *testing.T) {
			parity16(t, "silu(T)", []*tensor.Tensor{a}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				xT, err := xs[0].Transpose(0, 1)
				if err != nil {
					return nil, err
				}
				return ops.SiLU(xT)
			}, tol, viaF32)
		})
	}
}

func TestHalfNormParity(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		tol := tol16(dt)
		x := rand16(t, dt, []int{2, 3, 513}, 60)
		g := rand16(t, dt, []int{513}, 61)
		b := rand16(t, dt, []int{513}, 62)
		t.Run(dt.String()+"/rmsnorm", func(t *testing.T) {
			parity16(t, "rmsnorm", []*tensor.Tensor{x, g}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.RMSNorm(xs[0], xs[1], 1e-6) }, tol, viaF32)
		})
		t.Run(dt.String()+"/layernorm", func(t *testing.T) {
			parity16(t, "layernorm", []*tensor.Tensor{x, g, b}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.LayerNorm(xs[0], xs[1], xs[2], 1e-5)
			}, tol, viaF32)
		})
	}
}

func TestHalfSoftmaxReduceParity(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		tol := tol16(dt)
		a := rand16(t, dt, []int{3, 5, 300}, 50)
		for _, axis := range []int{-1, 1, 0} {
			t.Run(dt.String()+"/softmax", func(t *testing.T) {
				parity16(t, "softmax", []*tensor.Tensor{a}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Softmax(xs[0], axis) }, tol, viaF32)
			})
		}
		t.Run(dt.String()+"/logsoftmax", func(t *testing.T) {
			parity16(t, "logsoftmax", []*tensor.Tensor{a}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.LogSoftmax(xs[0], -1) }, tol, viaF32)
		})
		for _, opts := range []ops.ReduceOptions{{Axes: []int{-1}}, {Axes: []int{1}}, {Axes: []int{0, 2}}} {
			for name, fn := range map[string]func(*tensor.Tensor, ops.ReduceOptions) (*tensor.Tensor, error){
				"sum": ops.Sum, "max": ops.Max, "min": ops.Min,
			} {
				t.Run(dt.String()+"/"+name, func(t *testing.T) {
					parity16(t, name, []*tensor.Tensor{a}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return fn(xs[0], opts) }, tol, viaF32)
				})
			}
		}
	}
}

func TestHalfRoPEParity(t *testing.T) {
	cpu := device.CPU()
	const B, H, D = 1, 3, 64
	for _, positions := range [][]int64{{0, 1, 2, 3, 4, 5, 6, 7}, {1000, 4095, 8191, 32767}} {
		T := len(positions)
		x := rand16(t, dtype.BF16, []int{B, H, T, D}, 80)
		p, _ := tensor.New(positions, []int{T}, cpu)
		inv := make([]float32, D/2)
		for i := range inv {
			inv[i] = float32(math.Pow(500000, -float64(2*i)/D)) * 0.25
		}
		ic, _ := tensor.New(inv, []int{D / 2}, cpu)
		// As TestRoPEParity: the angle's f32 rounding grows with the position.
		tol := tol16(dtype.BF16) + 1e-7*float64(positions[T-1])
		for _, c := range []struct {
			name string
			f    func(xs ...*tensor.Tensor) (*tensor.Tensor, error)
		}{
			{"rope", func(v ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.RoPE(v[0], v[1], 10000) }},
			{"rope_i", func(v ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.RoPEInterleaved(v[0], v[1], 10000) }},
			{"rope_scaled", func(v ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.RoPEWithInvFreq(v[0], v[1], v[2]) }},
		} {
			t.Run(c.name, func(t *testing.T) { parity16(t, c.name, []*tensor.Tensor{x, p, ic}, c.f, tol, cpuSame) })
		}
	}
}

func TestHalfMatMulParity(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		tol := tol16(dt)
		for _, sz := range [][3]int{{4, 5, 6}, {33, 17, 65}, {1, 768, 50}, {8, 100, 33}, {9, 100, 33}} {
			M, K, N := sz[0], sz[1], sz[2]
			a := rand16(t, dt, []int{M, K}, 30)
			b := rand16(t, dt, []int{K, N}, 31)
			w := rand16(t, dt, []int{N, K}, 32)
			transB := func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				wT, err := xs[1].Transpose(0, 1)
				if err != nil {
					return nil, err
				}
				return ops.MatMul(xs[0], wT)
			}
			t.Run(dt.String()+"/plain", func(t *testing.T) {
				parity16(t, "matmul", []*tensor.Tensor{a, b}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.MatMul(xs[0], xs[1]) }, tol, viaF32)
			})
			t.Run(dt.String()+"/transB", func(t *testing.T) { parity16(t, "matmul(transB)", []*tensor.Tensor{a, w}, transB, tol, viaF32) })
			t.Run(dt.String()+"/transB(cpu)", func(t *testing.T) { parity16(t, "matmul(transB)", []*tensor.Tensor{a, w}, transB, tol, cpuSame) })
			// matmul_mixed: F32 x times the 16-bit weight (x rounded to the
			// weight's precision first), F32 out; and 16-bit into F32.
			x32 := castCPU(t, a, dtype.F32)
			t.Run(dt.String()+"/mixed", func(t *testing.T) {
				parity16(t, "matmul_mixed", []*tensor.Tensor{x32, w}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
					wT, err := xs[1].Transpose(0, 1)
					if err != nil {
						return nil, err
					}
					return ops.MatMulMixed(xs[0], wT)
				}, 1e-3, cpuSame)
			})
			t.Run(dt.String()+"/mixed_f32out", func(t *testing.T) {
				parity16(t, "matmul_mixed(f32 out)", []*tensor.Tensor{a, w}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
					wT, err := xs[1].Transpose(0, 1)
					if err != nil {
						return nil, err
					}
					return ops.MatMulMixedF32Out(xs[0], wT)
				}, 1e-3, cpuSame)
			})
		}
		a3 := rand16(t, dt, []int{6, 9, 20}, 40)
		b3 := rand16(t, dt, []int{6, 20, 11}, 41)
		t.Run(dt.String()+"/batched", func(t *testing.T) {
			parity16(t, "matmul_batched", []*tensor.Tensor{a3, b3}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.MatMul(xs[0], xs[1]) }, tol, viaF32)
		})
	}
}

func TestHalfConv3dParity(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		tol := tol16(dt)
		x := rand16(t, dt, []int{1, 3, 5, 6, 7}, 93)
		w := rand16(t, dt, []int{4, 3, 3, 3, 3}, 94)
		b := rand16(t, dt, []int{4}, 95)
		for _, c := range []struct{ stride, pad [3]int }{{[3]int{1, 1, 1}, [3]int{1, 1, 1}}, {[3]int{1, 2, 2}, [3]int{0, 1, 1}}, {[3]int{2, 1, 1}, [3]int{2, 0, 0}}} {
			t.Run(dt.String()+"/conv3d", func(t *testing.T) {
				parity16(t, "conv3d", []*tensor.Tensor{x, w, b}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
					return ops.Conv3d(xs[0], xs[1], xs[2], c.stride, c.pad)
				}, tol, cpuSame)
			})
		}
		t.Run(dt.String()+"/conv3d-nobias", func(t *testing.T) {
			parity16(t, "conv3d", []*tensor.Tensor{x, w}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.Conv3d(xs[0], xs[1], nil, [3]int{1, 1, 1}, [3]int{0, 1, 1})
			}, tol, cpuSame)
		})
	}
}

// f8Weight is an (R, C) F8E4M3 weight of random codes (no NaN codes) and
// its F32 block scale (R/bR, C/bC), on the CPU.
func f8Weight(t *testing.T, R, C, bR, bC int, seed uint64) (w, s *tensor.Tensor) {
	t.Helper()
	w = castCPU(t, mustNew(t, randF32(R*C, seed), []int{R, C}, device.CPU()), dtype.F8E4M3)
	sv := randF32((R/bR)*(C/bC), seed+1)
	for i := range sv {
		sv[i] = float32(math.Abs(float64(sv[i])))/4 + 0.01
	}
	return w, mustNew(t, sv, []int{R / bR, C / bC}, device.CPU())
}

func TestFP8Parity(t *testing.T) {
	const N, K, bR, bC = 48, 64, 16, 32
	w, s := f8Weight(t, N, K, bR, bC, 110)
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.F16} {
		t.Run("dequant/"+dt.String(), func(t *testing.T) {
			parity16(t, "fp8_block_dequant", []*tensor.Tensor{w, s}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.DequantizeF8Block(xs[0], xs[1], bR, bC, dt)
			}, 0, cpuSame)
		})
		t.Run("cast/"+dt.String(), func(t *testing.T) {
			parity16(t, "cast(F8E4M3)", []*tensor.Tensor{w}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.Cast(xs[0], dt) }, 0, cpuSame)
		})
	}
	// M <= 8: fp8_block_gemv; F32 M > 8: matmul_w8; BF16 M > 8: the
	// dequantize into the scratch buffer and matmul_mixed.
	for _, M := range []int{1, 4, 8, 9, 33} {
		for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
			x := rand16(t, dt, []int{M, K}, uint64(120+M))
			if dt == dtype.F32 {
				x = mustNew(t, randF32(M*K, uint64(120+M)), []int{M, K}, device.CPU())
			}
			tol := 1e-3
			if dt == dtype.BF16 {
				tol = tol16(dt)
			}
			t.Run("matmul/"+dt.String(), func(t *testing.T) {
				parity16(t, "matmul_f8w", []*tensor.Tensor{x, w, s}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
					return ops.MatMulF8W(xs[0], xs[1], xs[2], bR, bC, false)
				}, tol, cpuSame)
			})
		}
	}
}

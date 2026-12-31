//go:build darwin && arm64 && !nometal

package metal_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Parity of every Metal kernel against the CPU, in the style of
// kernels/webgpu's tests. Each test skips when no Metal device opens
// (a VM without GPU access, or LIGHT_METAL=off).

func metalOrSkip(t *testing.T) device.Device {
	t.Helper()
	g, err := device.Metal(0)
	if err != nil {
		t.Skipf("no Metal device: %v", err)
	}
	return g
}

func randF32(n int, seed uint64) []float32 {
	r := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	out := make([]float32, n)
	for i := range out {
		out[i] = r.Float32()*4 - 2
	}
	return out
}

func mustNew(t *testing.T, data []float32, dims []int, dev device.Device) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(data, dims, dev)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func toGPU(t *testing.T, x *tensor.Tensor, g device.Device) *tensor.Tensor {
	t.Helper()
	y, err := x.To(g)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

func toCPUF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if !c.IsContiguous() || c.Offset() != 0 {
		if c, err = c.Contiguous(); err != nil {
			t.Fatal(err)
		}
	}
	return tensor.MustSlice[float32](c)
}

func assertClose(t *testing.T, name string, want, got []float32, tol float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: length CPU=%d Metal=%d", name, len(want), len(got))
	}
	bad, maxDiff := 0, 0.0
	for i := range want {
		w, g := float64(want[i]), float64(got[i])
		if math.IsNaN(w) && math.IsNaN(g) {
			continue
		}
		if math.IsInf(w, 0) || math.IsInf(g, 0) || math.IsNaN(w) || math.IsNaN(g) {
			if w != g {
				bad++
				if bad <= 5 {
					t.Errorf("%s[%d]: CPU=%v Metal=%v", name, i, w, g)
				}
			}
			continue
		}
		diff := math.Abs(w - g)
		maxDiff = max(maxDiff, diff)
		if diff > tol+tol*math.Abs(w) {
			bad++
			if bad <= 5 {
				t.Errorf("%s[%d]: CPU=%v Metal=%v (diff %g)", name, i, w, g, diff)
			}
		}
	}
	if bad > 5 {
		t.Errorf("%s: %d mismatches total", name, bad)
	}
	t.Logf("%s: Metal vs CPU max diff %.3g (tol %g)", name, maxDiff, tol)
}

// parityN runs fn on CPU inputs and on their Metal copies and compares.
func parityN(t *testing.T, name string, ins []*tensor.Tensor, fn func(xs ...*tensor.Tensor) (*tensor.Tensor, error), tol float64) {
	t.Helper()
	g := metalOrSkip(t)
	want, err := fn(ins...)
	if err != nil {
		t.Fatalf("%s CPU: %v", name, err)
	}
	gins := make([]*tensor.Tensor, len(ins))
	for i, x := range ins {
		if x != nil {
			gins[i] = toGPU(t, x, g)
		}
	}
	got, err := fn(gins...)
	if err != nil {
		t.Fatalf("%s Metal: %v", name, err)
	}
	if got.Device().Kind() != device.KindMetal {
		t.Fatalf("%s: output on %v, want Metal", name, got.Device())
	}
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: shape CPU=%v Metal=%v", name, want.Shape(), got.Shape())
	}
	assertClose(t, name, toCPUF32(t, want), toCPUF32(t, got), tol)
}

func parity1(t *testing.T, name string, a *tensor.Tensor, fn func(*tensor.Tensor) (*tensor.Tensor, error), tol float64) {
	t.Helper()
	parityN(t, name, []*tensor.Tensor{a}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return fn(xs[0]) }, tol)
}

func parity2(t *testing.T, name string, a, b *tensor.Tensor, fn func(a, b *tensor.Tensor) (*tensor.Tensor, error), tol float64) {
	t.Helper()
	parityN(t, name, []*tensor.Tensor{a, b}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) { return fn(xs[0], xs[1]) }, tol)
}

func TestDeviceInfo(t *testing.T) {
	metalOrSkip(t)
	d, err := metaldev.Get()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("Metal device %q unified=%v maxBufferLength=%d MiB workingSet=%d MiB",
		d.Name, d.UnifiedMemory, d.MaxBufferLength>>20, d.WorkingSetSize>>20)
	if !d.UnifiedMemory {
		t.Log("not unified memory: shared buffers still work, but host access is slower")
	}
}

func TestSmokeAdd(t *testing.T) {
	g := metalOrSkip(t)
	a := toGPU(t, mustNew(t, []float32{1, 2, 3, 4}, []int{4}, device.CPU()), g)
	b := toGPU(t, mustNew(t, []float32{10, 20, 30, 40}, []int{4}, device.CPU()), g)
	out, err := ops.Add(a, b)
	if err != nil {
		t.Fatal(err)
	}
	got := toCPUF32(t, out)
	for i, w := range []float32{11, 22, 33, 44} {
		if got[i] != w {
			t.Fatalf("got %v", got)
		}
	}
}

func TestBinaryParity(t *testing.T) {
	cpu := device.CPU()
	n := 1000
	a := mustNew(t, randF32(n, 1), []int{10, 100}, cpu)
	b := mustNew(t, randF32(n, 2), []int{10, 100}, cpu)
	for name, fn := range map[string]func(a, b *tensor.Tensor) (*tensor.Tensor, error){
		"add": ops.Add, "sub": ops.Sub, "mul": ops.Mul, "div": ops.Div, "maximum": ops.Maximum,
	} {
		t.Run(name, func(t *testing.T) { parity2(t, name, a, b, fn, 1e-5) })
	}
	pos := make([]float32, n)
	for i, v := range randF32(n, 3) {
		pos[i] = float32(math.Abs(float64(v))) + 0.1
	}
	ap := mustNew(t, pos, []int{10, 100}, cpu)
	t.Run("pow", func(t *testing.T) { parity2(t, "pow", ap, b, ops.Pow, 1e-4) })
}

func TestBinaryBroadcastParity(t *testing.T) {
	cpu := device.CPU()
	a := mustNew(t, randF32(2*3*4, 5), []int{2, 3, 4}, cpu)
	row := mustNew(t, randF32(4, 6), []int{4}, cpu)
	col := mustNew(t, randF32(3, 7), []int{3, 1}, cpu)
	scalar := mustNew(t, []float32{0.125}, []int{1}, cpu)
	t.Run("row", func(t *testing.T) { parity2(t, "add(row)", a, row, ops.Add, 1e-5) })
	t.Run("col", func(t *testing.T) { parity2(t, "mul(col)", a, col, ops.Mul, 1e-5) })
	t.Run("scalar_lhs", func(t *testing.T) { parity2(t, "sub(scalar,t)", scalar, a, ops.Sub, 1e-5) })
	t.Run("transposed", func(t *testing.T) {
		g := metalOrSkip(t)
		m := mustNew(t, randF32(6*7, 9), []int{6, 7}, cpu)
		o := mustNew(t, randF32(7*6, 10), []int{7, 6}, cpu)
		mT, _ := m.Transpose(0, 1)
		want, err := ops.Add(mT, o)
		if err != nil {
			t.Fatal(err)
		}
		mTG, _ := toGPU(t, m, g).Transpose(0, 1)
		got, err := ops.Add(mTG, toGPU(t, o, g))
		if err != nil {
			t.Fatal(err)
		}
		assertClose(t, "add(T)", toCPUF32(t, want), toCPUF32(t, got), 1e-5)
	})
	t.Run("narrowed", func(t *testing.T) {
		g := metalOrSkip(t)
		m := mustNew(t, randF32(8*5, 11), []int{8, 5}, cpu)
		o := mustNew(t, randF32(4*5, 12), []int{4, 5}, cpu)
		mN, _ := m.Narrow(0, 3, 4)
		want, _ := ops.Mul(mN, o)
		mNG, _ := toGPU(t, m, g).Narrow(0, 3, 4)
		got, err := ops.Mul(mNG, toGPU(t, o, g))
		if err != nil {
			t.Fatal(err)
		}
		assertClose(t, "mul(narrow)", toCPUF32(t, want), toCPUF32(t, got), 1e-5)
	})
}

func TestUnaryParity(t *testing.T) {
	cpu := device.CPU()
	n := 777
	a := mustNew(t, randF32(n, 20), []int{7, 111}, cpu)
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
		t.Run(name, func(t *testing.T) { parity1(t, name, a, fn, 1e-4) })
	}
	pos := make([]float32, n)
	for i, v := range randF32(n, 21) {
		pos[i] = float32(math.Abs(float64(v))) + 0.05
	}
	ap := mustNew(t, pos, []int{7, 111}, cpu)
	t.Run("log", func(t *testing.T) { parity1(t, "log", ap, ops.Log, 1e-4) })
	t.Run("sqrt", func(t *testing.T) { parity1(t, "sqrt", ap, ops.Sqrt, 1e-5) })
}

func TestReduceParity(t *testing.T) {
	cpu := device.CPU()
	a := mustNew(t, randF32(4*6*300, 70), []int{4, 6, 300}, cpu)
	fns := map[string]func(*tensor.Tensor, ops.ReduceOptions) (*tensor.Tensor, error){
		"sum": ops.Sum, "mean": ops.Mean, "max": ops.Max, "min": ops.Min,
	}
	cases := []ops.ReduceOptions{
		{}, {Axes: []int{-1}}, {Axes: []int{0}}, {Axes: []int{1}}, {Axes: []int{0, 2}},
		{Axes: []int{1}, KeepDims: true},
	}
	for name, fn := range fns {
		for _, opts := range cases {
			t.Run(name, func(t *testing.T) {
				parity1(t, name, a, func(x *tensor.Tensor) (*tensor.Tensor, error) { return fn(x, opts) }, 1e-4)
			})
		}
	}
	near := make([]float32, 5*7)
	for i, v := range randF32(len(near), 71) {
		near[i] = 1 + v/10
	}
	p := mustNew(t, near, []int{5, 7}, cpu)
	t.Run("prod", func(t *testing.T) {
		parity1(t, "prod", p, func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.Prod(x, ops.ReduceOptions{Axes: []int{1}}) }, 1e-4)
	})
}

func TestSoftmaxParity(t *testing.T) {
	a := mustNew(t, randF32(3*5*300, 50), []int{3, 5, 300}, device.CPU())
	for _, axis := range []int{-1, 1, 0} {
		t.Run("softmax", func(t *testing.T) {
			parity1(t, "softmax", a, func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.Softmax(x, axis) }, 1e-5)
		})
	}
	t.Run("logsoftmax", func(t *testing.T) {
		parity1(t, "logsoftmax", a, func(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.LogSoftmax(x, -1) }, 1e-4)
	})
}

func TestNormParity(t *testing.T) {
	cpu := device.CPU()
	x := mustNew(t, randF32(6*513, 60), []int{2, 3, 513}, cpu)
	g := mustNew(t, randF32(513, 61), []int{513}, cpu)
	b := mustNew(t, randF32(513, 62), []int{513}, cpu)
	t.Run("rmsnorm", func(t *testing.T) {
		parity2(t, "rmsnorm", x, g, func(a, w *tensor.Tensor) (*tensor.Tensor, error) { return ops.RMSNorm(a, w, 1e-6) }, 1e-4)
	})
	t.Run("layernorm", func(t *testing.T) {
		parityN(t, "layernorm", []*tensor.Tensor{x, g, b}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
			return ops.LayerNorm(xs[0], xs[1], xs[2], 1e-5)
		}, 1e-4)
	})
	for _, c := range []struct{ N, C, H, W, G int }{{2, 8, 5, 7, 4}, {1, 32, 16, 16, 32}, {1, 6, 3, 3, 1}} {
		xs := mustNew(t, randF32(c.N*c.C*c.H*c.W, 63), []int{c.N, c.C, c.H, c.W}, cpu)
		gs := mustNew(t, randF32(c.C, 64), []int{c.C}, cpu)
		bs := mustNew(t, randF32(c.C, 65), []int{c.C}, cpu)
		t.Run("groupnorm", func(t *testing.T) {
			parityN(t, "groupnorm", []*tensor.Tensor{xs, gs, bs}, func(v ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.GroupNorm(v[0], v[1], v[2], c.G, 1e-6)
			}, 1e-4)
		})
	}
}

func TestRoPEParity(t *testing.T) {
	cpu := device.CPU()
	rng := rand.New(rand.NewPCG(5, 6))
	const B, H, D = 1, 3, 64
	for _, positions := range [][]int64{{0, 1, 2, 3, 4, 5, 6, 7}, {41}, {1000, 4095, 8191, 32767}} {
		T := len(positions)
		xs := make([]float32, B*H*T*D)
		for i := range xs {
			xs[i] = float32(rng.NormFloat64())
		}
		x, _ := tensor.New(xs, []int{B, H, T, D}, cpu)
		p, _ := tensor.New(positions, []int{T}, cpu)
		inv := make([]float32, D/2)
		for i := range inv {
			inv[i] = float32(math.Pow(500000, -float64(2*i)/D)) * 0.25
		}
		ic, _ := tensor.New(inv, []int{D / 2}, cpu)
		// The angle's f32 rounding is ~pos·6e-8 rad: 2e-3 at 32k.
		tol := 1e-5 + 1e-7*float64(positions[T-1])
		for _, c := range []struct {
			name string
			f    func(xs ...*tensor.Tensor) (*tensor.Tensor, error)
		}{
			{"rope", func(v ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.RoPE(v[0], v[1], 10000) }},
			{"rope_i", func(v ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.RoPEInterleaved(v[0], v[1], 10000) }},
			{"rope_scaled", func(v ...*tensor.Tensor) (*tensor.Tensor, error) { return ops.RoPEWithInvFreq(v[0], v[1], v[2]) }},
		} {
			t.Run(c.name, func(t *testing.T) { parityN(t, c.name, []*tensor.Tensor{x, p, ic}, c.f, tol) })
		}
	}
}

func TestMatMulParity(t *testing.T) {
	cpu := device.CPU()
	for _, sz := range [][3]int{{4, 5, 6}, {33, 17, 65}, {128, 64, 256}, {1, 768, 50}, {8, 100, 33}, {9, 100, 33}} {
		M, K, N := sz[0], sz[1], sz[2]
		a := mustNew(t, randF32(M*K, 30), []int{M, K}, cpu)
		b := mustNew(t, randF32(K*N, 31), []int{K, N}, cpu)
		w := mustNew(t, randF32(N*K, 32), []int{N, K}, cpu)
		t.Run("plain", func(t *testing.T) { parity2(t, "matmul", a, b, ops.MatMul, 1e-3) })
		t.Run("transB", func(t *testing.T) {
			parity2(t, "matmul(transB)", a, w, func(x, w *tensor.Tensor) (*tensor.Tensor, error) {
				wT, err := w.Transpose(0, 1)
				if err != nil {
					return nil, err
				}
				return ops.MatMul(x, wT)
			}, 1e-3)
		})
	}
}

func TestBatchedMatMulParity(t *testing.T) {
	cpu := device.CPU()
	B, M, K, N := 6, 9, 20, 11
	a := mustNew(t, randF32(B*M*K, 40), []int{B, M, K}, cpu)
	b := mustNew(t, randF32(B*K*N, 41), []int{B, K, N}, cpu)
	parity2(t, "matmul_batched", a, b, ops.MatMul, 1e-3)
}

// matmul_w16 with the weight narrowed on the GPU (covers the casts too:
// they must equal the CPU's bit for bit).
func TestMatMulW16Parity(t *testing.T) {
	g := metalOrSkip(t)
	cpu := device.CPU()
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		for _, M := range []int{1, 5, 8, 9, 37} {
			const N, K = 129, 257
			xc := mustNew(t, randF32(M*K, 80), []int{M, K}, cpu)
			w32 := mustNew(t, randF32(N*K, 81), []int{N, K}, cpu)
			wc, err := ops.Cast(w32, dt)
			if err != nil {
				t.Fatal(err)
			}
			want, err := ops.MatMulW16(xc, wc)
			if err != nil {
				t.Fatal(err)
			}
			wg, err := ops.Cast(toGPU(t, w32, g), dt)
			if err != nil {
				t.Fatal(err)
			}
			wgc, err := wg.To(cpu)
			if err != nil {
				t.Fatal(err)
			}
			if string(wc.Storage().CPUBytes()) != string(wgc.Storage().CPUBytes()) {
				t.Fatalf("%v: Metal narrowing differs from the CPU's", dt)
			}
			got, err := ops.MatMulW16(toGPU(t, xc, g), wg)
			if err != nil {
				t.Fatal(err)
			}
			assertClose(t, "matmul_w16 "+dt.String(), toCPUF32(t, want), toCPUF32(t, got), 1e-3)
		}
	}
}

func TestFlashAttentionParity(t *testing.T) {
	cpu := device.CPU()
	for _, c := range []struct{ B, H, S, D int }{{1, 2, 7, 16}, {2, 3, 70, 64}, {1, 1, 130, 128}} {
		n := c.B * c.H * c.S * c.D
		q := mustNew(t, randF32(n, 90), []int{c.B, c.H, c.S, c.D}, cpu)
		k := mustNew(t, randF32(n, 91), []int{c.B, c.H, c.S, c.D}, cpu)
		v := mustNew(t, randF32(n, 92), []int{c.B, c.H, c.S, c.D}, cpu)
		for _, causal := range []bool{false, true} {
			t.Run("sdpa", func(t *testing.T) {
				parityN(t, "flash_attention", []*tensor.Tensor{q, k, v}, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
					return ops.FlashAttention(xs[0], xs[1], xs[2], causal)
				}, 1e-4)
			})
		}
	}
}

func TestConv2dParity(t *testing.T) {
	cpu := device.CPU()
	const N, Cin, H, W, Cout, kH, kW = 2, 3, 9, 7, 20, 3, 3
	in := mustNew(t, randF32(N*Cin*H*W, 110), []int{N, Cin, H, W}, cpu)
	w := mustNew(t, randF32(Cout*Cin*kH*kW, 111), []int{Cout, Cin, kH, kW}, cpu)
	bias := mustNew(t, randF32(Cout, 112), []int{Cout}, cpu)
	for _, tc := range []struct {
		name                 string
		stride, padding, dil [2]int
		bias                 bool
	}{
		{"s1p1_bias", [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true},
		{"s2p0", [2]int{2, 2}, [2]int{0, 0}, [2]int{1, 1}, false},
		{"s2p1_bias", [2]int{2, 1}, [2]int{1, 2}, [2]int{1, 1}, true},
		{"dil2", [2]int{1, 1}, [2]int{2, 2}, [2]int{2, 2}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ins := []*tensor.Tensor{in, w, nil}
			if tc.bias {
				ins[2] = bias
			}
			parityN(t, "conv2d", ins, func(xs ...*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.Conv2dDilated(xs[0], xs[1], xs[2], tc.stride, tc.padding, tc.dil, 1)
			}, 1e-4)
		})
	}
}

// Casts F32 <-> BF16 / F16 must equal the CPU's bit for bit, including
// rounding ties, subnormals, overflow and NaN.
func TestCastParity(t *testing.T) {
	g := metalOrSkip(t)
	cpu := device.CPU()
	vals := []float32{-3.7, -1, -0.5, 0, 0.5, 1, 2.9, 100000.5, -123456, 65504, 65520, 1e-6, 6e-8, 1e-40,
		float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()), 1.00390625, 1.01171875}
	vals = append(vals, randF32(1001, 120)...)
	f := mustNew(t, vals, []int{len(vals)}, cpu)
	fG := toGPU(t, f, g)
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		want, err := ops.Cast(f, dt)
		if err != nil {
			t.Fatal(err)
		}
		got, err := ops.Cast(fG, dt)
		if err != nil {
			t.Fatal(err)
		}
		gotC, err := got.To(cpu)
		if err != nil {
			t.Fatal(err)
		}
		if string(want.Storage().CPUBytes()) != string(gotC.Storage().CPUBytes()) {
			t.Errorf("F32→%v bits differ from the CPU's", dt)
		}
		back, err := ops.Cast(got, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		wantBack, _ := ops.Cast(want, dtype.F32)
		assertClose(t, dt.String()+"→F32", toCPUF32(t, wantBack), toCPUF32(t, back), 0)
	}
	same, err := ops.Cast(fG, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "cast same", vals, toCPUF32(t, same), 0)
	// A pair with no Metal kernel (F32 → I32) runs the CPU kernel in place.
	wantI, _ := ops.Cast(f, dtype.I32)
	gotI, err := ops.Cast(fG, dtype.I32)
	if err != nil {
		t.Fatal(err)
	}
	gotIC, _ := gotI.To(cpu)
	if string(wantI.Storage().CPUBytes()) != string(gotIC.Storage().CPUBytes()) {
		t.Error("F32→I32 (CPU fallback) differs")
	}
}

// Contiguous on 1-, 2-, 4- and 8-byte element types (the strided copies).
func TestContiguousParity(t *testing.T) {
	g := metalOrSkip(t)
	cpu := device.CPU()
	base := mustNew(t, randF32(4*5*6, 130), []int{4, 5, 6}, cpu)
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.I64, dtype.U8} {
		x, err := ops.Cast(base, dt)
		if err != nil {
			t.Fatal(err)
		}
		xp, _ := x.Permute(2, 0, 1)
		want, err := xp.Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		xg := toGPU(t, x, g)
		xgp, _ := xg.Permute(2, 0, 1)
		got, err := xgp.Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		gc, err := got.To(cpu)
		if err != nil {
			t.Fatal(err)
		}
		if string(want.Storage().CPUBytes()) != string(gc.Storage().CPUBytes()) {
			t.Errorf("%v: permuted Contiguous differs", dt)
		}
	}
}

// An op with no Metal kernel (concat) runs the CPU kernel on the shared
// buffers, and its output stays on Metal and feeds later GPU work.
func TestCPUFallback(t *testing.T) {
	g := metalOrSkip(t)
	cpu := device.CPU()
	a := mustNew(t, randF32(12, 140), []int{3, 4}, cpu)
	b := mustNew(t, randF32(8, 141), []int{2, 4}, cpu)
	want, err := ops.Concat([]*tensor.Tensor{a, b}, 0)
	if err != nil {
		t.Fatal(err)
	}
	want, _ = ops.Mul(want, want)
	ag, bg := toGPU(t, a, g), toGPU(t, b, g)
	// Queue GPU work on the inputs first, so the fallback has to sync.
	ag, _ = ops.Mul(ag, toGPU(t, mustNew(t, []float32{1}, []int{1}, cpu), g))
	got, err := ops.Concat([]*tensor.Tensor{ag, bg}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got.Device().Kind() != device.KindMetal {
		t.Fatalf("fallback output on %v", got.Device())
	}
	got, err = ops.Mul(got, got)
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "concat(fallback)·mul", toCPUF32(t, want), toCPUF32(t, got), 1e-6)
}

// A long dependent chain crosses several command buffers (64 dispatches
// each) with several in flight: ordering and the final sync must hold.
func TestBatching(t *testing.T) {
	g := metalOrSkip(t)
	cpu := device.CPU()
	x := mustNew(t, randF32(4096, 150), []int{4096}, cpu)
	one := mustNew(t, []float32{0.001}, []int{1}, cpu)
	want, gx, gone := x, toGPU(t, x, g), toGPU(t, one, g)
	var err error
	for range 500 {
		want, _ = ops.Add(want, one)
		if gx, err = ops.Add(gx, gone); err != nil {
			t.Fatal(err)
		}
	}
	assertClose(t, "chain", toCPUF32(t, want), toCPUF32(t, gx), 1e-5)
	d, _ := metaldev.Get()
	if err := d.Flush(); err != nil {
		t.Fatal(err)
	}
	submits, dispatches := d.Counters()
	t.Logf("%d command buffers, %d dispatches so far", submits, dispatches)
}

func TestCopyFrom(t *testing.T) {
	g := metalOrSkip(t)
	cpu := device.CPU()
	src := mustNew(t, randF32(37, 160), []int{37}, cpu)
	dst := toGPU(t, mustNew(t, make([]float32, 37), []int{37}, cpu), g)
	if err := dst.CopyFrom(src); err != nil {
		t.Fatal(err)
	}
	assertClose(t, "CopyFrom(host)", tensor.MustSlice[float32](src), toCPUF32(t, dst), 0)
	dst2 := toGPU(t, mustNew(t, make([]float32, 37), []int{37}, cpu), g)
	if err := dst2.CopyFrom(dst); err != nil {
		t.Fatal(err)
	}
	assertClose(t, "CopyFrom(device)", tensor.MustSlice[float32](src), toCPUF32(t, dst2), 0)
}

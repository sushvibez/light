//go:build darwin && arm64 && !nometal

package metal_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Native FP8 compute on Metal (ops.QuantAct: quant_act_f8, then
// matmul_f8_act on the codes) against the CPU's reference kernels, with no
// CPU fallback. Both widen the same codes to F32 exactly and sum the exact
// products in F32, so they differ only by the order of the sums.

// f8ActX is (rows, k) F32 values of very different sizes by 16-value block
// (tiny, zero and outlier blocks among them), at dt, on the CPU.
func f8ActX(t *testing.T, dt dtype.DType, rows, k int, seed uint64) *tensor.Tensor {
	t.Helper()
	v := randF32(rows*k, seed)
	for i := range v {
		switch b := i / 16; {
		case b%7 == 3:
			v[i] *= 1e-4
		case b%11 == 5:
			v[i] = 0
		case b%13 == 6:
			v[i] *= 40
		}
	}
	return castTo(t, mustNew(t, v, []int{rows, k}, device.CPU()), dt)
}

// f8ActW is an (n, k) F8E4M3 weight of random codes, on the CPU.
func f8ActW(t *testing.T, n, k int, seed uint64) *tensor.Tensor {
	t.Helper()
	v := randF32(n*k, seed)
	for i := range v {
		v[i] *= 300 // the codes' whole range, subnormals to 448
	}
	return castTo(t, mustNew(t, v, []int{n, k}, device.CPU()), dtype.F8E4M3)
}

// f8ActClose checks got against want within tol of want's largest magnitude.
func f8ActClose(t *testing.T, name string, want, got []float32, tol float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	var amax, dmax float64
	for i := range want {
		amax = max(amax, math.Abs(float64(want[i])))
		dmax = max(dmax, math.Abs(float64(got[i])-float64(want[i])))
	}
	t.Logf("%s: max diff %.3g of max %.3g", name, dmax, amax)
	if amax == 0 || dmax > tol*amax {
		t.Errorf("%s: max diff %.3g, more than %g of the largest value %.3g", name, dmax, tol, amax)
	}
}

func TestFP8ActParity(t *testing.T) {
	g := metalOrSkip(t)
	cpu := device.CPU()
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		for _, d := range [][3]int{{70, 36, 96}, {4, 16, 32}, {130, 64, 272}} {
			M, N, K := d[0], d[1], d[2]
			t.Run(fmt.Sprintf("%v/%dx%dx%d", dt, M, N, K), func(t *testing.T) {
				// x starts 2 rows into its buffer; out is rows 3.. of a larger one.
				full := f8ActX(t, dt, M+2, K, uint64(300+M))
				w := f8ActW(t, N, K, uint64(310+N))
				run := func(dev device.Device) []float32 {
					t.Helper()
					xf, wd := full, w
					if dev.Kind() != device.KindCPU {
						xf, wd = toGPU(t, full, dev), toGPU(t, w, dev)
					}
					x, err := xf.Narrow(0, 2, M)
					if err != nil {
						t.Fatal(err)
					}
					buf, err := tensor.Zeros(dtype.F32, []int{M + 3, N}, dev)
					if err != nil {
						t.Fatal(err)
					}
					out, err := buf.Narrow(0, 3, M)
					if err != nil {
						t.Fatal(err)
					}
					a, err := ops.NewQuantAct(false, 8, dev) // grows
					if err == nil {
						err = a.Set(x)
					}
					if err == nil {
						err = a.MatMulF8Into(out, wd, 0.01)
					}
					if err != nil {
						t.Fatal(err)
					}
					all := anyToF32(t, buf)
					for i, v := range all[:3*N] {
						if v != 0 {
							t.Fatalf("%v: wrote outside the output slice at %d", dev, i)
						}
					}
					return all[3*N:]
				}
				want := run(cpu)
				registry.FallbackCounts(device.KindMetal, true)
				got := run(g)
				if fb := registry.FallbackCounts(device.KindMetal, true); len(fb) > 0 {
					t.Errorf("native FP8: %s", devtest.FallbackSummary(fb))
				}
				f8ActClose(t, "matmul_f8_act", want, got, 1e-5)
			})
		}
	}
}

// nn.Linear with a weight-only FP8 weight and nn.SetNativeFP on (what
// -native-fp turns on): on Metal it takes the native path, every op on
// Metal, and matches the CPU's native run; the widened run differs (the
// activations were rounded).
func TestFP8ActLinearParity(t *testing.T) {
	g := metalOrSkip(t)
	defer nn.SetNativeFP(false)
	const M, N, K = 64, 48, 128
	x0 := f8ActX(t, dtype.F32, M, K, 320)
	w0 := f8ActW(t, N, K, 321)
	run := func(dev device.Device, native bool) []float32 {
		t.Helper()
		nn.SetNativeFP(native)
		x, w := x0, w0
		if dev.Kind() != device.KindCPU {
			x, w = toGPU(t, x0, dev), toGPU(t, w0, dev)
		}
		l, err := nn.NewLinearPlaceholder(K, N, false, dev)
		if err == nil {
			err = l.SetWeight(w)
		}
		if err != nil {
			t.Fatal(err)
		}
		l.F8WeightOnly, l.WScale = true, 0.002
		if _, ok := l.NativeFormat(M); ok != native {
			t.Fatalf("%v: native %v, want %v", dev, ok, native)
		}
		y, err := l.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		return anyToF32(t, y)
	}
	want := run(device.CPU(), true)
	wide := run(device.CPU(), false)
	registry.FallbackCounts(device.KindMetal, true)
	got := run(g, true)
	devtest.NoFallbacks(t)
	f8ActClose(t, "native Linear", want, got, 1e-5)
	same := true
	for i := range want {
		same = same && want[i] == wide[i]
	}
	if same {
		t.Error("native equals widened: the activations were not rounded")
	}
}

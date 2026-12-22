//go:build !nocuda && cgo

package ops_test

import (
	"os"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The same product with a BF16 weight, an FP8 and an NVFP4 one widened to
// BF16, and both natively, at MiniMax-H3's shapes: what -native-fp is worth.
// LIGHT_NATIVE_FP_BENCH=1 (needs ~2 GB on the card).
func TestNativeFPBench(t *testing.T) {
	if os.Getenv("LIGHT_NATIVE_FP_BENCH") != "1" {
		t.Skip("set LIGHT_NATIVE_FP_BENCH=1")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	for _, c := range []struct {
		name    string
		m, n, k int
	}{{"q/k/v", 9750, 7168, 5376}, {"attention out", 9750, 5376, 7168}, {"ff up, a slice", 2432, 14336, 5376}, {"ff down, a slice", 2432, 5376, 14336}} {
		x := nfTensor(t, 1, dtype.BF16, c.m, c.k, 0)
		w8, _, w4, _ := nfWeights(t, 2, c.n, c.k)
		x, err := x.To(dev)
		must(err)
		w8, err = w8.To(dev)
		must(err)
		w4, err = w4.To(dev)
		must(err)
		w16, err := tensor.Empty(dtype.BF16, []int{c.n, c.k}, dev)
		must(err)
		must(ops.DequantizeNVFP4Into(w16, w4))
		wT, err := w16.Transpose(0, 1)
		must(err)
		out, err := tensor.Empty(dtype.F32, []int{c.m, c.n}, dev)
		must(err)
		a8, err := ops.NewQuantAct(false, c.m*c.k, dev)
		must(err)
		a4, err := ops.NewQuantAct(true, c.m*c.k, dev)
		must(err)
		must(a8.Set(x))
		must(a4.Set(x))
		var base time.Duration
		for _, r := range []struct {
			name string
			f    func() error
			nv   bool
			nat  bool
		}{
			{"bf16", func() error { return ops.MatMulMixedF32OutInto(out, x, wT) }, false, false},
			{"fp8 widened", func() error { return ops.MatMulF8PerTensorMixedF32OutInto(out, x, w8, 0.01) }, false, false},
			{"nvfp4 widened", func() error { return ops.MatMulNVFP4WInto(out, x, w4) }, false, false},
			{"fp8 rounding", func() error { return a8.Set(x) }, false, true},
			{"fp8 native gemm", func() error { return a8.MatMulF8Into(out, w8, 0.01) }, false, true},
			{"nvfp4 rounding", func() error { return a4.Set(x) }, true, true},
			{"nvfp4 native gemm", func() error { return a4.MatMulNVFP4Into(out, w4) }, true, true},
		} {
			if r.nat && !ops.NativeFPOK(dev, r.nv, c.m, c.n, c.k) {
				t.Logf("%-17s %-18s not on this GPU", c.name, r.name)
				continue
			}
			const n = 20
			for range 3 {
				must(r.f())
			}
			must(cudart.DeviceSynchronize())
			t0 := time.Now()
			for range n {
				must(r.f())
			}
			must(cudart.DeviceSynchronize())
			d := time.Since(t0) / n
			if base == 0 {
				base = d
			}
			t.Logf("%-17s %-18s %8.2f ms  %5.2fx of bf16's speed", c.name, r.name, float64(d.Microseconds())/1e3, float64(base)/float64(d))
		}
	}
}

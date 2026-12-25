package quant_test

import (
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/gguf"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// fv5Fixture opens quant/testdata/fv5 (scripts/verify/make_fv5_fixtures.py):
// FV5 / FV5B tensors packed as the fermion-fv5 llama.cpp fork lays them out,
// and their values from the fork's own NumPy dequantizer.
func fv5Fixture(t *testing.T) (*gguf.File, map[string]*tensor.Tensor) {
	t.Helper()
	fh, err := os.Open("testdata/fv5/blocks.gguf")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { fh.Close() })
	g, err := gguf.Open(fh)
	if err != nil {
		t.Fatal(err)
	}
	rh, err := os.Open("testdata/fv5/blocks_ref.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	defer rh.Close()
	ref, _, err := safetensors.Load(rh, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return g, ref
}

// Light's FV5 / FV5B dequantization equals the fork's bit for bit
// (dequantize_row_fv5 / _fv5b; zeros compare equal whatever their sign).
func TestFV5DequantMatchesFork(t *testing.T) {
	g, ref := fv5Fixture(t)
	for name, dt := range map[string]dtype.DType{"fv5.weight": dtype.FV5, "fv5b.weight": dtype.FV5B} {
		w, err := g.TensorRowMajor(name, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if w.DType() != dt {
			t.Fatalf("%s: dtype %v, want %v", name, w.DType(), dt)
		}
		got, err := quant.Dequantize(w)
		if err != nil {
			t.Fatal(err)
		}
		if !got.Shape().Equal(ref[name].Shape()) {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), ref[name].Shape())
		}
		gs, ws := tensor.MustSlice[float32](got), tensor.MustSlice[float32](ref[name])
		bad := 0
		for i := range ws {
			if gs[i] != ws[i] && !(math.IsNaN(float64(gs[i])) && math.IsNaN(float64(ws[i]))) {
				if bad < 5 {
					t.Errorf("%s[%d] = %g, fork %g", name, i, gs[i], ws[i])
				}
				bad++
			}
		}
		if bad > 0 {
			t.Errorf("%s: %d of %d values differ", name, bad, len(ws))
		}
		raw, _ := g.TensorBytes(name)
		if dt == dtype.FV5 {
			if err := quant.ValidateFV5(raw); err != nil {
				t.Errorf("fixture fails the fork's invariants: %v", err)
			}
			bad := append([]byte(nil), raw...)
			bad[8] |= 1
			bad[40] |= 1 // bp & bn overlap
			if quant.ValidateFV5(bad) == nil {
				t.Error("ValidateFV5 accepted bp & bn != 0")
			}
		}
	}
}

// The CPU matmul_q kernel on the packed planes (decode and prefill shapes)
// equals x · dequant(W)ᵀ in float64 up to F32 summation order.
func TestFV5MatMulQCPU(t *testing.T) {
	g, ref := fv5Fixture(t)
	for _, name := range []string{"fv5.weight", "fv5b.weight"} {
		w, err := g.TensorRowMajor(name, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if !ops.MatMulQFusedOn(device.KindCPU, w.DType()) {
			t.Fatalf("%v: no CPU matmul_q kernel", w.DType())
		}
		N, K := w.Dim(0), w.Dim(1)
		wv := tensor.MustSlice[float32](ref[name])
		xs := tensor.MustSlice[float32](ref["x"])
		for _, M := range []int{1, 3} {
			x, err := tensor.New(xs[:M*K], []int{M, K}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			y, err := ops.MatMulQ(x, w)
			if err != nil {
				t.Fatal(err)
			}
			ys := tensor.MustSlice[float32](y)
			for m := range M {
				for n := range N {
					var want, mag float64
					for k := range K {
						p := float64(xs[m*K+k]) * float64(wv[n*K+k])
						want += p
						mag += math.Abs(p)
					}
					if d := math.Abs(float64(ys[m*N+n]) - want); d > 1e-6*mag+1e-37 {
						t.Errorf("%s M=%d [%d,%d] = %g, want %g", name, M, m, n, ys[m*N+n], want)
					}
				}
			}
		}
	}
}

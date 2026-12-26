package ops_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestMatMulW16CPUOneRow checks the CPU BF16-weight matmul for one
// activation row (the fused widen + dot path) and for several rows against
// an F64 product of the widened weights.
func TestMatMulW16CPUOneRow(t *testing.T) {
	const K, N = 96, 37
	rng := rand.New(rand.NewSource(3))
	wf := make([]float32, N*K)
	for i := range wf {
		wf[i] = float32(rng.NormFloat64())
	}
	w32, _ := tensor.New(wf, []int{N, K}, device.CPU())
	w, err := ops.Cast(w32, dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	wb, _ := ops.Cast(w, dtype.F32)
	wide := tensor.MustSlice[float32](wb)
	for _, M := range []int{1, 3} {
		xf := make([]float32, M*K)
		for i := range xf {
			xf[i] = float32(rng.NormFloat64())
		}
		x, _ := tensor.New(xf, []int{M, K}, device.CPU())
		y, err := ops.MatMulW16(x, w)
		if err != nil {
			t.Fatal(err)
		}
		got := tensor.MustSlice[float32](y)
		for m := range M {
			for n := range N {
				want := 0.0
				for k := range K {
					want += float64(xf[m*K+k]) * float64(wide[n*K+k])
				}
				if d := math.Abs(want - float64(got[m*N+n])); d > 1e-4 {
					t.Fatalf("M=%d (%d,%d): %v, want %v", M, m, n, got[m*N+n], want)
				}
			}
		}
	}
}

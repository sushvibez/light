package simd

import (
	"math"
	"math/rand/v2"
	"testing"
)

// The row helpers give the plain loops' bits at every length.
func TestRowOpsMatchLoops(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	for n := 1; n < 140; n++ {
		x, y := make([]float32, n), make([]float32, n)
		for i := range x {
			x[i], y[i] = float32(rng.NormFloat64()*3), float32(rng.NormFloat64())
		}
		if n%5 == 0 {
			x[n/2] = float32(math.Inf(-1))
		}
		s := float32(rng.Float64() + 0.1)
		check := func(name string, got func([]float32), want func([]float32)) {
			a, b := append([]float32(nil), x...), append([]float32(nil), x...)
			got(a)
			want(b)
			for i := range a {
				if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
					t.Fatalf("%s n=%d: element %d %g, loop %g", name, n, i, a[i], b[i])
				}
			}
		}
		check("MulScalar", func(v []float32) { MulScalar(v, s) }, func(v []float32) {
			for i := range v {
				v[i] *= s
			}
		})
		check("DivScalar", func(v []float32) { DivScalar(v, s) }, func(v []float32) {
			for i := range v {
				v[i] /= s
			}
		})
		check("AddTo", func(v []float32) { AddTo(v, y) }, func(v []float32) {
			for i := range v {
				v[i] += y[i]
			}
		})
		check("Add", func(v []float32) { Add(v, append([]float32(nil), v...), y) }, func(v []float32) {
			for i := range v {
				v[i] = v[i] + y[i]
			}
		})
		check("Add into y", func(v []float32) { z := append([]float32(nil), y...); Add(z, v, z); copy(v, z) }, func(v []float32) {
			for i := range v {
				v[i] = v[i] + y[i]
			}
		})
		m := x[0]
		for _, v := range x[1:] {
			if v > m {
				m = v
			}
		}
		if got := Max(x); got != m {
			t.Fatalf("Max n=%d: %g, loop %g", n, got, m)
		}
	}
}

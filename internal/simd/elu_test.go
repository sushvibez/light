package simd

import (
	"math"
	"testing"
)

// ELU's AVX2 pass gives the bits of the chunked Exp path (eluGo), tail
// lengths included, on specials, the ±0 boundary and a sweep of inputs.
func TestELUMatchesGoPath(t *testing.T) {
	if !useAVX2 {
		t.Skip("no AVX2")
	}
	xs := []float32{0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()), 1e-30, -1e-30, 88, -88, -104, -200}
	for i := range 100003 {
		xs = append(xs, float32(-60+float64(i)*0.0009))
	}
	for _, alpha := range []float32{1, 0.7, 1.67} {
		for _, n := range []int{len(xs), 13, 8, 5} {
			src := xs[len(xs)-n:]
			got, want := make([]float32, n), make([]float32, n)
			ELU(got, src, alpha)
			eluGo(want, src, alpha)
			for i := range got {
				g, w := got[i], want[i]
				if math.Float32bits(g) != math.Float32bits(w) && !(g != g && w != w) {
					t.Fatalf("alpha %g: elu(%g) = %g, Go path %g", alpha, src[i], g, w)
				}
			}
		}
	}
}

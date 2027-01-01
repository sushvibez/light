package cpu

import (
	"math"
	"testing"
)

// eluF32 against alpha·expm1(x) in float64: within one ulp of 1 (times
// alpha) absolute, plus two ulps of the result; NaN and ±Inf as math.Exp
// gives them; the positive side exact.
func TestELUF32Accuracy(t *testing.T) {
	var xs []float32
	for i := range 200001 {
		xs = append(xs, float32(-100+float64(i)*0.00075)) // -100 to 50
	}
	for e := -40; e <= 0; e++ {
		v := float32(math.Ldexp(1.37, e))
		xs = append(xs, v, -v)
	}
	xs = append(xs, 0, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()))
	for _, alpha := range []float64{1, 0.7} {
		got := make([]float32, len(xs))
		eluF32(alpha, 0)(got, xs)
		for i, x := range xs {
			g := float64(got[i])
			var want float64
			if x > 0 {
				want = float64(x)
			} else {
				want = alpha * math.Expm1(float64(x))
			}
			switch {
			case math.IsNaN(want):
				if !math.IsNaN(g) {
					t.Errorf("alpha %g: elu(%g) = %g, want NaN", alpha, x, g)
				}
				continue
			case math.IsInf(want, 0) || x > 0:
				if g != want {
					t.Errorf("alpha %g: elu(%g) = %g, want %g", alpha, x, g, want)
				}
				continue
			}
			tol := alpha*0x1p-24*1.5 + 2*math.Abs(want)*0x1p-24
			if d := math.Abs(g - want); d > tol {
				t.Errorf("alpha %g: elu(%g) = %g, want %g (diff %.3g > %.3g)", alpha, x, g, want, d, tol)
			}
		}
	}
}

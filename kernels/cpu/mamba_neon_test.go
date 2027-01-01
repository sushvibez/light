package cpu

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"
)

// decayExpFused is decayExp as arm64's Go compiler builds it: on arm64 the
// two agree bit for bit over the polynomial range (so mambaStep4NEON,
// which computes decayExpFused, has the scalar scan's bits); everywhere
// decayExpFused is as accurate as decayExp.
func TestNEONDecayExpFusedForm(t *testing.T) {
	arm := runtime.GOARCH == "arm64"
	rng := rand.New(rand.NewPCG(15, 16))
	var worst float64
	for i := range 400000 {
		x := -float64(i) * 1.75e-3 // 0 .. -700
		if i%2 == 1 {
			x = -700 * rng.Float64() * math.Pow(10, -8*rng.Float64())
		}
		got, ref := decayExpFused(x), decayExp(x)
		if arm && math.Float64bits(got) != math.Float64bits(ref) {
			t.Fatalf("x=%g: decayExpFused %g (%#016x), compiled decayExp %g (%#016x)", x, got, math.Float64bits(got), ref, math.Float64bits(ref))
		}
		if want := math.Exp(x); want > 0 {
			worst = max(worst, math.Abs(got-want)/want)
		}
	}
	if worst > 1e-10 {
		t.Fatalf("decayExpFused: worst relative error %.2e", worst)
	}
	t.Logf("arm64 %v; worst relative error %.2e", arm, worst)
}

// mambaStep4NEON (on arm64 the assembly; elsewhere its Go model) against
// mambaStep4Fused, bit for bit, C away from B (cn > n) and n = 1 included.
func TestNEONMambaStepMatchesFused(t *testing.T) {
	t.Logf("NEON assembly: %v", runtime.GOARCH == "arm64" && mambaStep4OK)
	rng := rand.New(rand.NewPCG(17, 18))
	for _, n := range []int{1, 3, 16, 64} {
		for rep := range 10 {
			cn := n + rep%3
			h, a := make([]float64, 4*n), make([]float64, 4*n)
			for i := range h {
				h[i] = rng.NormFloat64()
				a[i] = -math.Exp(2 * rng.NormFloat64())
			}
			bc := make([]float32, cn+n)
			for i := range bc {
				bc[i] = float32(rng.NormFloat64())
			}
			var dtu [8]float64
			for l := range 4 {
				dtu[l] = softplus(rng.NormFloat64())
				dtu[4+l] = dtu[l] * rng.NormFloat64()
			}
			if rep == 0 {
				dtu[1] = 0 // decays of exactly 1
			}
			for i := range a {
				if a[i]*dtu[i%4] < -700 {
					a[i] = -700 / dtu[i%4] * rng.Float64()
				}
			}
			wh := append([]float64(nil), h...)
			var y, wy [4]float64
			mambaStep4NEON(&h[0], &a[0], &bc[0], n, cn, &dtu[0], &y[0], &mambaNEONConst[0])
			mambaStep4Fused(&wh[0], &a[0], &bc[0], n, cn, &dtu[0], &wy[0])
			for i := range h {
				if math.Float64bits(h[i]) != math.Float64bits(wh[i]) {
					t.Fatalf("n=%d h[%d] = %g (%#016x), model %g (%#016x)", n, i, h[i], math.Float64bits(h[i]), wh[i], math.Float64bits(wh[i]))
				}
			}
			for l := range y {
				if math.Float64bits(y[l]) != math.Float64bits(wy[l]) {
					t.Fatalf("n=%d y[%d] = %g, model %g", n, l, y[l], wy[l])
				}
			}
		}
	}
}

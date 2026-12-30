package cpu

import (
	"math"
	"testing"
)

// decayExp against math.Exp over the scan's range (x <= 0).
func TestDecayExp(t *testing.T) {
	var worst float64
	for i := 0; i <= 2000000; i++ {
		x := -float64(i) * 3.5e-4 // 0 .. -700
		want := math.Exp(x)
		got := decayExp(x)
		if want > 0 {
			worst = max(worst, math.Abs(got-want)/want)
		}
	}
	if worst > 1e-10 {
		t.Fatalf("decayExp: worst relative error %.2e", worst)
	}
	for _, x := range []float64{0, 1, 5, -701, -1e9, math.Inf(-1)} {
		if got, want := decayExp(x), math.Exp(x); math.Abs(got-want) > 1e-12*math.Abs(want) {
			t.Fatalf("decayExp(%g) = %g, want %g", x, got, want)
		}
	}
	t.Logf("worst relative error %.2e", worst)
}

var benchExpX = func() []float64 {
	x := make([]float64, 16)
	for i := range x {
		x[i] = -0.37 * float64(i+1)
	}
	return x
}()

func BenchmarkDecayExp(b *testing.B) {
	h := make([]float64, 16)
	for range b.N / 16 {
		for n, x := range benchExpX {
			h[n] = decayExp(x)*h[n] + 1
		}
	}
}

func BenchmarkMathExp(b *testing.B) {
	h := make([]float64, 16)
	for range b.N / 16 {
		for n, x := range benchExpX {
			h[n] = math.Exp(x)*h[n] + 1
		}
	}
}

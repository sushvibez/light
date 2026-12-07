package diffusion

import (
	"math"
	"testing"
)

// TestWanEulerSigmas checks Lightning's 4-step schedule at shift 5: σ =
// 1, 0.9375, 0.8333, 0.625, 0; with boundary 0.875 the first two steps run
// the high-noise expert.
func TestWanEulerSigmas(t *testing.T) {
	got := WanEulerSigmas(4, 5)
	want := []float64{1, 0.9375, 5.0 / 6, 0.625, 0}
	for i := range want {
		if math.Abs(float64(got[i])-want[i]) > 1e-6 {
			t.Fatalf("sigmas %v, want %v", got, want)
		}
	}
	high := 0
	for _, s := range got[:4] {
		if float64(s)*1000 >= 875 {
			high++
		}
	}
	if high != 2 {
		t.Errorf("%d high-noise steps, want 2", high)
	}
}

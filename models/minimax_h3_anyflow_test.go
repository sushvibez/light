package models

import (
	"fmt"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
)

// The basis weights against Anyflow2CurvatureHead._coefficients
// (scripts/verify/ref_minimax_h3_anyflow.py), at both shifts, the tiny
// adapter's 8 bases and the published 128, empty intervals included.
func TestMiniMaxH3AnyFlowCoeffs(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"../diffusion/testdata/minimax-h3-anyflow/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	pairs, err := h3Host(ref["coeffs.pairs"])
	if err != nil {
		t.Fatal(err)
	}
	for _, shift := range []int{12, 3} {
		for _, k := range []int{8, 128} {
			want, err := h3Host(ref[fmt.Sprintf("coeffs.%d.%d", shift, k)])
			if err != nil {
				t.Fatal(err)
			}
			worst := 0.0
			for p := 0; p < len(pairs)/2; p++ {
				c, err := h3AnyFlowCoeffs(k, float64(shift), pairs[2*p], pairs[2*p+1])
				if err != nil {
					t.Fatal(err)
				}
				sum := 0.0
				for j, v := range c {
					worst = max(worst, float64(v-want[p*k+j]), float64(want[p*k+j]-v))
					sum += float64(v)
				}
				if sum < 0.9999 || sum > 1.0001 {
					t.Errorf("shift %d, K %d, %v→%v: weights sum to %g", shift, k, pairs[2*p], pairs[2*p+1], sum)
				}
			}
			t.Logf("shift %d, K %d: max diff %.3g", shift, k, worst)
			if worst > 2e-6 {
				t.Errorf("shift %d, K %d: coefficients differ by %.3g", shift, k, worst)
			}
		}
	}
	if _, err := h3AnyFlowCoeffs(8, 12, 0.5, 0.2); err == nil {
		t.Error("a backwards interval was accepted")
	}
}

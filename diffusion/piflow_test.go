package diffusion

import (
	"fmt"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestPiFlowMatchesDiffusers runs 4 PiFlow steps on the random outputs from
// scripts/verify/ref_piflow.py: schedule and sample after each step.
func TestPiFlowMatchesDiffusers(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"testdata/piflow/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f := func(name string) []float32 { return tensor.MustSlice[float32](ref[name]) }
	p, err := NewPiFlow(4)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range f("timesteps") {
		if p.Timesteps[i] != want {
			t.Errorf("timestep %d: %v, want %v", i, p.Timesteps[i], want)
		}
	}
	for i, want := range f("sigmas") {
		if p.Sigmas[i] != want {
			t.Errorf("sigma %d: %v, want %v", i, p.Sigmas[i], want)
		}
	}
	x := append([]float32(nil), f("x")...)
	for i := range 4 {
		if err := p.Step(f(fmt.Sprintf("u%d", i)), x, 5, i); err != nil {
			t.Fatal(err)
		}
		worst := 0.0
		for j, w := range f(fmt.Sprintf("x%d", i)) {
			worst = math.Max(worst, math.Abs(float64(x[j]-w)))
		}
		t.Logf("step %d: max |diff| %.3g", i, worst)
		if worst > 1e-5 {
			t.Errorf("step %d differs by %.3g", i, worst)
		}
	}
}

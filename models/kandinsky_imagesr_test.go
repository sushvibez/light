package models

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestKandinskyImageSRTinyMatchesRelease runs the tiny random transformers
// from scripts/verify/ref_kandinsky_imagesr_tiny.py (the release's baked
// bundle layout and an unbaked one) against kandinsky-image-sr's outputs at
// two baked timesteps.
func TestKandinskyImageSRTinyMatchesRelease(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"testdata/kandinsky-imagesr-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"baked", "unbaked"} {
		m, err := LoadKandinskyImageSRTransformer("testdata/kandinsky-imagesr-tiny/"+name, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if got := m.Cfg.BakedModulation; got != (name == "baked") {
			t.Fatalf("%s: baked_visual_modulation %v", name, got)
		}
		for _, ti := range []int{0, 2} {
			y, err := m.Forward(ref["latent"], ti)
			if err != nil {
				t.Fatal(err)
			}
			key := name + "_t" + string(rune('0'+ti))
			g, w := tensor.MustSlice[float32](y), tensor.MustSlice[float32](ref[key])
			if len(g) != len(w) {
				t.Fatalf("%s: %d values, want %d", key, len(g), len(w))
			}
			worst := 0.0
			for i := range w {
				worst = math.Max(worst, math.Abs(float64(g[i]-w[i])))
			}
			t.Logf("%s: max |diff| %.3g", key, worst)
			if worst > 2e-4 {
				t.Errorf("%s differs by %.3g", key, worst)
			}
		}
	}
	c := KandinskyImageSRConfig{BakedTimesteps: []float64{0.05, 0.15}}
	if i, err := c.TimestepIndex(0.15); err != nil || i != 1 {
		t.Errorf("TimestepIndex(0.15) = %d, %v", i, err)
	}
	if _, err := c.TimestepIndex(0.2); err == nil {
		t.Error("TimestepIndex(0.2): want an error")
	}
}

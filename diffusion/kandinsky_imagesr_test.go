package diffusion

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestKandinskyImageSRTinyPipeline runs the tiny bundle from
// scripts/verify/ref_kandinsky_imagesr_tiny.py (an unbaked transformer, a
// tiny FLUX-style VAE, 64-pixel tiles) against KandinskyImageSRPipeline:
// the first tile's encode and one-step prediction, and the whole image at
// x1 (padded to one tile), x2 (4 tiles) and x4 (12 tiles).
func TestKandinskyImageSRTinyPipeline(t *testing.T) {
	const dir = "testdata/kandinsky-imagesr-tiny-pipe"
	ref, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if !IsKandinskyImageSR(dir) {
		t.Fatal("IsKandinskyImageSR: false")
	}
	p, err := LoadKandinskyImageSR(dir, device.CPU(), KandinskyImageSRLoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	check := func(name string, got *tensor.Tensor, tol float64) {
		t.Helper()
		c, err := got.Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](ref[name])
		if len(g) != len(w) {
			t.Fatalf("%s: %d values, want %d", name, len(g), len(w))
		}
		worst := 0.0
		for i := range w {
			worst = math.Max(worst, math.Abs(float64(g[i]-w[i])))
		}
		t.Logf("%s: max |diff| %.3g", name, worst)
		if worst > tol {
			t.Errorf("%s differs by %.3g", name, worst)
		}
	}
	for _, f := range []int{1, 2, 4} {
		s := map[int]string{1: "x1", 2: "x2", 4: "x4"}[f]
		tm, err := p.Timestep(KandinskyImageSROptions{Factor: f})
		if err != nil {
			t.Fatal(err)
		}
		z, err := p.EncodeTile(ref["tile_"+s])
		if err != nil {
			t.Fatal(err)
		}
		check("lq_"+s, z, 1e-4)
		y, err := p.PredictLatents(ref["lq_"+s], tm)
		if err != nil {
			t.Fatal(err)
		}
		check("pred_"+s, y, 1e-4)
		out, err := p.Upscale(ref["image"], KandinskyImageSROptions{Factor: f})
		if err != nil {
			t.Fatal(err)
		}
		check("out_"+s, out, 1e-4)
	}
	four := 4
	if tm, err := p.Timestep(KandinskyImageSROptions{Factor: 2, Creativity: &four}); err != nil || tm != 0.15 {
		t.Errorf("x2 creativity 4: %g, %v", tm, err)
	}
	if _, err := p.Timestep(KandinskyImageSROptions{Factor: 2, T: 0.2}); err == nil {
		t.Error("x2 t 0.2: want an error (not baked)")
	}
}

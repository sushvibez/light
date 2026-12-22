package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestSteppeH3RealMatchesReference upscales random H3-shaped latents with a
// released Steppe-H3-Video file against Steppe's own code at F32 on CUDA
// (scripts/verify/ref_steppe_h3.py --real). Runs when LIGHT_STEPPE_H3_REF
// names the reference folder and LIGHT_STEPPE_H3_FILE the model file;
// LIGHT_STEPPE_H3_BF16=1 runs Light at BF16 (Use16) against the same F32
// reference, with a looser bound.
func TestSteppeH3RealMatchesReference(t *testing.T) {
	dir, file := os.Getenv("LIGHT_STEPPE_H3_REF"), os.Getenv("LIGHT_STEPPE_H3_FILE")
	if dir == "" || file == "" {
		t.Skip("LIGHT_STEPPE_H3_REF or LIGHT_STEPPE_H3_FILE not set")
	}
	var c struct {
		Spatial, Temporal bool
		Steps             int
		Shift, HFF        float64
		Guidance, Seconds float64
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Log("no CUDA device: running on the CPU")
		dev = device.CPU()
	}
	m, err := LoadSteppeH3(file, dev)
	if err != nil {
		t.Fatal(err)
	}
	bound := 1e-3
	if os.Getenv("LIGHT_STEPPE_H3_BF16") == "1" {
		if err := m.Use16(); err != nil {
			t.Fatal(err)
		}
		bound = 3e-2
	}
	run := func() (*tensor.Tensor, time.Duration) {
		t0 := time.Now()
		out, err := m.Upscale(ref["source"], SteppeH3Options{Spatial: c.Spatial, Temporal: c.Temporal, Steps: c.Steps,
			Shift: c.Shift, HFF: c.HFF, NegativeHFF: -1, Guidance: c.Guidance, NoiseScale: 1, Noise: ref["noise"]})
		if err != nil {
			t.Fatal(err)
		}
		if out, err = out.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		return out, time.Since(t0)
	}
	run() // warm-up
	out, took := run()
	g, w := tensor.MustSlice[float32](out), tensor.MustSlice[float32](ref["out"])
	if len(g) != len(w) {
		t.Fatalf("out %v, want %v", out.Shape(), ref["out"].Shape())
	}
	var d2, w2, md float64
	for i := range g {
		d := float64(g[i] - w[i])
		d2, w2, md = d2+d*d, w2+float64(w[i])*float64(w[i]), math.Max(md, math.Abs(d))
	}
	rel := math.Sqrt(d2 / w2)
	t.Logf("out %v: relative RMS %.3g, max |diff| %.3g; Light %v, reference %.2f s (incl. first-call setup)", out.Shape(), rel, md, took, c.Seconds)
	if rel > bound {
		t.Errorf("relative RMS %.3g", rel)
	}
}

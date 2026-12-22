package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestSteppeH3MatchesReference runs Steppe-H3-Video with tiny random
// weights against Steppe's own code (scripts/verify/ref_steppe_h3.py):
// spatial + frame-rate upscaling with the multistep student, spatial with
// padding to the window grid, and frame rate alone with the flow model and
// classifier-free guidance. CPU and WebGPU.
func TestSteppeH3MatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/steppe-h3/")
	raw, err := os.ReadFile(dir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]struct {
		Model             string
		Spatial, Temporal bool
		Steps             int
		Shift, HFF        float64
		Guidance          float64
		Target            []int
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	cmp := func(t *testing.T, name string, got, want *tensor.Tensor) {
		t.Helper()
		if !got.Shape().Equal(want.Shape()) {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
		}
		g, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
		md := 0.0
		for i := range gv {
			md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
		}
		t.Logf("%s: max diff %.3g", name, md)
		if md > 2e-4 {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	for _, dev := range devs {
		models := map[string]*SteppeH3{}
		for _, k := range []string{"multistep", "flow"} {
			m, err := LoadSteppeH3(dir+k+"_model.safetensors", dev)
			if err != nil {
				t.Fatal(err)
			}
			if m.Guided != (k == "multistep") {
				t.Fatalf("%s: guided %v", k, m.Guided)
			}
			models[k] = m
		}
		// At BF16 weights the run stays close to the F32 reference.
		m16, err := LoadSteppeH3(dir+"multistep_model.safetensors", dev)
		if err != nil {
			t.Fatal(err)
		}
		if err := m16.Use16(); err != nil {
			t.Fatal(err)
		}
		t.Run(dev.String()+"/bf16", func(t *testing.T) {
			ref, _, err := safetensors.LoadFiles([]string{dir + "multistep_st_ref.safetensors"}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			c := cases["multistep_st"]
			out, err := m16.Upscale(ref["source"], SteppeH3Options{Spatial: c.Spatial, Temporal: c.Temporal, Steps: c.Steps,
				Shift: c.Shift, HFF: c.HFF, NegativeHFF: -1, Guidance: c.Guidance, NoiseScale: 1, Noise: ref["noise"]})
			if err != nil {
				t.Fatal(err)
			}
			g, err := out.To(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](ref["out"])
			var d2, w2 float64
			for i := range gv {
				d := float64(gv[i] - wv[i])
				d2, w2 = d2+d*d, w2+float64(wv[i])*float64(wv[i])
			}
			rel := math.Sqrt(d2 / w2)
			t.Logf("bf16 out: relative RMS %.3g", rel)
			if rel > 2e-2 {
				t.Errorf("bf16 out: relative RMS %.3g", rel)
			}
		})
		for name, c := range cases {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				ref, _, err := safetensors.LoadFiles([]string{dir + name + "_ref.safetensors"}, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				m := models[c.Model]
				src, noise := ref["source"], ref["noise"]
				// The saved noise is already scaled; the first pass is on the
				// unpadded cases only.
				pad := src
				if c.Spatial && (src.Dim(3)%4 != 0 || src.Dim(4)%4 != 0) {
					pad = nil
				}
				if pad != nil {
					pv, err := pad.To(dev)
					if err != nil {
						t.Fatal(err)
					}
					xd, err := noise.To(dev)
					if err != nil {
						t.Fatal(err)
					}
					v, err := m.Velocity(xd, pv, 1, c.HFF, c.Guidance)
					if err != nil {
						t.Fatal(err)
					}
					cmp(t, "velocity0", v, ref["velocity0"])
				}
				out, err := m.Upscale(src, SteppeH3Options{Spatial: c.Spatial, Temporal: c.Temporal, Steps: c.Steps,
					Shift: c.Shift, HFF: c.HFF, NegativeHFF: -1, Guidance: c.Guidance, NoiseScale: 1, Noise: noise})
				if err != nil {
					t.Fatal(err)
				}
				cmp(t, "out", out, ref["out"])
			})
		}
	}
}

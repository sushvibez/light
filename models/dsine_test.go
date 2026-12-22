package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// DSINE on a tiny random checkpoint (scripts/verify/ref_anigen_dsine.py:
// DSINE-hub's own modules, a tiny tf_efficientnet arch) against
// Predictor.infer_tensor on a 70x90 image (padded to 96x96) and AniGen's
// estimate_normal of it. CPU and WebGPU.
func TestDSINETinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{"testdata/anigen-dsine.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadDSINE(testfix.Path("testdata/anigen-dsine/dsine.pt"), dev)
			if err != nil {
				t.Fatal(err)
			}
			n, err := m.Normals(ref["image"])
			if err != nil {
				t.Fatal(err)
			}
			cmp := func(name string, got *tensor.Tensor) {
				gv, wv := tensor.MustSlice[float32](got), tensor.MustSlice[float32](ref[name])
				if len(gv) != len(wv) {
					t.Fatalf("%s: %d values, want %d", name, len(gv), len(wv))
				}
				md := 0.0
				for i := range gv {
					md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
				}
				t.Logf("%s: max diff %.3g", name, md)
				if md > 2e-4 {
					t.Errorf("%s differs by %.3g", name, md)
				}
			}
			cmp("normal", n)
			a, err := AniGenNormalMap(n)
			if err != nil {
				t.Fatal(err)
			}
			cmp("anigen_normal", a)
		})
	}
}

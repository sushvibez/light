package cli

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testtmp"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// writeTecoTiny writes random weights with the tiny reference's shapes
// (models/testdata/temporal-sr-tiny/weights.json, 4x BD or 2x BI).
func writeTecoTiny(t *testing.T, dir, which string) string {
	t.Helper()
	b, err := os.ReadFile("../models/testdata/temporal-sr-tiny/weights.json")
	if err != nil {
		t.Fatal(err)
	}
	var m map[string][]struct {
		Name  string `json:"name"`
		Shape []int  `json:"shape"`
	}
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(1, 2))
	sd := map[string]*tensor.Tensor{}
	for _, e := range m[which] {
		n := 1
		for _, d := range e.Shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * 0.05)
		}
		if sd[e.Name], err = tensor.New(v, e.Shape, device.CPU()); err != nil {
			t.Fatal(err)
		}
	}
	p := filepath.Join(dir, which+".safetensors")
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, sd, nil); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return p
}

// light upscale -model tecogan-bd / frvsr-bi over a folder of frames, and
// -bench, on tiny random weights (CPU).
func TestUpscaleTemporalCLI(t *testing.T) {
	dir := testtmp.Dir(t)
	frames := filepath.Join(dir, "frames")
	if err := os.Mkdir(frames, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"f0.png", "f1.png", "f2.png"} {
		writeTestPNG(t, frames, n, 20, 12)
	}
	for _, c := range []struct {
		model, which string
		scale        int
	}{{"tecogan-bd", "bd4", 4}, {"frvsr-bi", "bi2", 2}} {
		w := writeTecoTiny(t, dir, c.which)
		out := filepath.Join(dir, c.model)
		if err := cmdUpscale([]string{"-device", "cpu", "-model", c.model, "-weights", w, frames, out}); err != nil {
			t.Fatalf("%s: %v", c.model, err)
		}
		for _, n := range []string{"f0.png", "f1.png", "f2.png"} {
			if gw, gh := pngSize(t, filepath.Join(out, n)); gw != 20*c.scale || gh != 12*c.scale {
				t.Errorf("%s %s: %dx%d, want %dx%d", c.model, n, gw, gh, 20*c.scale, 12*c.scale)
			}
		}
		if err := cmdUpscale([]string{"-device", "cpu", "-model", c.model, "-weights", w, "-bench", "2", "-bench-size", "32x24"}); err != nil {
			t.Fatalf("%s -bench: %v", c.model, err)
		}
	}
}

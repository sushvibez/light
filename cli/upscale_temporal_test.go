package cli

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testtmp"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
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

// -conv16 f16 must switch the 16-bit path on: dtype.F16 is the zero
// DType, and a check on the dtype alone once left F16 runs in F32.
func TestParseConv16(t *testing.T) {
	for _, c := range []struct {
		in  string
		dt  dtype.DType
		use bool
	}{{"", dtype.F32, false}, {"f16", dtype.F16, true}, {"bf16", dtype.BF16, true}} {
		dt, use, err := parseConv16(c.in)
		if err != nil || use != c.use || (use && dt != c.dt) {
			t.Errorf("parseConv16(%q) = %v, %v, %v; want %v, %v", c.in, dt, use, err, c.dt, c.use)
		}
	}
	if _, _, err := parseConv16("f32"); err == nil {
		t.Error("parseConv16(\"f32\"): want an error")
	}
}

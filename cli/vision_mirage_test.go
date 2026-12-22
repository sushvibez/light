package cli

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"strings"
	"testing"
)

// light vision -model <Mirage folder>: describe and -form on the tiny
// weights (random, so only the JSON shape is checked), and on the real
// weights when LIGHT_MIRAGE_DIR holds config.json, mirage.safetensors and
// mirage.cact.
func TestVisionMirageCommand(t *testing.T) {
	testfix.Need(t)
	dirs := []string{testfix.Path("../models/testdata/mirage-tiny")}
	if d := os.Getenv("LIGHT_MIRAGE_DIR"); d != "" {
		dirs = append(dirs, d)
	}
	img := testfix.Path("../models/testdata/vision-pre/a.png")
	for i, dir := range dirs {
		if !isMirage(dir) {
			t.Fatalf("%s: not taken for a Mirage folder", dir)
		}
		args := []string{"-device", "cpu", "-model", dir}
		if i == 0 {
			args = append(args, "-max-tokens", "48") // random weights never stop
		}
		out := runLight(t, cmdVision, append(args, img)...)
		var res map[string]any
		if err := json.Unmarshal([]byte(out), &res); err != nil {
			t.Fatalf("%s: describe output is not JSON: %v\n%s", dir, err, out)
		}
		t.Logf("%s: describe keys %v", dir, keys(res))
		if i > 0 && res["scene"] == nil {
			t.Fatalf("%s: real weights gave no scene:\n%s", dir, out)
		}
		out = runLight(t, cmdVision, "-device", "cpu", "-model", dir,
			"-form", `{"n": {"type": "integer", "minimum": 0, "maximum": 3}, "c": {"enum": ["red", "blue"]}}`, img)
		var form struct {
			Form map[string]struct {
				Value         any                `json:"value"`
				Probabilities map[string]float64 `json:"probabilities"`
			} `json:"form"`
		}
		if err := json.Unmarshal([]byte(out), &form); err != nil {
			t.Fatalf("%s: form output is not JSON: %v\n%s", dir, err, out)
		}
		for _, f := range []string{"n", "c"} {
			a, ok := form.Form[f]
			if !ok {
				t.Fatalf("%s: form has no field %q:\n%s", dir, f, out)
			}
			s := 0.0
			for _, p := range a.Probabilities {
				s += p
			}
			if s < 0.999 || s > 1.001 {
				t.Fatalf("%s: field %q probabilities sum to %v", dir, f, s)
			}
		}
		t.Logf("%s: form %s", dir, strings.Join(strings.Fields(out), " "))
	}
}

func keys(m map[string]any) []string {
	var k []string
	for s := range m {
		k = append(k, s)
	}
	return k
}

package models

import (
	"encoding/json"
	"fmt"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
)

// TestMirageRealMatchesCrate compares Light with swedishembedded/brain's
// Mirage (scripts/verify/ref_mirage_real.py): LIGHT_MIRAGE_DIR is the model
// folder, LIGHT_MIRAGE_REF a folder of <name>.png photos with the crate
// CLI's JSON beside them, <name>.bitmap.json and <name>.polygons.json
// (`brain mirage describe --mask_format ... --max_tokens 600`) and
// <name>.form.json (`brain mirage extract --form` with form.json). Light
// runs with `light vision`'s defaults; the JSON must be the same (key
// order aside), every number within 1e-4 relative (boxes, scores and mask
// pixels exactly as printed).
func TestMirageRealMatchesCrate(t *testing.T) {
	dir, ref := os.Getenv("LIGHT_MIRAGE_DIR"), os.Getenv("LIGHT_MIRAGE_REF")
	if dir == "" || ref == "" {
		t.Skip("LIGHT_MIRAGE_DIR and LIGHT_MIRAGE_REF not set")
	}
	m, err := LoadMirage(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	form, err := os.ReadFile(filepath.Join(ref, "form.json"))
	if err != nil {
		t.Fatal(err)
	}
	photos, _ := filepath.Glob(filepath.Join(ref, "*.png"))
	if len(photos) == 0 {
		t.Fatalf("no photos in %s", ref)
	}
	for _, p := range photos {
		name := strings.TrimSuffix(filepath.Base(p), ".png")
		rgb, h, w := mirageReadRGB(t, p)
		opts := MirageOptions{Conf: 0.3, TextConf: 0.3, MaskThreshold: 0.5, MaxObjects: 64, MaxTextLines: 32, MaxTokens: 600, Language: "en"}
		for _, mf := range []string{"bitmap", "polygons"} {
			opts.MaskFormat = mf
			res, err := m.Describe(rgb, h, w, opts)
			if err != nil {
				t.Fatal(err)
			}
			got, _ := json.Marshal(res)
			mirageCompareJSON(t, fmt.Sprintf("%s %s", name, mf), filepath.Join(ref, name+"."+mf+".json"), got)
		}
		ans, err := m.Extract(rgb, h, w, form, MirageOptions{Conf: 0.3, TextConf: 0.3, MaxObjects: 64, MaxTextLines: 32, Language: "en"})
		if err != nil {
			t.Fatal(err)
		}
		got, _ := MirageFormJSON(ans)
		mirageCompareJSON(t, name+" form", filepath.Join(ref, name+".form.json"), got)
	}
}

func mirageReadRGB(t *testing.T, path string) ([]byte, int, int) {
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	b := img.Bounds()
	rgb := make([]byte, 0, b.Dx()*b.Dy()*3)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, _ := img.At(x, y).RGBA()
			rgb = append(rgb, byte(r>>8), byte(g>>8), byte(bl>>8))
		}
	}
	return rgb, b.Dy(), b.Dx()
}

// mirageCompareJSON checks Light's JSON against the crate's (its last
// line, "usage" dropped).
func mirageCompareJSON(t *testing.T, label, refPath string, got []byte) {
	t.Helper()
	raw, err := os.ReadFile(refPath)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	var want, have any
	if err := json.Unmarshal([]byte(lines[len(lines)-1]), &want); err != nil {
		t.Fatalf("%s: %v", refPath, err)
	}
	if o, ok := want.(map[string]any); ok {
		delete(o, "usage")
	}
	if err := json.Unmarshal(got, &have); err != nil {
		t.Fatal(err)
	}
	var diffs []string
	worst := 0.0
	mirageJSONDiff(want, have, "", &diffs, &worst)
	if len(diffs) > 0 {
		if len(diffs) > 10 {
			diffs = diffs[:10]
		}
		t.Errorf("%s: differs from the crate:\n  %s", label, strings.Join(diffs, "\n  "))
		return
	}
	t.Logf("%s: equal (largest number difference %.2g)", label, worst)
}

func mirageJSONDiff(a, b any, path string, out *[]string, worst *float64) {
	switch x := a.(type) {
	case map[string]any:
		y, ok := b.(map[string]any)
		if !ok {
			*out = append(*out, path+": not an object")
			return
		}
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
			if _, ok := y[k]; !ok {
				*out = append(*out, path+"."+k+": missing")
			}
		}
		for k := range y {
			if _, ok := x[k]; !ok {
				*out = append(*out, path+"."+k+": extra")
			}
		}
		sort.Strings(keys)
		for _, k := range keys {
			if v, ok := y[k]; ok {
				mirageJSONDiff(x[k], v, path+"."+k, out, worst)
			}
		}
	case []any:
		y, ok := b.([]any)
		if !ok || len(y) != len(x) {
			*out = append(*out, fmt.Sprintf("%s: %d items, Light %v", path, len(x), b))
			return
		}
		for i := range x {
			mirageJSONDiff(x[i], y[i], fmt.Sprintf("%s[%d]", path, i), out, worst)
		}
	case float64:
		y, ok := b.(float64)
		if !ok {
			*out = append(*out, fmt.Sprintf("%s: %v, Light %v", path, x, b))
			return
		}
		d := math.Abs(x - y)
		*worst = max(*worst, d)
		if d > 1e-4*max(1, math.Abs(x)) {
			*out = append(*out, fmt.Sprintf("%s: %v, Light %v", path, x, y))
		}
	default:
		if a != b {
			*out = append(*out, fmt.Sprintf("%s: %v, Light %v", path, a, b))
		}
	}
}

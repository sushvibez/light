package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"image/png"
	"math"
	"os"
	"testing"
)

// The Go image processors against transformers 5's torchvision-backend
// CLIP / SigLIP / DPT / SAM processors (scripts/verify/ref_vision_preprocess.py)
// on a downscaled and an upscaled image: bit-identical pixels, and torch's
// bicubic F.interpolate to float rounding.
func TestVisionPreprocessMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/vision-pre/")
	raw, err := os.ReadFile(dir + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref map[string]json.RawMessage
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	type entry struct {
		Shape    []int
		Pixels   []float32
		Reshaped []int
	}
	for _, fam := range []string{"clip", "siglip", "dpt", "sam"} {
		var r map[string]json.RawMessage
		if err := json.Unmarshal(ref[fam], &r); err != nil {
			t.Fatal(err)
		}
		cfg := DefaultImageProcessor(fam)
		// The dumped config is complete: take it as preprocessor_config.json.
		tmp := testtmp.Dir(t)
		if err := os.WriteFile(tmp+"/preprocessor_config.json", r["config"], 0o644); err != nil {
			t.Fatal(err)
		}
		if cfg, err = LoadImageProcessor(tmp, fam); err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"a", "b"} {
			var e entry
			if err := json.Unmarshal(r[name], &e); err != nil {
				t.Fatal(err)
			}
			f, err := os.Open(dir + name + ".png")
			if err != nil {
				t.Fatal(err)
			}
			img, err := png.Decode(f)
			f.Close()
			if err != nil {
				t.Fatal(err)
			}
			p, err := PreprocessImage(img, cfg)
			if err != nil {
				t.Fatal(err)
			}
			if p.H != e.Shape[1] || p.W != e.Shape[2] {
				t.Fatalf("%s/%s: %dx%d, want %v", fam, name, p.H, p.W, e.Shape)
			}
			if e.Reshaped != nil && (p.ResizedH != e.Reshaped[0] || p.ResizedW != e.Reshaped[1]) {
				t.Errorf("%s/%s: resized %dx%d, want %v", fam, name, p.ResizedH, p.ResizedW, e.Reshaped)
			}
			diff, md := 0, 0.0
			for i := range p.Pixels {
				if p.Pixels[i] != e.Pixels[i] {
					diff++
					md = math.Max(md, math.Abs(float64(p.Pixels[i]-e.Pixels[i])))
				}
			}
			t.Logf("%s/%s %v: %d of %d values differ (max %.3g)", fam, name, e.Shape, diff, len(p.Pixels), md)
			if diff != 0 {
				t.Errorf("%s/%s: %d values differ", fam, name, diff)
			}
		}
	}
	var bc struct {
		In, Out []float32
		Shape   []int
		OutHW   []int `json:"out_hw"`
	}
	if err := json.Unmarshal(ref["bicubic"], &bc); err != nil {
		t.Fatal(err)
	}
	got := BicubicResize(bc.In, bc.Shape[0], bc.Shape[1], bc.Shape[2], bc.OutHW[0], bc.OutHW[1])
	md := 0.0
	for i := range got {
		md = math.Max(md, math.Abs(float64(got[i]-bc.Out[i])))
	}
	t.Logf("bicubic: max diff %.3g", md)
	if md > 1e-6 {
		t.Errorf("bicubic differs by %.3g", md)
	}
}

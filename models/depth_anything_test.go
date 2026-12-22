package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/tensor"
)

// Tiny Depth-Anything models (scripts/verify/ref_depth_anything.py:
// relative and metric heads over a 4-layer DINOv2) against transformers
// on CPU and WebGPU: predicted_depth on 40 x 56 pixels (interpolated
// positions, all four reassemble factors), and the processor + model +
// post_process_depth_estimation on a 61 x 47 PNG.
func TestDepthAnythingTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/depth-tiny/ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref map[string]struct {
		Pixels, Depth []float32
		Shape         []int
		ImageDepth    []float32 `json:"image_depth"`
		ImageShape    []int     `json:"image_shape"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(testfix.Path("testdata/vision-pre/a.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"relative", "metric"} {
		r := ref[name]
		for _, dev := range testDevices() {
			t.Run(fmt.Sprintf("%s/%v", name, dev), func(t *testing.T) {
				m, err := LoadDepthAnything(testfix.Path("testdata/depth-tiny/")+name, dev)
				if err != nil {
					t.Fatal(err)
				}
				px, err := tensor.New(r.Pixels, r.Shape, dev)
				if err != nil {
					t.Fatal(err)
				}
				d, err := m.Forward(px)
				if err != nil {
					t.Fatal(err)
				}
				scale := 1.0
				if name == "metric" {
					scale = 20
				}
				md := vtMaxDiff(t, d, r.Depth)
				t.Logf("predicted_depth %v: max diff %.3g", d.Shape(), md)
				if md > 2e-5*scale {
					t.Errorf("predicted_depth differs by %.3g", md)
				}
				got, w, h, err := m.Predict(img)
				if err != nil {
					t.Fatal(err)
				}
				if h != r.ImageShape[0] || w != r.ImageShape[1] {
					t.Fatalf("image depth %dx%d, want %v", h, w, r.ImageShape)
				}
				md = 0
				for i := range got {
					md = math.Max(md, math.Abs(float64(got[i]-r.ImageDepth[i])))
				}
				t.Logf("image depth %dx%d: max diff %.3g", h, w, md)
				if md > 2e-5*scale {
					t.Errorf("image depth differs by %.3g", md)
				}
			})
		}
	}
}

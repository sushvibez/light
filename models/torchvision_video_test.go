package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

const tvVideoTinyDir = "testdata/torchvision-video-tiny"

// The reduced torchvision video classifiers (scripts/verify/
// ref_torchvision_video.py: torchvision's own blocks at small widths,
// BatchNorm statistics randomised) against torchvision's eval logits.
func TestTorchvisionVideoTinyMatchesTorchvision(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join(tvVideoTinyDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	if err := json.Unmarshal(raw, &names); err != nil {
		t.Fatal(err)
	}
	for _, name := range names {
		t.Run(name, func(t *testing.T) {
			raw, err := os.ReadFile(filepath.Join(tvVideoTinyDir, name+".json"))
			if err != nil {
				t.Fatal(err)
			}
			var ref tvTinyRef
			if err := json.Unmarshal(raw, &ref); err != nil {
				t.Fatal(err)
			}
			dev := device.CPU()
			c, err := LoadTorchvisionVideo(ref.Arch, filepath.Join(tvVideoTinyDir, name+".pth"), dev)
			if err != nil {
				t.Fatal(err)
			}
			x, err := tensor.New(tvTinyInput(ref.InputShape), ref.InputShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}
			got := tensor.MustSlice[float32](y)
			if len(got) != len(ref.Logits) {
				t.Fatalf("%d logits (%v), want %d", len(got), y.Shape(), len(ref.Logits))
			}
			d := tvLogitsDiff(got, ref.Logits)
			t.Logf("%s: max diff %.3g (relative to max(1, |logit|)) in %v", ref.Arch, d, time.Since(t0).Round(time.Millisecond))
			if d > 1e-5 {
				t.Errorf("logits differ by %.3g: got %v, want %v", d, got, ref.Logits)
			}
		})
	}
}

// VideoClassification (resize without antialiasing, center crop,
// normalise) on seeded uint8 frames against torchvision.
func TestTorchvisionVideoPreprocess(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join(tvVideoTinyDir, "preprocess.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		W, H         int
		Crop, Resize [2]int
		Frames       []int
		Out          []float32
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for i, c := range cases {
		tr := TVVideoTransform{Crop: c.Crop, Resize: c.Resize, Mean: tvKineticsMean, Std: tvKineticsStd}
		n := 3 * c.W * c.H
		var frames [][]uint8
		for f := 0; f*n < len(c.Frames); f++ {
			fr := make([]uint8, n)
			for j := range fr {
				fr[j] = uint8(c.Frames[f*n+j])
			}
			frames = append(frames, fr)
		}
		got := tr.Apply(frames, c.W, c.H)
		if len(got) != len(c.Out) {
			t.Fatalf("case %d: %d values, want %d", i, len(got), len(c.Out))
		}
		md, off := 0.0, 0
		for j := range got {
			d := math.Abs(float64(got[j] - c.Out[j]))
			md = math.Max(md, d)
			if d > 1e-5 {
				off++
			}
		}
		t.Logf("case %d (%dx%d -> %v -> %v): max diff %.3g, %d of %d values off", i, c.W, c.H, c.Resize, c.Crop, md, off, len(got))
		if off > 0 {
			t.Errorf("case %d: %d values differ (max %.3g)", i, off, md)
		}
	}
}

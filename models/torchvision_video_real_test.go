package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

// Real torchvision video weights on CPU: LIGHT_TV_VIDEO_REF is the output
// of scripts/verify/ref_torchvision_video_real.py (its JSON names the
// weights file and the clip; ffmpeg on PATH). Teacher-forced: the logits
// on torchvision's preprocessed clip to 1e-4 relative RMS. Free run: the
// clip decoded and preprocessed by Light (video.ReadFrames, the preset):
// the input to within one uint8 level, the same top-5 labels.
func TestTorchvisionVideoRealMatchesTorchvision(t *testing.T) {
	rdir := os.Getenv("LIGHT_TV_VIDEO_REF")
	if rdir == "" {
		t.Skip("set LIGHT_TV_VIDEO_REF")
	}
	refs, err := filepath.Glob(filepath.Join(rdir, "*.json"))
	if err != nil || len(refs) == 0 {
		t.Fatalf("no *.json in %s", rdir)
	}
	for _, rp := range refs {
		var ref struct {
			Arch, File, Clip string
			FPS              float64
			Frames           int
			Logits           []float32
			Top5             [][3]any
		}
		raw, err := os.ReadFile(rp)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &ref); err != nil {
			t.Fatal(err)
		}
		t.Run(ref.Arch, func(t *testing.T) {
			dev := device.CPU()
			t0 := time.Now()
			c, err := LoadTorchvisionVideo(ref.Arch, ref.File, dev)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("loaded in %v (%s)", time.Since(t0).Round(time.Millisecond), c.Weights.Name)
			want, err := npy.ReadFile(filepath.Join(rdir, ref.Arch+"_input.npy"), dev)
			if err != nil {
				t.Fatal(err)
			}
			t0 = time.Now()
			y, err := c.Forward(want)
			if err != nil {
				t.Fatal(err)
			}
			got := tensor.MustSlice[float32](y)
			t.Logf("teacher-forced forward %v in %v: logits rel RMS %.3g, max %.3g", want.Shape(), time.Since(t0).Round(time.Millisecond),
				tvRelRMS(got, ref.Logits), tvLogitsDiff(got, ref.Logits))
			if r := tvRelRMS(got, ref.Logits); r > 1e-4 {
				t.Errorf("teacher-forced logits rel RMS %.3g", r)
			}

			frames, err := video.ReadFrames(ref.Clip, ref.FPS, ref.Frames)
			if err != nil {
				t.Fatal(err)
			}
			x, err := c.Preprocess(frames)
			if err != nil {
				t.Fatal(err)
			}
			xs, ws := tensor.MustSlice[float32](x), tensor.MustSlice[float32](want)
			if len(xs) != len(ws) {
				t.Fatalf("preprocessed %v, torchvision %v", x.Shape(), want.Shape())
			}
			md, off := 0.0, 0
			for i := range xs {
				d := math.Abs(float64(xs[i] - ws[i]))
				md = math.Max(md, d)
				if d > 1e-5 {
					off++
				}
			}
			t.Logf("preprocess: %d of %d values differ, max %.3g", off, len(xs), md)
			if md > 1.01/255/0.216989 {
				t.Errorf("preprocessed clip differs by more than one level: %.3g", md)
			}
			res, err := c.Classify(frames, 5)
			if err != nil {
				t.Fatal(err)
			}
			for i, r := range res {
				t.Logf("top-%d: %3d %-28s %.4f (torchvision %v %v %.4f)", i+1, r.Class, r.Label, r.Prob, ref.Top5[i][0], ref.Top5[i][1], ref.Top5[i][2])
				if int(ref.Top5[i][0].(float64)) != r.Class {
					t.Errorf("top-%d: class %d, torchvision %v", i+1, r.Class, ref.Top5[i][0])
				}
			}
		})
	}
}

// tvRelRMS is rms(got − want) / rms(want).
func tvRelRMS(got, want []float32) float64 {
	var d, w float64
	for i := range want {
		e := float64(got[i] - want[i])
		d += e * e
		w += float64(want[i]) * float64(want[i])
	}
	return math.Sqrt(d / max(w, 1e-30))
}

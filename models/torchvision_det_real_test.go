package models

import (
	"encoding/json"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// Real torchvision detection and segmentation weights on CPU:
// LIGHT_TV_WEIGHTS is a folder of their .pth files (download names) and
// LIGHT_TV_DET_REF the output of scripts/verify/ref_torchvision_det_real.py.
// Detection: every torchvision detection scoring 0.3 or more is found
// (label, box within 0.5 pixel, score to 1e-3). Segmentation: the logits
// to 1e-3 relative and the per-pixel argmax on at least 99.9% of the
// pixels.
func TestTorchvisionDetRealMatchesTorchvision(t *testing.T) {
	wdir, rdir := os.Getenv("LIGHT_TV_WEIGHTS"), os.Getenv("LIGHT_TV_DET_REF")
	if wdir == "" || rdir == "" {
		t.Skip("set LIGHT_TV_WEIGHTS and LIGHT_TV_DET_REF")
	}
	refs, err := filepath.Glob(filepath.Join(rdir, "*.json"))
	if err != nil || len(refs) == 0 {
		t.Fatalf("no *.json in %s", rdir)
	}
	for _, rp := range refs {
		var ref struct {
			Arch, File, Kind, Image string
			Boxes, Scores           []float32
			Labels                  []int
			Keypoints               []float32 // Keypoint R-CNN: (x, y, v) x 17 per detection
		}
		raw, err := os.ReadFile(rp)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &ref); err != nil {
			t.Fatal(err)
		}
		t.Run(ref.Arch, func(t *testing.T) {
			f, err := os.Open(ref.Image)
			if err != nil {
				t.Fatal(err)
			}
			img, _, err := image.Decode(f)
			f.Close()
			if err != nil {
				t.Fatal(err)
			}
			if ref.Kind == "segmentation" {
				tvDetRealSegment(t, ref.Arch, filepath.Join(wdir, ref.File), strings.TrimSuffix(rp, ".json")+".npy", img)
				return
			}
			d, err := LoadTorchvisionDetection(ref.Arch, filepath.Join(wdir, ref.File), device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			dets, err := d.DetectImage(img)
			if err != nil {
				t.Fatal(err)
			}
			found, want := 0, 0
			for j, s := range ref.Scores {
				if s < 0.3 {
					continue
				}
				want++
				for _, g := range dets {
					bd := 0.0
					for c := range 4 {
						bd = math.Max(bd, math.Abs(float64(g.Box[c]-ref.Boxes[4*j+c])))
					}
					if g.Label == ref.Labels[j] && bd < 0.5 && math.Abs(float64(g.Score-s)) < 1e-3 {
						found++
						if ref.Keypoints != nil {
							// Each keypoint within 1.5 pixels (an argmax
							// may move by one heatmap pixel).
							K := len(ref.Keypoints) / (3 * len(ref.Scores))
							for k := 0; k < K && k < len(g.Keypoints); k++ {
								w := ref.Keypoints[(j*K+k)*3:]
								if dx, dy := g.Keypoints[k][0]-w[0], g.Keypoints[k][1]-w[1]; math.Hypot(float64(dx), float64(dy)) > 1.5 {
									t.Errorf("detection %d keypoint %d at %v, torchvision %v", j, k, g.Keypoints[k], w[:3])
								}
							}
						}
						break
					}
				}
			}
			t.Logf("%s: %d of torchvision's %d detections >= 0.3 found (%d in all, %d from Light) in %v", ref.Arch, found, want,
				len(ref.Scores), len(dets), time.Since(t0).Round(time.Millisecond))
			if found != want {
				t.Errorf("%d detections missing", want-found)
			}
		})
	}
}

func tvDetRealSegment(t *testing.T, arch, weights, npyPath string, img image.Image) {
	s, err := LoadTorchvisionSegmentation(arch, weights, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	want, err := npy.ReadFile(npyPath, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	C, H, W := want.Dim(0), want.Dim(1), want.Dim(2)
	rgb, w, h := rgbBytes(img)
	x, err := tensor.New(s.Transform.Apply(rgb, w, h, false), []int{1, 3, H, W}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	y, err := s.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if y, err = y.Contiguous(); err != nil {
		t.Fatal(err)
	}
	got, ws := tensor.MustSlice[float32](y), tensor.MustSlice[float32](want)
	if len(got) != len(ws) {
		t.Fatalf("%d logits (%v), torchvision %d", len(got), y.Shape(), len(ws))
	}
	d := tvLogitsDiff(got, ws)
	agree := 0
	for p := range H * W {
		bg, bw := 0, 0
		for c := 1; c < C; c++ {
			if got[c*H*W+p] > got[bg*H*W+p] {
				bg = c
			}
			if ws[c*H*W+p] > ws[bw*H*W+p] {
				bw = c
			}
		}
		if bg == bw {
			agree++
		}
	}
	frac := float64(agree) / float64(H*W)
	t.Logf("%s: logits %.3g (relative), argmax agrees on %.4f of %dx%d", arch, d, frac, W, H)
	if d > 1e-3 || frac < 0.999 {
		t.Errorf("logits differ by %.3g, argmax agrees on %.4f", d, frac)
	}
}

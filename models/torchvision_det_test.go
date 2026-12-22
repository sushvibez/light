package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// tvDetImage is ref_torchvision_det.py's det_image: uint8 levels / 255 of
// round(127.5 + 120 sin(0.11 (c+1) x + 0.07 y + k) cos(0.05 y − 0.3 c +
// 0.013 x)), CHW.
func tvDetImage(h, w, k int) []float32 {
	out := make([]float32, 3*h*w)
	for c := range 3 {
		for y := range h {
			for x := range w {
				fc, fy, fx := float64(c), float64(y), float64(x)
				v := math.RoundToEven(127.5 + 120*math.Sin(0.11*(fc+1)*fx+0.07*fy+float64(k))*math.Cos(0.05*fy-0.3*fc+0.013*fx))
				out[(c*h+y)*w+x] = float32(v / 255)
			}
		}
	}
	return out
}

// Every reduced detector (Faster / Mask R-CNN v1 and v2, Faster R-CNN
// MobileNet v3 FPN and 320 FPN, Keypoint R-CNN, RetinaNet v1 and v2, FCOS,
// SSD300 VGG16, SSDlite320 MobileNet v3; two images of different sizes, so
// the transform resizes and pads) against torchvision's postprocessed
// outputs, on CPU and WebGPU: the same number of detections per image,
// each matched by label and box (1e-4 relative), its score to 1e-4, Mask
// R-CNN's pasted masks to 1e-4 and Keypoint R-CNN's keypoints and their
// scores to 1e-4 relative. The references were kept only when 1e-5 relative noise on the
// head outputs leaves the detections unchanged (no top-k, threshold or
// NMS decision on a near-tie).
func TestTorchvisionDetectionTinyMatchesTorchvision(t *testing.T) {
	testfix.Need(t)
	for _, name := range tvDetManifest(t, "detection") {
		t.Run(name, func(t *testing.T) {
			var ref struct {
				Arch    string
				Sizes   [][2]int
				MinSize int `json:"min_size"`
				MaxSize int `json:"max_size"`
				Resized [][2]int
				Counts  []int
				BNEps   *float64 `json:"bn_eps"`
			}
			raw, err := os.ReadFile(filepath.Join(tvDetTinyDir, name+".json"))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(raw, &ref); err != nil {
				t.Fatal(err)
			}
			want := tvDetRefTensors(t, name)
			var images [][]float32
			for k, s := range ref.Sizes {
				images = append(images, tvDetImage(s[0], s[1], k))
			}
			// The reduced models keep FrozenBatchNorm2d's eps 1e-5 unless
			// the reference says otherwise (Keypoint R-CNN: 0, as its
			// COCO_V1 weights).
			eps := 1e-5
			if ref.BNEps != nil {
				eps = *ref.BNEps
			}
			for _, dev := range tvDevices() {
				t.Run(fmt.Sprint(dev), func(t *testing.T) {
					d, err := LoadTorchvisionDetectionWith(ref.Arch, filepath.Join(tvDetTinyDir, name+".safetensors"), dev,
						TVDetOptions{MinSize: ref.MinSize, MaxSize: ref.MaxSize, BNEps: &eps})
					if err != nil {
						t.Fatal(err)
					}
					for k, s := range ref.Sizes {
						h, w := d.ResizedSize(s[0], s[1])
						if h != ref.Resized[k][0] || w != ref.Resized[k][1] {
							t.Errorf("image %d resized to %dx%d, torchvision %v", k, h, w, ref.Resized[k])
						}
					}
					t0 := time.Now()
					dets, err := d.Detect(images, ref.Sizes)
					if err != nil {
						t.Fatal(err)
					}
					t.Logf("%s: %v detections in %v", ref.Arch, ref.Counts, time.Since(t0).Round(time.Millisecond))
					for i, got := range dets {
						boxes, scores, labels := want[fmt.Sprintf("boxes%d", i)], want[fmt.Sprintf("scores%d", i)], want[fmt.Sprintf("labels%d", i)]
						masks := want[fmt.Sprintf("masks%d", i)]
						kps, kpScores := want[fmt.Sprintf("keypoints%d", i)], want[fmt.Sprintf("keypoints_scores%d", i)]
						worstKp, worstKpScore := 0.0, 0.0
						if len(got) != len(scores) {
							t.Errorf("image %d: %d detections, torchvision %d", i, len(got), len(scores))
							continue
						}
						used := make([]bool, len(got))
						worstBox, worstScore, worstMask := 0.0, 0.0, 0.0
						for j := range scores {
							wb := boxes[4*j : 4*j+4]
							best, bd := -1, math.Inf(1)
							for g, det := range got {
								if used[g] || det.Label != int(labels[j]) {
									continue
								}
								dd := 0.0
								for c := range 4 {
									dd = math.Max(dd, math.Abs(float64(det.Box[c]-wb[c]))/math.Max(1, math.Abs(float64(wb[c]))))
								}
								if dd < bd {
									best, bd = g, dd
								}
							}
							if best < 0 || bd > 1e-4 {
								var cb []float32
								if best >= 0 {
									cb = got[best].Box[:]
								}
								t.Errorf("image %d: torchvision's detection %d (label %v, box %v, score %v) not found (closest %.3g: %v)",
									i, j, labels[j], wb, scores[j], bd, cb)
								continue
							}
							used[best] = true
							det := got[best]
							worstBox = math.Max(worstBox, bd)
							worstScore = math.Max(worstScore, math.Abs(float64(det.Score-scores[j])))
							if kps != nil {
								K := len(kps) / (3 * len(scores))
								if len(det.Keypoints) != K {
									t.Fatalf("image %d detection %d: %d keypoints, torchvision %d", i, j, len(det.Keypoints), K)
								}
								for k := range K {
									for c := range 3 {
										wv := kps[(j*K+k)*3+c]
										worstKp = math.Max(worstKp, math.Abs(float64(det.Keypoints[k][c]-wv))/math.Max(1, math.Abs(float64(wv))))
									}
									wv := kpScores[j*K+k]
									worstKpScore = math.Max(worstKpScore, math.Abs(float64(det.KeypointScores[k]-wv))/math.Max(1, math.Abs(float64(wv))))
								}
							}
							if masks != nil {
								H, W := ref.Sizes[i][0], ref.Sizes[i][1]
								if det.Mask == nil {
									t.Fatalf("image %d detection %d: no mask", i, j)
								}
								for y := range H {
									for x := range W {
										worstMask = math.Max(worstMask, math.Abs(float64(det.Mask.At(x, y)-masks[(j*H+y)*W+x])))
									}
								}
							}
						}
						t.Logf("image %d: %d detections; worst box %.3g (relative), score %.3g, mask %.3g", i, len(got), worstBox, worstScore, worstMask)
						if worstScore > 1e-4 || worstMask > 1e-4 {
							t.Errorf("image %d: scores differ by %.3g, masks by %.3g", i, worstScore, worstMask)
						}
						if kps != nil {
							t.Logf("image %d: keypoints %.3g (relative), keypoint scores %.3g", i, worstKp, worstKpScore)
							if worstKp > 1e-4 || worstKpScore > 1e-4 {
								t.Errorf("image %d: keypoints differ by %.3g, their scores by %.3g", i, worstKp, worstKpScore)
							}
						}
					}
				})
			}
		})
	}
}

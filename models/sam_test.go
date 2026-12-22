package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// A tiny SamModel (scripts/verify/ref_sam.py: windowed attention with a
// padded 3x3 window, one global layer, relative positions) against
// transformers on CPU and WebGPU: the image embeddings of a 61 x 47 PNG
// through the processor, then the IoU predictions, the low-resolution
// masks and post_process_masks for a two-point (one negative), a box and
// a box + point prompt, multimask and single.
func TestSAMTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/sam-tiny/ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref map[string]json.RawMessage
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	var emb []float32
	if err := json.Unmarshal(ref["image_embeddings"], &emb); err != nil {
		t.Fatal(err)
	}
	type caseRef struct {
		Kwargs struct {
			InputPoints [][][2]float64 `json:"input_points"`
			InputLabels [][]int        `json:"input_labels"`
			InputBoxes  [][][4]float64 `json:"input_boxes"`
		}
		IoU, Masks []float32
		LowRes     []float32 `json:"low_res"`
		MasksShape []int     `json:"masks_shape"`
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
	for _, dev := range testDevices() {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			m, err := LoadSAM(testfix.Path("testdata/sam-tiny"), dev)
			if err != nil {
				t.Fatal(err)
			}
			im, err := m.EncodeImage(img)
			if err != nil {
				t.Fatal(err)
			}
			g := m.Cfg.Vision.ImageSize / m.Cfg.Vision.PatchSize
			o := &iop{}
			e := o.reshape(o.perm(im.Embed, 0, 2, 1), 1, im.Embed.Dim(2), g, g)
			if o.err != nil {
				t.Fatal(o.err)
			}
			md := vtMaxDiff(t, e, emb)
			t.Logf("image embeddings: max diff %.3g", md)
			if md > 2e-5 {
				t.Errorf("image embeddings differ by %.3g", md)
			}
			// The one-head-at-a-time path of the large global layers.
			samHeadGroupTokens = 0
			im1, err := m.EncodeImage(img)
			samHeadGroupTokens = 1024
			if err != nil {
				t.Fatal(err)
			}
			if d := vtMaxDiff(t, im1.Embed, tensorHost(t, im.Embed)); d > 1e-6 {
				t.Errorf("per-head attention differs by %.3g", d)
			}
			for _, name := range []string{"points", "box", "box_point"} {
				for _, multi := range []bool{true, false} {
					tag := name + map[bool]string{true: "_multi", false: "_single"}[multi]
					var c caseRef
					if err := json.Unmarshal(ref[tag], &c); err != nil {
						t.Fatal(err)
					}
					var pr SAMPrompt
					if len(c.Kwargs.InputPoints) > 0 {
						pr.Points, pr.Labels = c.Kwargs.InputPoints[0], c.Kwargs.InputLabels[0]
					}
					if len(c.Kwargs.InputBoxes) > 0 {
						b := c.Kwargs.InputBoxes[0][0]
						pr.Box = &b
					}
					res, err := m.Segment(im, pr, multi)
					if err != nil {
						t.Fatal(err)
					}
					cmp := func(what string, got, want []float32, tol float64) {
						if len(got) != len(want) {
							t.Fatalf("%s %s: %d values, want %d", tag, what, len(got), len(want))
						}
						d := 0.0
						for i := range got {
							d = math.Max(d, math.Abs(float64(got[i]-want[i])))
						}
						t.Logf("%s %s: max diff %.3g", tag, what, d)
						if d > tol {
							t.Errorf("%s %s differs by %.3g", tag, what, d)
						}
					}
					cmp("iou", res.IoU, c.IoU, 5e-5)
					cmp("low-res masks", res.LowRes, c.LowRes, 2e-5)
					cmp("masks", res.Masks, c.Masks, 2e-5)
					flips := 0
					for i := range res.Masks {
						if (res.Masks[i] > 0) != (c.Masks[i] > 0) {
							flips++
						}
					}
					if flips > 0 {
						t.Errorf("%s: %d mask pixels differ after thresholding", tag, flips)
					}
				}
			}
		})
	}
}

func tensorHost(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	h, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if h, err = h.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return append([]float32(nil), tensor.MustSlice[float32](h)...)
}

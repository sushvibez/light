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

func vtMaxDiff(t *testing.T, x *tensor.Tensor, want []float32) float64 {
	t.Helper()
	h, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](h)
	if len(got) != len(want) {
		t.Fatalf("%d values, want %d", len(got), len(want))
	}
	md := 0.0
	for i := range got {
		md = math.Max(md, math.Abs(float64(got[i]-want[i])))
	}
	return md
}

func testDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// Tiny CLIPModel and SiglipModel (scripts/verify/ref_clip_siglip.py)
// against transformers on CPU and WebGPU: the vision tower at the native
// size and at 40 x 48 (interpolated positions), hidden_states[-2], the
// image and text features and logits_per_image.
func TestCLIPSigLIPTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/clip-tiny/ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	type vis struct {
		Pixels, Last, Pooled, Penultimate []float32
		ImageEmbeds                       []float32 `json:"image_embeds"`
		Shape                             []int
	}
	var ref map[string]struct {
		Native, Interp   vis
		IDs              [][]int32
		Valid            []int
		TextEmbeds       []float32 `json:"text_embeds"`
		TextEmbedsMasked []float32 `json:"text_embeds_masked"`
		LogitsPerImage   []float32 `json:"logits_per_image"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"clip", "siglip"} {
		r := ref[name]
		for _, dev := range testDevices() {
			t.Run(fmt.Sprintf("%s/%v", name, dev), func(t *testing.T) {
				m, err := LoadImageText(testfix.Path("testdata/clip-tiny/")+name, dev)
				if err != nil {
					t.Fatal(err)
				}
				check := func(what string, x *tensor.Tensor, want []float32) {
					md := vtMaxDiff(t, x, want)
					t.Logf("%s: max diff %.3g", what, md)
					if md > 2e-5 {
						t.Errorf("%s differs by %.3g", what, md)
					}
				}
				var img *tensor.Tensor
				for _, v := range []struct {
					tag string
					r   vis
				}{{"native", r.Native}, {"interp", r.Interp}} {
					px, err := tensor.New(v.r.Pixels, v.r.Shape, dev)
					if err != nil {
						t.Fatal(err)
					}
					out, err := m.Vision.Forward(px, true)
					if err != nil {
						t.Fatal(err)
					}
					check(v.tag+" last", out.Last, v.r.Last)
					check(v.tag+" pooled", out.Pooled, v.r.Pooled)
					check(v.tag+" hidden[-2]", out.Hidden[len(out.Hidden)-2], v.r.Penultimate)
					check(v.tag+" image embeds", out.Embeds, v.r.ImageEmbeds)
					if v.tag == "native" {
						img = out.Embeds
					}
				}
				txt, err := m.TextEmbeds(r.IDs, nil)
				if err != nil {
					t.Fatal(err)
				}
				check("text embeds", txt, r.TextEmbeds)
				if r.Valid != nil {
					tm, err := m.TextEmbeds(r.IDs, r.Valid)
					if err != nil {
						t.Fatal(err)
					}
					check("text embeds (attention mask)", tm, r.TextEmbedsMasked)
				}
				if !m.SigLIP {
					if txt, err = txt.Narrow(0, 0, 2); err != nil {
						t.Fatal(err)
					}
				}
				lg, err := m.Logits(img, txt)
				if err != nil {
					t.Fatal(err)
				}
				md := 0.0
				for i := range lg {
					for j := range lg[i] {
						md = math.Max(md, math.Abs(float64(lg[i][j]-r.LogitsPerImage[i*len(lg[i])+j])))
					}
				}
				t.Logf("logits_per_image %v: max diff %.3g", lg, md)
				if md > 1e-4 {
					t.Errorf("logits differ by %.3g", md)
				}
			})
		}
	}
}

// The zero-shot-image-classification pipeline on the tiny CLIP with a
// letter-level BPE tokenizer and a 32 x 32 processor: token ids and label
// probabilities.
func TestZeroShotTinyMatchesPipeline(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/clip-tiny/pipeline.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref map[string]struct {
		Labels   []string
		Scores   map[string]float32
		InputIDs [][]int32 `json:"input_ids"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	r := ref["clip"]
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
		z, err := LoadZeroShot(testfix.Path("testdata/clip-tiny/clip"), dev)
		if err != nil {
			t.Fatal(err)
		}
		for i, l := range r.Labels {
			ids, _ := z.Tokenize(l)
			want := r.InputIDs[i]
			for len(want) > 0 && want[len(want)-1] == 49 && len(want) > len(ids) {
				want = want[:len(want)-1] // the batch's EOS padding
			}
			if fmt.Sprint(ids) != fmt.Sprint(want) {
				t.Errorf("%q: ids %v, want %v", l, ids, want)
			}
		}
		res, err := z.Classify(img, r.Labels, "{}")
		if err != nil {
			t.Fatal(err)
		}
		md := 0.0
		for _, s := range res {
			md = math.Max(md, math.Abs(float64(s.Prob-r.Scores[s.Label])))
		}
		t.Logf("%v: %v, max diff %.3g", dev, res, md)
		if md > 1e-5 {
			t.Errorf("%v: probabilities differ by %.3g", dev, md)
		}
	}
}

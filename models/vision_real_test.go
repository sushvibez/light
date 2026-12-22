package models

import (
	"encoding/json"
	"fmt"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestVisionRealMatchesTransformers checks CLIP ViT-B/32, SigLIP
// base-patch16-224, Depth-Anything-V2-Small and SAM ViT-B on their real
// weights against scripts/colab/vision_check.py's transformers F32
// references (LIGHT_VISION_REF=<its out_dir>) on the CPU: preprocessed
// pixels, embeddings, logits / pipeline scores, token ids, depth maps,
// SAM image embeddings, IoU predictions and masks.
func TestVisionRealMatchesTransformers(t *testing.T) {
	dir := os.Getenv("LIGHT_VISION_REF")
	if dir == "" {
		t.Skip("LIGHT_VISION_REF not set (scripts/colab/vision_check.py)")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "vision.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta map[string]json.RawMessage
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "vision.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	want := func(name string) []float32 {
		x, ok := ref[name]
		if !ok {
			t.Fatalf("reference has no %s", name)
		}
		return tensor.MustSlice[float32](x)
	}
	f, err := os.Open(filepath.Join(dir, "cats.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	diff := func(got, w []float32) (maxd, rel float64) {
		if len(got) != len(w) {
			t.Fatalf("%d values, want %d", len(got), len(w))
		}
		mx := 0.0
		for i := range got {
			maxd = math.Max(maxd, math.Abs(float64(got[i]-w[i])))
			mx = math.Max(mx, math.Abs(float64(w[i])))
		}
		return maxd, maxd / mx
	}
	host := func(x *tensor.Tensor) []float32 {
		h, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if h, err = h.Contiguous(); err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](h)
	}
	check := func(what string, got, w []float32, tol float64) {
		t.Helper()
		d, r := diff(got, w)
		t.Logf("%s: max |Δ| %.3g (%.2g of max |ref|)", what, d, r)
		if r > tol {
			t.Errorf("%s: relative difference %.3g over %.3g", what, r, tol)
		}
	}

	for _, name := range []string{"clip", "siglip"} {
		t.Run(name, func(t *testing.T) {
			var m struct {
				Dir           string
				Labels        []string
				Template      string
				Texts         []string
				InputIDs      [][]int32          `json:"input_ids"`
				AttentionMask [][]int            `json:"attention_mask"`
				Pipeline      map[string]float64 `json:"pipeline"`
				ForwardS      float64            `json:"forward_s"`
			}
			if err := json.Unmarshal(meta[name], &m); err != nil {
				t.Fatal(err)
			}
			z, err := LoadZeroShot(m.Dir, dev)
			if err != nil {
				t.Fatal(err)
			}
			p, err := PreprocessImage(img, z.Proc)
			if err != nil {
				t.Fatal(err)
			}
			check("pixel values", p.Pixels, want(name+".pixel_values"), 0)
			for i, s := range m.Texts {
				ids, n := z.Tokenize(s)
				w := m.InputIDs[i]
				if !z.Model.SigLIP {
					w = w[:len(ids)]
				}
				if fmt.Sprint(ids) != fmt.Sprint(w) {
					t.Errorf("%q: ids %v, want %v", s, ids, w)
				}
				if m.AttentionMask != nil && z.Model.SigLIP {
					real := 0
					for _, v := range m.AttentionMask[i] {
						real += v
					}
					t.Logf("%q: %d real tokens (Light %d)", s, real, n)
				}
			}
			px, err := tensor.New(p.Pixels, []int{1, 3, p.H, p.W}, dev)
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			ie, err := z.Model.ImageEmbeds(px)
			if err != nil {
				t.Fatal(err)
			}
			check("image embeds", host(ie), want(name+".image_embeds"), 1e-4)
			valid := make([]int, len(m.InputIDs))
			for i := range valid {
				if m.AttentionMask != nil {
					for _, v := range m.AttentionMask[i] {
						valid[i] += v
					}
				}
			}
			te, err := z.Model.TextEmbeds(m.InputIDs, valid)
			if err != nil {
				t.Fatal(err)
			}
			check("text embeds", host(te), want(name+".text_embeds"), 1e-4)
			lg, err := z.Model.Logits(ie, te)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("forward %.2f s (transformers %.2f s)", time.Since(t0).Seconds(), m.ForwardS)
			check("logits_per_image", lg[0], want(name+".logits_per_image"), 1e-4)
			res, err := z.Classify(img, m.Labels, m.Template)
			if err != nil {
				t.Fatal(err)
			}
			md := 0.0
			for _, r := range res {
				md = math.Max(md, math.Abs(float64(r.Prob)-m.Pipeline[r.Label]))
			}
			t.Logf("pipeline %v vs %v: max |Δp| %.3g", res, m.Pipeline, md)
			if md > 1e-4 {
				t.Errorf("pipeline scores differ by %.3g", md)
			}
		})
	}

	t.Run("depth", func(t *testing.T) {
		var m struct {
			Dir      string
			ForwardS float64 `json:"forward_s"`
		}
		if err := json.Unmarshal(meta["depth"], &m); err != nil {
			t.Fatal(err)
		}
		da, err := LoadDepthAnything(m.Dir, dev)
		if err != nil {
			t.Fatal(err)
		}
		p, err := PreprocessImage(img, da.Proc)
		if err != nil {
			t.Fatal(err)
		}
		check("pixel values", p.Pixels, want("depth.pixel_values"), 0)
		px, err := tensor.New(p.Pixels, []int{1, 3, p.H, p.W}, dev)
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		d, err := da.Forward(px)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%dx%d forward %.2f s (transformers %.2f s)", p.W, p.H, time.Since(t0).Seconds(), m.ForwardS)
		check("predicted_depth", host(d), want("depth.predicted_depth"), 1e-4)
		got, _, _, err := da.Predict(img)
		if err != nil {
			t.Fatal(err)
		}
		check("depth at image size", got, want("depth.image_depth"), 1e-4)
	})

	t.Run("sam", func(t *testing.T) {
		var m struct {
			Dir      string
			EncoderS float64 `json:"encoder_s"`
			Cases    map[string]struct {
				Prompt struct {
					InputPoints [][][2]float64 `json:"input_points"`
					InputLabels [][]int        `json:"input_labels"`
					InputBoxes  [][][4]float64 `json:"input_boxes"`
				}
				Multimask bool
				IoU       []float64
				Area      []int
			}
		}
		if err := json.Unmarshal(meta["sam"], &m); err != nil {
			t.Fatal(err)
		}
		s, err := LoadSAM(m.Dir, dev)
		if err != nil {
			t.Fatal(err)
		}
		p, err := PreprocessImage(img, s.Proc)
		if err != nil {
			t.Fatal(err)
		}
		check("pixel values", p.Pixels, want("sam.pixel_values"), 0)
		t0 := time.Now()
		im, err := s.EncodeImage(img)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("image encoder %.2f s (transformers %.2f s)", time.Since(t0).Seconds(), m.EncoderS)
		o := &iop{}
		g := s.Cfg.Vision.ImageSize / s.Cfg.Vision.PatchSize
		e := o.reshape(o.perm(im.Embed, 0, 2, 1), 1, im.Embed.Dim(2), g, g)
		if o.err != nil {
			t.Fatal(o.err)
		}
		check("image embeddings", host(e), want("sam.image_embeddings"), 1e-4)
		for tag, c := range m.Cases {
			var pr SAMPrompt
			if len(c.Prompt.InputPoints) > 0 {
				pr.Points, pr.Labels = c.Prompt.InputPoints[0], c.Prompt.InputLabels[0]
			}
			if len(c.Prompt.InputBoxes) > 0 {
				b := c.Prompt.InputBoxes[0][0]
				pr.Box = &b
			}
			r, err := s.Segment(im, pr, c.Multimask)
			if err != nil {
				t.Fatal(err)
			}
			check(tag+" iou", r.IoU, want("sam."+tag+".iou"), 1e-3)
			check(tag+" low-res masks", r.LowRes, want("sam."+tag+".low_res"), 1e-3)
			wm := want("sam." + tag + ".masks")
			flips, area := 0, make([]int, len(r.IoU))
			for i := range r.Masks {
				if r.Masks[i] > 0 {
					area[i/(r.W*r.H)]++
				}
				if (r.Masks[i] > 0) != (wm[i] > 0) {
					flips++
				}
			}
			t.Logf("%s: IoU %v (transformers %v), areas %v (transformers %v), %d of %d pixels differ",
				tag, r.IoU, c.IoU, area, c.Area, flips, len(r.Masks))
			if float64(flips) > 1e-4*float64(len(r.Masks)) {
				t.Errorf("%s: %d mask pixels differ", tag, flips)
			}
		}
	})
}

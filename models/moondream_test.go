package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image/png"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The repo's select_tiling on a few sizes (margins already removed).
func TestMoondreamTiling(t *testing.T) {
	for _, c := range []struct{ h, w, th, tw int }{
		{200, 900, 1, 1}, {288, 338, 3, 3}, {1000, 1500, 2, 4}, {2000, 2000, 3, 3}, {500, 4000, 1, 9},
	} {
		if th, tw := moondreamTiling(c.h, c.w, 266, 12); th != c.th || tw != c.tw {
			t.Errorf("%d x %d: %d x %d tiles, want %d x %d", c.h, c.w, th, tw, c.th, c.tw)
		}
	}
}

// A tiny Moondream 2 (scripts/verify/ref_moondream.py: the repo's own
// MoondreamModel at reduced widths, F32, random weights): the crops,
// the image embeddings, prompt logits, greedy caption / query tokens and
// detect / point objects, on CPU and WebGPU.
func TestMoondreamTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/moondream-tiny")
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	type gen struct {
		Prompt []int32 `json:"prompt"`
		Tokens []int32 `json:"tokens"`
	}
	type obj struct {
		X    *float64 `json:"x"`
		Y    *float64 `json:"y"`
		XMin *float64 `json:"x_min"`
		YMin *float64 `json:"y_min"`
		XMax *float64 `json:"x_max"`
		YMax *float64 `json:"y_max"`
	}
	type pts struct {
		Prompt  []int32 `json:"prompt"`
		Objects []obj   `json:"objects"`
	}
	var ref struct {
		Tiling         [2]int `json:"tiling"`
		Caption, Query gen
		Detect, Point  pts
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	want, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(dir + "/image.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadMoondreamConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	vc := cfg.Vision
	crops, tiling := MoondreamCrops(img, vc.CropSize, vc.Patch, vc.Margin, vc.MaxCrops)
	if tiling != ref.Tiling {
		t.Fatalf("tiling %v, want %v", tiling, ref.Tiling)
	}
	// Row sums per crop and channel: the bytes match Pillow's exactly.
	rs := tensor.MustSlice[float32](want["crop_row_sums"])
	S := vc.CropSize
	for n, c := range crops {
		for ch := range 3 {
			for y := range S {
				s := 0
				for x := range S {
					s += int(c[(y*S+x)*3+ch])
				}
				if w := rs[(n*3+ch)*S+y]; float32(s) != w {
					t.Fatalf("crop %d channel %d row %d: sum %d, want %v", n, ch, y, s, w)
				}
			}
		}
	}

	rel := func(t *testing.T, name string, got []float32, tol float64) {
		t.Helper()
		w := tensor.MustSlice[float32](want[name])
		if len(got) != len(w) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(w))
		}
		md, mx := 0.0, 0.0
		for i := range w {
			md = math.Max(md, math.Abs(float64(got[i]-w[i])))
			mx = math.Max(mx, math.Abs(float64(w[i])))
		}
		t.Logf("%s: max diff %.3g (%.3g relative)", name, md, md/mx)
		if md > tol*mx {
			t.Errorf("%s differs by %.3g relative", name, md/mx)
		}
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			m, err := LoadMoondream(dir, dev)
			if err != nil {
				t.Fatal(err)
			}
			emb, err := m.CropEmbeds(crops, tiling)
			if err != nil {
				t.Fatal(err)
			}
			ev, err := m.host(&iop{}, emb)
			if err != nil {
				t.Fatal(err)
			}
			rel(t, "image_embeds", ev, 2e-5)
			img0, err := m.PrefillImage(emb)
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range []struct {
				name string
				g    gen
			}{{"caption", ref.Caption}, {"query", ref.Query}} {
				logits, _, err := m.Prefill(img0.Clone(), c.g.Prompt)
				if err != nil {
					t.Fatal(err)
				}
				rel(t, c.name+"_logits", logits, 2e-5)
				toks, err := m.Answer(img0.Clone(), c.g.Prompt, MoondreamSampling{MaxTokens: 8})
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(toks, c.g.Tokens) {
					t.Errorf("%s tokens %v, want %v", c.name, toks, c.g.Tokens)
				}
			}
			for _, c := range []struct {
				name string
				p    pts
				size bool
			}{{"detect", ref.Detect, true}, {"point", ref.Point, false}} {
				_, hidden, err := m.Prefill(img0.Clone(), c.p.Prompt)
				if err != nil {
					t.Fatal(err)
				}
				cl, err := m.CoordLogits(hidden)
				if err != nil {
					t.Fatal(err)
				}
				rel(t, c.name+"_coord0", cl, 2e-5)
				objs, err := m.Points(img0.Clone(), c.p.Prompt, c.size, 3)
				if err != nil {
					t.Fatal(err)
				}
				if len(objs) != len(c.p.Objects) {
					t.Fatalf("%s: %d objects, want %d", c.name, len(objs), len(c.p.Objects))
				}
				for i, o := range objs {
					w := c.p.Objects[i]
					got, exp := []float64{o.X, o.Y}, []*float64{w.X, w.Y}
					if c.size {
						got, exp = []float64{o.XMin, o.YMin, o.XMax, o.YMax}, []*float64{w.XMin, w.YMin, w.XMax, w.YMax}
					}
					for j := range got {
						if exp[j] == nil || math.Abs(got[j]-*exp[j]) > 1e-6 {
							t.Errorf("%s object %d: %v, want %+v", c.name, i, o, w)
							break
						}
					}
				}
			}
		})
	}
}

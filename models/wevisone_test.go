package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image/png"
	"math"
	"os"
	"reflect"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

type wevisoneRef struct {
	IDs     []int64      `json:"ids"`
	Seg     int64        `json:"seg_token_id"`
	Grid    [][3]int     `json:"grid_thw"`
	Reply   string       `json:"reply"`
	Boxes   [][4]float64 `json:"boxes"`
	Photo   [2]int       `json:"photo_size"`
	Prompts []struct {
		Task   string       `json:"task"`
		Query  string       `json:"query"`
		Boxes  [][4]float64 `json:"boxes"`
		Size   [2]int       `json:"size"`
		Prompt string       `json:"prompt"`
	} `json:"prompts"`
	Parses []struct {
		Text  string                     `json:"text"`
		Seg   [][4]float64               `json:"seg_boxes"`
		Preds map[string][]WeVisOneShape `json:"predictions"`
	} `json:"parses"`
}

func readWeVisOneRef(t *testing.T, dir string) wevisoneRef {
	raw, err := os.ReadFile(dir + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref wevisoneRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	return ref
}

// The prompt templates and reply parsers against the release's
// prompts.build_prompt, engine.parse_seg_boxes and
// visualization.parse_predictions (scripts/verify/ref_wevisone.py).
func TestWeVisOneTextMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := readWeVisOneRef(t, testfix.Path("testdata/wevisone-tiny/"))
	for _, p := range ref.Prompts {
		got, err := WeVisOnePrompt(p.Task, p.Query, p.Boxes, p.Size[0], p.Size[1])
		if err != nil {
			t.Fatal(err)
		}
		if got != p.Prompt {
			t.Errorf("%s %q: prompt %q, want %q", p.Task, p.Query, got, p.Prompt)
		}
	}
	if _, err := WeVisOnePrompt("nope", "", nil, 0, 0); err == nil {
		t.Error("unknown task accepted")
	}
	for _, p := range ref.Parses {
		seg := ParseWeVisOneSegBoxes(p.Text)
		if len(seg) != len(p.Seg) || len(seg) > 0 && !reflect.DeepEqual(seg, p.Seg) {
			t.Errorf("%q: seg boxes %v, want %v", p.Text, seg, p.Seg)
		}
		got := ParseWeVisOnePredictions(p.Text, 640, 480)
		if len(got) != len(p.Preds) {
			t.Errorf("%q: %d labels, want %d", p.Text, len(got), len(p.Preds))
			continue
		}
		for _, l := range got {
			want := p.Preds[l.Label]
			if len(want) != len(l.Shapes) {
				t.Errorf("%q: label %q has %d shapes, want %d", p.Text, l.Label, len(l.Shapes), len(want))
				continue
			}
			for i, s := range l.Shapes {
				if s.Type != want[i].Type || len(s.Coords) != len(want[i].Coords) {
					t.Errorf("%q: %q shape %d = %+v, want %+v", p.Text, l.Label, i, s, want[i])
					continue
				}
				for k := range s.Coords {
					if math.Abs(s.Coords[k]-want[i].Coords[k]) > 1e-9 {
						t.Errorf("%q: %q shape %d = %v, want %v", p.Text, l.Label, i, s.Coords, want[i].Coords)
						break
					}
				}
			}
		}
	}
}

// TestWeVisOneMatchesReference runs a tiny random WeVisOne-VL (a Qwen3-VL
// with deepstack after vision blocks 0..2 and the release's pixel decoder
// with a small config, every weight random) against the official
// wevisone_vl code in F32 (scripts/verify/ref_wevisone.py): the
// teacher-forced pass's pre-merge ViT maps and last-layer hidden states,
// the <OBJ> states, the parsed boxes, the decoder canvas and every decoder
// stage up to the full-resolution mask logits and the photo-size
// probabilities, on the CPU and WebGPU. The decoder loads from the
// release's mask_decoder.pt layout.
func TestWeVisOneMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/wevisone-tiny/")
	ref := readWeVisOneRef(t, dir)
	want, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	boxes := ParseWeVisOneSegBoxes(ref.Reply)
	if !reflect.DeepEqual(boxes, ref.Boxes) {
		t.Fatalf("boxes %v, want %v", boxes, ref.Boxes)
	}
	var b32 [][4]float32
	for _, b := range boxes {
		b32 = append(b32, [4]float32{float32(b[0]), float32(b[1]), float32(b[2]), float32(b[3])})
	}
	f, err := os.Open(dir + "photo.png")
	if err != nil {
		t.Fatal(err)
	}
	photo, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	rgb, pw, ph := ImageRGB(photo)
	if pw != ref.Photo[0] || ph != ref.Photo[1] {
		t.Fatalf("photo %dx%d, want %v", pw, ph, ref.Photo)
	}

	cmp := func(t *testing.T, name string, got *tensor.Tensor, wantT *tensor.Tensor, tol float64) {
		t.Helper()
		if got == nil {
			t.Fatalf("%s: nil", name)
		}
		g, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if g, err = g.Contiguous(); err != nil {
			t.Fatal(err)
		}
		if g.NumElements() != wantT.NumElements() {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), wantT.Shape())
		}
		gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](wantT)
		md, mx := 0.0, 0.0
		for i := range gv {
			md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
			mx = math.Max(mx, math.Abs(float64(wv[i])))
		}
		t.Logf("%s: max diff %.3g (max |ref| %.3g)", name, md, mx)
		if md > tol*math.Max(1, mx) {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	cmpHost := func(t *testing.T, name string, got [][]float32, wantT *tensor.Tensor) {
		t.Helper()
		wv := tensor.MustSlice[float32](wantT)
		md := 0.0
		n := 0
		for _, row := range got {
			for _, v := range row {
				md = math.Max(md, math.Abs(float64(v-wv[n])))
				n++
			}
		}
		if n != len(wv) {
			t.Fatalf("%s: %d values, want %d", name, n, len(wv))
		}
		t.Logf("%s: max diff %.3g", name, md)
		if md > 1e-4 {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}

	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			vis, err := LoadQwen35VisionFromHF(dir, dev)
			if err != nil {
				t.Fatal(err)
			}
			lm, err := LoadCausalLMFromHF(dir, dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			dec, err := LoadWeVisOneDecoder(dir+"mask_decoder.pt", nil, dev)
			if err != nil {
				t.Fatal(err)
			}
			if dec.SegTokenID != ref.Seg || dec.Cfg.CNNImageSize != 96 || dec.Cfg.Heads != 4 {
				t.Fatalf("sidecar: seg %d, cfg %+v", dec.SegTokenID, dec.Cfg)
			}
			pv, err := want["pixel_values"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			feat, err := WeVisOneTeacherForce(lm, vis, dec.Cfg.VisionFeatureLayers, pv, ref.Grid[0], ref.IDs, ref.Seg)
			if err != nil {
				t.Fatal(err)
			}
			for i, m := range feat.Maps {
				cmp(t, "premerge."+string(rune('0'+i)), m, want["premerge."+string(rune('0'+i))], 1e-4)
			}
			cmp(t, "hidden", feat.Hidden, want["hidden"], 1e-4)
			cmp(t, "t_seg", feat.TSeg, want["t_seg"], 1e-4)

			canvas, err := WeVisOneCanvas(rgb, pw, ph, dec.Cfg.CNNImageSize, dev)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "canvas", canvas, want["image"], 1e-6)

			out, err := dec.Forward(canvas, feat.Maps, feat.TSeg, b32)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "memory", out.Memory, want["memory"], 1e-4)
			cmp(t, "content", out.Content, want["content"], 1e-4)
			cmp(t, "query_pos", out.QueryPos, want["query_pos"], 1e-4)
			cmp(t, "queries", out.Queries, want["queries"], 1e-4)
			cmp(t, "pixel_feature", out.PixelFeature, want["pixel_feature"], 1e-4)
			cmp(t, "mask_logits_coarse", out.Coarse, want["mask_logits_coarse"], 1e-4)
			cmp(t, "mask_logits_aux", out.Aux, want["mask_logits_aux"], 1e-4)
			cmp(t, "mask_logits", out.Logits, want["mask_logits"], 1e-4)
			probs, err := WeVisOneMaskProbs(out.Logits, pw, ph)
			if err != nil {
				t.Fatal(err)
			}
			cmpHost(t, "probs", probs, want["probs"])
		})
	}
}

package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"image/png"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// vlmTinyRef is ref.json of scripts/verify/make_llava_tiny.py and
// make_paligemma_tiny.py.
type vlmTinyRef struct {
	Kind       string      `json:"kind"`
	IDs        []int64     `json:"ids"`
	ImageToken int64       `json:"image_token"`
	BreakToken int64       `json:"break_token"`
	EndToken   int64       `json:"end_token"`
	PVShape    []int       `json:"pixel_values_shape"`
	FShape     []int       `json:"features_shape"`
	Last       []float64   `json:"last_logits"`
	Greedy     []int64     `json:"greedy"`
	Steps      [][]float64 `json:"step_logits"`
}

func readVLMTiny(t *testing.T, dir string) (vlmTinyRef, image.Image) {
	t.Helper()
	raw, err := os.ReadFile(dir + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref vlmTinyRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(dir + "image.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return ref, img
}

// relMaxDiff is max |got − want| / max |want|.
func relMaxDiff[T float32 | float64](got []float32, want []T) float64 {
	md, ma := 0.0, 0.0
	for i := range want {
		md = math.Max(md, math.Abs(float64(got[i])-float64(want[i])))
		ma = math.Max(ma, math.Abs(float64(want[i])))
	}
	if ma == 0 {
		return md
	}
	return md / ma
}

// vlmTinyDevices: the CPU, then WebGPU and CUDA when present.
func vlmTinyDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// checkVLMDecode runs the prefill on merged embeddings h through prefill,
// then 8 greedy steps through step, against the reference logits.
func checkVLMDecode(t *testing.T, dev device.Device, ref vlmTinyRef, logits *tensor.Tensor, step func(tok int64) (*tensor.Tensor, error)) {
	t.Helper()
	last := lastLogitsRow(t, logits)
	rd := relMaxDiff(last, ref.Last)
	got5, want5 := top5(last), top5(toF32(ref.Last))
	t.Logf("%v: prefill top-5 %v (ref %v), last logits within %.3g relative", dev, got5, want5, rd)
	if !slices.Equal(got5, want5) || rd > 1e-4 {
		t.Errorf("%v: prefill logits differ", dev)
	}
	next := int64(got5[0])
	var gen []int64
	sd := 0.0
	for i := range ref.Greedy {
		gen = append(gen, next)
		lg, err := step(next)
		if err != nil {
			t.Fatal(err)
		}
		row := lastLogitsRow(t, lg)
		sd = math.Max(sd, relMaxDiff(row, ref.Steps[i]))
		next = int64(top5(row)[0])
	}
	t.Logf("%v: greedy %v (ref %v), step logits within %.3g relative", dev, gen, ref.Greedy, sd)
	if !slices.Equal(gen, ref.Greedy) || sd > 1e-4 {
		t.Errorf("%v: decode differs", dev)
	}
}

// Tiny random LLaVA 1.5 (CLIP tower, feature layer -2 without the class
// token, GELU projector, Llama decoder) against transformers F32
// (scripts/verify/make_llava_tiny.py): the processor's pixel_values, the
// projected features, the merged embeddings, the prefill's last logits and
// 8 greedy steps through the KV cache, on the CPU, WebGPU and CUDA.
func TestLlavaTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	testLlavaTiny(t, testfix.Path("testdata/llava-tiny/"))
}

// The same for LLaVA-NeXT (anyres: the base view plus a 2 x 2 tile grid,
// unpadded, image_newline after each row; Mistral decoder).
func TestLlavaNextTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	testLlavaTiny(t, testfix.Path("testdata/llava-next-tiny/"))
}

func testLlavaTiny(t *testing.T, dir string) {
	ref, img := readVLMTiny(t, dir)
	wantPV, wantF, wantM := readF32File(t, dir+"pixel_values.f32"), readF32File(t, dir+"features.f32"), readF32File(t, dir+"merged.f32")
	for di, dev := range vlmTinyDevices() {
		vis, err := LoadLlavaFromHF(dir, dev)
		if err != nil {
			t.Fatal(err)
		}
		im, err := vis.Preprocess(img)
		if err != nil {
			t.Fatal(err)
		}
		if di == 0 {
			px := im.Pixels
			if vis.Pixtral != nil {
				px = im.Pixtral.Pixels
			}
			if len(px) != len(wantPV) {
				t.Fatalf("pixel_values: %d values, want %d %v", len(px), len(wantPV), ref.PVShape)
			}
			md := 0.0
			for i, v := range wantPV {
				md = math.Max(md, math.Abs(float64(px[i]-v)))
			}
			t.Logf("pixel_values %v: max diff %.3g", ref.PVShape, md)
			if md > 1e-6 {
				t.Fatalf("pixel_values differ from the processor's")
			}
		}
		feats, err := vis.Features(im)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(feats.Shape().Dims(), ref.FShape) {
			t.Fatalf("%v: features %v, want %v", dev, feats.Shape(), ref.FShape)
		}
		fd := relMaxDiff(hostF32(t, feats), wantF)
		t.Logf("%v: features %v within %.3g relative", dev, ref.FShape, fd)
		if fd > 1e-4 {
			t.Errorf("%v: features differ", dev)
		}
		lay := vis.ImageTokens(im, ref.ImageToken, ref.BreakToken, ref.EndToken)
		at := slices.Index(ref.IDs, ref.ImageToken)
		if at < 0 || at+len(lay) > len(ref.IDs) || !slices.Equal(ref.IDs[at:at+len(lay)], lay) {
			t.Fatalf("image token run (%d tokens) differs from the processor's", len(lay))
		}

		lm, err := LoadCausalLMFromHF(dir, dev, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		ids, err := tensor.New(ref.IDs, []int{1, len(ref.IDs)}, dev)
		if err != nil {
			t.Fatal(err)
		}
		h, err := lm.Embed(ids)
		if err != nil {
			t.Fatal(err)
		}
		if h, err = ScatterImage(h, ref.IDs, ref.ImageToken, feats); err != nil {
			t.Fatal(err)
		}
		md := relMaxDiff(hostF32(t, h), wantM)
		t.Logf("%v: merged embeddings within %.3g relative", dev, md)
		if md > 1e-4 {
			t.Errorf("%v: merged embeddings differ", dev)
		}
		cache := NewKVCache(lm.NumLayers())
		logits, err := lm.ForwardEmbeds(h, cache)
		if err != nil {
			t.Fatal(err)
		}
		checkVLMDecode(t, dev, ref, logits, func(tok int64) (*tensor.Tensor, error) {
			x, err := tensor.New([]int64{tok}, []int{1, 1}, dev)
			if err != nil {
				return nil, err
			}
			return lm.ForwardWithCache(x, cache)
		})
	}
}

// LLaVA-NeXT's anyres helpers against transformers' select_best_resolution,
// get_patch_output_size and unpad_image on llava-v1.6's pinpoints.
func TestLlavaAnyresGeometry(t *testing.T) {
	pins := [][2]int{{336, 672}, {672, 336}, {672, 672}, {1008, 336}, {336, 1008}}
	for _, c := range []struct {
		h, w     int
		best     [2]int
		rh, rw   int
		unpadded [2]int // rows, cols of the 24-patch grid after unpad_image
	}{
		// values from transformers 5.21
		{480, 640, [2]int{672, 672}, 504, 672, [2]int{36, 48}},
		{1000, 300, [2]int{1008, 336}, 1008, 303, [2]int{72, 22}},
		{200, 800, [2]int{336, 1008}, 252, 1008, [2]int{18, 72}},
	} {
		best := selectBestResolution(c.h, c.w, pins)
		rh, rw := patchOutputSize(c.h, c.w, best)
		r0, r1, c0, c1 := unpadBox(best[0]/336*24, best[1]/336*24, c.h, c.w)
		if best != c.best || rh != c.rh || rw != c.rw || [2]int{r1 - r0, c1 - c0} != c.unpadded {
			t.Errorf("%dx%d: best %v resized %dx%d unpadded %dx%d; want %v %dx%d %v",
				c.h, c.w, best, rh, rw, r1-r0, c1-c0, c.best, c.rh, c.rw, c.unpadded)
		}
	}
}

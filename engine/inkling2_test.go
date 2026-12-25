package engine

import (
	"encoding/json"
	"image"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/chattemplate"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
)

// The engine's image path on the tiny Inkling-2 with its vision tower
// (models/testdata/inkling2-vl-tiny, scripts/verify/ref_inkling2_vision.py):
// each image's one placeholder expands to its tile count (2x3 and 1x1), the
// tower's features go into the prefill, and the prefill's last logits and
// three cached greedy steps match transformers'.
func TestInkling2ImagePath(t *testing.T) {
	const dir = "../models/testdata/inkling2-vl-tiny"
	raw, err := os.ReadFile(dir + ".json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Images []struct {
			H, W int
			RGB  []int
		}
		IDs    []int64
		Logits []float32
		Greedy []int64
		Steps  [][]float32
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	cpu := device.CPU()
	lm, err := models.LoadInkling2ChatFromHF(dir, cpu)
	if err != nil {
		t.Fatal(err)
	}
	var imgs []image.Image
	for _, im := range ref.Images {
		img := image.NewRGBA(image.Rect(0, 0, im.W, im.H))
		for i := 0; i < im.W*im.H; i++ {
			copy(img.Pix[4*i:], []uint8{uint8(im.RGB[3*i]), uint8(im.RGB[3*i+1]), uint8(im.RGB[3*i+2]), 255})
		}
		imgs = append(imgs, img)
	}
	// The template's prompt: one placeholder per image.
	const img = 57
	var ids []int32
	for i, id := range ref.IDs {
		if id == img && i > 0 && ref.IDs[i-1] == id {
			continue
		}
		ids = append(ids, int32(id))
	}
	m := &Model{Spec: Spec{ID: "inkling2-vl-tiny", Repo: dir}, LM: lm, Dev: cpu, Template: Template{Source: "jinja"}}
	cache := models.NewKVCache(lm.NumLayers())
	forward, prompt, err := m.multimodal([]Message{{Role: "user", Images: imgs}}, ids, cache)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(prompt, ref.IDs) {
		t.Fatalf("expanded prompt %v, want %v", prompt, ref.IDs)
	}
	V := lm.VocabSize()
	diff := func(got, want []float32) float64 {
		md := 0.0
		for i := range want {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		return md
	}
	argmax := func(v []float32) int64 {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return int64(best)
	}
	row, err := forward(prompt)
	if err != nil {
		t.Fatal(err)
	}
	md := diff(row, ref.Logits[len(ref.Logits)-V:])
	var gen []int64
	for i := range ref.Greedy {
		next := argmax(row)
		gen = append(gen, next)
		if row, err = forward([]int64{next}); err != nil {
			t.Fatal(err)
		}
		md = math.Max(md, diff(row, ref.Steps[i]))
	}
	t.Logf("greedy %v (ref %v), logits within %.3g", gen, ref.Greedy, md)
	if !slices.Equal(gen, ref.Greedy) || md > 2e-4 {
		t.Errorf("engine image path differs from transformers")
	}
}

// Inkling-2's own chat template (chattemplate/testdata/hf/inkling2, from the
// release) writes one <|content_image|> + image token per attached image,
// before the text: the placeholders multimodalInkling2 expands.
func TestInkling2TemplateImagePlaceholders(t *testing.T) {
	ct, err := chattemplate.LoadDir("../chattemplate/testdata/hf/inkling2")
	if err != nil {
		t.Fatal(err)
	}
	text, err := ct.Render([]chattemplate.Message{{Role: "user", Content: "What is this?", Images: 2}}, chattemplate.Options{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	const img = "<|content_image|><|unused_200054|><|end_message|>"
	if n := strings.Count(text, "<|unused_200054|>"); n != 2 || !strings.Contains(text, "<|message_user|>"+img) {
		t.Fatalf("rendered %q: want two %q in the user turn", text, img)
	}
	t.Logf("%q", text)
}

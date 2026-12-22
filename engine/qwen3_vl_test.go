package engine

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
)

// The engine's image path on the tiny Qwen3-VL (models/testdata/qwen3vl-tiny,
// scripts/verify/make_qwen3vl_tiny.py): the one placeholder expands to the
// processor's 64 image tokens, the tower's merged and deepstack features go
// into the prefill, and the prefill and 8 decode steps match transformers'
// logits.
func TestQwen3VLImagePath(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("../models/testdata/qwen3vl-tiny/")
	raw, err := os.ReadFile(dir + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs    []int64     `json:"ids"`
		Last   []float64   `json:"last_logits"`
		Greedy []int64     `json:"greedy"`
		Steps  [][]float64 `json:"step_logits"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	cpu := device.CPU()
	lm, err := models.LoadCausalLMFromHF(dir, cpu, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	img, err := LoadImage(dir + "image.png")
	if err != nil {
		t.Fatal(err)
	}
	// The template's prompt: one placeholder where the image goes.
	var ids []int32
	for i, id := range ref.IDs {
		if id == lm.Cfg.ImageTokenID && i > 0 && ref.IDs[i-1] == id {
			continue
		}
		ids = append(ids, int32(id))
	}
	m := &Model{Spec: Spec{ID: "qwen3vl-tiny", Repo: dir}, LM: lm, Dev: cpu, Template: Template{Source: "jinja"}}
	cache := models.NewKVCache(lm.NumLayers())
	forward, prompt, err := m.multimodal([]Message{{Role: "user", Images: []image.Image{img}}}, ids, cache)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(prompt, ref.IDs) {
		t.Fatalf("expanded prompt has %d ids, want %d", len(prompt), len(ref.IDs))
	}
	diff := func(got []float32, want []float64) float64 {
		md := 0.0
		for i := range want {
			md = math.Max(md, math.Abs(float64(got[i])-want[i]))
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
	md := diff(row, ref.Last)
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
	if !slices.Equal(gen, ref.Greedy) || md > 1e-4 {
		t.Errorf("engine image path differs from transformers")
	}
}

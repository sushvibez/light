package engine

import (
	"encoding/json"
	"image"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/models"
)

// Inkling-2-Mini through the engine on its real weights: the checkpoint's
// tokenizer and chat template (text, and an image before the question with
// its placeholder expanded to one token per tile) give transformers' prompt
// ids, and the greedy replies are transformers' tokens
// (scripts/verify/ref_inkling2_real.py; LIGHT_INKLING2_REF names its output
// folder, LIGHT_INKLING2_REPO the repo or snapshot folder, default
// thinkingmachines/Inkling-2-Mini; on the GPU unless LIGHT_INKLING2_CPU=1).
func TestInkling2RealEngine(t *testing.T) {
	dir := os.Getenv("LIGHT_INKLING2_REF")
	if dir == "" {
		t.Skip("LIGHT_INKLING2_REF not set (scripts/verify/ref_inkling2_real.py output)")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	type refCase struct {
		Question   string  `json:"question"`
		IDs        []int64 `json:"ids"`
		Greedy     []int64 `json:"greedy"`
		GreedyText string  `json:"greedy_text"`
	}
	var ref struct {
		Text  refCase `json:"text"`
		Image refCase `json:"image"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	repo := os.Getenv("LIGHT_INKLING2_REPO")
	if repo == "" {
		repo = "thinkingmachines/Inkling-2-Mini"
	}
	dev := "gpu"
	if os.Getenv("LIGHT_INKLING2_CPU") == "1" {
		dev = "cpu"
	}
	m, err := Load(Spec{ID: "inkling-2-mini", Repo: repo, DType: "f32", Device: dev})
	if err != nil {
		t.Fatal(err)
	}
	img, err := LoadImage(filepath.Join(dir, "image.png"))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name string
		ref  refCase
		msgs []Message
	}{
		{"text", ref.Text, []Message{{Role: "user", Content: ref.Text.Question}}},
		{"image", ref.Image, []Message{{Role: "user", Content: ref.Image.Question, Images: []image.Image{img}}}},
	} {
		ids, err := m.PromptIDs(c.msgs, GenOpts{})
		if err != nil {
			t.Fatal(err)
		}
		prompt := toI64(ids)
		if hasImages(c.msgs) {
			if _, prompt, err = m.multimodal(c.msgs, ids, models.NewKVCache(m.LM.NumLayers())); err != nil {
				t.Fatal(err)
			}
		}
		if !slices.Equal(prompt, c.ref.IDs) {
			t.Errorf("%s: prompt ids differ (%d, transformers %d)\n got %v\nwant %v", c.name, len(prompt), len(c.ref.IDs), prompt, c.ref.IDs)
		}
		text, st, err := m.Generate(t.Context(), c.msgs, GenOpts{Temperature: 0, MaxTokens: len(c.ref.Greedy)}, nil)
		if err != nil {
			t.Fatal(err)
		}
		got := toI64(st.IDs)
		t.Logf("%s: %d prompt tokens, prefill %.0f ms, %d tokens at %.2f tok/s (%s): %q", c.name, st.PromptTokens, st.PrefillMS, st.Tokens, st.TokPerSec, st.Stop, text)
		n := len(got)
		if st.Stop != "eos" {
			n = len(c.ref.Greedy)
		}
		if len(got) < n || !slices.Equal(got[:n], c.ref.Greedy[:min(n, len(c.ref.Greedy))]) {
			t.Errorf("%s: greedy reply %v\n             transformers %v (%q)", c.name, got, c.ref.Greedy, c.ref.GreedyText)
		}
	}
}

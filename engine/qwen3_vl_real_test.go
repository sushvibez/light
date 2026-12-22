package engine

import (
	"encoding/json"
	"image"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/models"
)

// Image chat and a text-only prompt through the engine on
// Qwen3-VL-2B-Instruct (real weights): the checkpoint's tokenizer and chat
// template, the <|image_pad|> expansion, the vision tower and the MRoPE /
// deepstack prefill. The expanded prompt ids equal transformers' processor
// output and the greedy replies equal transformers' 16 tokens
// (scripts/colab/qwen3vl_check.py; LIGHT_QWEN3VL_REF names its folder,
// LIGHT_QWEN3VL_DEVICE=cuda runs on the GPU, LIGHT_QWEN3VL_DTYPE=w16 keeps
// the weights in BF16 under F32 compute).
func TestQwen3VLRealEngine(t *testing.T) {
	dir := os.Getenv("LIGHT_QWEN3VL_REF")
	if dir == "" {
		t.Skip("LIGHT_QWEN3VL_REF not set (scripts/colab/qwen3vl_check.py output)")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Repo     string  `json:"repo"`
		Question string  `json:"question"`
		TextQ    string  `json:"text_prompt"`
		IDs      []int64 `json:"ids"`
		Greedy   []int64 `json:"greedy"`
		GreedyTx string  `json:"greedy_text"`
		TextIDs  []int64 `json:"text_ids"`
		TextGen  []int64 `json:"text_greedy"`
		TextTx   string  `json:"text_greedy_text"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dev := "cpu"
	if os.Getenv("LIGHT_QWEN3VL_DEVICE") == "cuda" {
		dev = "gpu"
	}
	dt := "f32"
	if os.Getenv("LIGHT_QWEN3VL_DTYPE") == "w16" {
		dt = "w16"
	}
	m, err := Load(Spec{ID: ref.Repo, Repo: ref.Repo, DType: dt, Device: dev})
	if err != nil {
		t.Fatal(err)
	}
	img, err := LoadImage(filepath.Join(dir, "image.png"))
	if err != nil {
		t.Fatal(err)
	}
	msgs := []Message{{Role: "user", Content: ref.Question, Images: []image.Image{img}}}

	// The rendered, tokenized and expanded prompt, as Generate builds it.
	ids := m.Tok.Encode(m.Prompt(msgs))
	_, prompt, err := m.multimodal(msgs, ids, models.NewKVCache(m.LM.NumLayers()))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(prompt, ref.IDs) {
		t.Errorf("image prompt: %d ids, transformers %d (equal %v)\n got %v\nwant %v", len(prompt), len(ref.IDs), false, prompt, ref.IDs)
	}
	text, st, err := m.Generate(t.Context(), msgs, GenOpts{Temperature: 0, MaxTokens: len(ref.Greedy)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("image: %d prompt tokens (ref %d); reply %q", st.PromptTokens, len(ref.IDs), text)
	if strings.TrimSpace(text) != strings.TrimSpace(ref.GreedyTx) {
		t.Errorf("image reply %q\n            want %q", text, ref.GreedyTx)
	}

	tmsgs := []Message{{Role: "user", Content: ref.TextQ}}
	tids := m.Tok.Encode(m.Prompt(tmsgs))
	got := make([]int64, len(tids))
	for i, id := range tids {
		got[i] = int64(id)
	}
	if !slices.Equal(got, ref.TextIDs) {
		t.Errorf("text prompt ids differ:\n got %v\nwant %v", got, ref.TextIDs)
	}
	text, _, err = m.Generate(t.Context(), tmsgs, GenOpts{Temperature: 0, MaxTokens: len(ref.TextGen)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("text: reply %q", text)
	if strings.TrimSpace(text) != strings.TrimSpace(ref.TextTx) {
		t.Errorf("text reply %q\n           want %q", text, ref.TextTx)
	}
}

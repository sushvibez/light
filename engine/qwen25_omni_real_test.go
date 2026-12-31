package engine

import (
	"encoding/json"
	"image"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// TestQwen25OmniChatMatchesTransformers replays
// scripts/verify/ref_qwen25_omni_chat.py (transformers' thinker, BF16
// weights with F32 compute, greedy) through the chat engine at -dtype w16
// (the same arithmetic): for a picture and for a clip, the expanded prompt
// ids equal the processor's and the greedy tokens equal transformers'.
//
//	LIGHT_QWEN25_OMNI_CHAT_REF=<out> go test ./engine -run TestQwen25OmniChatMatchesTransformers -v -timeout 120m
//
// <out> holds ref.json and the inputs, image.png and clip.wav.
func TestQwen25OmniChatMatchesTransformers(t *testing.T) {
	dir := os.Getenv("LIGHT_QWEN25_OMNI_CHAT_REF")
	if dir == "" {
		t.Skip("set LIGHT_QWEN25_OMNI_CHAT_REF to the folder of scripts/verify/ref_qwen25_omni_chat.py")
	}
	var meta struct {
		Repo  string `json:"repo"`
		Cases []struct {
			Name    string    `json:"name"`
			IDs     []int64   `json:"ids"`
			Gen     []int64   `json:"gen"`
			GenText string    `json:"gen_text"`
			Margins []float64 `json:"margins"`
			GenS    float64   `json:"generate_s"`
		} `json:"cases"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	m, err := NewRuntime().Load(Spec{ID: meta.Repo, Repo: meta.Repo, DType: "w16", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s at w16: loaded in %.1f s", meta.Repo, time.Since(t0).Seconds())
	img, err := LoadImage(filepath.Join(dir, "image.png"))
	if err != nil {
		t.Fatal(err)
	}
	clip, err := LoadAudio(filepath.Join(dir, "clip.wav"))
	if err != nil {
		t.Fatal(err)
	}
	prompts := map[string]Message{
		"image": {Role: "user", Content: "Describe this image in one sentence.", Images: []image.Image{img}},
		"audio": {Role: "user", Content: "Transcribe this audio.", Audios: [][]float32{clip}},
	}
	for _, c := range meta.Cases {
		msgs := []Message{prompts[c.Name]}
		ids, err := m.PromptIDs(msgs, GenOpts{})
		if err != nil {
			t.Fatal(err)
		}
		var clips [][]float32
		var imgs []image.Image
		clips, imgs = msgs[0].Audios, msgs[0].Images
		t1 := time.Now()
		text, st, err := m.Generate(t.Context(), msgs, GenOpts{MaxTokens: len(c.Gen)}, nil)
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(t1).Seconds()
		in, err := m.omni25.ExpandPrompt(toI64(ids), clips, imgs)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(in.IDs, c.IDs) {
			t.Errorf("%s: prompt ids differ from the processor's (%d vs %d)", c.Name, len(in.IDs), len(c.IDs))
		}
		got := make([]int64, len(st.IDs))
		for i, id := range st.IDs {
			got[i] = int64(id)
		}
		k := 0
		for k < min(len(got), len(c.Gen)) && got[k] == c.Gen[k] {
			k++
		}
		// The engine leaves the end-of-turn token out of the reply.
		want := c.Gen
		if n := len(want); n > 0 && m.eos[want[n-1]] {
			want = want[:n-1]
		}
		t.Logf("%s: %d prompt tokens, %d tokens in %.1f s (prefill %.1f s; transformers %.1f s), equal for %d of %d\n light: %q\n transformers: %q",
			c.Name, st.PromptTokens, len(got), el, st.PrefillMS/1000, c.GenS, k, len(c.Gen), text, c.GenText)
		if !slices.Equal(got, want) {
			if k < len(c.Margins) && c.Margins[k] < 0.05 {
				t.Logf("%s: token %d parts at a near tie (margin %.3g)", c.Name, k, c.Margins[k])
			} else {
				t.Errorf("%s: greedy tokens\n got %v\nwant %v", c.Name, got, c.Gen)
			}
		}
	}
}

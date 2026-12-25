package tokenizer

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/chattemplate"
)

// tekkenCases is testdata/tekken_v15/cases.json, written by
// scripts/verify/ref_tekken_v15.py with mistral-common 2.0.0rc1.
type tekkenCases struct {
	Version string `json:"version"`
	Texts   []struct {
		Text string  `json:"text"`
		Tiny []int32 `json:"tiny"`
		Full []int32 `json:"full"`
	} `json:"texts"`
	Chats []struct {
		Name            string          `json:"name"`
		ReasoningEffort string          `json:"reasoning_effort"`
		Tools           json.RawMessage `json:"tools"`
		Messages        json.RawMessage `json:"messages"`
		IDs             []int32         `json:"ids"`
		Rendered        string          `json:"rendered"`
	} `json:"chats"`
}

func loadTekkenCases(t *testing.T) tekkenCases {
	t.Helper()
	raw, err := os.ReadFile("testdata/tekken_v15/cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var c tekkenCases
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	return c
}

func checkTekkenTexts(t *testing.T, b *BPE, c tekkenCases, full bool) {
	t.Helper()
	for _, tc := range c.Texts {
		want := tc.Tiny
		if full {
			want = tc.Full
		}
		if got := b.EncodePlain(tc.Text); !equalIDs(got, want) {
			t.Errorf("%q:\n got  %v\n want %v", tc.Text, got, want)
		}
		if d := b.Decode(want); d != tc.Text {
			t.Errorf("decode %q, want %q", d, tc.Text)
		}
	}
}

// Mistral 5 Nano's tekken.json cut to 3,000 tokens: plain-text ids equal
// mistral-common's Tekkenizer.encode (right-aligned digit groups, \p{Lu}
// case splits, Unicode whitespace), and the generated v15 chat template
// rendered by Light and tokenized equals encode_chat_completion, for each
// reasoning effort, a system turn, a multi-turn chat and tools.
func TestTekkenV15MatchesMistralCommon(t *testing.T) {
	c := loadTekkenCases(t)
	b, tk, err := LoadTekken("testdata/tekken_v15/tekken_tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	if tk.Version != c.Version || tk.NumSpecial != 1000 || tk.ID("[MODEL_SETTINGS]") != 36 || tk.ID("[THINK]") != 34 || tk.ID("<SPECIAL_999>") != 999 {
		t.Fatalf("metadata %s %d %d %d", tk.Version, tk.NumSpecial, tk.ID("[MODEL_SETTINGS]"), tk.ID("[THINK]"))
	}
	if tk.Image == nil || tk.Image.PatchSize != 14 || tk.Image.MaxImageSize != 1540 || tk.Image.SpatialMergeSize != 2 {
		t.Fatalf("image %+v", tk.Image)
	}
	checkTekkenTexts(t, b, c, false)

	tpl, err := chattemplate.MistralV15()
	if err != nil {
		t.Fatal(err)
	}
	for _, ch := range c.Chats {
		opt := chattemplate.Options{Tools: ch.Tools}
		if ch.ReasoningEffort != "" {
			opt.Vars = map[string]any{"reasoning_effort": ch.ReasoningEffort}
		}
		s, err := tpl.RenderJSON(ch.Messages, opt)
		if err != nil {
			t.Fatalf("%s: %v", ch.Name, err)
		}
		if s != ch.Rendered {
			t.Errorf("%s: rendered\n got  %q\n want %q", ch.Name, s, ch.Rendered)
		}
		if got := b.Encode(s); !equalIDs(got, ch.IDs) {
			t.Errorf("%s:\n got  %v\n want %v", ch.Name, got, ch.IDs)
		}
	}
	if _, err := tpl.Render([]chattemplate.Message{{Role: "user", Content: "hi"}}, chattemplate.Options{Vars: map[string]any{"reasoning_effort": "medium"}}); err == nil {
		t.Error("reasoning_effort medium accepted")
	}
}

// The release's full tekken.json (262,144 ids), from the Hugging Face cache
// or LIGHT_TEKKEN_V15.
func TestTekkenV15FullMatchesMistralCommon(t *testing.T) {
	path := os.Getenv("LIGHT_TEKKEN_V15")
	if path == "" {
		home, _ := os.UserHomeDir()
		m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/*/tekken.json"))
		if len(m) == 0 {
			t.Skip("set LIGHT_TEKKEN_V15 to Mistral 5 Nano's tekken.json")
		}
		path = m[0]
	}
	b, tk, err := LoadTekken(path)
	if err != nil {
		t.Fatal(err)
	}
	if b.VocabSize() < 262144-tk.NumSpecial {
		t.Fatalf("vocab %d", b.VocabSize())
	}
	checkTekkenTexts(t, b, loadTekkenCases(t), true)
}

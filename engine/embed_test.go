package engine

import (
	"slices"
	"testing"

	"github.com/sushvibez/light/models"
)

// embedRuneTok is a fake tokenizer: one id per rune, an optional post-processor
// template (pre ids, text, post ids) as tokenizers' TemplateProcessing.
type embedRuneTok struct {
	pre, post []int32
	last      string // the last text passed to Encode
}

func (r *embedRuneTok) Encode(text string) []int32 {
	r.last = text
	var ids []int32
	for _, c := range text {
		ids = append(ids, int32(c))
	}
	return ids
}
func (r *embedRuneTok) Decode(ids []int32) string      { return "" }
func (r *embedRuneTok) VocabSize() int                 { return 0x110000 }
func (r *embedRuneTok) TokenToID(tok string) int32     { return -1 }
func (r *embedRuneTok) IDToToken(id int32) string      { return "" }
func (r *embedRuneTok) EncodePair(a, b string) []int32 { return nil }
func (r *embedRuneTok) EncodeWithSpecial(text string) []int32 {
	plain := r.Encode(text)
	return append(append(append([]int32(nil), r.pre...), plain...), r.post...)
}

func embedIDs(s string) []int64 {
	var out []int64
	for _, c := range s {
		out = append(out, int64(c))
	}
	return out
}

// TestEmbedEncodeTemplate checks the text embedders' tokenization: the
// post-processor template, truncation that keeps the template's specials
// (BERT [CLS] ... [SEP], Qwen3-Embedding's appended <|endoftext|>), the
// prompt prefix joined to the text, and Nemotron's retrieval template.
func TestEmbedEncodeTemplate(t *testing.T) {
	bert := &Embedder{Tok: &embedRuneTok{pre: []int32{1}, post: []int32{2}}, Text: &models.TextEmbedder{Arch: "bert", MaxTokens: 6}}
	if got, want := bert.Encode("abc"), append(append([]int64{1}, embedIDs("abc")...), 2); !slices.Equal(got, want) {
		t.Errorf("bert short: %v, want %v", got, want)
	}
	if got, want := bert.Encode("abcdefgh"), append(append([]int64{1}, embedIDs("abcd")...), 2); !slices.Equal(got, want) {
		t.Errorf("bert truncated: %v, want %v", got, want)
	}
	if got, want := bert.EncodePrefixed("abcdefgh", "q:"), append(append([]int64{1}, embedIDs("q:ab")...), 2); !slices.Equal(got, want) {
		t.Errorf("bert prefixed: %v, want %v", got, want)
	}
	qwen := &Embedder{Tok: &embedRuneTok{post: []int32{9}}, Text: &models.TextEmbedder{Arch: "qwen3", MaxTokens: 4}}
	if got, want := qwen.Encode("abcdef"), append(embedIDs("abc"), 9); !slices.Equal(got, want) {
		t.Errorf("qwen3 truncated: %v, want %v", got, want)
	}
	tok := &embedRuneTok{pre: []int32{1}}
	nem := &Embedder{Tok: tok, Text: &models.TextEmbedder{Arch: "nemotron", MaxTokens: 100}}
	got := nem.EncodePrefixed("a[b]<c>", "query:  ")
	want := "query: a[‌b]<‌c>"
	if tok.last != want || !slices.Equal(got, embedIDs(want)) {
		t.Errorf("nemotron: encoded %q as %v, want %q without specials", tok.last, got, want)
	}
}

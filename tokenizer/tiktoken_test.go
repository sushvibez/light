package tokenizer

import (
	"encoding/base64"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// kimiPattern is tokenization_kimia.py's pat_str (Qwen2's).
const kimiPattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

// TestTiktokenRanks builds a tiny tiktoken file (the 256 bytes, then a few
// merged tokens) and checks tiktoken's rules: a piece that is a token is
// emitted whole, otherwise the lowest-rank pair merges first.
func TestTiktokenRanks(t *testing.T) {
	var sb strings.Builder
	for i := range 256 {
		fmt.Fprintf(&sb, "%s %d\n", base64.StdEncoding.EncodeToString([]byte{byte(i)}), i)
	}
	for i, tok := range []string{"he", "ll", "hell", "hello", " w"} {
		fmt.Fprintf(&sb, "%s %d\n", base64.StdEncoding.EncodeToString([]byte(tok)), 256+i)
	}
	b, err := LoadTiktoken(strings.NewReader(sb.String()), kimiPattern, map[string]int32{"<|im_end|>": 300})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		text string
		want []int32
	}{
		{"hello world", []int32{259, 260, 'o', 'r', 'l', 'd'}},
		{"shell", []int32{'s', 258}},
		{"hello<|im_end|>", []int32{259, 300}},
	} {
		got := b.Encode(c.text)
		if !slices.Equal(got, c.want) {
			t.Errorf("Encode(%q) = %v, want %v", c.text, got, c.want)
		}
		if d := b.Decode(got); d != c.text {
			t.Errorf("Decode(%v) = %q, want %q", got, d, c.text)
		}
	}
	if got := b.EncodePlain("<|"); !slices.Equal(got, []int32{'<', '|'}) {
		t.Errorf("EncodePlain = %v", got)
	}
}

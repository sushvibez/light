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

// TestTiktokenGLM4 checks LoadTiktoken with GLM-4's pattern on a tiny rank
// file: lowest-rank merges first ("lo" before "ll"), merges into a token
// not ranked by its own parts (" wor"), a whole-token pre-token kept whole
// though no merge path reaches it, and specials registered afterwards.
func TestTiktokenGLM4(t *testing.T) {
	var sb strings.Builder
	rank := 0
	add := func(s string) {
		fmt.Fprintf(&sb, "%s %d\n", base64.StdEncoding.EncodeToString([]byte(s)), rank)
		rank++
	}
	for b := range 256 {
		add(string([]byte{byte(b)}))
	}
	add("lo")   // 256
	add("ll")   // 257
	add("hell") // 258: not reachable by merges from h+e+ll ("he" absent), whole-word only
	add(" wor") // 259: " wo" + "r"
	add("llo")  // 260
	add(" w")   // 261
	add(" wo")  // 262
	b, err := LoadTiktoken(strings.NewReader(sb.String()), GLM4PreTokenPattern, nil)
	if err != nil {
		t.Fatal(err)
	}
	// "hello": lo (256) before ll (257), then l + lo = llo (260).
	// " world": " w" (261), " wo" (262), " wor" (259).
	got := b.Encode("hello world")
	want := []int32{'h', 'e', 260, 259, 'l', 'd'}
	if !slices.Equal(got, want) {
		t.Errorf("Encode = %v, want %v", got, want)
	}
	if s := b.Decode(got); s != "hello world" {
		t.Errorf("Decode = %q", s)
	}
	if got := b.Encode("hell"); !slices.Equal(got, []int32{258}) {
		t.Errorf("whole-token pre-token: %v, want [258]", got)
	}
	b.RegisterSpecial("<|user|>", 300)
	if got := b.Encode("<|user|>\nhi"); !slices.Equal(got, []int32{300, '\n', 'h', 'i'}) {
		t.Errorf("specials: %v", got)
	}
}

package tokenizer

import (
	"encoding/base64"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// A tiktoken rank file of the 256 bytes and a few merged tokens: BPE from
// it merges lowest rank first, keeps whole-token pre-tokens, decodes back.
func TestNewBPEFromTiktoken(t *testing.T) {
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
	b, err := NewBPEFromTiktoken(strings.NewReader(sb.String()), GLM4PreTokenPattern)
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

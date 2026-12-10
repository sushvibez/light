package tokenizer

import (
	"encoding/json"
	"os"
	"slices"
	"testing"
)

// The RWKV World tokenizer against BlinkDL's TRIE_TOKENIZER over the whole
// rwkv_vocab_v20230424.txt (scripts/verify/ref_rwkv.py): the fixture keeps
// only the entries that occur inside the test texts, which leaves greedy
// longest match unchanged. Texts cover leading spaces, tabs and newlines,
// CJK, emoji, accents, code and control bytes.
func TestRWKVWorldMatchesReference(t *testing.T) {
	tok, err := LoadRWKVWorldFile("testdata/rwkv_world/rwkv_vocab_subset.txt")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("testdata/rwkv_world/cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Cases []struct {
			Text string  `json:"text"`
			IDs  []int32 `json:"ids"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	for _, c := range ref.Cases {
		got := tok.Encode(c.Text)
		if !slices.Equal(got, c.IDs) {
			t.Errorf("Encode(%q)\n got %v\nwant %v", c.Text, got, c.IDs)
		}
		if s := tok.Decode(c.IDs); s != c.Text {
			t.Errorf("Decode: %q, want %q", s, c.Text)
		}
	}
	for _, lit := range []struct{ in, want string }{
		{`'\x00'`, "\x00"}, {`b'\xe4\xb8'`, "\xe4\xb8"}, {`"'"`, "'"}, {`'\\n'`, `\n`}, {`'　'`, "　"}, {`'中'`, "中"},
	} {
		if got, err := pyLiteral(lit.in); err != nil || got != lit.want {
			t.Errorf("pyLiteral(%s) = %q, %v; want %q", lit.in, got, err, lit.want)
		}
	}
}

package tokenizer

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestOpenCLIPBytesContractionsAndPadding(t *testing.T) {
	var alphabet [256]rune
	buildByteEncoder(&alphabet, map[rune]byte{})
	v := map[string]int32{"<|startoftext|>": 1000, "<|endoftext|>": 1001}
	for i, r := range alphabet {
		v[string(r)] = int32(i)
		v[string(r)+"</w>"] = int32(i + 256)
	}
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := LoadCLIPTokenizer(strings.NewReader(string(raw)), strings.NewReader("#version: 0.2\n"))
	if err != nil {
		t.Fatal(err)
	}
	ids := tok.EncodeOpenCLIP("We're caf\u00e9 &amp;")
	want := []int64{1000, 119, 357, 39, 114, 357, 99, 97, 102, 195, 425, 294, 1001}
	if len(ids) != 77 {
		t.Fatal(len(ids))
	}
	for i, w := range want {
		if ids[i] != w {
			t.Fatalf("%d: got %d want %d", i, ids[i], w)
		}
	}
	for _, id := range ids[len(want):] {
		if id != 0 {
			t.Fatal("not zero padded")
		}
	}
	ids = tok.EncodeOpenCLIP(strings.Repeat("a ", 100))
	if ids[76] != 1001 {
		t.Fatal("truncation lost EOS")
	}
}

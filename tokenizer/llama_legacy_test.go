package tokenizer

import (
	"bytes"
	"os"
	"slices"
	"testing"
)

// A Llama tokenizer saved with legacy false (testdata/llama_legacy_false:
// TinyLlama-1.1B-Chat's layout, a 280-token vocabulary): transformers 5's
// AutoTokenizer puts no "▁" after a special token or before a leading
// space, where the raw tokenizer.json (tokenizers' Tokenizer.from_file)
// does. Reference ids from tokenizers 0.23.3 / transformers 5.27.1.
func TestLlamaLegacyFalse(t *testing.T) {
	dir := "testdata/llama_legacy_false/"
	cases := []struct {
		text      string
		raw, auto []int32
	}{
		{"Hi</s>\nHi a", []int32{264, 2, 259, 260, 276, 268}, []int32{264, 2, 260, 276, 268}},
		{"Hi a</s> X", []int32{264, 268, 2, 259, 266}, []int32{264, 268, 2, 266}},
		{"</s>Hi", []int32{2, 264}, []int32{2, 276}},
		{" Hi</s>a\n", []int32{259, 264, 2, 268, 260}, []int32{264, 2, 267, 260}},
	}
	data, err := os.ReadFile(dir + "tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := LoadBPE(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	withConf, err := LoadBPEFile(dir + "tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	viaLoad, err := Load(dir + "tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		if got := raw.Encode(c.text); !slices.Equal(got, c.raw) {
			t.Errorf("raw %q: got %v want %v", c.text, got, c.raw)
		}
		if got := withConf.Encode(c.text); !slices.Equal(got, c.auto) {
			t.Errorf("LoadBPEFile %q: got %v want %v", c.text, got, c.auto)
		}
		if got := viaLoad.Encode(c.text); !slices.Equal(got, c.auto) {
			t.Errorf("Load %q: got %v want %v", c.text, got, c.auto)
		}
	}
}

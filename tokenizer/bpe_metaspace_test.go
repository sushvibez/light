package tokenizer

import (
	"fmt"
	"testing"
)

// The newer SentencePiece BPE export (Llama 2 with legacy=false, Indic
// Parler-TTS's prompt tokenizer) has no normalizer and a Metaspace
// pre-tokenizer (prepend_scheme first, split false): spaces become "▁",
// one is prepended unless the text starts with one, and the whole text is
// one BPE word with byte fallback. Ids as transformers' LlamaTokenizerFast.
func TestBPEMetaspaceSentencePiece(t *testing.T) {
	js := `{"version":"1.0","added_tokens":[{"id":0,"content":"<unk>","special":true},{"id":1,"content":"<s>","special":true}],
"normalizer":null,
"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false},
"model":{"type":"BPE","unk_token":"<unk>","fuse_unk":true,"byte_fallback":true,
 "vocab":{"<unk>":0,"<s>":1,"<0xE2>":2,"<0x82>":3,"<0xB9>":4,"▁":5,"a":6,"b":7,"▁a":8,"▁ab":9,"ab":10},
 "merges":["▁ a","a b","▁a b"]}}`
	tk, err := Parse([]byte(js))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		in   string
		want []int32
	}{
		{"ab", []int32{9}},
		{"ab ab", []int32{9, 9}},
		{"  ab", []int32{5, 9}},
		{"b₹", []int32{5, 7, 2, 3, 4}},
	} {
		if got := tk.Encode(c.in); fmt.Sprint(got) != fmt.Sprint(c.want) {
			t.Errorf("%q: %v, want %v", c.in, got, c.want)
		}
	}
}

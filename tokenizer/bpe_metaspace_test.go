package tokenizer

import (
	"fmt"
	"strings"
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

// Parakeet's tokenizer.json (nvidia/parakeet-tdt-0.6b-v3): a Precompiled
// normalizer, a Metaspace pre-tokenizer with split true and prepend_scheme
// always, byte fallback, and a Metaspace decoder. It is SentencePiece BPE:
// decode turns "▁" into spaces and drops the leading one, and non-ASCII
// pieces stay UTF-8 (they were once decoded as GPT-2 byte-level text,
// which lost every space and turned "ü" into the byte 0xFC). Encode
// merges within "▁"-led words only.
func TestBPEMetaspaceSplitParakeet(t *testing.T) {
	js := `{"version":"1.0","added_tokens":[{"id":0,"content":"<unk>","special":true}],
"normalizer":{"type":"Sequence","normalizers":[{"type":"Precompiled","precompiled_charsmap":""}]},
"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},
"decoder":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},
"model":{"type":"BPE","unk_token":"<unk>","byte_fallback":true,
 "vocab":{"<unk>":0,"▁":1,"a":2,"b":3,"ü":4,"▁a":5,"▁ab":6,"b▁":7,"▁ü":8,",":9},
 "merges":["b ▁","▁ a","▁a b","▁ ü"]}}`
	bpe, err := LoadBPE(strings.NewReader(js))
	if err != nil {
		t.Fatal(err)
	}
	if got, want := bpe.Decode([]int32{6, 9, 8, 6}), "ab, ü ab"; got != want {
		t.Errorf("decode %q, want %q", got, want)
	}
	// "b ▁" is the first merge, but the split keeps the words apart.
	if got, want := fmt.Sprint(bpe.Encode("ab ab")), fmt.Sprint([]int32{6, 6}); got != want {
		t.Errorf("encode %v, want %v", got, want)
	}
	if got, want := fmt.Sprint(bpe.Encode("  ab")), fmt.Sprint([]int32{1, 6}); got != want {
		t.Errorf("encode %v, want %v", got, want)
	}
}

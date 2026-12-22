package tokenizer_test

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/sushvibez/light/tokenizer"
)

func TestParseDispatch(t *testing.T) {
	bpeJSON := `{"model":{"type":"BPE","vocab":{"h":0,"i":1,"hi":2},"merges":["h i"]},"added_tokens":[{"id":10,"content":"<s>","special":true}]}`
	tok, err := tokenizer.Parse([]byte(bpeJSON))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := tok.(*tokenizer.BPE); !ok {
		t.Errorf("BPE json gave %T", tok)
	}
	if got := tok.Encode("<s>hi"); !reflect.DeepEqual(got, []int32{10, 2}) {
		t.Errorf("BPE Encode = %v", got)
	}
	if tok, _ := tokenizer.Parse([]byte(wordPieceJSON)); tok == nil {
		t.Error("WordPiece json gave nil")
	} else if _, ok := tok.(*tokenizer.WordPiece); !ok {
		t.Errorf("WordPiece json gave %T", tok)
	}
	if tok, _ := tokenizer.Parse([]byte(unigramJSON(false, "always", true))); tok == nil {
		t.Error("Unigram json gave nil")
	} else if _, ok := tok.(*tokenizer.Unigram); !ok {
		t.Errorf("Unigram json gave %T", tok)
	}
	if _, err := tokenizer.Parse([]byte(`{"model":{"type":"Nope","vocab":{}}}`)); err == nil {
		t.Error("expected error for unsupported model type")
	}
	if _, err := tokenizer.Parse([]byte(`{bad`)); err == nil {
		t.Error("expected error for bad json")
	}
}

func TestBPEPairMerges(t *testing.T) {
	// tokenizers >= 0.20 writes merges as [["a","b"], ...].
	js := `{"model":{"type":"BPE","vocab":{"h":0,"i":1,"hi":2},"merges":[["h","i"]]}}`
	bpe, err := tokenizer.LoadBPE(strings.NewReader(js))
	if err != nil {
		t.Fatal(err)
	}
	if got := bpe.Encode("hi"); !reflect.DeepEqual(got, []int32{2}) {
		t.Errorf("Encode = %v", got)
	}
}

func TestLoadFromDisk(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "tokenizer.json")
	if err := os.WriteFile(path, []byte(wordPieceJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.Encode("the cat"); !reflect.DeepEqual(got, []int32{8, 9}) {
		t.Errorf("Encode = %v", got)
	}
	if _, err := tokenizer.Load(filepath.Join(dir, "missing.json")); err == nil {
		t.Error("expected error for missing file")
	}
}

// Tokens only in tokenizer_config.json's added_tokens_decoder (MiniMax-H3's
// <d> / </d>) are matched atomically, as transformers loads the pair.
func TestLoadConfigAddedTokens(t *testing.T) {
	dir := t.TempDir()
	js := `{"model":{"type":"BPE","vocab":{"h":0,"i":1,"hi":2,"<":3,"d":4,">":5,"/":6},"merges":["h i"]},` +
		`"added_tokens":[{"id":10,"content":"<s>","special":true}]}`
	conf := `{"added_tokens_decoder":{"10":{"content":"<s>","special":true},` +
		`"11":{"content":"<d>","lstrip":false,"rstrip":false,"normalized":false,"special":true},` +
		`"12":{"content":"</d>","special":true}}}`
	path := filepath.Join(dir, "tokenizer.json")
	if err := os.WriteFile(path, []byte(js), 0o644); err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.Encode("<d>hi</d>"); !reflect.DeepEqual(got, []int32{3, 4, 5, 2, 3, 6, 4, 5}) {
		t.Errorf("without a config: %v", got)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), []byte(conf), 0o644); err != nil {
		t.Fatal(err)
	}
	if tok, err = tokenizer.Load(path); err != nil {
		t.Fatal(err)
	}
	if got := tok.Encode("<s><d>hi</d>"); !reflect.DeepEqual(got, []int32{10, 11, 2, 12}) {
		t.Errorf("Encode = %v, want [10 11 2 12]", got)
	}
	if id := tok.TokenToID("</d>"); id != 12 {
		t.Errorf("TokenToID(</d>) = %d", id)
	}
}

// additional_special_tokens missing from the vocabulary get the next free
// ids in list order (transformers' add_special_tokens).
func TestLoadConfigAdditionalSpecialTokens(t *testing.T) {
	dir := t.TempDir()
	js := `{"model":{"type":"BPE","vocab":{"h":0,"i":1,"hi":2,"<":3,"d":4,">":5,"/":6},"merges":["h i"]},` +
		`"added_tokens":[{"id":7,"content":"<s>","special":true}]}`
	conf := `{"added_tokens_decoder":{"7":{"content":"<s>","special":true}},` +
		`"additional_special_tokens":["<s>","<d>",{"content":"</d>"},"hi"]}`
	path := filepath.Join(dir, "tokenizer.json")
	for name, s := range map[string]string{"tokenizer.json": js, "tokenizer_config.json": conf} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	tok, err := tokenizer.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.Encode("<s><d>hi</d>"); !reflect.DeepEqual(got, []int32{7, 8, 2, 9}) {
		t.Errorf("Encode = %v, want [7 8 2 9]", got)
	}
}

// A BPE tokenizer.json's TemplateProcessing post_processor (Gemma 3's
// leading <bos>) is applied by EncodeWithSpecial, not by Encode.
func TestBPEPostProcessorTemplate(t *testing.T) {
	js := `{"model":{"type":"BPE","vocab":{"h":0,"i":1,"hi":2},"merges":["h i"]},` +
		`"added_tokens":[{"id":10,"content":"<bos>","special":true}],` +
		`"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<bos>","type_id":0}},` +
		`{"Sequence":{"id":"A","type_id":0}}],"pair":[],"special_tokens":{"<bos>":{"id":"<bos>","ids":[10],"tokens":["<bos>"]}}}}`
	tok, err := tokenizer.Parse([]byte(js))
	if err != nil {
		t.Fatal(err)
	}
	te, ok := tok.(tokenizer.TemplateEncoder)
	if !ok {
		t.Fatalf("%T is not a TemplateEncoder", tok)
	}
	if got := te.EncodeWithSpecial("hi"); !reflect.DeepEqual(got, []int32{10, 2}) {
		t.Errorf("EncodeWithSpecial = %v, want [10 2]", got)
	}
	if got := tok.Encode("hi"); !reflect.DeepEqual(got, []int32{2}) {
		t.Errorf("Encode = %v, want [2]", got)
	}
}

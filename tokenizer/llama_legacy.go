package tokenizer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// LoadBPEFile is LoadBPE on a tokenizer.json path that also reads the
// tokenizer_config.json beside it, as transformers loads the pair: a Llama
// tokenizer saved with legacy false (withLlamaLegacyFalse).
func LoadBPEFile(path string) (*BPE, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if conf, err := os.ReadFile(filepath.Join(filepath.Dir(path), "tokenizer_config.json")); err == nil {
		data = withLlamaLegacyFalse(data, conf)
	}
	return LoadBPE(bytes.NewReader(data))
}

// withLlamaLegacyFalse rewrites the SentencePiece normalizer of a Llama
// tokenizer.json (Sequence of Prepend "▁" and Replace " " -> "▁", no
// pre_tokenizer) as transformers' LlamaTokenizer does when
// tokenizer_config.json sets "legacy": false (TinyLlama-1.1B-Chat): no
// normalizer and a Metaspace pre-tokenizer with prepend_scheme "first" and
// split false, so no "▁" goes after a special token ("</s>\n" is
// [</s>, \n], not [</s>, ▁, \n]). Anything else is returned as is.
func withLlamaLegacyFalse(data, conf []byte) []byte {
	var c struct {
		Class  string `json:"tokenizer_class"`
		Legacy *bool  `json:"legacy"`
	}
	if json.Unmarshal(conf, &c) != nil || c.Legacy == nil || *c.Legacy ||
		(c.Class != "LlamaTokenizer" && c.Class != "LlamaTokenizerFast") {
		return data
	}
	var doc map[string]json.RawMessage
	if json.Unmarshal(data, &doc) != nil {
		return data
	}
	if pt := bytes.TrimSpace(doc["pre_tokenizer"]); len(pt) != 0 && string(pt) != "null" {
		return data
	}
	var norm struct {
		Type        string `json:"type"`
		Normalizers []struct {
			Type    string `json:"type"`
			Prepend string `json:"prepend"`
			Pattern struct {
				String string `json:"String"`
			} `json:"pattern"`
			Content string `json:"content"`
		} `json:"normalizers"`
	}
	if json.Unmarshal(doc["normalizer"], &norm) != nil || norm.Type != "Sequence" || len(norm.Normalizers) != 2 {
		return data
	}
	p, r := norm.Normalizers[0], norm.Normalizers[1]
	if p.Type != "Prepend" || p.Prepend != "▁" || r.Type != "Replace" || r.Pattern.String != " " || r.Content != "▁" {
		return data
	}
	doc["normalizer"] = json.RawMessage("null")
	doc["pre_tokenizer"] = json.RawMessage(`{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false}`)
	out, err := json.Marshal(doc)
	if err != nil {
		panic(fmt.Sprintf("tokenizer: re-encode: %v", err)) // the document was just decoded
	}
	return out
}

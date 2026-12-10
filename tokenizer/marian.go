package tokenizer

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// Marian is transformers' MarianTokenizer (Helsinki-NLP/opus-mt-*): the
// source text is segmented by source.spm (a SentencePiece unigram model),
// each piece is looked up in vocab.json (pieces missing from it become
// <unk>) and </s> is appended. A leading ">>xx<<" language code is kept as
// one token. Decoding maps ids back to pieces through vocab.json (or
// target_vocab.json for models with separate vocabularies), drops the
// special tokens, joins the pieces and turns ▁ into spaces.
//
// The models' nmt_nfkc normalisation is applied only for the whitespace
// rules (SentencePieceModel leaves the precompiled NFKC map unapplied), so
// text with characters NFKC rewrites can tokenize differently.
type Marian struct {
	Source, Target *SentencePieceModel
	vocab          map[string]int32 // source pieces -> ids
	rev            map[int32]string // ids -> target pieces
	Separate       bool             // separate source / target vocabularies
	UnkID, EOSID   int32
	PadID          int32 // -1 when the vocab has no <pad>
}

// LoadMarian reads a Marian tokenizer folder: vocab.json, source.spm,
// target.spm and, when tokenizer_config.json sets separate_vocabs,
// target_vocab.json.
func LoadMarian(dir string) (*Marian, error) {
	read := func(name string) (map[string]int32, error) {
		raw, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return nil, err
		}
		var v map[string]int32
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, fmt.Errorf("marian tokenizer: %s: %w", name, err)
		}
		return v, nil
	}
	vocab, err := read("vocab.json")
	if err != nil {
		return nil, err
	}
	m := &Marian{vocab: vocab, PadID: -1}
	if raw, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json")); err == nil {
		var c struct {
			Separate bool `json:"separate_vocabs"`
		}
		_ = json.Unmarshal(raw, &c)
		m.Separate = c.Separate
	}
	target := vocab
	if m.Separate {
		if target, err = read("target_vocab.json"); err != nil {
			return nil, err
		}
	}
	m.rev = make(map[int32]string, len(target))
	for p, id := range target {
		m.rev[id] = p
	}
	if m.Source, err = LoadSentencePieceModel(filepath.Join(dir, "source.spm")); err != nil {
		return nil, err
	}
	if m.Target, err = LoadSentencePieceModel(filepath.Join(dir, "target.spm")); err != nil {
		return nil, err
	}
	var ok bool
	if m.UnkID, ok = vocab["<unk>"]; !ok {
		return nil, fmt.Errorf("marian tokenizer: vocab.json has no <unk>")
	}
	if m.EOSID, ok = vocab["</s>"]; !ok {
		return nil, fmt.Errorf("marian tokenizer: vocab.json has no </s>")
	}
	if id, ok := vocab["<pad>"]; ok {
		m.PadID = id
	}
	return m, nil
}

// Encode returns the source ids of text with </s> appended, as
// MarianTokenizer(text)["input_ids"].
func (m *Marian) Encode(text string) []int32 {
	var out []int32
	if strings.HasPrefix(text, ">>") {
		if end := strings.Index(text, "<<"); end >= 0 {
			code := text[:end+2]
			if id, ok := m.vocab[code]; ok {
				out = append(out, id)
			} else {
				out = append(out, m.UnkID)
			}
			text = text[end+2:]
		}
	}
	for _, sid := range m.Source.Encode(text) {
		id, ok := m.vocab[m.Source.IDToPiece(sid)]
		if !ok {
			id = m.UnkID
		}
		out = append(out, id)
	}
	return append(out, m.EOSID)
}

// Decode is MarianTokenizer.decode(ids, skip_special_tokens=True).
func (m *Marian) Decode(ids []int32) string {
	var b strings.Builder
	for _, id := range ids {
		if id == m.EOSID || id == m.UnkID || id == m.PadID {
			continue
		}
		b.WriteString(m.rev[id])
	}
	return strings.TrimSpace(strings.ReplaceAll(b.String(), "▁", " "))
}

// IDToToken returns the target piece of id ("" when unknown).
func (m *Marian) IDToToken(id int32) string { return m.rev[id] }

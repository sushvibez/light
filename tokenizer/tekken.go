package tokenizer

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
)

// Tekken is the metadata of a Mistral tekken.json beside its BPE.
type Tekken struct {
	Version    string // config.version, e.g. "v15"
	NumSpecial int    // control-token ids are 0..NumSpecial-1; text ids are rank + NumSpecial
	// Specials maps each control token's string to its id, the
	// <SPECIAL_n> fillers included.
	Specials map[string]int32
	// Image is the "image" section (patch size, largest side, merge size),
	// nil for a text-only tokenizer.
	Image *TekkenImage
	// ModelSettings is the raw "model_settings_builder" section (v15: the
	// reasoning_effort enum and its default), nil when absent.
	ModelSettings json.RawMessage
}

// TekkenImage is tekken.json's image section.
type TekkenImage struct {
	PatchSize        int `json:"image_patch_size"`
	MaxImageSize     int `json:"max_image_size"`
	SpatialMergeSize int `json:"spatial_merge_size"`
}

// ID returns the id of a control token such as "[INST]", or -1.
func (t *Tekken) ID(s string) int32 {
	if id, ok := t.Specials[s]; ok {
		return id
	}
	return -1
}

var tekkenFiller = regexp.MustCompile(`^<SPECIAL_\d+>$`)

// LoadTekken reads a Mistral tekken.json (mistral-common's Tekkenizer):
// a tiktoken vocabulary of base64 token bytes whose first
// default_vocab_size - default_num_special_tokens entries are kept, shifted
// past the control tokens, and the encoding's split pattern (v15's
// right-aligned digit groups included). The named control tokens ([INST],
// [IMG], [THINK], [MODEL_SETTINGS] ...) are matched atomically by Encode,
// as in a rendered chat template; EncodePlain is mistral-common's encode of
// plain text. The <SPECIAL_n> fillers are not registered.
func LoadTekken(path string) (*BPE, *Tekken, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("tekken: %w", err)
	}
	var f struct {
		Config struct {
			Pattern           string `json:"pattern"`
			NumVocabTokens    int    `json:"num_vocab_tokens"`
			DefaultVocabSize  int    `json:"default_vocab_size"`
			DefaultNumSpecial int    `json:"default_num_special_tokens"`
			Version           string `json:"version"`
		} `json:"config"`
		Vocab []struct {
			Rank       int    `json:"rank"`
			TokenBytes string `json:"token_bytes"`
		} `json:"vocab"`
		SpecialTokens []struct {
			Rank     int    `json:"rank"`
			TokenStr string `json:"token_str"`
		} `json:"special_tokens"`
		Image         *TekkenImage    `json:"image"`
		ModelSettings json.RawMessage `json:"model_settings_builder"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		return nil, nil, fmt.Errorf("tekken: %s: %w", path, err)
	}
	c := f.Config
	nSpecial := c.DefaultNumSpecial
	if nSpecial == 0 || len(f.SpecialTokens) > nSpecial {
		return nil, nil, fmt.Errorf("tekken: %d special tokens, default_num_special_tokens %d", len(f.SpecialTokens), nSpecial)
	}
	inner := c.DefaultVocabSize - nSpecial
	if inner <= 0 || inner > len(f.Vocab) {
		return nil, nil, fmt.Errorf("tekken: vocab size %d with %d specials and %d tokens", c.DefaultVocabSize, nSpecial, len(f.Vocab))
	}
	ranks := make(map[string]int32, inner)
	for i, v := range f.Vocab[:inner] {
		if v.Rank != i {
			return nil, nil, fmt.Errorf("tekken: vocab entry %d has rank %d", i, v.Rank)
		}
		b, err := base64.StdEncoding.DecodeString(v.TokenBytes)
		if err != nil {
			return nil, nil, fmt.Errorf("tekken: vocab entry %d: %w", i, err)
		}
		ranks[string(b)] = int32(i)
	}
	t := &Tekken{Version: c.Version, NumSpecial: nSpecial, Specials: map[string]int32{}, Image: f.Image}
	if len(f.ModelSettings) > 0 && string(f.ModelSettings) != "null" {
		t.ModelSettings = f.ModelSettings
	}
	named := map[string]int32{}
	for _, s := range f.SpecialTokens {
		t.Specials[s.TokenStr] = int32(s.Rank)
		if !tekkenFiller.MatchString(s.TokenStr) {
			named[s.TokenStr] = int32(s.Rank)
		}
	}
	// mistral-common fills the ids past the listed tokens with fillers.
	for i := len(f.SpecialTokens); i < nSpecial; i++ {
		t.Specials[fmt.Sprintf("<SPECIAL_%d>", i)] = int32(i)
	}
	b, err := newRankedBPE(ranks, int32(nSpecial), c.Pattern, named)
	if err != nil {
		return nil, nil, fmt.Errorf("tekken: %w", err)
	}
	return b, t, nil
}

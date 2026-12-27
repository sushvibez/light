package engine

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// TestKimiAudioRealTokenizer checks Light's Kimi-Audio text tokenizer
// against the release's TikTokenTokenizer, from
// scripts/verify/ref_kimi_audio_real.py's ref.json: the instruction's ids,
// the cases' other text messages, the special token ids, and the greedy
// answers decoded to the same text.
// LIGHT_KIMI_AUDIO_REPO is the model folder (tiktoken.model).
//
//	LIGHT_KIMI_AUDIO_REF=<out> LIGHT_KIMI_AUDIO_REPO=<model dir> go test ./engine -run TestKimiAudioRealTokenizer -v
func TestKimiAudioRealTokenizer(t *testing.T) {
	dir, repo := os.Getenv("LIGHT_KIMI_AUDIO_REF"), os.Getenv("LIGHT_KIMI_AUDIO_REPO")
	if dir == "" || repo == "" {
		t.Skip("set LIGHT_KIMI_AUDIO_REF (scripts/verify/ref_kimi_audio_real.py's folder) and LIGHT_KIMI_AUDIO_REPO")
	}
	var meta struct {
		Instruction    string             `json:"instruction"`
		InstructionIDs []int32            `json:"instruction_ids"`
		Texts          map[string][]int32 `json:"texts"` // every text message of the cases
		Tokens         map[string]int32   `json:"tokens"`
		Cases          map[string]struct {
			GenText []int32 `json:"gen_text"`
			Text    string  `json:"text"`
		} `json:"cases"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	var cfg struct {
		NumBaseTokens int32 `json:"num_base_tokens"`
		TokenOffset   int32 `json:"kimia_token_offset"`
	}
	if raw, err = os.ReadFile(filepath.Join(repo, "config.json")); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	tok, err := loadKimiAudioTokenizer(filepath.Join(repo, "tiktoken.model"), cfg.NumBaseTokens)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.EncodePlain(meta.Instruction); !slices.Equal(got, meta.InstructionIDs) {
		t.Errorf("instruction %q: ids %v, want %v", meta.Instruction, got, meta.InstructionIDs)
	}
	for text, want := range meta.Texts {
		if got := tok.EncodePlain(text); !slices.Equal(got, want) {
			t.Errorf("%q: ids %v, want %v", text, got, want)
		}
	}
	sp := kimiAudioSpecials(cfg.NumBaseTokens)
	names := map[string]string{"msg_end": "<|im_msg_end|>", "media_begin": "<|im_media_begin|>", "media_end": "<|im_media_end|>",
		"kimia_text_blank": "<|im_kimia_text_blank|>", "kimia_text_eos": "<|im_kimia_text_eos|>",
		"kimia_user_msg_start": "<|im_kimia_user_msg_start|>", "kimia_assistant_msg_start": "<|im_kimia_assistant_msg_start|>",
		"kimia_speech_ct_id": "<|im_kimia_speech_ct_id|>", "kimia_speech_ctd_id": "<|im_kimia_speech_ctd_id|>"}
	for k, n := range names {
		if want, ok := meta.Tokens[k]; ok && sp[n] != want {
			t.Errorf("%s: id %d, want %d", n, sp[n], want)
		}
	}
	for name, c := range meta.Cases {
		var ids []int32
		for _, id := range c.GenText {
			if id == meta.Tokens["kimia_text_eos"] {
				break
			}
			if id < cfg.TokenOffset { // KimiAudio.generate keeps the ids below the audio offset
				ids = append(ids, id)
			}
		}
		if got := tok.Decode(ids); got != c.Text {
			t.Errorf("%s: decoded %q, want %q", name, got, c.Text)
		} else {
			t.Logf("%s: %q", name, got)
		}
	}
}

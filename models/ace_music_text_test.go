package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/tokenizer"
)

type aceTextCase struct {
	Condition struct {
		Caption         string  `json:"caption"`
		Lyrics          string  `json:"lyrics"`
		DurationSeconds float64 `json:"duration_seconds"`
		BPM             *string `json:"bpm"`
		TimeSignature   *string `json:"timesignature"`
		KeyScale        *string `json:"keyscale"`
		VocalLanguage   *string `json:"vocal_language"`
	} `json:"condition"`
	Prompt    string  `json:"prompt"`
	Lyric     string  `json:"lyric"`
	PromptIDs []int64 `json:"prompt_ids"`
	LyricIDs  []int64 `json:"lyric_ids"`
}

func aceStr(p *string) string {
	if p == nil {
		return ""
	}
	return *p
}

func loadAceTextCases(t *testing.T) []aceTextCase {
	t.Helper()
	b, err := os.ReadFile("testdata/ace-music-text/cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cs []aceTextCase
	if err := json.Unmarshal(b, &cs); err != nil {
		t.Fatal(err)
	}
	return cs
}

func (c aceTextCase) condition() AceMusicCondition {
	k := c.Condition
	return AceMusicCondition{
		Caption: k.Caption, Lyrics: k.Lyrics, DurationSeconds: k.DurationSeconds,
		BPM: aceStr(k.BPM), TimeSignature: aceStr(k.TimeSignature), KeyScale: aceStr(k.KeyScale),
		VocalLanguage: aceStr(k.VocalLanguage),
	}
}

// The prompts match the release's format_condition exactly
// (scripts/verify/ref_ace_music_text.py).
func TestAceMusicConditionTextMatchesRelease(t *testing.T) {
	for i, c := range loadAceTextCases(t) {
		p, l := FormatAceMusicCondition(c.condition())
		if p != c.Prompt {
			t.Errorf("case %d caption prompt:\n got %q\nwant %q", i, p, c.Prompt)
		}
		if l != c.Lyric {
			t.Errorf("case %d lyric prompt:\n got %q\nwant %q", i, l, c.Lyric)
		}
	}
}

// Token ids match the release's tokenizer call, truncation included. Needs
// the release's dit/tokenizer folder (23 MB) in LIGHT_ACE_TOKENIZER.
func TestAceMusicConditionIDsMatchRelease(t *testing.T) {
	dir := os.Getenv("LIGHT_ACE_TOKENIZER")
	if dir == "" {
		t.Skip("set LIGHT_ACE_TOKENIZER to the release's dit/tokenizer folder")
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range loadAceTextCases(t) {
		p, l := AceMusicConditionIDs(tok, c.condition())
		if !slices.Equal(p, c.PromptIDs) {
			t.Errorf("case %d caption ids: got %d tokens, want %d; first diff at %d", i, len(p), len(c.PromptIDs), firstDiff(p, c.PromptIDs))
		}
		if !slices.Equal(l, c.LyricIDs) {
			t.Errorf("case %d lyric ids: got %d tokens, want %d; first diff at %d", i, len(l), len(c.LyricIDs), firstDiff(l, c.LyricIDs))
		}
	}
}

func firstDiff(a, b []int64) int {
	for i := range min(len(a), len(b)) {
		if a[i] != b[i] {
			return i
		}
	}
	return min(len(a), len(b))
}

func TestAceMusicDiTLanguage(t *testing.T) {
	for _, c := range []struct{ planned, lyrics, fallback, want string }{
		{"en", "[verse]\nhello", "", "en"},
		{"", "[intro] [outro]", "", "zxx"},
		{"unknown", "words here", "", "en"},
		{"N/A", "words here", "fr", "fr"},
		{" ko , en", "words", "", "ko"},
	} {
		if got := AceMusicDiTLanguage(c.planned, c.lyrics, c.fallback); got != c.want {
			t.Errorf("AceMusicDiTLanguage(%q, %q, %q) = %q, want %q", c.planned, c.lyrics, c.fallback, got, c.want)
		}
	}
}

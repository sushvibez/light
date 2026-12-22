package models

import (
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"

	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// ACE Music's text conditions: the caption and lyrics prompts the DiT's two
// text towers read (acemusic/lm/conditions.py).

const aceMusicTask = "Generate audio semantic tokens based on the given conditions:"

// The DiT tokenizes each prompt without special tokens and keeps at most
// this many tokens (backend/pytorch/dit.py).
const (
	aceMusicPromptLimit = 512
	aceMusicLyricLimit  = 2048
)

// AceMusicCondition is what the language model's plan hands the DiT. The
// metadata fields are text as the plan wrote it; "" means not given.
type AceMusicCondition struct {
	Caption         string
	Lyrics          string
	DurationSeconds float64
	BPM             string
	TimeSignature   string
	KeyScale        string
	// VocalLanguage is the plan's language list ("en", "ja, en", ...).
	VocalLanguage string
	// FallbackLanguage is used when the plan names no language and the
	// lyrics have words. The release guesses it with py3langid; Light does
	// not, so this defaults to "en".
	FallbackLanguage string
}

func aceMetaText(v string) string {
	t := strings.TrimSpace(v)
	switch t {
	case "", "-1", "None", "none", "null", "N/A", "nan", "NaN":
		return "N/A"
	}
	return t
}

var aceSectionTag = regexp.MustCompile(`\[[^\]]*\]`)

// AceMusicDiTLanguage is the DiT's language line: "zxx" for lyrics with no
// words outside [section] tags, else the plan's first language code, else
// the fallback.
func AceMusicDiTLanguage(planned, lyrics, fallback string) string {
	words := strings.TrimSpace(aceSectionTag.ReplaceAllString(lyrics, " "))
	if words == "" {
		return "zxx"
	}
	first := strings.TrimSpace(strings.Split(planned, ",")[0])
	switch first {
	case "", "unknown", "und", "zxx", "None", "none", "null", "N/A":
	default:
		return first
	}
	if fallback == "" {
		return "en"
	}
	return fallback
}

// FormatAceMusicCondition returns the caption and lyrics prompts exactly as
// the release writes them.
func FormatAceMusicCondition(c AceMusicCondition) (prompt, lyric string) {
	ts := aceMetaText(c.TimeSignature)
	if ts != "N/A" {
		ts = strings.TrimSpace(strings.ReplaceAll(ts, "time signature", ""))
		if ts == "" {
			ts = "N/A"
		}
	}
	meta := "- bpm: " + aceMetaText(c.BPM) + "\n" +
		"- timesignature: " + ts + "\n" +
		"- keyscale: " + aceMetaText(c.KeyScale) + "\n" +
		"- duration: " + strconv.FormatInt(int64(math.Ceil(c.DurationSeconds)), 10) + " seconds\n"
	prompt = "# Instruction\n" + aceMusicTask + "\n\n# Caption\n" + c.Caption + "\n\n# Metas\n" + meta + "<|endoftext|>\n"
	lyric = "# Languages\n" + AceMusicDiTLanguage(c.VocalLanguage, c.Lyrics, c.FallbackLanguage) +
		"\n\n# Lyric\n" + c.Lyrics + "<|endoftext|>\n"
	return prompt, lyric
}

// AceMusicConditionIDs tokenizes both prompts as the DiT does: no special
// tokens added, truncated to 512 and 2048 tokens.
func AceMusicConditionIDs(tok tokenizer.Tokenizer, c AceMusicCondition) (prompt, lyric []int64) {
	p, l := FormatAceMusicCondition(c)
	return aceIDs(tok.Encode(p), aceMusicPromptLimit), aceIDs(tok.Encode(l), aceMusicLyricLimit)
}

func aceIDs(ids []int32, limit int) []int64 {
	if len(ids) > limit {
		ids = ids[:limit]
	}
	out := make([]int64, len(ids))
	for i, v := range ids {
		out[i] = int64(v)
	}
	return out
}

// EncodeCondition formats, tokenizes and encodes a condition with both text
// towers: the caption and lyrics hidden states the DiT attends to.
func (d *AceMusicDiT) EncodeCondition(tok tokenizer.Tokenizer, c AceMusicCondition) (prompt, lyric *tensor.Tensor, err error) {
	pi, li := AceMusicConditionIDs(tok, c)
	if prompt, err = d.EncodePrompt(pi); err != nil {
		return nil, nil, fmt.Errorf("ace music: caption: %w", err)
	}
	if lyric, err = d.EncodeLyrics(li); err != nil {
		return nil, nil, fmt.Errorf("ace music: lyrics: %w", err)
	}
	return prompt, lyric, nil
}

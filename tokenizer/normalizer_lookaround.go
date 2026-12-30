package tokenizer

import (
	"strings"
	"unicode"
)

// Replace normalizers whose Oniguruma patterns use look-around, which Go's
// RE2 lacks, written out by hand for the exact patterns that ship in
// tokenizer.json files (gradium/phonon-*: Pocket TTS's text preparation).
// Each function returns the input with every match replaced by content, as
// the tokenizers library's Replace does (left to right, non-overlapping).
var lookaroundReplacers = map[string]func(s, content string) string{
	// a colon with a space or an edge on one side, or ; ( ) → content
	`(?<!\S):|:(?!\S)|[;()]`: func(s, content string) string {
		r := []rune(s)
		var b strings.Builder
		for i, c := range r {
			switch {
			case c == ';' || c == '(' || c == ')':
				b.WriteString(content)
			case c == ':' && (i == 0 || unicode.IsSpace(r[i-1]) || i == len(r)-1 || unicode.IsSpace(r[i+1])):
				b.WriteString(content)
			default:
				b.WriteRune(c)
			}
		}
		return b.String()
	},
	// runs of spaces and punctuation (and $ not after a digit) right before
	// a . or , are dropped
	"(?:\\s|[!()*,\\-./:;<=>?\\[\\\\\\]^_`{|}~]|(?<![0-9])\\$)+(?=[.,])": func(s, content string) string {
		r := []rune(s)
		inSet := func(i int) bool {
			c := r[i]
			if unicode.IsSpace(c) || strings.ContainsRune("!()*,-./:;<=>?[\\]^_`{|}~", c) {
				return true
			}
			return c == '$' && (i == 0 || r[i-1] < '0' || r[i-1] > '9')
		}
		var b strings.Builder
		for i := 0; i < len(r); {
			if !inSet(i) {
				b.WriteRune(r[i])
				i++
				continue
			}
			j := i
			for j < len(r) && inSet(j) {
				j++
			}
			// The greedy run backs off to the last position followed by . or ,
			// (inside the run: neither ends one, both belong to the set).
			k := -1
			for p := j - 1; p > i; p-- {
				if r[p] == '.' || r[p] == ',' {
					k = p
					break
				}
			}
			if k < 0 {
				b.WriteRune(r[i])
				i++
				continue
			}
			b.WriteString(content)
			i = k
		}
		return b.String()
	},
	// a trailing ' after sentence or clause punctuation
	`(?<=[.!?,;])'$`: func(s, content string) string {
		r := []rune(s)
		if n := len(r); n >= 2 && r[n-1] == '\'' && strings.ContainsRune(".!?,;", r[n-2]) {
			return string(r[:n-1]) + content
		}
		return s
	},
	// end of text right after a letter or a digit
	`(?<=[\p{Alphabetic}\p{N}])$`: func(s, content string) string {
		r := []rune(s)
		if n := len(r); n > 0 && (unicode.IsLetter(r[n-1]) || unicode.Is(unicode.Other_Alphabetic, r[n-1]) || unicode.IsNumber(r[n-1])) {
			return s + content
		}
		return s
	},
	// Oniguruma's \s is Unicode white space (RE2's is ASCII)
	`\s+`: func(s, content string) string {
		var b strings.Builder
		space := false
		for _, c := range s {
			if unicode.IsSpace(c) {
				if !space {
					b.WriteString(content)
				}
				space = true
				continue
			}
			space = false
			b.WriteRune(c)
		}
		return b.String()
	},
}

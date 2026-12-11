package tokenizer

import (
	"strings"
	"unicode/utf8"
)

// ReplaceInvalidUTF8 replaces each maximal ill-formed subsequence of s
// with U+FFFD, as Python's bytes.decode("utf-8", errors="replace") does
// when HF tokenizers finish a byte-level decode (a transcript cut off in
// the middle of a character ends in one U+FFFD, not a raw lead byte).
// Unlike strings.ToValidUTF8, a run of several ill-formed sequences gives
// one U+FFFD each. Valid strings come back unchanged.
func ReplaceInvalidUTF8(s string) string {
	if utf8.ValidString(s) {
		return s
	}
	var b strings.Builder
	b.Grow(len(s) + 2)
	for i := 0; i < len(s); {
		r, n := utf8.DecodeRuneInString(s[i:])
		if r != utf8.RuneError || n > 1 {
			b.WriteString(s[i : i+n])
			i += n
			continue
		}
		b.WriteRune(utf8.RuneError)
		i += invalidPrefixLen(s[i:])
	}
	return b.String()
}

// invalidPrefixLen is the length of the maximal ill-formed subsequence at
// the start of s (Unicode 3.9, "U+FFFD substitution of maximal subparts"):
// a valid lead byte plus the continuation bytes that could still begin a
// well-formed sequence, else one byte.
func invalidPrefixLen(s string) int {
	c := s[0]
	var need int
	lo, hi := byte(0x80), byte(0xBF) // allowed range of the second byte
	switch {
	case c >= 0xC2 && c <= 0xDF:
		need = 1
	case c == 0xE0:
		need, lo = 2, 0xA0
	case c == 0xED:
		need, hi = 2, 0x9F
	case c >= 0xE1 && c <= 0xEF:
		need = 2
	case c == 0xF0:
		need, lo = 3, 0x90
	case c == 0xF4:
		need, hi = 3, 0x8F
	case c >= 0xF1 && c <= 0xF3:
		need = 3
	default:
		return 1
	}
	n := 1
	for k := 0; k < need && n < len(s); k++ {
		x := s[n]
		if k == 0 && (x < lo || x > hi) || k > 0 && (x < 0x80 || x > 0xBF) {
			break
		}
		n++
	}
	return n
}

package tokenizer

import (
	"slices"
	"strings"
	"sync"
	"unicode/utf8"
)

// Unicode canonical normalization (NFD and NFC) for tokenizer.json's "NFD"
// and "NFC" normalizers, from the tables in nfc_table.go (no
// golang.org/x/text): canonical decomposition, canonical ordering of
// combining marks, and canonical composition (UAX #15). Hangul syllables
// are handled algorithmically.

const (
	hangulSBase  = 0xAC00
	hangulLBase  = 0x1100
	hangulVBase  = 0x1161
	hangulTBase  = 0x11A7
	hangulLCount = 19
	hangulVCount = 21
	hangulTCount = 28
	hangulNCount = hangulVCount * hangulTCount
	hangulSCount = hangulLCount * hangulNCount
)

var (
	nfcOnce   sync.Once
	nfcDec    map[rune][]rune
	nfcClass  map[rune]uint8
	nfcPairs  map[[2]rune]rune
	nfcMinCan rune // smallest rune that decomposes or has a nonzero class
)

func nfcTables() {
	nfcOnce.Do(func() {
		d := []rune(nfcDecomp)
		nfcDec = make(map[rune][]rune, len(d)/3)
		nfcMinCan = utf8.MaxRune
		for i := 0; i < len(d); {
			r, n := d[i], int(d[i+1])
			nfcDec[r] = d[i+2 : i+2+n : i+2+n]
			nfcMinCan = min(nfcMinCan, r)
			i += 2 + n
		}
		c := []rune(nfcCCC)
		nfcClass = make(map[rune]uint8, len(c)/2)
		for i := 0; i+1 < len(c); i += 2 {
			nfcClass[c[i]] = uint8(c[i+1])
			nfcMinCan = min(nfcMinCan, c[i])
		}
		p := []rune(nfcComp)
		nfcPairs = make(map[[2]rune]rune, len(p)/3)
		for i := 0; i+2 < len(p); i += 3 {
			nfcPairs[[2]rune{p[i], p[i+1]}] = p[i+2]
		}
	})
}

// nfcStable reports whether s has no rune that normalization could touch
// (every rune below the first that decomposes or combines; ASCII and most
// Latin-1 text).
func nfcStable(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			for _, r := range s[i:] {
				if r >= nfcMinCan {
					return false
				}
			}
			return true
		}
	}
	return true
}

// nfdRunes returns the canonical decomposition of s, canonically ordered.
func nfdRunes(s string) []rune {
	out := make([]rune, 0, len(s))
	for _, r := range s {
		if r >= hangulSBase && r < hangulSBase+hangulSCount {
			si := r - hangulSBase
			out = append(out, hangulLBase+si/hangulNCount, hangulVBase+(si%hangulNCount)/hangulTCount)
			if t := si % hangulTCount; t != 0 {
				out = append(out, hangulTBase+t)
			}
			continue
		}
		if d, ok := nfcDec[r]; ok {
			out = append(out, d...)
			continue
		}
		out = append(out, r)
	}
	// Canonical ordering: a stable sort of each run of nonzero-class runes
	// by class.
	for i := 0; i < len(out); {
		if nfcClass[out[i]] == 0 {
			i++
			continue
		}
		j := i + 1
		for j < len(out) && nfcClass[out[j]] != 0 {
			j++
		}
		if j-i > 1 {
			slices.SortStableFunc(out[i:j], func(a, b rune) int { return int(nfcClass[a]) - int(nfcClass[b]) })
		}
		i = j
	}
	return out
}

// nfdString is Unicode NFD.
func nfdString(s string) string {
	nfcTables()
	if nfcStable(s) {
		return s
	}
	return string(nfdRunes(s))
}

// nfcCompose returns the primary composite of a and b, if there is one.
func nfcCompose(a, b rune) (rune, bool) {
	if a >= hangulLBase && a < hangulLBase+hangulLCount && b >= hangulVBase && b < hangulVBase+hangulVCount {
		return hangulSBase + ((a-hangulLBase)*hangulVCount+(b-hangulVBase))*hangulTCount, true
	}
	if a >= hangulSBase && a < hangulSBase+hangulSCount && (a-hangulSBase)%hangulTCount == 0 &&
		b > hangulTBase && b < hangulTBase+hangulTCount {
		return a + (b - hangulTBase), true
	}
	c, ok := nfcPairs[[2]rune{a, b}]
	return c, ok
}

// nfcString is Unicode NFC: canonical decomposition, then canonical
// composition, where a rune joins the last starter unless a rune between
// them has a class of zero or at least its own.
func nfcString(s string) string {
	nfcTables()
	if nfcStable(s) {
		return s
	}
	rs := nfdRunes(s)
	if len(rs) == 0 {
		return ""
	}
	out := make([]rune, 0, len(rs))
	starter := -1
	var last uint8 // class of the last rune appended after the starter
	for _, r := range rs {
		cc := nfcClass[r]
		if starter >= 0 {
			blocked := len(out)-1 > starter && (last == 0 || last >= cc)
			if !blocked {
				if c, ok := nfcCompose(out[starter], r); ok {
					out[starter] = c
					continue
				}
			}
		}
		if cc == 0 {
			starter = len(out)
		}
		out = append(out, r)
		last = cc
	}
	var sb strings.Builder
	sb.Grow(len(s))
	for _, r := range out {
		sb.WriteRune(r)
	}
	return sb.String()
}

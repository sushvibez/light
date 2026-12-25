package tokenizer

import (
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Precompiled is SentencePiece's precompiled character map (the
// "Precompiled" normalizer of tokenizer.json, e.g. nmt_nfkc): a darts-clone
// double-array trie over UTF-8 byte strings whose values index replacement
// strings. Normalize follows HF tokenizers: per grapheme cluster, a cluster
// shorter than 6 bytes is replaced whole when the trie matches a prefix of
// it (the shortest match), else each character is replaced on its own match.
//
// Grapheme clusters are approximated (a base character with its combining
// marks, ZWJ / ZWNJ, variation selectors and emoji modifiers; CR LF; Hangul
// jamo sequences; regional indicator pairs) rather than the full UAX #29.
type Precompiled struct {
	trie       []uint32
	normalized string
}

// NewPrecompiled parses the base64 precompiled_charsmap of tokenizer.json.
func NewPrecompiled(b64 string) (*Precompiled, error) {
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: precompiled_charsmap: %w", err)
	}
	if len(raw) < 4 {
		return nil, fmt.Errorf("tokenizer: precompiled_charsmap too short")
	}
	size := int(binary.LittleEndian.Uint32(raw))
	if size%4 != 0 || 4+size > len(raw) {
		return nil, fmt.Errorf("tokenizer: precompiled_charsmap trie size %d of %d bytes", size, len(raw))
	}
	p := &Precompiled{trie: make([]uint32, size/4), normalized: string(raw[4+size:])}
	for i := range p.trie {
		p.trie[i] = binary.LittleEndian.Uint32(raw[4+4*i:])
	}
	return p, nil
}

// transform returns the replacement of the shortest trie key that prefixes
// chunk.
func (p *Precompiled) transform(chunk string) (string, bool) {
	offset := func(u uint32) uint32 { return (u >> 10) << ((u & (1 << 9)) >> 6) }
	if len(p.trie) == 0 {
		return "", false
	}
	pos := offset(p.trie[0])
	for i := 0; i < len(chunk); i++ {
		c := chunk[i]
		if c == 0 {
			break
		}
		pos ^= uint32(c)
		if int(pos) >= len(p.trie) {
			return "", false
		}
		u := p.trie[pos]
		if u&((1<<31)|0xFF) != uint32(c) {
			return "", false
		}
		pos ^= offset(u)
		if (u>>8)&1 == 1 {
			if int(pos) >= len(p.trie) {
				return "", false
			}
			idx := int(p.trie[pos] & ((1 << 31) - 1))
			if idx > len(p.normalized) {
				return "", false
			}
			end := strings.IndexByte(p.normalized[idx:], 0)
			if end < 0 {
				end = len(p.normalized) - idx
			}
			return p.normalized[idx : idx+end], true
		}
	}
	return "", false
}

// Normalize applies the map to s.
func (p *Precompiled) Normalize(s string) string {
	var sb strings.Builder
	sb.Grow(len(s))
	for len(s) > 0 {
		n := graphemeLen(s)
		g := s[:n]
		s = s[n:]
		if len(g) < 6 {
			if norm, ok := p.transform(g); ok {
				sb.WriteString(norm)
				continue
			}
		}
		for i, r := range g {
			part := g[i : i+utf8.RuneLen(r)]
			if norm, ok := p.transform(part); ok {
				sb.WriteString(norm)
			} else {
				sb.WriteString(part)
			}
		}
	}
	return sb.String()
}

// graphemeLen is the byte length of the grapheme cluster at the start of s
// (see Precompiled for the approximation).
func graphemeLen(s string) int {
	r, n := utf8.DecodeRuneInString(s)
	if r == '\r' && len(s) > 1 && s[1] == '\n' {
		return 2
	}
	if r == '\r' || r == '\n' || (unicode.IsControl(r) && r != 0x200D) {
		return n
	}
	prev := r
	riPair := isRegionalIndicator(r)
	for n < len(s) {
		next, m := utf8.DecodeRuneInString(s[n:])
		switch {
		case graphemeExtend(next):
		case prev == 0x200D && unicode.Is(unicode.So, next): // ZWJ emoji sequence
		case riPair && isRegionalIndicator(next):
			riPair = false
		case hangulJoins(prev, next):
		default:
			return n
		}
		prev = next
		n += m
	}
	return n
}

func graphemeExtend(r rune) bool {
	return unicode.In(r, unicode.Mn, unicode.Me, unicode.Mc) || r == 0x200C || r == 0x200D ||
		(r >= 0xFF9E && r <= 0xFF9F) || (r >= 0x1F3FB && r <= 0x1F3FF) || (r >= 0xE0020 && r <= 0xE007F)
}

func isRegionalIndicator(r rune) bool { return r >= 0x1F1E6 && r <= 0x1F1FF }

// hangulJoins reports whether Hangul jamo / syllables prev and next form one
// cluster (L+L, L+V, L+LV, L+LVT, LV/V+V, LV/V+T, LVT/T+T).
func hangulJoins(prev, next rune) bool {
	isL := func(r rune) bool { return r >= 0x1100 && r <= 0x115F || r >= 0xA960 && r <= 0xA97C }
	isV := func(r rune) bool { return r >= 0x1160 && r <= 0x11A7 || r >= 0xD7B0 && r <= 0xD7C6 }
	isT := func(r rune) bool { return r >= 0x11A8 && r <= 0x11FF || r >= 0xD7CB && r <= 0xD7FB }
	isSyl := r2syl(next)
	lv := func(r rune) bool { return r >= 0xAC00 && r <= 0xD7A3 && (r-0xAC00)%28 == 0 }
	lvt := func(r rune) bool { return r >= 0xAC00 && r <= 0xD7A3 && (r-0xAC00)%28 != 0 }
	switch {
	case isL(prev):
		return isL(next) || isV(next) || isSyl
	case lv(prev) || isV(prev):
		return isV(next) || isT(next)
	case lvt(prev) || isT(prev):
		return isT(next)
	}
	return false
}

func r2syl(r rune) bool { return r >= 0xAC00 && r <= 0xD7A3 }

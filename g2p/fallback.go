package g2p

import (
	"strings"
)

// Out-of-vocabulary English words. misaki falls back to espeak-ng (and,
// without it, drops the word); Light has no espeak, so it first tries to
// split the word into two dictionary words (a compound) and otherwise
// spells it with letter-to-sound rules: common digraphs and vowel teams,
// magic e, soft c / g, primary stress on the first syllable (the second
// after a weak prefix, the one before -tion / -ic endings) and reduced
// vowels elsewhere. Good enough for names and rare words to come out
// pronounceable, not exact.

type seg struct {
	ph    string
	vowel bool // a syllable nucleus
	long  bool // a vowel that does not reduce when unstressed
}

func isVowelLetter(c byte) bool { return strings.IndexByte("aeiou", c) >= 0 }

// compound splits word into two known words.
func (l *lexicon) compound(word string) (string, bool) {
	best := ""
	bestScore := 0
	for k := 3; k <= len(word)-3; k++ {
		a, b := l.plain(word[:k]), l.plain(word[k:])
		if a == "" || b == "" {
			continue
		}
		score := min(k, len(word)-k)
		if score > bestScore {
			best = a + applyStress(b, -1)
			bestScore = score
		}
	}
	return best, best != ""
}

// plain returns the dictionary pronunciation of a lowercase word (DEFAULT
// for tagged entries).
func (l *lexicon) plain(w string) string {
	for _, d := range []map[string]entry{l.golds, l.silvers} {
		e, ok := d[w]
		if !ok {
			continue
		}
		if e.tags == nil {
			return e.ps
		}
		if p := e.tags["DEFAULT"]; p != nil {
			return *p
		}
	}
	return ""
}

// guess pronounces an out-of-vocabulary word.
func (l *lexicon) guess(word string) (string, bool) {
	w := strings.ToLower(strings.NewReplacer("’", "'", "‘", "'").Replace(word))
	poss := false
	if strings.HasSuffix(w, "'s") {
		w, poss = w[:len(w)-2], true
	}
	w = strings.ReplaceAll(w, "'", "")
	for i := 0; i < len(w); i++ {
		if w[i] < 'a' || w[i] > 'z' {
			return "", false
		}
	}
	if w == "" {
		return "", false
	}
	ps, ok := l.compound(w)
	if !ok {
		ps = letterToSound(w)
		if l.british {
			ps = toBritish(ps)
		}
	}
	if poss {
		ps = l.suffixS(ps)
	}
	return ps, ps != ""
}

var weakPrefixes = []string{"be", "de", "re", "con", "com", "ex", "pre", "pro", "a"}

func letterToSound(w string) string {
	segs := spell(w)
	var nuclei []int
	for i, s := range segs {
		if s.vowel {
			nuclei = append(nuclei, i)
		}
	}
	if len(nuclei) == 0 {
		var b strings.Builder
		for _, s := range segs {
			b.WriteString(s.ph)
		}
		return b.String()
	}
	stressed := 0
	if len(nuclei) > 1 {
		for _, p := range weakPrefixes {
			if strings.HasPrefix(w, p) && len(w) > len(p)+3 && !isVowelLetter(w[len(p)]) {
				stressed = 1
				break
			}
		}
		for _, suf := range []string{"tion", "sion", "ic", "ical", "ity", "ian"} {
			if strings.HasSuffix(w, suf) {
				n := 2
				if suf == "ity" || suf == "ical" {
					n = 3
				}
				stressed = max(0, len(nuclei)-n)
				break
			}
		}
	}
	var b strings.Builder
	for i, s := range segs {
		if !s.vowel {
			b.WriteString(s.ph)
			continue
		}
		if i == nuclei[stressed] {
			b.WriteRune(primary)
			b.WriteString(s.ph)
			continue
		}
		if !s.long {
			switch s.ph {
			case "æ", "ɛ", "ʌ", "ɑ", "ɔ":
				b.WriteString("ə")
				continue
			case "ɜɹ":
				b.WriteString("əɹ")
				continue
			}
		}
		b.WriteString(s.ph)
	}
	return b.String()
}

// spell maps letters to phoneme segments.
func spell(w string) []seg {
	var out []seg
	n := len(w)
	at := func(i int) byte {
		if i < 0 || i >= n {
			return 0
		}
		return w[i]
	}
	soft := func(c byte) bool { return c == 'e' || c == 'i' || c == 'y' }
	// magic e: vowel + one consonant + final e (or e + s / d).
	magic := func(i int) bool {
		c := at(i + 1)
		if c == 0 || isVowelLetter(c) || c == 'w' || c == 'x' || c == 'y' || at(i+2) != 'e' {
			return false
		}
		rest := w[i+3:]
		return rest == "" || rest == "s" || rest == "d"
	}
	vowelsBefore := func(i int) bool {
		for j := 0; j < i; j++ {
			if isVowelLetter(w[j]) || (w[j] == 'y' && j > 0) {
				return true
			}
		}
		return false
	}
	cons := func(ph string) { out = append(out, seg{ph: ph}) }
	vow := func(ph string, long bool) { out = append(out, seg{ph: ph, vowel: true, long: long}) }
	for i := 0; i < n; {
		rest := w[i:]
		c := w[i]
		next := at(i + 1)
		matched := true
		switch {
		// Endings.
		case strings.HasPrefix(rest, "tion"):
			cons("ʃ")
			vow("ə", false)
			cons("n")
			i += 4
		case strings.HasPrefix(rest, "sion"):
			if i > 0 && isVowelLetter(at(i-1)) {
				cons("ʒ")
			} else {
				cons("ʃ")
			}
			vow("ə", false)
			cons("n")
			i += 4
		case strings.HasPrefix(rest, "ture"):
			cons("ʧ")
			vow("əɹ", false)
			i += 4
		case strings.HasPrefix(rest, "cial") || strings.HasPrefix(rest, "tial"):
			cons("ʃ")
			vow("ə", false)
			cons("l")
			i += 4
		case rest == "le" && i > 0 && !isVowelLetter(at(i-1)):
			vow("ᵊ", false)
			cons("l")
			i += 2
		case rest == "ous" || rest == "ious":
			if c == 'i' {
				vow("i", false)
				i++
			}
			vow("ə", false)
			cons("s")
			i += 3
		case rest == "e" && vowelsBefore(i):
			i++ // silent final e
		case rest == "es" && i > 1 && vowelsBefore(i) && strings.IndexByte("sxzh", at(i-1)) < 0:
			cons("z")
			i += 2
		case rest == "ed" && i > 1 && vowelsBefore(i):
			switch at(i - 1) {
			case 't', 'd':
				vow("ᵻ", false)
				cons("d")
			case 'p', 'k', 's', 'f', 'x', 'h':
				cons("t")
			default:
				cons("d")
			}
			i += 2
		// Vowel teams.
		case strings.HasPrefix(rest, "eigh"):
			vow("A", true)
			i += 4
		case strings.HasPrefix(rest, "igh"):
			vow("I", true)
			i += 3
		case strings.HasPrefix(rest, "augh") || strings.HasPrefix(rest, "ough"):
			vow("ɔ", true)
			i += 4
		case strings.HasPrefix(rest, "air") || strings.HasPrefix(rest, "are") && i+3 == n:
			vow("ɛ", true)
			cons("ɹ")
			i += 3
		case strings.HasPrefix(rest, "ear"):
			vow("ɪ", true)
			cons("ɹ")
			i += 3
		case strings.HasPrefix(rest, "ee") || strings.HasPrefix(rest, "ea"):
			vow("i", true)
			i += 2
		case strings.HasPrefix(rest, "ie"):
			if i+2 == n {
				vow("i", true)
			} else {
				vow("i", true)
			}
			i += 2
		case strings.HasPrefix(rest, "ei") || strings.HasPrefix(rest, "ey") && i+2 < n:
			vow("A", true)
			i += 2
		case strings.HasPrefix(rest, "ey"):
			vow("i", false)
			i += 2
		case strings.HasPrefix(rest, "ai") || strings.HasPrefix(rest, "ay"):
			vow("A", true)
			i += 2
		case strings.HasPrefix(rest, "oa"):
			vow("O", true)
			i += 2
		case strings.HasPrefix(rest, "oo"):
			vow("u", true)
			i += 2
		case strings.HasPrefix(rest, "ou"):
			vow("W", true)
			i += 2
		case strings.HasPrefix(rest, "ow"):
			if i+2 == n {
				vow("O", true)
			} else {
				vow("W", true)
			}
			i += 2
		case strings.HasPrefix(rest, "oi") || strings.HasPrefix(rest, "oy"):
			vow("Y", true)
			i += 2
		case strings.HasPrefix(rest, "au") || strings.HasPrefix(rest, "aw"):
			vow("ɔ", true)
			i += 2
		case strings.HasPrefix(rest, "ew") || strings.HasPrefix(rest, "ui") || (strings.HasPrefix(rest, "ue") && i+2 == n):
			vow("u", true)
			i += 2
		case strings.HasPrefix(rest, "ar") && !isVowelLetter(at(i+2)):
			vow("ɑ", true)
			cons("ɹ")
			i += 2
		case strings.HasPrefix(rest, "or") && !isVowelLetter(at(i+2)):
			vow("ɔ", true)
			cons("ɹ")
			i += 2
		case (strings.HasPrefix(rest, "er") || strings.HasPrefix(rest, "ir") || strings.HasPrefix(rest, "ur")) && !isVowelLetter(at(i+2)):
			vow("ɜɹ", false)
			i += 2
		default:
			matched = false
		}
		if matched {
			continue
		}
		switch {
		case isVowelLetter(c):
			// Long in magic-e words and in an open first syllable (vowel,
			// one consonant, vowel: "robot", "kokoro").
			long := magic(i) || (!vowelsBefore(i) && next != 0 && !isVowelLetter(next) && next != 'x' &&
				next != 'r' && isVowelLetter(at(i+2)) && i+3 < n)
			switch c {
			case 'a':
				if long {
					vow("A", true)
				} else if i+1 == n {
					vow("ə", false)
				} else {
					vow("æ", false)
				}
			case 'e':
				if long || (i+1 == n && !vowelsBefore(i)) {
					vow("i", true)
				} else {
					vow("ɛ", false)
				}
			case 'i':
				if long {
					vow("I", true)
				} else if i+1 == n || (next != 0 && isVowelLetter(next)) {
					vow("i", true)
				} else {
					vow("ɪ", false)
				}
			case 'o':
				if long || i+1 == n || (next != 0 && isVowelLetter(next)) {
					vow("O", true)
				} else {
					vow("ɑ", false)
				}
			case 'u':
				if long || i+1 == n {
					vow("u", true)
				} else {
					vow("ʌ", false)
				}
			}
			i++
		case c == 'y':
			switch {
			case i == 0 || (next != 0 && isVowelLetter(next)):
				cons("j")
			case i+1 == n && !vowelsBefore(i):
				vow("I", true)
			case i+1 == n:
				vow("i", false)
			default:
				vow("ɪ", false)
			}
			i++
		default:
			i += consonant(w, i, &out, soft)
		}
	}
	return out
}

// consonant appends the consonant at w[i] (or a digraph starting there) and
// returns how many letters it used.
func consonant(w string, i int, out *[]seg, soft func(byte) bool) int {
	n := len(w)
	at := func(j int) byte {
		if j < 0 || j >= n {
			return 0
		}
		return w[j]
	}
	add := func(ph string) { *out = append(*out, seg{ph: ph}) }
	rest := w[i:]
	c, next := w[i], at(i+1)
	switch {
	case strings.HasPrefix(rest, "tch"):
		add("ʧ")
		return 3
	case strings.HasPrefix(rest, "sch"):
		add("sk")
		return 3
	case strings.HasPrefix(rest, "ch"):
		add("ʧ")
		return 2
	case strings.HasPrefix(rest, "sh"):
		add("ʃ")
		return 2
	case strings.HasPrefix(rest, "th"):
		add("θ")
		return 2
	case strings.HasPrefix(rest, "ph"):
		add("f")
		return 2
	case strings.HasPrefix(rest, "wh"):
		add("w")
		return 2
	case strings.HasPrefix(rest, "ck"):
		add("k")
		return 2
	case strings.HasPrefix(rest, "ng"):
		add("ŋ")
		return 2
	case strings.HasPrefix(rest, "nk"):
		add("ŋk")
		return 2
	case strings.HasPrefix(rest, "qu"):
		add("kw")
		return 2
	case strings.HasPrefix(rest, "dg"):
		add("ʤ")
		return 2
	case strings.HasPrefix(rest, "gh"):
		if i == 0 {
			add("ɡ")
		}
		return 2
	case i == 0 && (strings.HasPrefix(rest, "kn") || strings.HasPrefix(rest, "gn")):
		add("n")
		return 2
	case i == 0 && strings.HasPrefix(rest, "wr"):
		add("ɹ")
		return 2
	case i == 0 && strings.HasPrefix(rest, "ps"):
		add("s")
		return 2
	case rest == "mb":
		add("m")
		return 2
	case next == c && c != 'c':
		consonant(w[:i+1]+w[i+2:], i, out, soft)
		return 2
	}
	switch c {
	case 'c':
		if soft(next) {
			add("s")
		} else {
			add("k")
		}
		if next == 'c' {
			return 2
		}
	case 'g':
		if soft(next) && i+1 < n-1 {
			add("ʤ")
		} else {
			add("ɡ")
		}
	case 'j':
		add("ʤ")
	case 'q':
		add("k")
	case 'x':
		if i == 0 {
			add("z")
		} else {
			add("ks")
		}
	case 's':
		if i > 0 && isVowelLetter(at(i-1)) && isVowelLetter(next) {
			add("z")
		} else if i == n-1 && i > 0 && strings.IndexByte("bdgvmnlraeiouwy", at(i-1)) >= 0 {
			add("z")
		} else {
			add("s")
		}
	case 'r':
		add("ɹ")
	default:
		add(string(c))
	}
	return 1
}

// toBritish maps an American letter-to-sound guess onto misaki's British
// symbols: TRAP æ → a, GOAT O → Q, ᵻ → ɪ, flapped / glottal t → t, and the
// rhotic vowels non-rhotic (ɜɹ → ɜː, ɑɹ → ɑː, ɔɹ → ɔː, ɪɹ → ɪə, ɛɹ → ɛː,
// ʊɹ → ʊə, final əɹ → ə). An approximation, as the American rules are.
func toBritish(ps string) string {
	ps = strings.NewReplacer("ɜɹ", "ɜː", "ɑɹ", "ɑː", "ɔɹ", "ɔː", "ɪɹ", "ɪə", "ɛɹ", "ɛː", "ʊɹ", "ʊə",
		"æ", "a", "O", "Q", "ᵻ", "ɪ", "ɾ", "t", "ʔ", "t").Replace(ps)
	if strings.HasSuffix(ps, "əɹ") {
		ps = strings.TrimSuffix(ps, "ɹ")
	}
	return ps
}

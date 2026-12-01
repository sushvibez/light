package g2p

import (
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// This file ports misaki's en.Lexicon (misaki 0.9.4, American English):
// gold / silver dictionary lookup with part-of-speech variants, stress
// adjustment, -s / -ed / -ing stemming, spelled-out acronyms and numbers.

const (
	primary   = 'ˈ'
	secondary = 'ˌ'
)

var (
	vowels         = runeSet("AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ")
	consonants     = runeSet("bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ")
	usTaus         = runeSet("AIOWYiuæɑəɛɪɹʊʌ")
	diphthongs     = runeSet("AIOQWYʤʧ")
	puncts         = runeSet(";:,.!?—…\"“”")
	nonQuotePuncts = runeSet(";:,.!?—…")
	subtokenJunks  = runeSet("',-._‘’/")
	ordinals       = map[string]bool{"st": true, "nd": true, "rd": true, "th": true}
	addSymbols     = map[string]string{".": "dot", "/": "slash"}
	symbols        = map[string]string{"%": "percent", "&": "and", "+": "plus", "@": "at"}
	currencies     = map[string][2]string{"$": {"dollar", "cent"}, "£": {"pound", "pence"}, "€": {"euro", "cent"}}
)

func runeSet(s string) map[rune]bool {
	m := map[rune]bool{}
	for _, r := range s {
		m[r] = true
	}
	return m
}

func hasRune(s string, set map[rune]bool) bool {
	for _, r := range s {
		if set[r] {
			return true
		}
	}
	return false
}

func allRunes(s string, set map[rune]bool) bool {
	for _, r := range s {
		if !set[r] {
			return false
		}
	}
	return true
}

// isAlpha is Python's str.isalpha.
func isAlpha(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !unicode.IsLetter(r) {
			return false
		}
	}
	return true
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// lexiconOrd reports misaki's LEXICON_ORDS: ' - A-Z a-z.
func lexiconOrd(r rune) bool {
	return r == '\'' || r == '-' || (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z')
}

func allLexiconOrds(s string) bool {
	for _, r := range s {
		if !lexiconOrd(r) {
			return false
		}
	}
	return true
}

// none is Python's None for stress values.
var none = math.NaN()

func isNone(f float64) bool { return math.IsNaN(f) }

// applyStress is misaki's apply_stress.
func applyStress(ps string, stress float64) string {
	if isNone(stress) {
		return ps
	}
	hasP := strings.ContainsRune(ps, primary)
	hasS := strings.ContainsRune(ps, secondary)
	switch {
	case stress < -1:
		return strings.NewReplacer(string(primary), "", string(secondary), "").Replace(ps)
	case stress == -1 || ((stress == 0 || stress == -0.5) && hasP):
		return strings.ReplaceAll(strings.ReplaceAll(ps, string(secondary), ""), string(primary), string(secondary))
	case (stress == 0 || stress == 0.5 || stress == 1) && !hasP && !hasS:
		if !hasRune(ps, vowels) {
			return ps
		}
		return restress(string(secondary) + ps)
	case stress >= 1 && !hasP && hasS:
		return strings.ReplaceAll(ps, string(secondary), string(primary))
	case stress > 1 && !hasP && !hasS:
		if !hasRune(ps, vowels) {
			return ps
		}
		return restress(string(primary) + ps)
	}
	return ps
}

// restress moves each stress mark to just before the next vowel.
func restress(ps string) string {
	rs := []rune(ps)
	type item struct {
		key float64
		r   rune
	}
	items := make([]item, len(rs))
	for i, r := range rs {
		items[i] = item{float64(i), r}
		if r == primary || r == secondary {
			for j := i; j < len(rs); j++ {
				if vowels[rs[j]] {
					items[i].key = float64(j) - 0.5
					break
				}
			}
		}
	}
	sort.SliceStable(items, func(a, b int) bool {
		if items[a].key != items[b].key {
			return items[a].key < items[b].key
		}
		return items[a].r < items[b].r
	})
	var b strings.Builder
	for _, it := range items {
		b.WriteRune(it.r)
	}
	return b.String()
}

func stressWeight(ps string) int {
	n := 0
	for _, r := range ps {
		if diphthongs[r] {
			n += 2
		} else {
			n++
		}
	}
	return n
}

// tokenContext is misaki's TokenContext: whether the next word starts with
// a vowel (fv: -1 unknown, 0 no, 1 yes) and whether it is "to".
type tokenContext struct {
	fv       int
	futureTo bool
}

// lexicon is misaki's Lexicon for American English.
type lexicon struct {
	golds, silvers map[string]entry
	british        bool // misaki's British rules (gb dictionaries)
}

func (l *lexicon) gold(w string) (string, bool) {
	e, ok := l.golds[w]
	if !ok || e.tags != nil {
		return "", false
	}
	return e.ps, true
}

func parentTag(tag string) string {
	switch {
	case strings.HasPrefix(tag, "VB"):
		return "VERB"
	case strings.HasPrefix(tag, "NN"):
		return "NOUN"
	case strings.HasPrefix(tag, "ADV") || strings.HasPrefix(tag, "RB"):
		return "ADV"
	case strings.HasPrefix(tag, "ADJ") || strings.HasPrefix(tag, "JJ"):
		return "ADJ"
	}
	return tag
}

// res is a lookup result; ok false is Python's (None, None).
type res struct {
	ps     string
	rating int
	ok     bool
}

func (l *lexicon) getNNP(word string) res {
	var b strings.Builder
	for _, c := range word {
		if !unicode.IsLetter(c) {
			continue
		}
		p, ok := l.gold(string(unicode.ToUpper(c)))
		if !ok {
			return res{}
		}
		b.WriteString(p)
	}
	ps := applyStress(b.String(), 0)
	if i := strings.LastIndex(ps, string(secondary)); i >= 0 {
		ps = ps[:i] + string(primary) + ps[i+len(string(secondary)):]
	}
	return res{ps, 3, true}
}

var vsRe = regexp.MustCompile(`(?i)^vs\.?$`)

func (l *lexicon) specialCase(word, tag string, stress float64, ctx *tokenContext) res {
	switch {
	case tag == "ADD" && addSymbols[word] != "":
		return l.lookup(addSymbols[word], "", -0.5, ctx)
	case symbols[word] != "":
		return l.lookup(symbols[word], "", none, ctx)
	}
	if strings.Contains(strings.Trim(word, "."), ".") && isAlpha(strings.ReplaceAll(word, ".", "")) {
		longest := 0
		for _, p := range strings.Split(word, ".") {
			longest = max(longest, utf8.RuneCountInString(p))
		}
		if longest < 3 {
			return l.getNNP(word)
		}
	}
	switch {
	case word == "a" || word == "A":
		if tag == "DT" {
			return res{"ɐ", 4, true}
		}
		return res{"ˈA", 4, true}
	case word == "am" || word == "Am" || word == "AM":
		if strings.HasPrefix(tag, "NN") {
			return l.getNNP(word)
		} else if ctx.fv == -1 || word != "am" || (!isNone(stress) && stress > 0) {
			p, _ := l.gold("am")
			return res{p, 4, true}
		}
		return res{"ɐm", 4, true}
	case word == "an" || word == "An" || word == "AN":
		if word == "AN" && strings.HasPrefix(tag, "NN") {
			return l.getNNP(word)
		}
		return res{"ɐn", 4, true}
	case word == "I" && tag == "PRP":
		return res{string(secondary) + "I", 4, true}
	case (word == "by" || word == "By" || word == "BY") && parentTag(tag) == "ADV":
		return res{"bˈI", 4, true}
	case word == "to" || word == "To" || (word == "TO" && (tag == "TO" || tag == "IN")):
		switch ctx.fv {
		case -1:
			p, _ := l.gold("to")
			return res{p, 4, true}
		case 0:
			return res{"tə", 4, true}
		}
		return res{"tʊ", 4, true}
	case word == "in" || word == "In" || (word == "IN" && tag != "NNP"):
		s := ""
		if ctx.fv == -1 || tag != "IN" {
			s = string(primary)
		}
		return res{s + "ɪn", 4, true}
	case word == "the" || word == "The" || (word == "THE" && tag == "DT"):
		if ctx.fv == 1 {
			return res{"ði", 4, true}
		}
		return res{"ðə", 4, true}
	case tag == "IN" && vsRe.MatchString(word):
		return l.lookup("versus", "", none, ctx)
	case word == "used" || word == "Used" || word == "USED":
		e := l.golds["used"]
		key := "DEFAULT"
		if (tag == "VBD" || tag == "JJ") && ctx.futureTo {
			key = "VBD"
		}
		if p := e.tags[key]; p != nil {
			return res{*p, 4, true}
		}
	}
	return res{}
}

func (l *lexicon) isKnown(word, tag string) bool {
	if _, ok := l.golds[word]; ok {
		return true
	}
	if _, ok := l.silvers[word]; ok {
		return true
	}
	if symbols[word] != "" {
		return true
	}
	if !isAlpha(word) || !allLexiconOrds(word) {
		return false
	}
	if utf8.RuneCountInString(word) == 1 {
		return true
	}
	if word == strings.ToUpper(word) {
		if _, ok := l.golds[strings.ToLower(word)]; ok {
			return true
		}
	}
	_, n := utf8.DecodeRuneInString(word)
	return word[n:] == strings.ToUpper(word[n:])
}

func (l *lexicon) lookup(word, tag string, stress float64, ctx *tokenContext) res {
	isNNP := false
	if _, inGold := l.golds[word]; word == strings.ToUpper(word) && !inGold {
		word = strings.ToLower(word)
		isNNP = tag == "NNP"
	}
	e, found := l.golds[word]
	rating := 4
	if !found && !isNNP {
		e, found = l.silvers[word]
		rating = 3
	}
	ps, have := e.ps, found
	if found && e.tags != nil {
		t := tag
		if ctx != nil && ctx.fv == -1 && hasKey(e.tags, "None") {
			t = "None"
		} else if !hasKey(e.tags, t) {
			t = parentTag(t)
		}
		p, ok := e.tags[t]
		if !ok {
			p = e.tags["DEFAULT"]
		}
		have = p != nil
		if have {
			ps = *p
		}
	}
	if !have || (isNNP && !strings.ContainsRune(ps, primary)) {
		return l.getNNP(word)
	}
	return res{applyStress(ps, stress), rating, true}
}

func hasKey(m map[string]*string, k string) bool {
	_, ok := m[k]
	return ok
}

func lastRune(s string) rune {
	r, _ := utf8.DecodeLastRuneInString(s)
	return r
}

func (l *lexicon) suffixS(stem string) string {
	switch r := lastRune(stem); {
	case stem == "":
		return ""
	case strings.ContainsRune("ptkfθ", r):
		return stem + "s"
	case strings.ContainsRune("szʃʒʧʤ", r):
		if l.british {
			return stem + "ɪz"
		}
		return stem + "ᵻz"
	}
	return stem + "z"
}

func (l *lexicon) stemS(word, tag string, stress float64, ctx *tokenContext) res {
	n := len(word)
	if utf8.RuneCountInString(word) < 3 || !strings.HasSuffix(word, "s") {
		return res{}
	}
	var stem string
	switch {
	case !strings.HasSuffix(word, "ss") && l.isKnown(word[:n-1], tag):
		stem = word[:n-1]
	case (strings.HasSuffix(word, "'s") || (n > 4 && strings.HasSuffix(word, "es") && !strings.HasSuffix(word, "ies"))) && l.isKnown(word[:n-2], tag):
		stem = word[:n-2]
	case n > 4 && strings.HasSuffix(word, "ies") && l.isKnown(word[:n-3]+"y", tag):
		stem = word[:n-3] + "y"
	default:
		return res{}
	}
	r := l.lookup(stem, tag, stress, ctx)
	if !r.ok {
		return res{"", r.rating, false}
	}
	return res{l.suffixS(r.ps), r.rating, r.ps != ""}
}

func (l *lexicon) suffixEd(stem string) string {
	rs := []rune(stem)
	switch {
	case len(rs) == 0:
		return ""
	case strings.ContainsRune("pkfθʃsʧ", rs[len(rs)-1]):
		return stem + "t"
	case rs[len(rs)-1] == 'd':
		if l.british {
			return stem + "ɪd"
		}
		return stem + "ᵻd"
	case rs[len(rs)-1] != 't':
		return stem + "d"
	case l.british || len(rs) < 2:
		return stem + "ɪd"
	case usTaus[rs[len(rs)-2]]:
		return string(rs[:len(rs)-1]) + "ɾᵻd"
	}
	return stem + "ᵻd"
}

func (l *lexicon) stemEd(word, tag string, stress float64, ctx *tokenContext) res {
	n := len(word)
	if utf8.RuneCountInString(word) < 4 || !strings.HasSuffix(word, "d") {
		return res{}
	}
	var stem string
	switch {
	case !strings.HasSuffix(word, "dd") && l.isKnown(word[:n-1], tag):
		stem = word[:n-1]
	case n > 4 && strings.HasSuffix(word, "ed") && !strings.HasSuffix(word, "eed") && l.isKnown(word[:n-2], tag):
		stem = word[:n-2]
	default:
		return res{}
	}
	r := l.lookup(stem, tag, stress, ctx)
	if !r.ok {
		return res{}
	}
	return res{l.suffixEd(r.ps), r.rating, r.ps != ""}
}

func (l *lexicon) suffixIng(stem string) string {
	rs := []rune(stem)
	switch {
	case len(rs) == 0:
		return ""
	case l.british:
		if r := rs[len(rs)-1]; r == 'ə' || r == 'ː' {
			return "" // misaki leaves these to its fallback
		}
	case len(rs) > 1 && rs[len(rs)-1] == 't' && usTaus[rs[len(rs)-2]]:
		return string(rs[:len(rs)-1]) + "ɾɪŋ"
	}
	return stem + "ɪŋ"
}

var doubledIng = regexp.MustCompile(`(bbing|cching|dding|gging|kking|lling|mming|nning|pping|rring|ssing|tting|vving|xxing|zzing|cking)$`)

func (l *lexicon) stemIng(word, tag string, stress float64, ctx *tokenContext) res {
	n := len(word)
	if utf8.RuneCountInString(word) < 5 || !strings.HasSuffix(word, "ing") {
		return res{}
	}
	var stem string
	switch {
	case n > 5 && l.isKnown(word[:n-3], tag):
		stem = word[:n-3]
	case l.isKnown(word[:n-3]+"e", tag):
		stem = word[:n-3] + "e"
	case n > 5 && doubledIng.MatchString(word) && l.isKnown(word[:n-4], tag):
		stem = word[:n-4]
	default:
		return res{}
	}
	r := l.lookup(stem, tag, stress, ctx)
	if !r.ok {
		return res{}
	}
	return res{l.suffixIng(r.ps), r.rating, r.ps != ""}
}

func (l *lexicon) getWord(word, tag string, stress float64, ctx *tokenContext) res {
	if r := l.specialCase(word, tag, stress, ctx); r.ok {
		return r
	}
	wl := strings.ToLower(word)
	_, inGold := l.golds[word]
	_, inSilver := l.silvers[word]
	_, n := utf8.DecodeRuneInString(word)
	if utf8.RuneCountInString(word) > 1 && isAlpha(strings.ReplaceAll(word, "'", "")) && word != wl &&
		(tag != "NNP" || utf8.RuneCountInString(word) > 7) && !inGold && !inSilver &&
		(word == strings.ToUpper(word) || word[n:] == strings.ToLower(word[n:])) {
		_, g := l.golds[wl]
		_, s := l.silvers[wl]
		if g || s || l.stemS(wl, tag, stress, ctx).ok || l.stemEd(wl, tag, stress, ctx).ok || l.stemIng(wl, tag, stress, ctx).ok {
			word = wl
		}
	}
	switch {
	case l.isKnown(word, tag):
		return l.lookup(word, tag, stress, ctx)
	case strings.HasSuffix(word, "s'") && l.isKnown(word[:len(word)-2]+"'s", tag):
		return l.lookup(word[:len(word)-2]+"'s", tag, stress, ctx)
	case strings.HasSuffix(word, "'") && l.isKnown(word[:len(word)-1], tag):
		return l.lookup(word[:len(word)-1], tag, stress, ctx)
	}
	if r := l.stemS(word, tag, stress, ctx); r.ok {
		return r
	}
	if r := l.stemEd(word, tag, stress, ctx); r.ok {
		return r
	}
	s := stress
	if isNone(s) {
		s = 0.5
	}
	if r := l.stemIng(word, tag, s, ctx); r.ok {
		return r
	}
	return res{}
}

func isCurrency(word string) bool {
	if !strings.Contains(word, ".") {
		return true
	}
	if strings.Count(word, ".") > 1 {
		return false
	}
	_, cents, _ := strings.Cut(word, ".")
	return utf8.RuneCountInString(cents) < 3
}

var (
	numSuffixRe = regexp.MustCompile(`[a-z']+$`)
	nonLetterRe = regexp.MustCompile(`[^a-z]+`)
)

func (l *lexicon) getNumber(word, currency string, isHead bool) res {
	suffix := numSuffixRe.FindString(word)
	word = word[:len(word)-len(suffix)]
	var result []res
	if strings.HasPrefix(word, "-") {
		result = append(result, l.lookup("minus", "", none, nil))
		word = word[1:]
	}
	extend := func(num string, escape bool) {
		if !escape {
			n, _ := strconv.ParseInt(num, 10, 64)
			num = cardinal(n)
		}
		for _, w := range nonLetterRe.Split(num, -1) {
			if w == "" || w == "and" {
				continue
			}
			st := none
			if w == "point" {
				st = -2
			}
			result = append(result, l.lookup(w, "", st, nil))
		}
	}
	digitsEach := func(num string) {
		for _, c := range num {
			extend(string(c), false)
		}
	}
	_, isCur := currencies[currency]
	switch {
	case isDigits(word) && ordinals[suffix]:
		n, _ := strconv.ParseInt(word, 10, 64)
		extend(ordinal(n), true)
	case len(result) == 0 && len(word) == 4 && !isCur && isDigits(word):
		n, _ := strconv.ParseInt(word, 10, 64)
		extend(year(n), true)
	case !isHead && !strings.Contains(word, "."):
		num := strings.ReplaceAll(word, ",", "")
		switch {
		case num == "":
		case num[0] == '0' || len(num) > 3:
			digitsEach(num)
		case len(num) == 3 && !strings.HasSuffix(num, "00"):
			extend(num[:1], false)
			if num[1] == '0' {
				result = append(result, l.lookup("O", "", -2, nil))
				extend(num[2:], false)
			} else {
				extend(num[1:], false)
			}
		default:
			extend(num, false)
		}
	case strings.Count(word, ".") > 1 || !isHead:
		for _, num := range strings.Split(strings.ReplaceAll(word, ",", ""), ".") {
			switch {
			case num == "":
			case num[0] == '0' || (len(num) != 2 && strings.Trim(num[1:], "0") != ""):
				digitsEach(num)
			default:
				extend(num, false)
			}
		}
	case isCur && isCurrency(word):
		units := currencies[currency]
		type pair struct {
			n    int64
			unit string
		}
		var pairs []pair
		for i, num := range strings.Split(strings.ReplaceAll(word, ",", ""), ".") {
			if i >= 2 {
				break
			}
			n, _ := strconv.ParseInt(num, 10, 64)
			pairs = append(pairs, pair{n, units[i]})
		}
		if len(pairs) > 1 {
			if pairs[1].n == 0 {
				pairs = pairs[:1]
			} else if pairs[0].n == 0 {
				pairs = pairs[1:]
			}
		}
		for i, p := range pairs {
			if i > 0 {
				result = append(result, l.lookup("and", "", none, nil))
			}
			extend(strconv.FormatInt(p.n, 10), false)
			if (p.n != 1 && p.n != -1) && p.unit != "pence" {
				result = append(result, l.stemS(p.unit+"s", "", none, nil))
			} else {
				result = append(result, l.lookup(p.unit, "", none, nil))
			}
		}
	default:
		var text string
		switch {
		case isDigits(word):
			n, _ := strconv.ParseInt(word, 10, 64)
			text = cardinal(n)
		case !strings.Contains(word, "."):
			n, _ := strconv.ParseInt(strings.ReplaceAll(word, ",", ""), 10, 64)
			if ordinals[suffix] {
				text = ordinal(n)
			} else {
				text = cardinal(n)
			}
		default:
			w := strings.ReplaceAll(word, ",", "")
			if strings.HasPrefix(w, ".") {
				text = "point"
				for _, c := range w[1:] {
					text += " " + ones[c-'0']
				}
			} else {
				text = decimal(w)
			}
		}
		extend(text, true)
	}
	if len(result) == 0 {
		return res{}
	}
	parts := make([]string, 0, len(result))
	rating := 5
	for _, r := range result {
		parts = append(parts, r.ps)
		if r.rating < rating {
			rating = r.rating
		}
	}
	out := strings.Join(parts, " ")
	switch suffix {
	case "s", "'s":
		out = l.suffixS(out)
	case "ed", "'d":
		out = l.suffixEd(out)
	case "ing":
		out = l.suffixIng(out)
	}
	return res{out, rating, true}
}

func (l *lexicon) appendCurrency(ps, currency string) string {
	u, ok := currencies[currency]
	if !ok {
		return ps
	}
	if r := l.stemS(u[0]+"s", "", none, nil); r.ok {
		return ps + " " + r.ps
	}
	return ps
}

func isNumber(word string, isHead bool) bool {
	digit := false
	for _, c := range word {
		if c >= '0' && c <= '9' {
			digit = true
			break
		}
	}
	if !digit {
		return false
	}
	for _, s := range []string{"ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s"} {
		if strings.HasSuffix(word, s) {
			word = word[:len(word)-len(s)]
			break
		}
	}
	for i, c := range word {
		if !(c >= '0' && c <= '9') && c != ',' && c != '.' && !(isHead && i == 0 && c == '-') {
			return false
		}
	}
	return true
}

// call is Lexicon.__call__ on one (possibly merged) token.
func (l *lexicon) call(tk *mtoken, ctx *tokenContext) res {
	word := tk.text
	if tk.alias != nil {
		word = *tk.alias
	}
	word = strings.NewReplacer("‘", "'", "’", "'").Replace(word)
	stress := none
	if word != strings.ToLower(word) {
		stress = 0.5
		if word == strings.ToUpper(word) {
			stress = 2
		}
	}
	if r := l.getWord(word, tk.tag, stress, ctx); r.ok {
		return res{applyStress(l.appendCurrency(r.ps, tk.currency), tk.stress), r.rating, true}
	}
	if isNumber(word, tk.isHead) {
		r := l.getNumber(word, tk.currency, tk.isHead)
		if !r.ok {
			return r
		}
		return res{applyStress(r.ps, tk.stress), r.rating, true}
	}
	return res{}
}

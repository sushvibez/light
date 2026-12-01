// Package g2p turns English text into the phoneme strings Kokoro speaks:
// a pure-Go port of misaki's English G2P (hexgrad/misaki, Apache-2.0),
// American English.
//
// misaki looks words up in its gold and silver dictionaries (with
// part-of-speech variants, -s / -ed / -ing stemming and stress rules),
// spells numbers, currency and acronyms, and handles punctuation; Light
// ports that logic and fetches the dictionaries at run time (LexiconDir).
// Two parts differ:
//
//   - misaki tokenizes and tags with spaCy (en_core_web_sm). Light splits
//     punctuation off whitespace-separated words itself and assigns
//     part-of-speech tags with a few context rules (determiner → noun,
//     "to" / modal / pronoun → verb, noun → verb, capitalized mid-sentence
//     → proper noun; otherwise none, so the dictionary's DEFAULT reading).
//     Words whose entry depends on the tag (read, live, record, close …)
//     can come out in the other reading.
//   - misaki's last resort for unknown words is espeak-ng; Light uses a
//     compound split or letter-to-sound rules (fallback.go).
//
// Long text is split for Kokoro's 510-phoneme limit as KPipeline does:
// at sentence punctuation, then clause punctuation, then commas.
package g2p

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// mtoken is misaki's MToken (with its "_" extension fields inlined).
type mtoken struct {
	text, tag, ws string
	ps            string
	hasPS         bool
	rating        int
	stress        float64
	currency      string
	prespace      bool
	isHead        bool
	alias         *string
}

func (t *mtoken) setPS(ps string, rating int) {
	t.ps, t.hasPS, t.rating = ps, true, rating
}

// G2P is the English grapheme-to-phoneme converter.
type G2P struct {
	lex lexicon
	// Fallback pronounces words the dictionaries lack (letter-to-sound
	// rules); without it they are dropped, as misaki does without espeak.
	Fallback bool
}

type dialect struct {
	once   sync.Once
	loaded *G2P
	err    error
}

var dialects [2]dialect // American, British

// NewEnglish loads (downloading once) misaki's American English
// dictionaries. The result is shared and safe for concurrent use.
func NewEnglish() (*G2P, error) { return newEnglish(false) }

// NewBritish is NewEnglish for British English (Kokoro's b* voices): misaki's
// gb dictionaries (RP vowels: ɒ, Q, ː, non-rhotic) and its British rules
// (-s / -ed as ɪz / ɪd, no flapped t; -ing after ə / ː left to the fallback).
// Letter-to-sound guesses for unknown words are mapped from the American
// rules to the British symbols (approximate, as the American ones are).
func NewBritish() (*G2P, error) { return newEnglish(true) }

func newEnglish(british bool) (*G2P, error) {
	d := &dialects[0]
	pre := "us"
	if british {
		d, pre = &dialects[1], "gb"
	}
	d.once.Do(func() {
		var paths [2]string
		for i, name := range []string{pre + "_gold.json", pre + "_silver.json"} {
			if paths[i], d.err = lexiconFile(name); d.err != nil {
				return
			}
		}
		g := &G2P{Fallback: true}
		g.lex.british = british
		if g.lex.golds, d.err = loadDict(paths[0]); d.err != nil {
			return
		}
		if g.lex.silvers, d.err = loadDict(paths[1]); d.err != nil {
			return
		}
		d.loaded = g
	})
	if d.err != nil {
		return nil, d.err
	}
	g := *d.loaded
	return &g, nil
}

// ---------------------------------------------------------------------------
// Tokenizer (in place of spaCy's)

var (
	chunkRe = regexp.MustCompile(`\S+\s*`)
	linkRe  = regexp.MustCompile(`\[([^\]]+)\]\(([^\)]*)\)`)
)

const (
	prefixPunct = "\"“‘([{¿¡$£€#*"
	suffixPunct = "\"”’)]},;:!?…%*"
)

// split breaks one whitespace-free chunk into tokens: leading and trailing
// punctuation, dashes and ellipses inside.
func (g *G2P) split(chunk string) []string {
	var pre, suf []string
	for chunk != "" {
		r, n := utf8.DecodeRuneInString(chunk)
		if !strings.ContainsRune(prefixPunct, r) {
			break
		}
		pre = append(pre, chunk[:n])
		chunk = chunk[n:]
	}
	for chunk != "" {
		if strings.HasSuffix(chunk, "...") {
			suf = append([]string{"..."}, suf...)
			chunk = chunk[:len(chunk)-3]
			continue
		}
		r, n := utf8.DecodeLastRuneInString(chunk)
		if r == '.' {
			body := chunk[:len(chunk)-1]
			_, known := g.lex.golds[chunk]
			if known || (strings.Contains(body, ".") && isAlpha(strings.ReplaceAll(body, ".", ""))) {
				break
			}
		} else if !strings.ContainsRune(suffixPunct, r) {
			break
		}
		suf = append([]string{chunk[len(chunk)-n:]}, suf...)
		chunk = chunk[:len(chunk)-n]
	}
	var mid []string
	for chunk != "" {
		i := strings.IndexAny(chunk, "—–…")
		if j := strings.Index(chunk, "--"); j >= 0 && (i < 0 || j < i) {
			if j > 0 {
				mid = append(mid, chunk[:j])
			}
			mid = append(mid, "—")
			chunk = chunk[j+2:]
			continue
		}
		if i < 0 {
			mid = append(mid, chunk)
			break
		}
		_, n := utf8.DecodeRuneInString(chunk[i:])
		if i > 0 {
			mid = append(mid, chunk[:i])
		}
		mid = append(mid, chunk[i:i+n])
		chunk = chunk[i+n:]
	}
	return append(append(pre, mid...), suf...)
}

var (
	determiners = setOf("a an the this that these those my your his her its our their some any no every each either neither another")
	possessives = setOf("my your his her its our their")
	preps       = setOf("in on at by for with about against between into through during before after above below from up down of off over under than as since until while because if although though whether like near")
	pronouns    = setOf("i you he she it we they me him us them")
	modals      = setOf("can could may might must shall should will would")
	haves       = setOf("have has had having")
	bes         = setOf("is are was were be been being am isn't aren't wasn't weren't")
	thirdPerson = setOf("he she it")
)

func setOf(s string) map[string]bool {
	m := map[string]bool{}
	for _, w := range strings.Fields(s) {
		m[w] = true
	}
	return m
}

func punctTag(t string, prevWS bool) (string, bool) {
	switch t {
	case ".", "!", "?", "...", "…", "?!", "!?":
		return ".", true
	case ",":
		return ",", true
	case ";", ":", "—", "–", "--":
		return ":", true
	case "-": // spaCy tags a lone hyphen HYPH: misaki then drops it
		return "HYPH", true
	case "“", "‘":
		return "``", true
	case "”", "’":
		return "''", true
	case "\"":
		if prevWS {
			return "``", true
		}
		return "''", true
	case "(", "[", "{":
		return "-LRB-", true
	case ")", "]", "}":
		return "-RRB-", true
	case "$", "£", "€", "#":
		return "$", true
	case "*":
		return "NFP", true
	}
	return "", false
}

// hasVariants reports whether a word's dictionary entry depends on its tag.
func (g *G2P) hasVariants(w string) bool {
	if e, ok := g.lex.golds[w]; ok {
		return e.tags != nil
	}
	e, ok := g.lex.silvers[w]
	return ok && e.tags != nil
}

// tagTokens assigns Penn Treebank tags with context rules.
func (g *G2P) tagTokens(toks []*mtoken) {
	for i, t := range toks {
		prevWS := i == 0 || toks[i-1].ws != "" || toks[i-1].tag == "-LRB-" || toks[i-1].tag == "``"
		if tg, ok := punctTag(t.text, prevWS); ok {
			t.tag = tg
			continue
		}
		w := strings.ToLower(t.text)
		prev, prevTag := "", ""
		if i > 0 {
			prev, prevTag = strings.ToLower(toks[i-1].text), toks[i-1].tag
		}
		start := i == 0 || prevTag == "." || prevTag == "``" || prevTag == ":"
		first, _ := utf8.DecodeRuneInString(t.text)
		switch {
		case isNumber(t.text, true) || isDigits(strings.TrimRight(t.text, "stndrh")):
			t.tag = "CD"
		case t.text == "I":
			t.tag = "PRP"
		case w == "to":
			t.tag = "TO"
		case (w == "a" && t.text == "a") || (t.text == "A" && start):
			t.tag = "DT"
		case t.text == "A":
			t.tag = "NNP"
		case w == "that":
			// A determiner (stressed) at a sentence start or after a verb
			// or preposition; otherwise a conjunction or relative pronoun.
			if start || prevTag == "IN" || strings.HasPrefix(prevTag, "VB") {
				t.tag = "DT"
			} else {
				t.tag = "IN"
			}
		case determiners[w]:
			t.tag = "DT"
			if possessives[w] {
				t.tag = "PRP$"
			}
		case modals[w]:
			t.tag = "MD"
		case pronouns[w]:
			t.tag = "PRP"
		case preps[w]:
			t.tag = "IN"
		case bes[w]:
			t.tag = "VBZ"
			if w == "am" || w == "are" {
				t.tag = "VBP"
			}
		case !start && unicode.IsUpper(first) && w != "i":
			t.tag = "NNP"
		case len(t.text) > 1 && t.text == strings.ToUpper(t.text) && isAlpha(t.text):
			t.tag = "NNP"
		case prevTag == "TO" || prevTag == "MD" || prev == "do" || prev == "does" || prev == "did" ||
			prev == "don't" || prev == "doesn't" || prev == "didn't" || prev == "let's":
			t.tag = "VB"
		case haves[prev] || (bes[prev] && strings.HasSuffix(w, "ed")):
			t.tag = "VBN"
		case prevTag == "PRP" && !strings.HasSuffix(w, "ly"):
			switch {
			case strings.HasSuffix(w, "ed"):
				t.tag = "VBD"
			case thirdPerson[prev]:
				t.tag = "VBZ"
			default:
				t.tag = "VBP"
			}
		case (prevTag == "NN" || prevTag == "NNP") && g.hasVariants(w):
			// After a noun, a word with several readings is most likely the
			// verb (in the past tense when that is ambiguous).
			t.tag = "VBD"
		case g.hasVariants(w) && i+1 < len(toks) && (determiners[strings.ToLower(toks[i+1].text)] && strings.ToLower(toks[i+1].text) != "that"):
			// A word with several readings right before a determiner takes
			// an object: the verb ("record the meeting").
			t.tag = "VB"
		case prevTag == "NN" && !strings.HasSuffix(w, "ly"):
			t.tag = "NN" // the noun phrase goes on ("the old man")
		case prevTag == "DT" || prevTag == "PRP$" || prevTag == "JJ":
			t.tag = "NN"
		case strings.HasSuffix(w, "ly"):
			t.tag = "RB"
		case strings.HasSuffix(w, "ing"):
			t.tag = "VBG"
		case strings.HasSuffix(w, "ed"):
			t.tag = "VBD"
		default:
			t.tag = "" // unknown: dictionary entries use their DEFAULT reading
		}
	}
}

// feature is a [text](feature) annotation: /phonemes/ replaces the words'
// pronunciation; a number sets their stress (misaki's syntax).
type feature struct {
	ps     string
	hasPS  bool
	stress float64
}

func parseFeature(f string) (feature, bool) {
	switch {
	case len(f) > 1 && f[0] == '/' && f[len(f)-1] == '/':
		return feature{ps: strings.Trim(f, "/"), hasPS: true, stress: none}, true
	case f == "0.5" || f == "+0.5":
		return feature{stress: 0.5}, true
	case f == "-0.5":
		return feature{stress: -0.5}, true
	}
	if n, err := strconv.Atoi(strings.TrimPrefix(f, "+")); err == nil {
		return feature{stress: float64(n)}, true
	}
	return feature{}, false
}

// tokenize splits text into tagged tokens.
func (g *G2P) tokenize(text string) []*mtoken {
	type span struct {
		start, end int
		f          feature
	}
	var spans []span
	var b strings.Builder
	last := 0
	for _, m := range linkRe.FindAllStringSubmatchIndex(text, -1) {
		b.WriteString(text[last:m[0]])
		start := b.Len()
		b.WriteString(text[m[2]:m[3]])
		if f, ok := parseFeature(text[m[4]:m[5]]); ok {
			spans = append(spans, span{start, b.Len(), f})
		}
		last = m[1]
	}
	b.WriteString(text[last:])
	text = strings.TrimLeftFunc(b.String(), unicode.IsSpace)
	shift := b.Len() - len(text)
	var toks []*mtoken
	for _, loc := range chunkRe.FindAllStringIndex(text, -1) {
		chunk := text[loc[0]:loc[1]]
		word := strings.TrimRightFunc(chunk, unicode.IsSpace)
		ws := ""
		if len(word) < len(chunk) {
			ws = " "
		}
		var f *feature
		for i := range spans {
			if s := spans[i]; loc[0]+shift >= s.start && loc[0]+shift < s.end {
				f = &spans[i].f
			}
		}
		parts := g.split(word)
		for i, p := range parts {
			t := &mtoken{text: p, stress: none, isHead: true}
			if i == len(parts)-1 {
				t.ws = ws
			}
			if f != nil {
				if f.hasPS {
					if i == 0 && (len(toks) == 0 || toks[len(toks)-1].ws != "" || !toks[len(toks)-1].hasPS) {
						t.setPS(f.ps, 5)
					} else {
						t.setPS("", 5)
					}
				} else {
					t.stress = f.stress
				}
			}
			toks = append(toks, t)
		}
	}
	g.tagTokens(toks)
	return toks
}

// subtokenize is misaki's subtokenize regex
//
//	^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|
//	\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|
//	[^-_\p{L}'‘’\d]|['‘’]+$
//
// as a scanner (Go's regexp has no lookahead).
func subtokenize(word string) []string {
	r := []rune(word)
	n := len(r)
	isQ := func(i int) bool { return i < n && (r[i] == '\'' || r[i] == '‘' || r[i] == '’') }
	isL := func(i int) bool { return i < n && unicode.IsLetter(r[i]) }
	isLu := func(i int) bool { return i < n && unicode.IsUpper(r[i]) }
	isLl := func(i int) bool { return i < n && unicode.IsLower(r[i]) }
	isD := func(i int) bool { return i < n && unicode.IsDigit(r[i]) }
	isSep := func(i int) bool { return i < n && (r[i] == ',' || r[i] == '.') }
	numUnit := func(p int) int {
		switch {
		case isD(p) && isSep(p+1) && isD(p+2):
			return p + 3
		case isD(p) && isD(p+1):
			return p + 2
		case isSep(p) && isD(p+1):
			return p + 2
		case isD(p):
			return p + 1
		}
		return -1
	}
	match := func(i int) int {
		// ^['‘’]+
		if i == 0 && isQ(0) {
			j := 0
			for isQ(j) {
				j++
			}
			return j
		}
		// \p{Lu}(?=\p{Lu}\p{Ll})
		if isLu(i) && isLu(i+1) && isLl(i+2) {
			return i + 1
		}
		// (?:^-)?(?:\d?[,.]?\d)+
		p := i
		if i == 0 && i < n && r[i] == '-' && numUnit(1) > 0 {
			p = 1
		}
		if e := numUnit(p); e > 0 {
			for {
				nx := numUnit(e)
				if nx < 0 {
					break
				}
				e = nx
			}
			return e
		}
		// [-_]+
		if i < n && (r[i] == '-' || r[i] == '_') {
			j := i
			for j < n && (r[j] == '-' || r[j] == '_') {
				j++
			}
			return j
		}
		// ['‘’]{2,}
		if isQ(i) && isQ(i+1) {
			j := i
			for isQ(j) {
				j++
			}
			return j
		}
		// \p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})
		for a := i; ; a++ {
			for b := a; ; b += 2 {
				if isLl(b) && isLu(b+1) {
					return b + 1
				}
				if !(isQ(b) && isL(b+1)) {
					break
				}
			}
			if !isL(a) {
				break
			}
		}
		// \p{L}+(?:['‘’]\p{L})*
		if isL(i) {
			j := i
			for isL(j) {
				j++
			}
			for isQ(j) && isL(j+1) {
				j += 2
				for isL(j) {
					j++
				}
			}
			return j
		}
		// [^-_\p{L}'‘’\d]
		if i < n && r[i] != '-' && r[i] != '_' && !isL(i) && !isQ(i) && !isD(i) {
			return i + 1
		}
		// ['‘’]+$
		if isQ(i) {
			j := i
			for isQ(j) {
				j++
			}
			if j == n {
				return j
			}
		}
		return -1
	}
	var out []string
	for i := 0; i < n; {
		e := match(i)
		if e <= i {
			i++
			continue
		}
		out = append(out, string(r[i:e]))
		i = e
	}
	return out
}

// ---------------------------------------------------------------------------
// misaki's G2P.__call__

var punctTags = map[string]bool{".": true, ",": true, "-LRB-": true, "-RRB-": true, "``": true, `""`: true, "''": true, ":": true, "$": true, "#": true, "NFP": true}

var punctTagPhonemes = map[string]string{"-LRB-": "(", "-RRB-": ")", "``": "“", `""`: "”", "''": "”"}

// word is one retokenized item: a single token or a group of subtokens
// written without spaces between them.
type word struct {
	tok   *mtoken
	group []*mtoken
}

func (g *G2P) retokenize(tokens []*mtoken) []word {
	var words []word
	currency := ""
	for i, token := range tokens {
		var tks []*mtoken
		if token.alias == nil && !token.hasPS {
			for _, s := range subtokenize(token.text) {
				tks = append(tks, &mtoken{text: s, tag: token.tag, stress: token.stress, isHead: true})
			}
			if len(tks) == 0 {
				tks = []*mtoken{{text: token.text, tag: token.tag, stress: token.stress, isHead: true}}
			}
		} else {
			tks = []*mtoken{token}
		}
		tks[len(tks)-1].ws = token.ws
		for j, tk := range tks {
			switch {
			case tk.alias != nil || tk.hasPS:
			case tk.tag == "$" && currencies[tk.text] != [2]string{}:
				currency = tk.text
				tk.setPS("", 4)
			case tk.tag == ":" && (tk.text == "-" || tk.text == "–"):
				tk.setPS("—", 3)
			case punctTags[tk.tag] && !allASCIILetters(tk.text):
				ps, ok := punctTagPhonemes[tk.tag]
				if !ok {
					var b strings.Builder
					for _, c := range tk.text {
						if puncts[c] {
							b.WriteRune(c)
						}
					}
					ps = b.String()
				}
				tk.setPS(ps, 4)
			case currency != "":
				if tk.tag != "CD" {
					currency = ""
				} else if j+1 == len(tks) && (i+1 == len(tokens) || tokens[i+1].tag != "CD") {
					tk.currency = currency
				}
			case 0 < j && j < len(tks)-1 && tk.text == "2" && isAlpha(lastRuneStr(tks[j-1].text)+firstRuneStr(tks[j+1].text)):
				to := "to"
				tk.alias = &to
			}
			if tk.alias != nil || tk.hasPS {
				words = append(words, word{tok: tk})
			} else if n := len(words); n > 0 && words[n-1].group != nil && words[n-1].group[len(words[n-1].group)-1].ws == "" {
				tk.isHead = false
				words[n-1].group = append(words[n-1].group, tk)
			} else if tk.ws != "" {
				words = append(words, word{tok: tk})
			} else {
				words = append(words, word{group: []*mtoken{tk}})
			}
		}
	}
	for i, w := range words {
		if len(w.group) == 1 {
			words[i] = word{tok: w.group[0]}
		}
	}
	return words
}

func allASCIILetters(s string) bool {
	for _, c := range s {
		c = unicode.ToLower(c)
		if c < 'a' || c > 'z' {
			return false
		}
	}
	return true
}

func lastRuneStr(s string) string {
	r, _ := utf8.DecodeLastRuneInString(s)
	return string(r)
}

func firstRuneStr(s string) string {
	r, _ := utf8.DecodeRuneInString(s)
	return string(r)
}

// mergeTokens is misaki's merge_tokens; unk nil leaves the phonemes unset.
func mergeTokens(tokens []*mtoken, unk *string) *mtoken {
	var text strings.Builder
	for i, tk := range tokens {
		text.WriteString(tk.text)
		if i < len(tokens)-1 {
			text.WriteString(tk.ws)
		}
	}
	best, bestW := tokens[0], -1
	for _, tk := range tokens {
		w := 0
		for _, c := range tk.text {
			if string(c) == strings.ToLower(string(c)) {
				w++
			} else {
				w += 2
			}
		}
		if w > bestW {
			best, bestW = tk, w
		}
	}
	m := &mtoken{text: text.String(), tag: best.tag, ws: tokens[len(tokens)-1].ws, isHead: tokens[0].isHead,
		prespace: tokens[0].prespace, stress: none}
	stresses := map[float64]bool{}
	for _, tk := range tokens {
		if !isNone(tk.stress) {
			stresses[tk.stress] = true
		}
		if tk.currency > m.currency {
			m.currency = tk.currency
		}
	}
	if len(stresses) == 1 {
		for s := range stresses {
			m.stress = s
		}
	}
	if unk != nil {
		var ps strings.Builder
		for _, tk := range tokens {
			cur := ps.String()
			if tk.prespace && cur != "" && !unicode.IsSpace(lastRune(cur)) && tk.hasPS && tk.ps != "" {
				ps.WriteByte(' ')
			}
			if tk.hasPS {
				ps.WriteString(tk.ps)
			} else {
				ps.WriteString(*unk)
			}
		}
		m.setPS(ps.String(), 0)
	}
	return m
}

func tokenContextOf(ctx tokenContext, ps string, hasPS bool, tk *mtoken) tokenContext {
	fv := ctx.fv
	if hasPS && ps != "" {
		for _, c := range ps {
			if vowels[c] || consonants[c] || nonQuotePuncts[c] {
				switch {
				case nonQuotePuncts[c]:
					fv = -1
				case vowels[c]:
					fv = 1
				default:
					fv = 0
				}
				break
			}
		}
	}
	return tokenContext{fv: fv, futureTo: tk.text == "to" || tk.text == "To" || (tk.text == "TO" && (tk.tag == "TO" || tk.tag == "IN"))}
}

func resolveTokens(tokens []*mtoken) {
	var text strings.Builder
	for i, tk := range tokens {
		text.WriteString(tk.text)
		if i < len(tokens)-1 {
			text.WriteString(tk.ws)
		}
	}
	t := text.String()
	kinds := map[int]bool{}
	for _, c := range t {
		if subtokenJunks[c] {
			continue
		}
		switch {
		case unicode.IsLetter(c):
			kinds[0] = true
		case c >= '0' && c <= '9':
			kinds[1] = true
		default:
			kinds[2] = true
		}
	}
	prespace := strings.ContainsAny(t, " /") || len(kinds) > 1
	for i, tk := range tokens {
		if !tk.hasPS {
			if i == len(tokens)-1 && utf8.RuneCountInString(tk.text) == 1 && nonQuotePuncts[firstRune(tk.text)] {
				tk.setPS(tk.text, 3)
			} else if allRunes(tk.text, subtokenJunks) {
				tk.setPS("", 3)
			}
		} else if i > 0 {
			tk.prespace = prespace
		}
	}
	if prespace {
		return
	}
	type idx struct {
		p, w, i int
	}
	var indices []idx
	for i, tk := range tokens {
		if tk.hasPS && tk.ps != "" {
			p := 0
			if strings.ContainsRune(tk.ps, primary) {
				p = 1
			}
			indices = append(indices, idx{p, stressWeight(tk.ps), i})
		}
	}
	if len(indices) == 2 && utf8.RuneCountInString(tokens[indices[0].i].text) == 1 {
		k := indices[1].i
		tokens[k].ps = applyStress(tokens[k].ps, -0.5)
		return
	}
	sum := 0
	for _, x := range indices {
		sum += x.p
	}
	if len(indices) < 2 || sum <= (len(indices)+1)/2 {
		return
	}
	for a := 1; a < len(indices); a++ {
		for b := a; b > 0; b-- {
			x, y := indices[b-1], indices[b]
			if x.p > y.p || (x.p == y.p && (x.w > y.w || (x.w == y.w && x.i > y.i))) {
				indices[b-1], indices[b] = y, x
			}
		}
	}
	for _, x := range indices[:len(indices)/2] {
		tokens[x.i].ps = applyStress(tokens[x.i].ps, -0.5)
	}
}

func firstRune(s string) rune {
	r, _ := utf8.DecodeRuneInString(s)
	return r
}

// Token is one word or punctuation mark of the converted text.
type Token struct {
	Text, Phonemes string
	Space          bool // followed by whitespace
}

// Tokens converts one line of text (misaki's G2P.__call__ with unk="").
func (g *G2P) Tokens(text string) []Token {
	words := g.retokenize(g.tokenize(text))
	ctx := tokenContext{fv: -1}
	for i := len(words) - 1; i >= 0; i-- {
		w := words[i]
		if w.tok != nil {
			tk := w.tok
			if !tk.hasPS {
				if r := g.lex.call(tk, &ctx); r.ok {
					tk.setPS(r.ps, r.rating)
				} else if g.Fallback {
					if ps, ok := g.lex.guess(tk.text); ok {
						tk.setPS(ps, 1)
					}
				}
			}
			ctx = tokenContextOf(ctx, tk.ps, tk.hasPS, tk)
			continue
		}
		grp := w.group
		left, right := 0, len(grp)
		fallback := false
		for left < right {
			var tk *mtoken
			busy := false
			for _, x := range grp[left:right] {
				if x.alias != nil || x.hasPS {
					busy = true
				}
			}
			var r res
			if !busy {
				tk = mergeTokens(grp[left:right], nil)
				r = g.lex.call(tk, &ctx)
			}
			switch {
			case r.ok:
				grp[left].setPS(r.ps, r.rating)
				for _, x := range grp[left+1 : right] {
					x.setPS("", r.rating)
				}
				ctx = tokenContextOf(ctx, r.ps, true, tk)
				right, left = left, 0
			case left+1 < right:
				left++
			default:
				right--
				x := grp[right]
				if !x.hasPS {
					if allRunes(x.text, subtokenJunks) {
						x.setPS("", 3)
					} else if g.Fallback {
						fallback = true
					}
				}
				left = 0
			}
			if fallback {
				break
			}
		}
		if fallback {
			tk := mergeTokens(grp, nil)
			ps, _ := g.lex.guess(tk.text)
			grp[0].setPS(ps, 1)
			for _, x := range grp[1:] {
				x.setPS("", 1)
			}
		} else {
			resolveTokens(grp)
		}
	}
	empty := ""
	out := make([]Token, 0, len(words))
	for _, w := range words {
		tk := w.tok
		if tk == nil {
			tk = mergeTokens(w.group, &empty)
		}
		ps := strings.NewReplacer("ɾ", "T", "ʔ", "t").Replace(tk.ps)
		out = append(out, Token{Text: tk.text, Phonemes: ps, Space: tk.ws != ""})
	}
	return out
}

// Chunk is a piece of text and its phonemes, short enough for one Kokoro
// pass.
type Chunk struct {
	Text, Phonemes string
}

// MaxPhonemes is Kokoro's per-pass limit.
const MaxPhonemes = 510

func tokensPS(ts []Token) string {
	var b strings.Builder
	for _, t := range ts {
		b.WriteString(t.Phonemes)
		if t.Space {
			b.WriteByte(' ')
		}
	}
	return strings.TrimSpace(b.String())
}

func tokensText(ts []Token) string {
	var b strings.Builder
	for _, t := range ts {
		b.WriteString(t.Text)
		if t.Space {
			b.WriteByte(' ')
		}
	}
	return strings.TrimSpace(b.String())
}

func runeLen(s string) int { return utf8.RuneCountInString(s) }

// waterfallLast picks where to cut: after the last sentence end, else the
// last clause mark, else the last comma or dash (KPipeline.waterfall_last).
func waterfallLast(ts []Token, next int) int {
	for _, w := range []string{"!.?…", ":;", ",—"} {
		z := -1
		for i := len(ts) - 1; i >= 0; i-- {
			if runeLen(ts[i].Phonemes) == 1 && strings.Contains(w, ts[i].Phonemes) {
				z = i
				break
			}
		}
		if z < 0 {
			continue
		}
		z++
		if z < len(ts) && (ts[z].Phonemes == ")" || ts[z].Phonemes == "”") {
			z++
		}
		if next-runeLen(tokensPS(ts[:z])) <= MaxPhonemes {
			return z
		}
	}
	return len(ts)
}

var lineSplit = regexp.MustCompile(`\n+`)

// Chunks converts text to Kokoro-sized phoneme chunks: lines are converted
// separately (KPipeline splits on newlines) and long lines are cut at
// punctuation (KPipeline.en_tokenize).
func (g *G2P) Chunks(text string) []Chunk {
	var out []Chunk
	for _, line := range lineSplit.Split(strings.TrimSpace(text), -1) {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var tks []Token
		pcount := 0
		emit := func(ts []Token) {
			ps := tokensPS(ts)
			if ps == "" {
				return
			}
			if r := []rune(ps); len(r) > MaxPhonemes {
				ps = string(r[:MaxPhonemes])
			}
			out = append(out, Chunk{Text: tokensText(ts), Phonemes: ps})
		}
		for _, t := range g.Tokens(line) {
			next := t.Phonemes
			if t.Space {
				next += " "
			}
			nextCount := pcount + runeLen(strings.TrimRight(next, " "))
			if nextCount > MaxPhonemes {
				z := waterfallLast(tks, nextCount)
				emit(tks[:z])
				tks = tks[z:]
				pcount = runeLen(tokensPS(tks))
				if len(tks) == 0 {
					next = strings.TrimLeft(next, " ")
				}
			}
			tks = append(tks, t)
			pcount += runeLen(next)
		}
		if len(tks) > 0 {
			emit(tks)
		}
	}
	return out
}

// Phonemize converts text to one phoneme string (chunks joined by spaces).
func (g *G2P) Phonemize(text string) string {
	var parts []string
	for _, c := range g.Chunks(text) {
		parts = append(parts, c.Phonemes)
	}
	return strings.Join(parts, " ")
}

// String describes the converter.
func (g *G2P) String() string {
	lang := "en-us"
	if g.lex.british {
		lang = "en-gb"
	}
	return fmt.Sprintf("misaki %s G2P (%d gold, %d silver entries)", lang, len(g.lex.golds), len(g.lex.silvers))
}

// IsBritish reports whether lang (or, when lang is "" or "auto", the voice:
// Kokoro's b* voices such as bf_emma, bm_george, the first of an averaged
// "a,b" list or a .pt path's file name) asks for British English. lang is
// "en-us" / "a" / "american" or "en-gb" / "b" / "british".
func IsBritish(lang, voice string) (bool, error) {
	switch strings.ToLower(lang) {
	case "", "auto":
		v := voice
		if i := strings.IndexByte(v, ','); i >= 0 {
			v = v[:i]
		}
		if i := strings.LastIndexAny(v, `/\`); i >= 0 {
			v = v[i+1:]
		}
		return strings.HasPrefix(strings.ToLower(strings.TrimSpace(v)), "b"), nil
	case "en-us", "en", "a", "american", "us":
		return false, nil
	case "en-gb", "b", "british", "gb", "uk":
		return true, nil
	}
	return false, fmt.Errorf("g2p: language %q: want en-us or en-gb", lang)
}

// NewDialect is NewBritish when british, else NewEnglish.
func NewDialect(british bool) (*G2P, error) { return newEnglish(british) }

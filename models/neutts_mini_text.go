package models

import (
	"fmt"
	"math"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/sushvibez/light/tokenizer"
)

// NeuTTS Mini's text front end. The backbone reads text as whitespace
// units, each cut into SentencePiece (unigram) pieces with a marker before
// every word; the Qwen tokenizer only sizes the frame budget. The release's
// normaliser (ICU-based, per language: numbers, dates, money, abbreviations;
// with its own G2P for Chinese and MeCab for Japanese) runs before this: NeuTTSMiniNormalise
// covers the parts of it that need no tables (see its comment).

// ntUnigram is the runtime's UnigramTokenizer (SentencePiece's unigram
// Viterbi, identity normaliser).
type ntUnigram struct {
	pieces                                 []string
	scores                                 []float32
	types                                  []int32
	matchable                              map[string]int32
	maxLen                                 int
	unk                                    int32
	byteFallback, dummyPrefix, removeExtra bool
	escapeWS                               bool
	minScore, maxScore                     float32
	byteID                                 [256]int32
}

const (
	ntSPNormal      = 1
	ntSPUnknown     = 2
	ntSPControl     = 3
	ntSPUserDefined = 4
	ntSPUnused      = 5
	ntSPByte        = 6
)

func loadNtUnigram(g *ntGGUF, p string) (*ntUnigram, error) {
	if n := g.str(p + "normalizer"); n != "" && n != "identity" {
		return nil, fmt.Errorf("%s: SentencePiece normaliser %s isn't supported (identity only)", g.path, n)
	}
	u := &ntUnigram{pieces: g.strs(p + "pieces"), matchable: map[string]int32{}}
	for _, v := range g.nums(p + "scores") {
		u.scores = append(u.scores, float32(v))
	}
	for _, v := range g.ints(p + "types") {
		u.types = append(u.types, int32(v))
	}
	if len(u.pieces) == 0 || len(u.scores) != len(u.pieces) || len(u.types) != len(u.pieces) {
		return nil, fmt.Errorf("%s: %spieces, scores and types differ in length", g.path, p)
	}
	u.unk = int32(g.uOr(p+"unk_id", 0))
	u.byteFallback = g.boolOr(p+"byte_fallback", false)
	u.dummyPrefix = g.boolOr(p+"add_dummy_prefix", false)
	u.removeExtra = g.boolOr(p+"remove_extra_whitespaces", false)
	u.escapeWS = g.boolOr(p+"escape_whitespaces", true)
	u.minScore, u.maxScore = math.MaxFloat32, math.SmallestNonzeroFloat32
	for i := range u.byteID {
		u.byteID[i] = -1
	}
	for i, t := range u.types {
		if t == ntSPNormal {
			u.minScore = min(u.minScore, u.scores[i])
			u.maxScore = max(u.maxScore, u.scores[i])
		}
		switch t {
		case ntSPNormal, ntSPUserDefined, ntSPUnused:
			u.matchable[u.pieces[i]] = int32(i)
			u.maxLen = max(u.maxLen, len(u.pieces[i]))
		case ntSPByte:
			var v uint
			if _, err := fmt.Sscanf(u.pieces[i], "<0x%02X>", &v); err == nil && v < 256 {
				u.byteID[v] = int32(i)
			}
		}
	}
	if u.byteFallback {
		for _, id := range u.byteID {
			if id < 0 {
				return nil, fmt.Errorf("%s: byte fallback without a piece for every byte", g.path)
			}
		}
	}
	return u, nil
}

func (u *ntUnigram) normalize(text string) string {
	isWS := func(c byte) bool { return c == ' ' || c == '\t' || c == '\n' || c == '\r' }
	i, n := 0, len(text)
	if u.removeExtra {
		for i < n && isWS(text[i]) {
			i++
		}
		for n > i && isWS(text[n-1]) {
			n--
		}
	}
	if i == n {
		return ""
	}
	ws := " "
	if u.escapeWS {
		ws = "\u2581"
	}
	var b strings.Builder
	if u.dummyPrefix {
		b.WriteString(ws)
	}
	prev := false
	for ; i < n; i++ {
		c := text[i]
		if c == ' ' {
			if u.removeExtra && prev {
				continue
			}
			b.WriteString(ws)
			prev = true
		} else {
			b.WriteByte(c)
			prev = false
		}
	}
	return b.String()
}

func ntCharLen(c byte) int {
	return int("\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x02\x02\x03\x04"[c>>4])
}

func (u *ntUnigram) encode(text string) []int32 {
	s := u.normalize(text)
	if s == "" {
		return nil
	}
	type node struct {
		id    int32
		score float32
		start int
	}
	size := len(s)
	unkScore := u.minScore - 10
	best := make([]node, size+1)
	for i := range best {
		best[i] = node{-1, 0, -1}
	}
	for start := 0; start < size; {
		here := best[start].score
		mb := min(ntCharLen(s[start]), size-start)
		single := false
		for l := 1; l <= u.maxLen && start+l <= size; l++ {
			id, ok := u.matchable[s[start:start+l]]
			if !ok || u.types[id] == ntSPUnused {
				continue
			}
			score := u.scores[id]
			if u.types[id] == ntSPUserDefined {
				score = float32(l)*u.maxScore - 0.1
			}
			cand := score + here
			t := &best[start+l]
			if t.start == -1 || cand > t.score {
				*t = node{id, cand, start}
			}
			if l == mb {
				single = true
			}
		}
		if !single {
			t := &best[start+mb]
			cand := unkScore + here
			if t.start == -1 || cand > t.score {
				*t = node{u.unk, cand, start}
			}
		}
		start += mb
	}
	type seg struct {
		a  int
		id int32
	}
	var path []seg
	for end := size; end > 0; end = best[end].start {
		path = append(path, seg{best[end].start, best[end].id})
	}
	var out []int32
	for k := len(path) - 1; k >= 0; k-- {
		a, id := path[k].a, path[k].id
		b := size
		if k > 0 {
			b = path[k-1].a
		}
		if id == u.unk && u.byteFallback {
			for j := a; j < b; j++ {
				out = append(out, u.byteID[s[j]])
			}
		} else {
			out = append(out, id)
		}
	}
	return out
}

// loadNtQwen builds the Qwen2 BPE (the backbone's qwen.* metadata, in
// llama.cpp's tokenizer.ggml.* form) that sizes the frame budget.
func loadNtQwen(g *ntGGUF, p string) (*tokenizer.BPE, error) {
	meta := map[string]any{}
	for _, k := range []string{"model", "pre", "tokens", "token_type", "merges"} {
		if v, ok := g.f.Meta[p+k]; ok {
			meta["tokenizer.ggml."+k] = v
		}
	}
	if m, _ := meta["tokenizer.ggml.model"].(string); m != "gpt2" {
		return nil, fmt.Errorf("%s: tokenizer %q isn't supported (gpt2 only)", g.path, m)
	}
	if pre, _ := meta["tokenizer.ggml.pre"].(string); pre != "qwen2" {
		return nil, fmt.Errorf("%s: pre-tokenizer %q isn't supported (qwen2 only)", g.path, pre)
	}
	bpe, _, err := tokenizer.FromGGUFMeta(meta)
	return bpe, err
}

// ntQuoteMap maps curly quotes to straight ones.
func ntQuoteMap(text string) string {
	r := strings.NewReplacer("\u2018", "'", "\u2019", "'", "\u201C", "\"", "\u201D", "\"")
	return r.Replace(text)
}

func ntIsWS(c rune) bool {
	return c == ' ' || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
		(c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000
}

// ntWhitespaceUnits splits text at whitespace.
func ntWhitespaceUnits(text string) []string {
	return strings.FieldsFunc(text, ntIsWS)
}

// ntIsNonspeech is true for a unit without a letter or digit.
func ntIsNonspeech(unit string) bool {
	for _, c := range unit {
		if unicode.IsLetter(c) || unicode.IsNumber(c) {
			return false
		}
	}
	return true
}

func ntHangulToPUA(s string) string {
	var b strings.Builder
	for _, ch := range s {
		k := int(ch) - 0xAC00
		if k >= 0 && k < 11172 {
			b.WriteRune(rune(0xE000 + k/(21*28)))
			b.WriteRune(rune(0xE100 + k/28%21))
			if k%28 != 0 {
				b.WriteRune(rune(0xE200 + k%28))
			}
		} else {
			b.WriteRune(ch)
		}
	}
	return b.String()
}

func (m *NeuTTSMini) pieces(unit string) []int32 {
	if m.hangulPUA {
		unit = ntHangulToPUA(unit)
	}
	return m.spm.encode(unit)
}

// textIDs is the text's ids: a word marker before each speech unit (the
// first one before everything) and 1 + each piece id.
func (m *NeuTTSMini) textIDs(units []string) []int32 {
	var heads []int
	for i, u := range units {
		if !ntIsNonspeech(u) {
			heads = append(heads, i)
		}
	}
	if len(heads) > 0 {
		heads[0] = 0
	}
	var out []int32
	h := 0
	for i, u := range units {
		if h < len(heads) && heads[h] == i {
			out = append(out, int32(m.HP.TextUnit))
			h++
		}
		for _, p := range m.pieces(u) {
			out = append(out, 1+p)
		}
	}
	return out
}

func (m *NeuTTSMini) limitTokens(norm string) int {
	ids := m.qwen.Encode("<|im_start|>assistant\n" + norm + "<|im_end|>\n<|im_start|>assistant\n")
	return max(0, len(ids)-8)
}

func (m *NeuTTSMini) frameLimit(li, n int) int {
	f := 3 * m.Set.R50[li] * float64(n)
	return min(int(math.Ceil(f))+50, m.Set.MaxFramesCap)
}

// prompt is make_prompt: the language and timestamps tokens, then the
// voice's transcript and the text as one run of text ids.
func (m *NeuTTSMini) prompt(iso string, voiceUnits []string, norm string, units []string) (*ntPrompt, error) {
	li := m.LangIndex(iso)
	if li < 0 {
		return nil, fmt.Errorf("neutts: language %s isn't one of the model's (%s)", iso, strings.Join(m.HP.Languages, ", "))
	}
	p := &ntPrompt{iso: iso, prefix: []int32{int32(m.HP.Lang0 + li), int32(m.HP.Timestamps)}}
	all := append([]string(nil), voiceUnits...)
	if iso == "ja" && len(voiceUnits) > 0 {
		last := voiceUnits[len(voiceUnits)-1]
		if !strings.HasSuffix(last, "\u3002") && !strings.HasSuffix(last, "\uFF01") && !strings.HasSuffix(last, "\uFF1F") {
			all = append(all, "\u3002")
		}
	}
	all = append(all, units...)
	p.text = m.textIDs(all)
	p.units = units
	for _, u := range units {
		if !ntIsNonspeech(u) {
			p.nUnits++
		}
	}
	if iso == "ja" {
		norm = strings.Join(units, "")
	}
	n := m.limitTokens(norm)
	p.maxFrames = m.frameLimit(li, n)
	p.typicalFrames = m.Set.R50[li] * float64(n)
	return p, nil
}

// ntWordTexts groups the units into words: each speech unit with the
// nonspeech units after it (the first word also takes those before it).
func ntWordTexts(units []string) []string {
	var heads []int
	for i, u := range units {
		if !ntIsNonspeech(u) {
			heads = append(heads, i)
		}
	}
	if len(heads) > 0 {
		heads[0] = 0
	}
	var out []string
	for w, h := range heads {
		end := len(units)
		if w+1 < len(heads) {
			end = heads[w+1]
		}
		out = append(out, strings.Join(units[h:end], " "))
	}
	return out
}

var (
	ntEllipsis = regexp.MustCompile(`\s*(\.\.\.|\x{2026})\s*`)
	ntDigits   = regexp.MustCompile(`\d+`)
)

// NeuTTSMiniNormalise is the part of the release's text normaliser that
// needs no tables: curly quotes straightened, an ellipsis read as a comma,
// whitespace collapsed, whole numbers (English only) written out, and a
// full stop at the end when the text has no closing punctuation. The
// release also reads dates, times, money, units, abbreviations and
// acronyms in each language, and has its own Chinese and Japanese front ends: give
// such text already written out ("three dollars", "Doctor Smith").
func NeuTTSMiniNormalise(text, iso string) string {
	t := ntQuoteMap(text)
	t = ntEllipsis.ReplaceAllString(t, ", ")
	if iso == "en" {
		t = ntDigits.ReplaceAllStringFunc(t, func(s string) string {
			if len(s) > 15 {
				return s
			}
			n := 0
			for _, c := range s {
				n = 10*n + int(c-'0')
			}
			return ntNumberWords(n)
		})
	}
	t = strings.Join(ntWhitespaceUnits(t), " ")
	if t == "" {
		return t
	}
	last, _ := utf8.DecodeLastRuneInString(strings.TrimRight(t, "\"')]}\u00BB"))
	if !strings.ContainsRune(".!?,;:\u3002\uFF01\uFF1F", last) {
		t += "."
	}
	return t
}

func ntNumberWords(n int) string {
	ones := []string{"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
		"thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"}
	tens := []string{"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
	var say func(n int) string
	say = func(n int) string {
		switch {
		case n < 20:
			return ones[n]
		case n < 100:
			if n%10 == 0 {
				return tens[n/10]
			}
			return tens[n/10] + " " + ones[n%10]
		case n < 1000:
			if n%100 == 0 {
				return ones[n/100] + " hundred"
			}
			return ones[n/100] + " hundred " + say(n%100)
		}
		for _, s := range []struct {
			v    int
			name string
		}{{1_000_000_000_000, "trillion"}, {1_000_000_000, "billion"}, {1_000_000, "million"}, {1000, "thousand"}} {
			if n >= s.v {
				r := say(n/s.v) + " " + s.name
				if n%s.v != 0 {
					r += " " + say(n%s.v)
				}
				return r
			}
		}
		return ""
	}
	return say(n)
}

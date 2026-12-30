package models

import (
	"math"
	"strings"
	"unicode"
)

// TinyASRWord is a word (or, for scripts without spaces, a unit) with its
// times in seconds; Join: written with no space before it.
type TinyASRWord struct {
	Text       string  `json:"text"`
	Start, End float32 `json:"-"`
	Join       bool    `json:"join,omitempty"`
}

// taEOUToken is the model's end-of-utterance token (v5.6 on): not text.
const taEOUToken = 12

// taLag is how late the transducer writes a word after its sound (s).
const taLag = 0.32

type taW struct {
	w         string
	t, te, tw float64
	ts        []taTS
	join      bool
}

type taTS struct {
	off int
	t   float64
}

// taWords turns tokens into words: "▁" starts a word, punctuation sticks
// to the word before; t0 is the time of frame 0 (s).
func taWords(pieces []string, tk []TinyASRToken, t0 float64) []taW {
	var out []taW
	for _, k := range tk {
		if k.ID == taEOUToken {
			continue
		}
		p := ""
		if int(k.ID) < len(pieces) {
			p = pieces[k.ID]
		}
		t := t0 + float64(k.Frame)*0.04
		if n := len(out); n > 0 && !strings.HasPrefix(p, "▁") {
			last := &out[n-1]
			last.ts = append(last.ts, taTS{len(last.w), t})
			last.w += p
			last.te = t
			if strings.IndexFunc(p, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }) >= 0 {
				last.tw = t
			}
			continue
		}
		out = append(out, taW{w: strings.ReplaceAll(p, "▁", ""), t: t, te: t, tw: t, ts: []taTS{{0, t}}})
	}
	kept := out[:0]
	for _, w := range out {
		if w.w != "" {
			kept = append(kept, w)
		}
	}
	return kept
}

func taWide(c rune) bool { return c >= 0x2E80 && unicode.IsLetter(c) }

// taCharUnits splits a word of a script without spaces (Chinese) into one
// unit per character, timed by the token it falls in (the release's
// char_units).
func taCharUnits(w taW, out []taW) []taW {
	type ci struct {
		off int
		c   rune
	}
	var ch []ci
	for i, c := range w.w {
		ch = append(ch, ci{i, c})
	}
	run := func(c rune) bool { return (unicode.IsLetter(c) || unicode.IsDigit(c)) && !taWide(c) }
	opening := func(c rune) bool { return strings.ContainsRune("«“「『《(（\"", c) }
	var cl [][2]int
	a := 0
	for i := 1; i <= len(ch); i++ {
		nw := i == len(ch)
		if !nw {
			c, p := ch[i].c, ch[i-1].c
			nw = !opening(p) && (taWide(c) || opening(c) || run(c) && !(run(p) || strings.ContainsRune(".,:'-%", p)))
		}
		if nw {
			cl = append(cl, [2]int{a, i})
			a = i
		}
	}
	time := func(bt int) float64 {
		for j := len(w.ts) - 1; j >= 0; j-- {
			if w.ts[j].off <= bt {
				return w.ts[j].t
			}
		}
		return w.t
	}
	for k, r := range cl {
		b0, b1 := ch[r[0]].off, ch[r[1]-1].off
		end := len(w.w)
		if r[1] < len(ch) {
			end = ch[r[1]].off
		}
		t, te := time(b0), time(b1)
		out = append(out, taW{w: w.w[b0:end], t: t, te: te, tw: te, ts: []taTS{{0, t}}, join: k > 0 || w.join})
	}
	return out
}

// taSpans times words from their emissions (no VAD: every frame counts as
// voiced): a word ends at its last emission and begins where the previous
// word ended, both moved back by the model's delay.
func taSpans(ws []taW, from float64) [][2]float32 {
	out := make([][2]int64, 0, len(ws))
	for _, w := range ws {
		a := max(int64(math.Round((w.t-taLag)/0.04)), int64(math.Round(from/0.04)))
		b := int64(math.Round((max(w.tw, w.t) + 0.04 - taLag) / 0.04))
		b = max(b, a+1)
		out = append(out, [2]int64{a, b})
		from = float64(b) * 0.04
	}
	for i := 1; i < len(out); i++ {
		if out[i][0]-out[i-1][1] <= 3 {
			out[i-1][1] = out[i][0]
		}
	}
	r := make([][2]float32, len(out))
	for i, s := range out {
		r[i] = [2]float32{float32(float64(s[0]) * 0.04), float32(float64(s[1]) * 0.04)}
	}
	return r
}

// taCap is w with its first letter upper-cased (not after a digit).
func taCap(w string) string {
	for i, c := range w {
		if unicode.IsLetter(c) || unicode.IsDigit(c) {
			if unicode.IsLetter(c) {
				return w[:i] + strings.ToUpper(string(c)) + w[i+len(string(c)):]
			}
			return w
		}
	}
	return w
}

// taIsEnd reports whether w ends a sentence.
func taIsEnd(w string, l *TinyASRLang) bool {
	w = strings.TrimSuffix(strings.TrimSuffix(w, "\""), "»")
	if w == "" {
		return false
	}
	r := []rune(w)
	last := r[len(r)-1]
	return strings.ContainsRune(".?!…។؟", last) || strings.ContainsRune(l.Ends, last)
}

// Words turns a piece's tokens into timed words the way the release shows
// them: units for scripts without spaces, the first word capitalized when
// a sentence starts there, « » as the language writes them. t0 is the
// piece's start (s), from the end of the previous word given out.
func (m *TinyASR) Words(tk []TinyASRToken, lang int, t0, from float64, sentenceStart bool) []TinyASRWord {
	l := &m.Langs[lang]
	ws := taWords(m.Pieces, tk, t0)
	if l.Units == "char" {
		var u []taW
		for _, w := range ws {
			if strings.IndexFunc(w.w, taWide) >= 0 {
				u = taCharUnits(w, u)
			} else {
				u = append(u, w)
			}
		}
		ws = u
	}
	if sentenceStart && len(ws) > 0 {
		ws[0].w = taCap(ws[0].w)
	}
	sp := taSpans(ws, from)
	out := make([]TinyASRWord, len(ws))
	for i, w := range ws {
		txt := w.w
		if l.Quotes[0] != 0 {
			txt = strings.NewReplacer("«", string(l.Quotes[0]), "»", string(l.Quotes[1])).Replace(txt)
		}
		out[i] = TinyASRWord{Text: txt, Start: sp[i][0], End: sp[i][1], Join: w.join}
	}
	return out
}

// TinyASRText joins words, with a space before each that is not joined.
func TinyASRText(ws []TinyASRWord) string {
	var b strings.Builder
	for i, w := range ws {
		if i > 0 && !w.Join {
			b.WriteByte(' ')
		}
		b.WriteString(w.Text)
	}
	return b.String()
}

// TinyASRPieceSec is the longest piece one full-context pass decodes.
const TinyASRPieceSec = 20

// Transcribe recognizes 16 kHz audio with the full-context pass: audio
// over TinyASRPieceSec is cut into pieces at the quietest 40 ms within the
// last 5 s of each (no VAD), decoded one after another.
func (m *TinyASR) Transcribe(audio []float32, lang, beam int) []TinyASRWord {
	const sr = 16000
	var words []TinyASRWord
	from := 0.0
	start := true
	for off := 0; off < len(audio); {
		end := len(audio)
		if end-off > TinyASRPieceSec*sr {
			end = off + taQuietCut(audio[off:off+TinyASRPieceSec*sr], sr)
		}
		tk := m.Full(audio[off:end], lang, beam)
		ws := m.Words(tk, lang, float64(off)/sr, from, start)
		if len(ws) > 0 {
			from = float64(ws[len(ws)-1].End)
			start = taIsEnd(ws[len(ws)-1].Text, &m.Langs[lang])
		}
		words = append(words, ws...)
		off = end
	}
	return words
}

// taQuietCut is the sample offset of the quietest 40 ms frame in the last
// 5 s of x (a whole frame's end).
func taQuietCut(x []float32, sr int) int {
	fr := sr / 25
	n := len(x) / fr
	lo := max(n-5*25, 1)
	best, bestE := n, math.Inf(1)
	for f := lo; f < n; f++ {
		var e float64
		for _, v := range x[f*fr : (f+1)*fr] {
			e += float64(v) * float64(v)
		}
		if e < bestE {
			best, bestE = f+1, e
		}
	}
	return best * fr
}

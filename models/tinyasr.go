package models

import (
	"fmt"
	"math"
	"os"
	"slices"
	"strings"

	"github.com/sushvibez/light/internal/simd"
)

// TinyASR is a Telegram TinyASR recognizer (TelegramMessenger/TinyASR):
// a causal Zipformer2 encoder with a per-language input vector, a
// stateless transducer decoder (grouped convolution over the last tokens,
// optionally plus an LSTM over the whole history through a scalar gate and
// a per-language vector), and a joiner restricted to each language's
// tokens; RNN-T or TDT (token-and-duration) decoding, greedy or beam
// search. It loads a .tzf runtime file (the int4 packs, dequantized to
// f32) or a float32 checkpoint folder; the port of the release's Rust
// library (model.rs) for the Zipformer packs.
type TinyASR struct {
	embed     taEmbed
	stacks    []taStack
	outDown   []float32
	posDim    int
	EncDim    int
	langVec   [][]float32
	langDec   [][]float32
	decEmb    []float32 // vocab x decDim
	decConv   []float32 // decDim x 4 x context
	decDim    int
	Context   int
	jEnc      taLinear
	jDec      taLinear
	jOut      []taLinear // per language: the output rows of its tokens
	jIDs      [][]int32  // per language: those tokens
	dur       *taLinear  // TDT duration head; nil: RNN-T
	lstm      *taLSTM
	Left      int // streaming left context (50 Hz frames)
	Chunk     int // streaming chunk (50 Hz frames)
	Pieces    []string
	Langs     []TinyASRLang
	VadOn     float32
	VadOff    float32
	Format    string
	Quantized int // tensors stored as integer codes in the file
}

// TinyASRLang is one language of a model and how it is written (the
// model file's text settings).
type TinyASRLang struct {
	Code     string
	FullStop rune
	Quotes   [2]rune // what the model's « » are shown as (0: as written)
	Own      string
	Units    string // "word", "char" or "khmer"
	Ends     string
	Trim     string
}

type taLSTM struct {
	ih, hh, proj taLinear
	gate         float32
	hidden       int
}

func (l *taLSTM) step(x, h, c []float32) {
	l.gates(l.ih.apply(x, 1), l.hh.apply(h, 1), h, c)
}

// gates turns the input and hidden products g, r (4 x hidden) into the new
// h and c (c updated in place).
func (l *taLSTM) gates(g, r, h, c []float32) {
	n := l.hidden
	a := make([]float32, 5*n) // i, f, g, o, then tanh(c)
	for j := range a[:4*n] {
		a[j] = g[j] + r[j]
	}
	simd.SigmoidPolyTo(a[:2*n], a[:2*n])
	simd.TanhPolyTo(a[2*n:3*n], a[2*n:3*n])
	simd.SigmoidPolyTo(a[3*n:4*n], a[3*n:4*n])
	for j := 0; j < n; j++ {
		c[j] = a[n+j]*c[j] + a[j]*a[2*n+j]
	}
	tc := a[4*n:]
	simd.TanhPolyTo(tc, c)
	for j := 0; j < n; j++ {
		h[j] = a[3*n+j] * tc[j]
	}
}

// LoadTinyASR loads a recognizer: a .tzf / .tzf.gz file or a float32
// checkpoint folder (config.json, model.safetensors, tokens.json).
func LoadTinyASR(path string) (*TinyASR, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	var f *tinyASRFile
	if st.IsDir() {
		f, err = readTinyASRFolder(path)
	} else {
		f, err = readTinyASRTZF(path)
	}
	if err != nil {
		return nil, err
	}
	return newTinyASR(f)
}

func newTinyASR(f *tinyASRFile) (*TinyASR, error) {
	m := &TinyASR{Format: f.Magic, Quantized: f.Quantized, Pieces: f.Pieces}
	var err error
	if f.Text["arch"] == "zapformer" || f.Cfg["arch"] == 1 {
		return nil, fmt.Errorf("tinyasr: Zapformer packs are not supported yet (Zipformer only)")
	}
	if m.Left, err = f.c("left_context", 0, 1024); err != nil {
		return nil, err
	}
	if m.Chunk, err = f.c("chunk", 1, 512); err != nil {
		return nil, err
	}
	if m.Context, err = f.c("context", 1, 16); err != nil {
		return nil, err
	}
	if m.stacks, m.posDim, err = loadTAStacks(f); err != nil {
		return nil, err
	}
	d0 := m.stacks[0].dim
	for _, s := range m.stacks {
		m.EncDim = max(m.EncDim, s.dim)
	}
	_, od, err := f.get("encoder.downsample_output.bias")
	if err != nil {
		return nil, err
	}
	m.outDown = taSoftmaxVec(od)
	if m.embed, err = loadTAEmbed(f, d0); err != nil {
		return nil, err
	}
	n, err := f.c("n_langs", 1, 256)
	if err != nil {
		return nil, err
	}
	if m.Langs, err = tinyASRLangs(f, n); err != nil {
		return nil, err
	}
	_, le, err := f.get("lang_embed.weight")
	if err != nil {
		return nil, err
	}
	if len(le) < n*d0 {
		return nil, fmt.Errorf("tinyasr: lang_embed has %d values, want %d", len(le), n*d0)
	}
	for k := 0; k < n; k++ {
		m.langVec = append(m.langVec, le[k*d0:(k+1)*d0])
	}
	dd, demb, err := f.get("decoder.embedding.weight")
	if err != nil {
		return nil, err
	}
	if len(dd) < 2 || dd[0] == 0 {
		return nil, fmt.Errorf("tinyasr: decoder.embedding.weight shape %v", dd)
	}
	m.decDim = len(demb) / dd[0]
	if m.decDim%4 != 0 {
		return nil, fmt.Errorf("tinyasr: decoder width %d not a multiple of 4", m.decDim)
	}
	m.decEmb = demb
	if f.Cfg["dec_conv2_k"] > 1 {
		return nil, fmt.Errorf("tinyasr: decoder conv2 (dec_conv2_k) is not supported yet")
	}
	if m.decConv, err = f.vec("decoder.conv.weight", m.decDim*4*m.Context); err != nil {
		return nil, err
	}
	if f.has("lang_dec.weight") {
		_, ld, _ := f.get("lang_dec.weight")
		if len(ld) < n*m.decDim {
			return nil, fmt.Errorf("tinyasr: lang_dec has %d values, want %d", len(ld), n*m.decDim)
		}
		for k := 0; k < n; k++ {
			m.langDec = append(m.langDec, ld[k*m.decDim:(k+1)*m.decDim])
		}
	}
	shared, err := f.c("shared", 0, 1<<16)
	if err != nil {
		return nil, err
	}
	size, err := f.c("lang_size", 0, 1<<16)
	if err != nil {
		return nil, err
	}
	if m.jEnc, err = f.linear("joiner.encoder_proj", true, 0, m.EncDim); err != nil {
		return nil, err
	}
	jdim := m.jEnc.N
	jo, err := f.linear("joiner.output_linear", true, 0, jdim)
	if err != nil {
		return nil, err
	}
	vocab := jo.N
	// The float32 checkpoint folder of a pack whose languages all write one
	// piece block (pl-cs-sk: the pl pieces, the language told apart by
	// lang_dec) holds only the shared and first-block rows; the runtime pack
	// fills the other languages' blocks with "<unused>" pieces: zero
	// weights and embeddings, bias -10000. Fill them the same way.
	if full := shared + n*size; vocab == shared+size && dd[0] == vocab && full > vocab && len(f.Pieces) >= full {
		jo.W = append(jo.W, make([]float32, (full-vocab)*jdim)...)
		for range full - vocab {
			jo.B = append(jo.B, -10000)
		}
		m.decEmb = append(m.decEmb, make([]float32, (full-vocab)*m.decDim)...)
		jo.N, dd[0], vocab = full, full, full
	}
	if shared+size == 0 || shared+n*size > vocab || vocab > dd[0] {
		return nil, fmt.Errorf("tinyasr: vocabulary %d does not fit shared %d + %d x %d (embeddings %d)", vocab, shared, n, size, dd[0])
	}
	firstAll := true
	if v, ok := f.Cfg["first_block_all"]; ok && v == 0 {
		firstAll = false
	}
	for k := 0; k < n; k++ {
		mine := map[rune]bool{}
		for _, c := range m.Langs[k].Own {
			mine[c] = true
		}
		theirs := map[rune]bool{}
		for _, l := range m.Langs {
			for _, c := range l.Own {
				if !mine[c] {
					theirs[c] = true
				}
			}
		}
		first := shared
		if firstAll || k == 0 {
			first = shared + size
		}
		var ids []int32
		for i := 0; i < first; i++ {
			ids = append(ids, int32(i))
		}
		if k != 0 {
			for i := shared + k*size; i < shared+(k+1)*size; i++ {
				ids = append(ids, int32(i))
			}
		}
		if len(theirs) > 0 {
			kept := ids[:0]
			for _, id := range ids {
				drop := false
				if int(id) < len(f.Pieces) {
					for _, c := range f.Pieces[id] {
						if theirs[c] {
							drop = true
							break
						}
					}
				}
				if !drop {
					kept = append(kept, id)
				}
			}
			ids = kept
		}
		if len(ids) == 0 || ids[0] != 0 {
			return nil, fmt.Errorf("tinyasr: language %d's outputs do not start with the blank", k)
		}
		lw := taLinear{N: len(ids), K: jdim, W: make([]float32, len(ids)*jdim), B: make([]float32, len(ids))}
		for j, id := range ids {
			copy(lw.W[j*jdim:(j+1)*jdim], jo.W[int(id)*jdim:(int(id)+1)*jdim])
			lw.B[j] = jo.B[id]
		}
		m.jOut = append(m.jOut, lw)
		m.jIDs = append(m.jIDs, ids)
	}
	if m.jDec, err = f.linear("joiner.decoder_proj", true, jdim, m.decDim); err != nil {
		return nil, err
	}
	if f.has("joiner.duration_linear.weight") {
		d, err := f.linear("joiner.duration_linear", true, 0, jdim)
		if err != nil {
			return nil, err
		}
		if d.N < 2 {
			return nil, fmt.Errorf("tinyasr: duration head with %d outputs", d.N)
		}
		m.dur = &d
	}
	if f.has("decoder.lstm.weight_ih_l0") {
		_, b2, err := f.get("decoder.lstm.bias_hh_l0")
		if err != nil {
			return nil, err
		}
		hidden := len(b2) / 4
		b1, err := f.vec("decoder.lstm.bias_ih_l0", 4*hidden)
		if err != nil {
			return nil, err
		}
		l := &taLSTM{hidden: hidden}
		if l.ih, err = f.linearNamed("decoder.lstm.weight_ih_l0", "", 4*hidden, m.decDim); err != nil {
			return nil, err
		}
		l.ih.B = make([]float32, 4*hidden)
		for i := range l.ih.B {
			l.ih.B[i] = b1[i] + b2[i]
		}
		if l.hh, err = f.linearNamed("decoder.lstm.weight_hh_l0", "", 4*hidden, hidden); err != nil {
			return nil, err
		}
		if l.proj, err = f.linearNamed("decoder.lstm_proj.weight", "", m.decDim, hidden); err != nil {
			return nil, err
		}
		g, err := f.vec("decoder.lstm_gate_m.g", 1)
		if err != nil {
			return nil, err
		}
		l.gate = g[0]
		m.lstm = l
	}
	m.VadOn, m.VadOff = 0.5, 0.35
	if v, ok := f.Text["vad_on"]; ok {
		fmt.Sscan(v, &m.VadOn)
		m.VadOff = m.VadOn * 0.7
	}
	if v, ok := f.Text["vad_off"]; ok {
		fmt.Sscan(v, &m.VadOff)
	}
	return m, nil
}

// tinyASRLangs reads the languages: TZF3 text settings, or the codes of
// the library's version 2 for older files.
func tinyASRLangs(f *tinyASRFile, n int) ([]TinyASRLang, error) {
	var out []TinyASRLang
	if len(f.Text) == 0 {
		v2 := []string{"en", "ru", "uk", "es", "it", "pt", "uz", "fa", "km"}
		var codes []string
		if _, ok := f.Cfg["lang.0"]; ok {
			for k := 0; k < n; k++ {
				i, err := f.c(fmt.Sprintf("lang.%d", k), 0, len(v2)-1)
				if err != nil {
					return nil, err
				}
				codes = append(codes, v2[i])
			}
		} else if n == 3 {
			codes = []string{"en", "ru", "uk"}
		} else if n == 4 {
			codes = []string{"en", "es", "it", "pt"}
		} else {
			return nil, fmt.Errorf("tinyasr: unknown language set of %d", n)
		}
		for _, c := range codes {
			l := TinyASRLang{Code: c, FullStop: '.', Units: "word"}
			switch c {
			case "uk":
				l.Own = "ґҐ"
			case "km":
				l.FullStop, l.Quotes, l.Units = '។', [2]rune{'“', '”'}, "khmer"
			}
			out = append(out, l)
		}
		return out, nil
	}
	for k := 0; k < n; k++ {
		p := fmt.Sprintf("lang.%d", k)
		code := f.Text[p]
		if code == "" {
			return nil, fmt.Errorf("tinyasr: %s is missing", p)
		}
		l := TinyASRLang{Code: code, FullStop: '.', Units: "word", Own: f.Text[p+".own"], Ends: f.Text[p+".ends"], Trim: f.Text[p+".trim"]}
		if s := []rune(f.Text[p+".full_stop"]); len(s) > 0 {
			l.FullStop = s[0]
		}
		if q := []rune(f.Text[p+".quotes"]); len(q) >= 2 {
			l.Quotes = [2]rune{q[0], q[1]}
		}
		if f.Cfg[p+".syllables"] != 0 {
			l.Units = "khmer"
		}
		switch u := f.Text[p+".units"]; u {
		case "":
		case "word", "char", "khmer":
			l.Units = u
		default:
			return nil, fmt.Errorf("tinyasr: unknown %s.units %q", p, u)
		}
		out = append(out, l)
	}
	return out, nil
}

// LangIndex finds a language by its code (or the code's first subtag);
// "" is the first language.
func (m *TinyASR) LangIndex(code string) (int, error) {
	if code == "" {
		return 0, nil
	}
	for i, l := range m.Langs {
		if strings.EqualFold(l.Code, code) {
			return i, nil
		}
	}
	for i, l := range m.Langs {
		if strings.EqualFold(strings.SplitN(l.Code, "-", 2)[0], code) {
			return i, nil
		}
	}
	codes := make([]string, len(m.Langs))
	for i, l := range m.Langs {
		codes[i] = l.Code
	}
	return 0, fmt.Errorf("tinyasr: language %q is not in this model (%s)", code, strings.Join(codes, ", "))
}

// IsTDT reports whether the model predicts durations (TDT) as well.
func (m *TinyASR) IsTDT() bool { return m.dur != nil }

// HasLSTM reports whether the decoder carries an LSTM over the history.
func (m *TinyASR) HasLSTM() bool { return m.lstm != nil }

// encode runs the stacks and the output combination: x (t x dim0) at
// 50 Hz to (ceil(t/2) x EncDim) at 25 Hz.
func (m *TinyASR) encode(x []float32, t int, states [][]taLayerState, masked []bool) ([]float32, int) {
	var outs [][]float32
	cur := x
	cd := m.stacks[0].dim
	left := 0
	if states != nil {
		left = m.Left
	}
	for s := range m.stacks {
		st := &m.stacks[s]
		if st.dim != cd {
			y := make([]float32, t*st.dim)
			mm := min(st.dim, cd)
			for i := 0; i < t; i++ {
				copy(y[i*st.dim:i*st.dim+mm], cur[i*cd:i*cd+mm])
			}
			cur, cd = y, st.dim
		}
		var ls []taLayerState
		if states != nil {
			ls = states[s]
		}
		st.forward(cur, t, ls, left, masked, m.posDim)
		outs = append(outs, append([]float32(nil), cur...))
	}
	last := len(m.stacks) - 1
	type piece struct{ s, a, b int }
	pieces := []piece{{last, 0, m.stacks[last].dim}}
	od := m.stacks[last].dim
	for i := last - 1; i >= 0; i-- {
		if d := m.stacks[i].dim; d > od {
			pieces = append(pieces, piece{i, od, d})
			od = d
		}
	}
	full := make([]float32, t*od)
	for i := 0; i < t; i++ {
		o := 0
		for _, p := range pieces {
			sd := m.stacks[p.s].dim
			copy(full[i*od+o:i*od+o+p.b-p.a], outs[p.s][i*sd+p.a:i*sd+p.b])
			o += p.b - p.a
		}
	}
	return taDownsample(full, t, od, m.outDown)
}

// EncodeFeatures is the full-context encoder output (frames at 25 Hz x
// EncDim, and their count) of fbank features (t x 80) in language lang.
func (m *TinyASR) EncodeFeatures(feats []float32, t, lang int) ([]float32, int) {
	e, tc := m.EmbedFeatures(feats, t, lang)
	return m.encode(e, tc, nil, nil)
}

// EmbedFeatures is the front end's output with the language vector added
// (t' x dim0 at 50 Hz).
func (m *TinyASR) EmbedFeatures(feats []float32, t, lang int) ([]float32, int) {
	rows, tc := m.embed.convs(feats, t, 3)
	x := m.embed.convnext(rows, tc+6)
	e := m.embed.finish(x, tc)
	lv := m.langVec[lang]
	for r := 0; r+len(lv) <= len(e); r += len(lv) {
		taAdd(e[r:r+len(lv)], lv)
	}
	return e, tc
}

// EncodeAudio is the full-context encoder output of 16 kHz audio; ok is
// false when it is too short (under 16 feature frames).
func (m *TinyASR) EncodeAudio(audio []float32, lang int) (enc []float32, te int, ok bool) {
	feats, t := TinyASRFbank(audio)
	if t < 16 {
		return nil, 0, false
	}
	enc, te = m.EncodeFeatures(feats, t, lang)
	return enc, te, true
}

// ---------------------------------------------------------------------------
// decoder and joiner

// TinyASRToken is one recognized token: id, output frame (40 ms) and
// log-probability.
type TinyASRToken struct {
	ID    int32
	Frame int
	LogP  float32
}

// taDecoding is a decoder state: the token history, its projected output,
// the LSTM state. Never modified in place once shared (hypotheses copy).
type taDecoding struct {
	ctx  []int32
	out  []float32
	h, c []float32
	lang int
	skip int // TDT: frames of the next chunk already jumped over
	run  int // TDT: zero-duration tokens in a row on the current frame
}

func (m *TinyASR) newDecoding(lang int) *taDecoding {
	d := &taDecoding{ctx: make([]int32, m.Context), lang: lang}
	if m.lstm != nil {
		d.h, d.c = make([]float32, m.lstm.hidden), make([]float32, m.lstm.hidden)
		m.lstm.step(m.embRow(0), d.h, d.c) // training runs the LSTM over [blank] + labels
	}
	d.out = m.decoderOut(d.ctx, d.h, lang)
	return d
}

func (m *TinyASR) embRow(id int32) []float32 {
	return m.decEmb[int(id)*m.decDim : (int(id)+1)*m.decDim]
}

// decoderY is the stateless decoder's output (decDim) for the last Context
// tokens: grouped convolution (4 channels a group) then ReLU.
func (m *TinyASR) decoderY(ctx []int32) []float32 {
	d, c := m.decDim, m.Context
	last := ctx[len(ctx)-c:]
	y := make([]float32, d)
	for o := 0; o < d; o++ {
		g := o / 4
		var a float32
		for k := 0; k < c; k++ {
			row := m.embRow(last[k])
			for i := 0; i < 4; i++ {
				a += m.decConv[(o*4+i)*c+k] * row[g*4+i]
			}
		}
		y[o] = max(a, 0)
	}
	return y
}

func (m *TinyASR) decoderOut(ctx []int32, h []float32, lang int) []float32 {
	y := m.decoderY(ctx)
	if m.lstm != nil {
		p := m.lstm.proj.apply(h, 1)
		for i := range y {
			y[i] += m.lstm.gate * p[i]
		}
	}
	if lang < len(m.langDec) {
		taAdd(y, m.langDec[lang])
	}
	return m.jDec.apply(y, 1)
}

// advance returns the state after emitting id (a new state; d is kept).
func (m *TinyASR) advance(d *taDecoding, id int32) *taDecoding {
	n := &taDecoding{lang: d.lang, skip: d.skip, run: d.run}
	n.ctx = append(append(make([]int32, 0, len(d.ctx)+1), d.ctx...), id)
	if m.lstm != nil {
		n.h, n.c = append([]float32(nil), d.h...), append([]float32(nil), d.c...)
		m.lstm.step(m.embRow(id), n.h, n.c)
	}
	n.out = m.decoderOut(n.ctx, n.h, n.lang)
	return n
}

func (m *TinyASR) ensureLang(d *taDecoding, lang int) *taDecoding {
	if d.lang == lang {
		return d
	}
	n := *d
	n.lang = lang
	n.out = m.decoderOut(d.ctx, d.h, lang)
	return &n
}

func (m *TinyASR) jointRow(ep []float32, i int, d *taDecoding, h []float32) {
	jd := m.jEnc.N
	e := ep[i*jd : (i+1)*jd]
	for j := range h {
		h[j] = e[j] + d.out[j]
	}
	simd.TanhPolyTo(h, h)
}

func taArgmax(v []float32, from int) int {
	a := from
	for j := from + 1; j < len(v); j++ {
		if v[j] > v[a] {
			a = j
		}
	}
	return a
}

// TinyASRMaxSymbols is the most tokens greedy RNN-T emits on one frame.
var TinyASRMaxSymbols = 3

const taTDTMaxSym = 5

// greedy decodes encoder frames from state d (RNN-T or TDT), the tokens'
// frames counted from frame0; it returns the tokens and the final state.
func (m *TinyASR) greedy(enc []float32, t, lang int, d *taDecoding, frame0 int) ([]TinyASRToken, *taDecoding) {
	d = m.ensureLang(d, lang)
	ep := m.jEnc.apply(enc, t)
	jd := m.jEnc.N
	out, ids := &m.jOut[lang], m.jIDs[lang]
	h := make([]float32, jd)
	var toks []TinyASRToken
	if m.dur != nil {
		i := d.skip
		for i < t {
			m.jointRow(ep, i, d, h)
			logit := out.apply(h, 1)
			dl := m.dur.apply(h, 1)
			best := taArgmax(logit, 0)
			id := ids[best]
			var dd int
			if id == 0 {
				dd = taArgmax(dl, 1)
				d.run = 0
			} else {
				dd = taArgmax(dl, 0)
				mx := logit[best]
				toks = append(toks, TinyASRToken{id, frame0 + i, mx - taLogSumExp(logit, mx)})
				run := d.run
				d = m.advance(d, id)
				if dd == 0 {
					d.run = run + 1
				} else {
					d.run = 0
				}
				if d.run >= taTDTMaxSym {
					dd, d.run = 1, 0
				}
			}
			i += dd
		}
		d.skip = i - t
		return toks, d
	}
	for i := 0; i < t; i++ {
		for s := 0; s < TinyASRMaxSymbols; s++ {
			m.jointRow(ep, i, d, h)
			logit := out.apply(h, 1)
			best := taArgmax(logit, 0)
			id := ids[best]
			if id == 0 {
				break
			}
			mx := logit[best]
			toks = append(toks, TinyASRToken{id, frame0 + i, mx - taLogSumExp(logit, mx)})
			d = m.advance(d, id)
		}
	}
	return toks, d
}

type taHyp struct {
	dec     *taDecoding
	logp    float32
	toks    []TinyASRToken
	pending bool // the last token is not in dec yet
}

func taSameToks(a, b []TinyASRToken) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].ID != b[i].ID {
			return false
		}
	}
	return true
}

func taLogAdd(a, b float32) float32 {
	hi, lo := max(a, b), min(a, b)
	return hi + float32(math.Log(1+math.Exp(float64(lo-hi))))
}

// taPushHyp merges hy into list (log-add on equal text) or appends it.
func taPushHyp(list []*taHyp, hy *taHyp) []*taHyp {
	for _, o := range list {
		if taSameToks(o.toks, hy.toks) {
			o.logp = taLogAdd(o.logp, hy.logp)
			return list
		}
	}
	return append(list, hy)
}

// taIhCache holds the LSTM input products (W_ih x + b) by token for one
// beam-search pass, the newest taIhMax (the release's IhCache): the input
// part depends on the token alone.
type taIhCache struct {
	ids  []int32
	rows [][]float32
}

const taIhMax = 64

func (c *taIhCache) get(id int32) []float32 {
	for i, v := range c.ids {
		if v == id {
			return c.rows[i]
		}
	}
	return nil
}

func (c *taIhCache) put(id int32, row []float32) {
	if len(c.ids) == taIhMax {
		c.ids, c.rows = c.ids[1:], c.rows[1:]
	}
	c.ids = append(c.ids, id)
	c.rows = append(c.rows, row)
}

func (m *TinyASR) settle(hs []*taHyp, ihc *taIhCache) {
	var ds []*taDecoding
	var ids []int32
	var at []*taHyp
	for _, h := range hs {
		if h.pending {
			ds = append(ds, h.dec)
			ids = append(ids, h.toks[len(h.toks)-1].ID)
			at = append(at, h)
		}
	}
	for i, d := range m.advanceMany(ds, ids, ihc) {
		at[i].dec = d
		at[i].pending = false
	}
}

// advanceMany is advance for several states at once: the LSTM, its
// projection and the joiner's decoder projection run as one product each;
// the LSTM input products come from ihc (computed once per token).
func (m *TinyASR) advanceMany(ds []*taDecoding, ids []int32, ihc *taIhCache) []*taDecoding {
	n := len(ds)
	if n == 0 {
		return nil
	}
	out := make([]*taDecoding, n)
	dd := m.decDim
	y := make([]float32, n*dd)
	for b, d := range ds {
		nd := &taDecoding{lang: d.lang, skip: d.skip, run: d.run}
		nd.ctx = append(append(make([]int32, 0, len(d.ctx)+1), d.ctx...), ids[b])
		copy(y[b*dd:(b+1)*dd], m.decoderY(nd.ctx))
		out[b] = nd
	}
	if l := m.lstm; l != nil {
		hn := l.hidden
		hs := make([]float32, n*hn)
		for b, d := range ds {
			copy(hs[b*hn:], d.h)
		}
		// input products of the tokens not cached yet, as one product
		var nw []int32
		for _, id := range ids {
			if ihc.get(id) == nil && !slices.Contains(nw, id) {
				nw = append(nw, id)
			}
		}
		var gi []float32
		if len(nw) > 0 {
			x := make([]float32, len(nw)*dd)
			for j, id := range nw {
				copy(x[j*dd:], m.embRow(id))
			}
			gi = l.ih.apply(x, len(nw))
		}
		g := make([]float32, n*4*hn)
		for b, id := range ids {
			if j := slices.Index(nw, id); j >= 0 {
				copy(g[b*4*hn:], gi[j*4*hn:(j+1)*4*hn])
			} else {
				copy(g[b*4*hn:], ihc.get(id))
			}
		}
		for j, id := range nw {
			ihc.put(id, gi[j*4*hn:(j+1)*4*hn:(j+1)*4*hn])
		}
		r := l.hh.apply(hs, n)
		for b, d := range ds {
			h, c := make([]float32, hn), append([]float32(nil), d.c...)
			l.gates(g[b*4*hn:(b+1)*4*hn], r[b*4*hn:(b+1)*4*hn], h, c)
			out[b].h, out[b].c = h, c
			copy(hs[b*hn:], h)
		}
		p := l.proj.apply(hs, n)
		for i := range y {
			y[i] += l.gate * p[i]
		}
	}
	for b, d := range out {
		if d.lang < len(m.langDec) {
			taAdd(y[b*dd:(b+1)*dd], m.langDec[d.lang])
		}
	}
	jo := m.jDec.apply(y, n)
	jn := m.jDec.N
	for b, d := range out {
		d.out = jo[b*jn : (b+1)*jn : (b+1)*jn]
	}
	return out
}

func (m *TinyASR) jointRows(ep []float32, i int, hs []*taHyp) []float32 {
	jd := m.jEnc.N
	rows := make([]float32, len(hs)*jd)
	for b, h := range hs {
		m.jointRow(ep, i, h.dec, rows[b*jd:(b+1)*jd])
	}
	return rows
}

func taLogSoftmax(v []float32) []float32 {
	mx := v[0]
	for _, x := range v {
		mx = max(mx, x)
	}
	lse := taLogSumExp(v, mx)
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = x - lse
	}
	return out
}

type taCand struct {
	score  float32
	hyp, k int
	lp     float32
	d      int
}

// taInsertTop keeps cand sorted by score, at most n long (an equal score
// goes after the earlier ones, as the release's insertion does).
func taInsertTop(cand []taCand, c taCand, n int) []taCand {
	if len(cand) >= n && !(c.score > cand[len(cand)-1].score) {
		return cand
	}
	pos := len(cand)
	for i, o := range cand {
		if c.score > o.score {
			pos = i
			break
		}
	}
	cand = append(cand, taCand{})
	copy(cand[pos+1:], cand[pos:])
	cand[pos] = c
	if len(cand) > n {
		cand = cand[:n]
	}
	return cand
}

// beamRNNT is icefall's modified_beam_search: per frame every hypothesis
// is extended by its log-softmax over the language's tokens, the beam
// best (hypothesis, token) pairs survive, at most one token a frame, equal
// texts merged.
func (m *TinyASR) beamRNNT(enc []float32, t, lang, beam int) []TinyASRToken {
	ep := m.jEnc.apply(enc, t)
	out, ids := &m.jOut[lang], m.jIDs[lang]
	hyps := []*taHyp{{dec: m.newDecoding(lang)}}
	ihc := &taIhCache{}
	for i := 0; i < t; i++ {
		nh := len(hyps)
		lg := out.apply(m.jointRows(ep, i, hyps), nh)
		vn := len(lg) / nh
		var cand []taCand
		for hi, hy := range hyps {
			logit := lg[hi*vn : (hi+1)*vn]
			mx := logit[0]
			for _, v := range logit {
				mx = max(mx, v)
			}
			lse := taLogSumExp(logit, mx)
			for k, v := range logit {
				cand = taInsertTop(cand, taCand{score: hy.logp + v - lse, hyp: hi, k: k, lp: v - lse}, beam)
			}
		}
		var next []*taHyp
		for _, c := range cand {
			id := ids[c.k]
			src := hyps[c.hyp]
			hy := &taHyp{dec: src.dec, logp: c.score, toks: src.toks}
			if id != 0 {
				hy.toks = append(append(make([]TinyASRToken, 0, len(src.toks)+1), src.toks...), TinyASRToken{id, i, c.lp})
				hy.pending = true
			}
			next = taPushHyp(next, hy)
		}
		m.settle(next, ihc)
		hyps = next
	}
	return taBest(hyps)
}

func taBest(hs []*taHyp) []TinyASRToken {
	var b *taHyp
	for _, h := range hs {
		if b == nil || h.logp > b.logp {
			b = h
		}
	}
	if b == nil {
		return nil
	}
	return b.toks
}

// beamTDT is the release's beam search over tokens and durations: frame
// buckets of hypotheses; per round on a frame the beam best are kept, each
// extended by its beam best (token, duration) pairs; a zero duration stays
// on the frame (at most taTDTMaxSym rounds, then forced on by one).
func (m *TinyASR) beamTDT(enc []float32, t, lang, beam int) []TinyASRToken {
	if t == 0 {
		return nil
	}
	ep := m.jEnc.apply(enc, t)
	out, ids := &m.jOut[lang], m.jIDs[lang]
	buckets := make([][]*taHyp, t)
	var done []*taHyp
	buckets[0] = []*taHyp{{dec: m.newDecoding(lang)}}
	ihc := &taIhCache{}
	for i := 0; i < t; i++ {
		cur := buckets[i]
		buckets[i] = nil
		for round := 0; round <= taTDTMaxSym; round++ {
			if len(cur) == 0 {
				break
			}
			keep := min(beam, len(cur))
			for j := 0; j < keep; j++ {
				best := j
				for q := j + 1; q < len(cur); q++ {
					if cur[q].logp > cur[best].logp {
						best = q
					}
				}
				cur[j], cur[best] = cur[best], cur[j]
			}
			cur = cur[:keep]
			m.settle(cur, ihc)
			var stay []*taHyp
			nh := len(cur)
			hrows := m.jointRows(ep, i, cur)
			lgall := out.apply(hrows, nh)
			ldall := m.dur.apply(hrows, nh)
			vn, dn := len(lgall)/nh, len(ldall)/nh
			for hi, hy := range cur {
				lt := taLogSoftmax(lgall[hi*vn : (hi+1)*vn])
				ld := taLogSoftmax(ldall[hi*dn : (hi+1)*dn])
				kk := min(beam, len(lt))
				var top []taCand
				for idx, val := range lt {
					top = taInsertTop(top, taCand{score: val, k: idx}, kk)
				}
				var cand []taCand
				for _, tp := range top {
					for d, l := range ld {
						if ids[tp.k] == 0 && d == 0 {
							continue
						}
						cand = taInsertTop(cand, taCand{score: hy.logp + tp.score + l, k: tp.k, d: d}, beam)
					}
				}
				for _, c := range cand {
					id := ids[c.k]
					nh := &taHyp{dec: hy.dec, logp: c.score, toks: hy.toks, pending: hy.pending}
					if id != 0 {
						nh.toks = append(append(make([]TinyASRToken, 0, len(hy.toks)+1), hy.toks...), TinyASRToken{id, i, lt[c.k]})
						nh.pending = true
					}
					switch {
					case c.d == 0:
						stay = taPushHyp(stay, nh)
					case i+c.d >= t:
						done = taPushHyp(done, nh)
					default:
						buckets[i+c.d] = taPushHyp(buckets[i+c.d], nh)
					}
				}
			}
			cur = stay
		}
		for _, hy := range cur { // still on this frame after the rounds: forced on by one
			if hy.pending {
				hy.dec = m.advance(hy.dec, hy.toks[len(hy.toks)-1].ID)
				hy.pending = false
			}
			if i+1 >= t {
				done = taPushHyp(done, hy)
			} else {
				buckets[i+1] = taPushHyp(buckets[i+1], hy)
			}
		}
	}
	return taBest(done)
}

// Search decodes an encoder output (te frames): beam search of width
// beam (RNN-T: modified beam search; TDT: over tokens and durations), or
// greedy for beam 1.
func (m *TinyASR) Search(enc []float32, te, lang, beam int) []TinyASRToken {
	if beam > 1 {
		if m.dur != nil {
			return m.beamTDT(enc, te, lang, beam)
		}
		return m.beamRNNT(enc, te, lang, beam)
	}
	toks, _ := m.greedy(enc, te, lang, m.newDecoding(lang), 0)
	return toks
}

// Full is the second pass over a finished segment of 16 kHz audio.
func (m *TinyASR) Full(audio []float32, lang, beam int) []TinyASRToken {
	enc, te, ok := m.EncodeAudio(audio, lang)
	if !ok {
		return nil
	}
	return m.Search(enc, te, lang, beam)
}

// ParamCount is the number of weights the runtime holds (the per-language
// joiner rows counted once each).
func (m *TinyASR) ParamCount() int {
	n := len(m.decEmb) + len(m.decConv) + len(m.jEnc.W) + len(m.jDec.W)
	lin := func(l *taLinear) int { return len(l.W) + len(l.B) }
	e := &m.embed
	n += lin(&e.c0) + lin(&e.c1) + lin(&e.c2) + len(e.dwW) + lin(&e.pw1) + lin(&e.pw2) + lin(&e.out)
	for _, s := range m.stacks {
		for _, l := range s.layers {
			for _, x := range []*taLinear{&l.attn.inProj, &l.attn.pos, &l.ff1.in, &l.ff1.out, &l.ff2.in, &l.ff2.out, &l.ff3.in, &l.ff3.out,
				&l.nonlin.in, &l.nonlin.out, &l.sa1.in, &l.sa1.out, &l.sa2.in, &l.sa2.out, &l.conv1.in, &l.conv1.out, &l.conv2.in, &l.conv2.out} {
				n += lin(x)
			}
		}
	}
	if len(m.jOut) > 0 {
		n += len(m.jOut[0].W)
	}
	if m.lstm != nil {
		n += lin(&m.lstm.ih) + lin(&m.lstm.hh) + lin(&m.lstm.proj)
	}
	return n
}

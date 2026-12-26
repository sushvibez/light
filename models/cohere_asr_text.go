package models

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"unicode"

	"github.com/sushvibez/light/tokenizer"
)

// CohereASRTokens is the text side of a cohere_asr_v2 release: the decoder's
// SentencePiece BPE (tokenizer.json), the word timestamp head's vocabulary
// (alignment_tokenizer/tokenizer.json), the prompt and processor settings
// (processor_config.json).
type CohereASRTokens struct {
	Tok      *tokenizer.BPE // decoder vocabulary (normalizer applied by normalize)
	Align    *tokenizer.BPE // CTC head classes (normalizer applied by alignNormalize)
	charsMap *tokenizer.Precompiled
	special  map[int32]bool
	Blank    int32 // the CTC blank: the alignment vocabulary's "▁"
	Features CohereASRFeatureConfig
	Template []string // prompt_template
	Langs    []string
	// processor settings of the word boundary placement
	SubsamplingFactor int
	BoundaryWindow    float64
	BoundaryPenalty   float64
	BoundaryMinFrames int
}

// cohereLanguages are the release's languages (processor LANGUAGES).
var cohereLanguages = []string{"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}

// LoadCohereASRTokens reads the tokenizers and processor_config.json of a
// repo or folder.
func LoadCohereASRTokens(repo string) (*CohereASRTokens, error) {
	t := &CohereASRTokens{Features: DefaultCohereASRFeatures(), SubsamplingFactor: 8, BoundaryWindow: 48,
		BoundaryPenalty: 0.05, BoundaryMinFrames: 6, Langs: cohereLanguages,
		Template: []string{"▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"}}
	var pc struct {
		FE         *CohereASRFeatureConfig `json:"feature_extractor"`
		Sub        int                     `json:"subsampling_factor"`
		Window     *float64                `json:"word_boundary_window_frames"`
		Penalty    *float64                `json:"word_boundary_penalty"`
		MinFrames  *int                    `json:"word_boundary_min_duration_frames"`
		Template   []string                `json:"prompt_template"`
		PromptSlot struct {
			Language struct {
				Values []string `json:"values"`
			} `json:"language"`
		} `json:"prompt_slots"`
	}
	pc.FE = &t.Features
	if err := readRepoOrDirJSON(repo, "processor_config.json", &pc); err != nil {
		return nil, err
	}
	if pc.Sub > 0 {
		t.SubsamplingFactor = pc.Sub
	}
	if pc.Window != nil {
		t.BoundaryWindow = *pc.Window
	}
	if pc.Penalty != nil {
		t.BoundaryPenalty = *pc.Penalty
	}
	if pc.MinFrames != nil {
		t.BoundaryMinFrames = *pc.MinFrames
	}
	if len(pc.Template) > 0 {
		t.Template = pc.Template
	}
	if len(pc.PromptSlot.Language.Values) > 0 {
		t.Langs = pc.PromptSlot.Language.Values
	}
	if t.Features.MinEnergyWindow == 0 {
		t.Features.MinEnergyWindow = 1600
	}
	var err error
	var charsMap string
	if t.Tok, charsMap, t.special, err = loadNormalizerFreeBPE(repo, "tokenizer.json"); err != nil {
		return nil, err
	}
	if t.charsMap, err = tokenizer.NewPrecompiled(charsMap); err != nil {
		return nil, err
	}
	if t.Align, _, _, err = loadNormalizerFreeBPE(repo, "alignment_tokenizer/tokenizer.json"); err != nil {
		return nil, err
	}
	if t.Blank = t.Align.TokenToID("▁"); t.Blank < 0 {
		return nil, fmt.Errorf("cohere_asr_v2: alignment vocabulary has no ▁")
	}
	return t, nil
}

// loadNormalizerFreeBPE loads a SentencePiece BPE tokenizer.json with its
// normalizer removed (applied by the caller instead: the Precompiled charsmap
// and look-around regexes are not Light's generic normalizers), returning the
// Precompiled charsmap and the special added tokens.
func loadNormalizerFreeBPE(repo, name string) (*tokenizer.BPE, string, map[int32]bool, error) {
	p, err := repoFile(repo, name)
	if err != nil {
		return nil, "", nil, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, "", nil, err
	}
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, "", nil, fmt.Errorf("%s: %w", name, err)
	}
	var norm struct {
		Type        string `json:"type"`
		CharsMap    string `json:"precompiled_charsmap"`
		Normalizers []struct {
			Type     string `json:"type"`
			CharsMap string `json:"precompiled_charsmap"`
		} `json:"normalizers"`
	}
	charsMap := ""
	if json.Unmarshal(doc["normalizer"], &norm) == nil {
		charsMap = norm.CharsMap
		for _, n := range norm.Normalizers {
			if n.Type == "Precompiled" {
				charsMap = n.CharsMap
			}
		}
	}
	var added []struct {
		ID      int32 `json:"id"`
		Special bool  `json:"special"`
	}
	_ = json.Unmarshal(doc["added_tokens"], &added)
	special := map[int32]bool{}
	for _, a := range added {
		if a.Special {
			special[a.ID] = true
		}
	}
	doc["normalizer"] = json.RawMessage("null")
	stripped, err := json.Marshal(doc)
	if err != nil {
		return nil, "", nil, err
	}
	tok, err := tokenizer.LoadBPE(bytes.NewReader(stripped))
	if err != nil {
		return nil, "", nil, fmt.Errorf("%s: %w", name, err)
	}
	return tok, charsMap, special, nil
}

// Prompt is the decoder prompt for a language ("" or "auto": detect) and a
// transcript mode ("" or "verbatim" keeps disfluencies, "clean" removes
// them): ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|mode|> <|lang|>.
func (t *CohereASRTokens) Prompt(lang, mode string) ([]int64, error) {
	if lang == "" || lang == "auto" {
		lang = "unklang"
	} else if lang = strings.ToLower(lang); !slices.Contains(t.Langs, lang) {
		return nil, fmt.Errorf("cohere_asr_v2: unsupported language %q (one of %s, or none to detect it)", lang, strings.Join(t.Langs, ", "))
	}
	if mode == "" {
		mode = "verbatim"
	}
	if mode != "verbatim" && mode != "clean" {
		return nil, fmt.Errorf("cohere_asr_v2: transcript mode %q (verbatim or clean)", mode)
	}
	ids := make([]int64, 0, len(t.Template))
	for _, s := range t.Template {
		s = strings.NewReplacer("{transcript_mode}", mode, "{language}", lang).Replace(s)
		id := t.Tok.TokenToID(s)
		if id < 0 {
			return nil, fmt.Errorf("cohere_asr_v2: prompt token %q not in the vocabulary", s)
		}
		ids = append(ids, int64(id))
	}
	return ids, nil
}

// Decode is the processor's decode with skip_special_tokens: the text of ids
// without the special tokens, trimmed.
func (t *CohereASRTokens) Decode(ids []int64) string {
	keep := make([]int32, 0, len(ids))
	for _, id := range ids {
		if !t.special[int32(id)] {
			keep = append(keep, int32(id))
		}
	}
	return strings.TrimSpace(tokenizer.ReplaceInvalidUTF8(t.Tok.Decode(keep)))
}

// normalize is tokenizer.json's normalizer: Precompiled, Prepend ▁, ▁ for spaces.
func (t *CohereASRTokens) normalize(s string) string {
	s = t.charsMap.Normalize(s)
	if s == "" {
		return s
	}
	return strings.ReplaceAll("▁"+s, " ", "▁")
}

// Tokenize is tokenizer.tokenize(text): the decoder vocabulary's pieces.
func (t *CohereASRTokens) Tokenize(text string) []string {
	ids := t.Tok.Encode(t.normalize(text))
	out := make([]string, len(ids))
	for i, id := range ids {
		out[i] = t.Tok.IDToToken(id)
	}
	return out
}

// pieceText is convert_tokens_to_string([piece]): ▁ as a space, a byte
// token as its byte (U+FFFD when not valid UTF-8 alone), one leading space
// dropped.
func pieceText(piece string) string {
	if len(piece) == 6 && strings.HasPrefix(piece, "<0x") && strings.HasSuffix(piece, ">") {
		var b byte
		if _, err := fmt.Sscanf(piece[3:5], "%02X", &b); err == nil {
			piece = tokenizer.ReplaceInvalidUTF8(string([]byte{b}))
		}
	}
	return strings.TrimPrefix(strings.ReplaceAll(piece, "▁", " "), " ")
}

// splitWords is the processor's _split_words: the words of the normalized
// text split before each ▁ (Metaspace, prepend never), or for Chinese and
// Japanese (noSpace) the tokenizer's pieces.
func (t *CohereASRTokens) splitWords(text string, noSpace bool) []string {
	var pieces []string
	if noSpace {
		pieces = t.Tokenize(text)
	} else {
		norm := t.normalize(text)
		start := 0
		for i := range norm {
			if strings.HasPrefix(norm[i:], "▁") && i > start {
				pieces = append(pieces, norm[start:i])
				start = i
			}
		}
		if start < len(norm) {
			pieces = append(pieces, norm[start:])
		}
	}
	words := make([]string, len(pieces))
	for i, p := range pieces {
		words[i] = pieceText(p)
	}
	return words
}

// alignNormalize is the alignment tokenizer's normalizer: whitespace runs
// (and U+001C–U+001F) to one space, U+066B between digits to ".", control,
// punctuation and symbol characters dropped except a "." between digits,
// stripped, Precompiled, then ▁ prepended and for spaces.
func (t *CohereASRTokens) alignNormalize(s string) string {
	var b strings.Builder
	inSpace := false
	for _, r := range s {
		if unicode.IsSpace(r) || (r >= 0x1C && r <= 0x1F) {
			if !inSpace {
				b.WriteByte(' ')
			}
			inSpace = true
			continue
		}
		inSpace = false
		b.WriteRune(r)
	}
	rs := []rune(b.String())
	digit := func(i int) bool { return i >= 0 && i < len(rs) && unicode.In(rs[i], unicode.Nd, unicode.No) }
	for i, r := range rs {
		if r == 0x066B && digit(i-1) && digit(i+1) {
			rs[i] = '.'
		}
	}
	b.Reset()
	for i, r := range rs {
		if r == '.' {
			if digit(i-1) && digit(i+1) {
				b.WriteRune(r)
			}
			continue
		}
		if unicode.In(r, unicode.C, unicode.P, unicode.S) {
			continue
		}
		b.WriteRune(r)
	}
	s = strings.TrimFunc(b.String(), unicode.IsSpace)
	s = t.charsMap.Normalize(s)
	if s == "" {
		return s
	}
	return strings.ReplaceAll("▁"+s, " ", "▁")
}

// casefold is Python's str.casefold for the languages of the release: lower
// case plus the full foldings that expand (ß, ŉ, ǰ, ΐ, ΰ, և, ẖ–ẚ, ﬀ–ﬆ) and
// the final sigma.
func casefold(s string) string {
	var b strings.Builder
	for _, r := range s {
		switch r {
		case 'ß', 'ẞ':
			b.WriteString("ss")
		case 'ς':
			b.WriteRune('σ')
		case 'ſ':
			b.WriteRune('s')
		case 'İ':
			b.WriteString("i\u0307")
		case 'ŉ':
			b.WriteString("ʼn")
		case 'ǰ':
			b.WriteString("j\u030c")
		case 'ΐ':
			b.WriteString("ι\u0308\u0301")
		case 'ΰ':
			b.WriteString("υ\u0308\u0301")
		case 'և':
			b.WriteString("եւ")
		case 'ẖ':
			b.WriteString("h\u0331")
		case 'ẗ':
			b.WriteString("t\u0308")
		case 'ẘ':
			b.WriteString("w\u030a")
		case 'ẙ':
			b.WriteString("y\u030a")
		case 'ẚ':
			b.WriteString("aʾ")
		case 'ﬀ':
			b.WriteString("ff")
		case 'ﬁ':
			b.WriteString("fi")
		case 'ﬂ':
			b.WriteString("fl")
		case 'ﬃ':
			b.WriteString("ffi")
		case 'ﬄ':
			b.WriteString("ffl")
		case 'ﬅ', 'ﬆ':
			b.WriteString("st")
		default:
			b.WriteRune(unicode.ToLower(r))
		}
	}
	return b.String()
}

// CohereASRWordLabels is one word of a text and its CTC labels (none for a
// word of punctuation only).
type CohereASRWordLabels struct {
	Word   string
	Labels []int32
}

// WordLabels is the processor's _map_to_ctc_labels: each word (split as
// splitWords) with the alignment vocabulary's ids of its case-folded text,
// blank dropped. The word's NFKC is not applied: the words come from the
// tokenizer's normalized text, NFKC already.
func (t *CohereASRTokens) WordLabels(text string, noSpace bool) []CohereASRWordLabels {
	var out []CohereASRWordLabels
	for _, w := range t.splitWords(text, noSpace) {
		var labels []int32
		if norm := t.alignNormalize(casefold(w)); norm != "" {
			for _, id := range t.Align.Encode(norm) {
				if id != t.Blank {
					labels = append(labels, id)
				}
			}
		}
		out = append(out, CohereASRWordLabels{w, labels})
	}
	return out
}

// isChineseOrJapaneseChar is the processor's _is_chinese_or_japanese_char.
func isChineseOrJapaneseChar(r rune) bool {
	return (r >= 0x4E00 && r <= 0x9FFF) || (r >= 0x3400 && r <= 0x4DBF) || (r >= 0x20000 && r <= 0x2A6DF) ||
		(r >= 0x2A700 && r <= 0x2B73F) || (r >= 0x2B740 && r <= 0x2B81F) || (r >= 0x2B820 && r <= 0x2CEAF) ||
		(r >= 0xF900 && r <= 0xFAFF) || (r >= 0x2F800 && r <= 0x2FA1F) || (r >= 0x3040 && r <= 0x30FF) ||
		(r >= 0x31F0 && r <= 0x31FF) || (r >= 0xFF66 && r <= 0xFF9F)
}

// CohereNoSpaceText reports whether text is mostly Chinese characters or
// kana (joined without spaces when the language was detected).
func CohereNoSpaceText(text string) bool { return cohereNoSpace("", text) }

// cohereNoSpace reports whether text in lang is written without spaces:
// Chinese and Japanese, or (lang "") mostly Chinese characters or kana.
func cohereNoSpace(lang, text string) bool {
	if lang == "zh" || lang == "ja" {
		return true
	}
	if lang != "" && lang != "auto" {
		return false
	}
	letters, cj := 0, 0
	for _, r := range text {
		if unicode.IsLetter(r) {
			letters++
			if isChineseOrJapaneseChar(r) {
				cj++
			}
		}
	}
	return 2*cj > letters
}

// CohereASRWord is one timed word: start and end in seconds.
type CohereASRWord struct {
	Text  string  `json:"text"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

// CohereASRAlignment is align_word_timestamps' output for one audio.
type CohereASRAlignment struct {
	Text      string          `json:"text"`
	Words     []CohereASRWord `json:"words"`
	Unaligned []string        `json:"unaligned_words,omitempty"`
	Error     string          `json:"alignment_error,omitempty"`
}

// AlignRow times the words of text on one chunk (the processor's _align_row
// and _time_words): forced alignment of the words' CTC labels on the word
// timestamp head's frames (ctc: (ceil(specFrames/8), Va) logits), each
// word's span refined to the spectrogram frames with the word boundary
// head's logits (boundary: (specFrames, 2); nil keeps the CTC times).
// Returns the timed words (seconds from the chunk's start), the words that
// could not be timed, and what went wrong ("" if nothing).
func (t *CohereASRTokens) AlignRow(text, lang string, ctc []float32, vocab int, boundary []float32, specFrames int) ([]CohereASRWord, []string, string) {
	words := t.WordLabels(text, cohereNoSpace(lang, text))
	var labels []int32
	for _, w := range words {
		labels = append(labels, w.Labels...)
	}
	if len(labels) == 0 {
		return nil, nil, ""
	}
	repeats := 0
	for i := 1; i < len(labels); i++ {
		if labels[i] == labels[i-1] {
			repeats++
		}
	}
	sf := t.SubsamplingFactor
	frames := (specFrames + sf - 1) / sf
	split := 0
	for _, parts := range []int{1, 2} {
		if frames*parts >= len(labels)+repeats {
			split = parts
			break
		}
	}
	if split == 0 {
		var un []string
		for _, w := range words {
			if len(w.Labels) > 0 {
				un = append(un, w.Word)
			}
		}
		return nil, un, fmt.Sprintf("%d frames are too few for %d CTC labels with %d adjacent repeats, even with each frame split in two.", frames, len(labels), repeats)
	}
	lp := make([]float32, frames*split*vocab)
	for f := range frames {
		row := logSoftmax32(ctc[f*vocab : (f+1)*vocab])
		for s := range split {
			copy(lp[(f*split+s)*vocab:], row)
		}
	}
	path := ctcForcedAlign(lp, frames*split, vocab, labels, t.Blank)
	step := sf / split
	var spans [][2]int
	for _, s := range ctcMergeTokens(path, t.Blank) {
		spans = append(spans, [2]int{s[0] * step, s[1] * step})
	}
	timed, msg := t.timeWords(words, spans, boundary, specFrames)
	return timed, nil, msg
}

// CohereASRChunkLogits is one chunk's alignment logits: the word timestamp
// head's (ceil(SpecFrames/8), Va) and the word boundary head's
// (SpecFrames, 2) (nil: CTC times only).
type CohereASRChunkLogits struct {
	CTC, Boundary []float32
	SpecFrames    int
}

// AlignAcross times one text over the chunks of one long audio as if their
// frames were one sequence, each frame timed from its own chunk's start (the
// processor's _align_text_across_chunks): word times in seconds from the
// start of the audio, the words that run past the audio (unaligned), and
// what went wrong. One chunk is AlignRow. Boundary logits are used only when
// every chunk has them.
func (t *CohereASRTokens) AlignAcross(text, lang string, chunks []CohereASRChunkLogits, vocab int) ([]CohereASRWord, []string, string) {
	if len(chunks) == 1 {
		c := chunks[0]
		return t.AlignRow(text, lang, c.CTC, vocab, c.Boundary, c.SpecFrames)
	}
	sf := t.SubsamplingFactor
	lengths := make([]int, len(chunks))
	numFrames := make([]int, len(chunks))
	for i, c := range chunks {
		lengths[i] = c.SpecFrames
		numFrames[i] = (c.SpecFrames + sf - 1) / sf
	}
	words := t.WordLabels(text, cohereNoSpace(lang, text))
	var labels []int32
	for _, w := range words {
		labels = append(labels, w.Labels...)
	}
	spans := t.alignLabelsAcross(labels, chunks, numFrames, vocab)

	// words with all their labels kept are timed; the rest run past the audio
	var kept []CohereASRWordLabels
	keptLabels, keptTimeable := 0, 0
	for _, w := range words {
		if keptLabels+len(w.Labels) > len(spans) {
			break
		}
		kept = append(kept, w)
		keptLabels += len(w.Labels)
		if len(w.Labels) > 0 {
			keptTimeable++
		}
	}
	var unaligned []string
	timeable := 0
	for _, w := range words {
		if len(w.Labels) > 0 {
			if timeable >= keptTimeable {
				unaligned = append(unaligned, w.Word)
			}
			timeable++
		}
	}

	// spans of the head's frames on the spectrogram frames of the whole audio
	var frameStarts, chunkEnds []int
	chunkStart, total := 0, 0
	for i, n := range numFrames {
		for k := range n {
			frameStarts = append(frameStarts, chunkStart+sf*k)
			chunkEnds = append(chunkEnds, chunkStart+lengths[i])
		}
		chunkStart += lengths[i]
	}
	total = chunkStart
	labelSpans := make([][2]int, keptLabels)
	for i, s := range spans[:keptLabels] {
		labelSpans[i] = [2]int{frameStarts[s[0]], min(frameStarts[s[1]-1]+sf, chunkEnds[s[1]-1])}
	}
	var boundary []float32
	for _, c := range chunks {
		if c.Boundary == nil {
			boundary = nil
			break
		}
		boundary = append(boundary, c.Boundary[:2*c.SpecFrames]...)
	}
	var timed []CohereASRWord
	msg := ""
	if keptLabels > 0 {
		timed, msg = t.timeWords(kept, labelSpans, boundary, total)
	}
	if len(unaligned) > 0 {
		leftover := fmt.Sprintf("The last %d words of the text could not be aligned; it may not match the audio.", len(unaligned))
		if msg == "" {
			msg = leftover
		} else {
			msg = leftover + " " + msg
		}
	}
	return timed, unaligned, msg
}

// alignLabelsAcross is the processor's _align_labels_across_chunks: each
// label's [start, end) frame of the head over all the chunks, for as many
// labels as the audio holds. What is left of the labels is aligned over the
// chunks not aligned yet and the next two, followed (unless they reach the
// end of the audio with frames enough) by free frames (log-probability 0 for
// every class) where labels past the audio land. The alignment is kept up to
// its first cut when it is on a blank on both sides of it; otherwise the next
// alignment starts from the same chunk.
func (t *CohereASRTokens) alignLabelsAcross(labels []int32, chunks []CohereASRChunkLogits, numFrames []int, vocab int) [][2]int {
	n := len(chunks)
	sum := func(a, b int) int {
		s := 0
		for _, v := range numFrames[a:b] {
			s += v
		}
		return s
	}
	var spans [][2]int
	var window [][]float32 // log-probs (frames × vocab) of the chunks from firstChunk on
	firstChunk, firstLabel := 0, 0
	for cut := 1; cut <= n; cut++ {
		if firstLabel == len(labels) {
			break
		}
		stop := min(cut+2, n)
		reachesEnd := stop == n
		endLabel := len(labels)
		if !reachesEnd {
			endLabel = min(len(labels), firstLabel+sum(firstChunk, stop))
		}
		for c := firstChunk + len(window); c < stop; c++ {
			lp := make([]float32, numFrames[c]*vocab)
			for f := range numFrames[c] {
				copy(lp[f*vocab:], logSoftmax32(chunks[c].CTC[f*vocab:(f+1)*vocab]))
			}
			window = append(window, lp)
		}
		piece := labels[firstLabel:endLabel]
		repeats := 0
		for i := 1; i < len(piece); i++ {
			if piece[i] == piece[i-1] {
				repeats++
			}
		}
		var lp []float32
		for _, w := range window {
			lp = append(lp, w...)
		}
		T := len(lp) / vocab
		if !reachesEnd || T < len(piece)+repeats {
			lp = append(lp, make([]float32, (len(piece)+repeats)*vocab)...)
			T += len(piece) + repeats
		}
		path := ctcForcedAlign(lp, T, vocab, piece, t.Blank)
		end := sum(firstChunk, cut)
		if cut < n && !(path[end-1] == t.Blank && path[end] == t.Blank) {
			continue
		}
		offset := sum(0, firstChunk)
		kept := ctcMergeTokens(path[:end], t.Blank)
		for _, s := range kept {
			spans = append(spans, [2]int{s[0] + offset, s[1] + offset})
		}
		window = window[cut-firstChunk:]
		firstChunk, firstLabel = cut, firstLabel+len(kept)
	}
	return spans
}

func logSoftmax32(x []float32) []float32 {
	mx := x[0]
	for _, v := range x {
		mx = max(mx, v)
	}
	var sum float64
	for _, v := range x {
		sum += math.Exp(float64(v - mx))
	}
	ls := float32(math.Log(sum))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v - mx - ls
	}
	return out
}

func (t *CohereASRTokens) timeWords(words []CohereASRWordLabels, labelSpans [][2]int, boundary []float32, frames int) ([]CohereASRWord, string) {
	hop := float64(t.Features.Hop) / float64(t.Features.SamplingRate)
	type span struct {
		word       string
		start, end int
	}
	var ws []span
	k := 0
	for _, w := range words {
		if len(w.Labels) == 0 {
			continue
		}
		first, last := labelSpans[k], labelSpans[k+len(w.Labels)-1]
		k += len(w.Labels)
		ws = append(ws, span{w.Word, first[0], last[1]})
	}
	round := func(x float64) float64 { return math.Round(x*100) / 100 }
	ctcTimed := make([]CohereASRWord, len(ws))
	for i, w := range ws {
		ctcTimed[i] = CohereASRWord{w.word, round(float64(w.start) * hop), round(float64(min(w.end, frames)) * hop)}
	}
	if boundary == nil {
		return ctcTimed, ""
	}
	start := make([]float64, frames+1)
	end := make([]float64, frames+1)
	logSig := func(x float32) float64 {
		// log-sigmoid in F32 as torch, then widened
		v := float64(x)
		if v >= 0 {
			return float64(float32(-math.Log1p(math.Exp(-v))))
		}
		return float64(float32(v - math.Log1p(math.Exp(v))))
	}
	for f := range frames {
		start[f], end[f] = logSig(boundary[2*f]), logSig(boundary[2*f+1])
	}
	start[frames], end[frames] = start[frames-1], end[frames-1]
	anchors := make([][2]float64, len(ws))
	for i, w := range ws {
		anchors[i] = [2]float64{float64(w.start), float64(w.end)}
	}
	b := placeWordBoundaries(start, end, anchors, t.BoundaryWindow, t.BoundaryPenalty, t.BoundaryMinFrames)
	if b == nil {
		return ctcTimed, fmt.Sprintf("Infeasible word boundary placement: %d words in %d spectrogram frames with `word_boundary_min_duration_frames=%d` and `word_boundary_window_frames=%v`; the words keep the word timestamp head's times.",
			len(ws), frames, t.BoundaryMinFrames, t.BoundaryWindow)
	}
	out := make([]CohereASRWord, len(ws))
	for i, w := range ws {
		out[i] = CohereASRWord{w.word, round(float64(b[i][0]) * hop), round(float64(b[i][1]) * hop)}
	}
	return out, ""
}

// ctcForcedAlign is torchaudio's forced_align (CPU kernel): the Viterbi path
// of the CTC topology over log-probs (T × V, row-major) for targets, in F32
// with its tie-breaking (stay over advance over skip on equal scores, the
// last state over the second to last). Returns one label per frame.
func ctcForcedAlign(lp []float32, T, V int, tg []int32, blank int32) []int32 {
	L := len(tg)
	S := 2*L + 1
	ninf := float32(math.Inf(-1))
	alphas := [2][]float32{make([]float32, S), make([]float32, S)}
	for i := range S {
		alphas[0][i], alphas[1][i] = ninf, ninf
	}
	back := make([]int8, T*S)
	R := 0
	for i := 1; i < L; i++ {
		if tg[i] == tg[i-1] {
			R++
		}
	}
	label := func(i int) int32 {
		if i%2 == 0 {
			return blank
		}
		return tg[i/2]
	}
	start := 1
	if T-(L+R) > 0 {
		start = 0
	}
	end := 2
	if S == 1 {
		end = 1
	}
	for i := start; i < end; i++ {
		alphas[0][i] = lp[int(label(i))]
	}
	for t := 1; t < T; t++ {
		if T-t <= L+R {
			if start%2 == 1 && tg[start/2] != tg[start/2+1] {
				start++
			}
			start++
		}
		if t <= L+R {
			if end%2 == 0 && end < 2*L && tg[end/2-1] != tg[end/2] {
				end++
			}
			end++
		}
		loop := start
		cur, prev := alphas[t%2], alphas[(t-1)%2]
		for j := range S {
			cur[j] = ninf
		}
		row := lp[t*V : (t+1)*V]
		if start == 0 {
			cur[0] = prev[0] + row[blank]
			back[t*S] = 0
			loop++
		}
		for i := loop; i < end; i++ {
			x0, x1, x2 := prev[i], prev[i-1], ninf
			if i%2 != 0 && i != 1 && tg[i/2] != tg[i/2-1] {
				x2 = prev[i-2]
			}
			var res float32
			switch {
			case x2 > x1 && x2 > x0:
				res, back[t*S+i] = x2, 2
			case x1 > x0 && x1 > x2:
				res, back[t*S+i] = x1, 1
			default:
				res, back[t*S+i] = x0, 0
			}
			cur[i] = res + row[label(i)]
		}
	}
	last := alphas[(T-1)%2]
	ltr := S - 2
	if S == 1 || last[S-1] > last[S-2] {
		ltr = S - 1
	}
	path := make([]int32, T)
	for t := T - 1; t >= 0; t-- {
		path[t] = label(ltr)
		ltr -= int(back[t*S+ltr])
	}
	return path
}

// ctcMergeTokens is torchaudio's merge_tokens: the [start, end) frames of
// each run of one non-blank label.
func ctcMergeTokens(path []int32, blank int32) [][2]int {
	var out [][2]int
	for s := 0; s < len(path); {
		e := s + 1
		for e < len(path) && path[e] == path[s] {
			e++
		}
		if path[s] != blank {
			out = append(out, [2]int{s, e})
		}
		s = e
	}
	return out
}

// placeWordBoundaries is the processor's _place_word_boundaries: a dynamic
// program placing start_1 < end_1 ≤ start_2 < end_2 ≤ … (each word at least
// minDur frames) with each boundary within window frames of its anchor,
// maximising the boundary scores minus penalty per frame from the anchors.
// nil when no placement satisfies the constraints.
func placeWordBoundaries(startScores, endScores []float64, anchors [][2]float64, window, penalty float64, minDur int) [][2]int {
	if len(anchors) == 0 {
		return [][2]int{}
	}
	const unreachable = -1e18
	n := len(startScores)
	type bp struct {
		start int
		index []int
	}
	backs := make([]*bp, 0, 2*len(anchors))
	var prevStart int
	var prevValues, prevBest []float64
	var prevBestIdx []int
	for b := range 2 * len(anchors) {
		anchor := anchors[b/2][b%2]
		low := int(math.Max(0, math.Floor(anchor-window)))
		high := int(math.Min(float64(n-1), math.Ceil(anchor+window)))
		if low > high {
			return nil
		}
		src := startScores
		if b%2 == 1 {
			src = endScores
		}
		values := make([]float64, high-low+1)
		for i := range values {
			values[i] = src[low+i] - penalty*math.Abs(float64(low+i)-anchor)
		}
		if prevValues == nil {
			backs = append(backs, nil)
		} else {
			gap := 0
			if b%2 == 1 {
				gap = minDur
			}
			idx := make([]int, len(values))
			for i := range values {
				latest := min(low+i-gap, prevStart+len(prevValues)-1) - prevStart
				best := unreachable
				if latest >= 0 {
					best = prevBest[latest]
					idx[i] = prevBestIdx[latest]
				}
				if best > unreachable/2 {
					values[i] += best
				} else {
					values[i] = unreachable
				}
			}
			backs = append(backs, &bp{prevStart, idx})
		}
		mx := values[0]
		for _, v := range values {
			mx = max(mx, v)
		}
		if mx < unreachable/2 {
			return nil
		}
		prevStart, prevValues = low, values
		prevBest = make([]float64, len(values))
		prevBestIdx = make([]int, len(values))
		run, runIdx := math.Inf(-1), 0
		for i, v := range values {
			run = max(run, v)
			prevBest[i] = run
			if v >= run {
				runIdx = max(runIdx, i)
			}
			prevBestIdx[i] = runIdx
		}
	}
	arg := 0
	for i, v := range prevValues {
		if v > prevValues[arg] {
			arg = i
		}
	}
	pos := prevStart + arg
	path := []int{pos}
	windowStart := prevStart
	for b := 2*len(anchors) - 1; b > 0; b-- {
		bk := backs[b]
		pos = bk.start + bk.index[pos-windowStart]
		windowStart = bk.start
		path = append(path, pos)
	}
	slices.Reverse(path)
	out := make([][2]int, len(anchors))
	for w := range anchors {
		out[w] = [2]int{path[2*w], path[2*w+1]}
	}
	return out
}

package tokenizer

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
	"unicode"
)

// BPE is a byte-level Byte-Pair-Encoding tokenizer compatible with the
// Hugging Face / GPT-2 convention.
//
// Encoding flow:
//  1. Special tokens (e.g. `<|im_start|>`) are scanned out as atomic
//     matches, longest-first. Their IDs are emitted directly.
//  2. The remaining text is pre-tokenized with the GPT-2 regex
//     (contractions, words, numbers, punctuation, whitespace).
//  3. Each pre-token is byte-encoded via the GPT-2 byte-to-unicode table.
//  4. Greedy-lowest-rank BPE merges are applied until none remain.
//  5. Each final piece is looked up in the vocabulary.
//
// Decoding reverses steps 4 and 3 and reconstructs the original UTF-8 bytes.
type BPE struct {
	vocab         map[string]int32
	vocabReverse  map[int32]string
	merges        map[mergeKey]int32 // rank; lower = preferred
	byteEncoder   [256]rune
	byteDecoder   map[rune]byte
	preTokenRE    *regexp.Regexp
	preTokenize   func(string) []string // gpt2PreTokenize, or a tokenizer's own chain (GGUF / llama.cpp, Split regexes); preTokenRE when nil
	ignoreMerges  bool                  // llama.cpp ignore_merges: a pre-token that is itself a vocab entry skips BPE
	specials      map[string]int32      // surface-form → id, atomic at encode time
	specialsByLen []string              // specials sorted longest first for greedy match
	specialRStrip map[string]bool       // special swallows the whitespace after it
	specialLStrip map[string]bool       // special swallows the whitespace before it
	post          *PostProcessor        // tokenizer.json post_processor (EncodeWithSpecial), or nil

	// SentencePiece mode (Llama-2 / Mistral / Phi-3 `tokenizer.json`: model
	// BPE with byte_fallback and no pre_tokenizer). Each special-free segment
	// is normalized (Prepend "▁", Replace " "→"▁"), BPE runs over runes
	// rather than GPT-2 byte-encoded text, and runes missing from the vocab
	// expand to `<0xNN>` byte pieces.
	spm             bool
	spmStripLeading bool // decoder has a Strip step: drop one leading space on decode
	spmSplit        bool // Metaspace split: BPE runs per "▁"-led word, not over the whole segment
	// Metaspace prepend_scheme "first": the replacement ("▁") is prepended
	// only to text at the very start of the input, not after a special
	// token. "" otherwise (the normalizer prepends, if at all).
	spmPrependFirst string
	byteFallback    bool
	normalizer      *textNormalizer
	unkID           int32 // -1 when absent

	// Byte-level BPE with a tokenizer.json normalizer (Apertus: Replace
	// "<think>" -> "<|inner_prefix|>", ...): text between added tokens is
	// normalized, then split again on the added tokens marked normalized
	// (matched in normalized text, as HF's AddedVocabulary does), then
	// pre-tokenized. nil when the normalizer has no step Light applies.
	byteNorm     *textNormalizer
	normSpecials []string        // normalized added tokens, longest first
	normalized   map[string]bool // the same as a set: not matched in the raw text

	// Greedy longest match (the RWKV World TRIE_TOKENIZER, LoadRWKVWorld):
	// raw token bytes -> id, and the longest entry's length. Set, it
	// replaces pre-tokenization and merges.
	longestVocab map[string]int32
	longestLen   int
}

type mergeKey struct {
	A, B string
}

// DefaultPreTokenPattern is an RE2-compatible approximation of GPT-2's
// pre-tokenization regex, its lookahead `\s+(?!\S)` written as `\s+`. NewBPE
// splits with gpt2PreTokenize instead, which keeps the lookahead's effect:
// the last space of a run before a word goes with the word ("  leading" is
// " " + " leading" in transformers, not "  " + "leading").
const DefaultPreTokenPattern = `'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}]+| ?[\p{N}]+| ?[^\s\p{L}\p{N}]+|\s+`

// gpt2PreTokenize is GPT-2's full regex through newRegexChain: the default
// for byte-level BPE with a bare ByteLevel pre-tokenizer (RoBERTa, GPT-2).
var gpt2PreTokenize = func() func(string) []string {
	f, err := newRegexChain([]string{reGPT2})
	if err != nil {
		panic(err)
	}
	return f
}()

// NewBPE constructs a BPE from a vocab and merge list. Merges are given in
// the form "A B" (space-separated); their position in the slice is their
// rank (0 = highest priority).
func NewBPE(vocab map[string]int32, merges []string) (*BPE, error) {
	if len(vocab) == 0 {
		return nil, fmt.Errorf("tokenizer: empty vocab")
	}
	mergeMap := make(map[mergeKey]int32, len(merges))
	for rank, line := range merges {
		parts := strings.SplitN(line, " ", 2)
		if len(parts) != 2 {
			return nil, fmt.Errorf("tokenizer: malformed merge line %q at rank %d", line, rank)
		}
		mergeMap[mergeKey{parts[0], parts[1]}] = int32(rank)
	}
	rev := make(map[int32]string, len(vocab))
	for tok, id := range vocab {
		rev[id] = tok
	}
	re, err := regexp.Compile(DefaultPreTokenPattern)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: pre-token regex: %w", err)
	}
	b := &BPE{
		vocab:         vocab,
		vocabReverse:  rev,
		merges:        mergeMap,
		preTokenRE:    re,
		preTokenize:   gpt2PreTokenize,
		byteDecoder:   make(map[rune]byte, 256),
		specials:      map[string]int32{},
		specialRStrip: map[string]bool{},
		specialLStrip: map[string]bool{},
		unkID:         -1,
	}
	buildByteEncoder(&b.byteEncoder, b.byteDecoder)
	return b, nil
}

// SetSentencePiece switches the encoder to SentencePiece-style BPE (see the
// struct comment). norm may be nil; byteFallback enables `<0xNN>` pieces for
// runes outside the vocab, otherwise they map to unk (or are dropped when
// unk is empty).
func (b *BPE) SetSentencePiece(norm *textNormalizer, byteFallback bool, unk string) {
	b.spm = true
	b.byteFallback = byteFallback
	b.normalizer = norm
	if id, ok := b.vocab[unk]; ok && unk != "" {
		b.unkID = id
	}
}

// SetPreTokenizer replaces the GPT-2 regex pre-tokenizer with fn, which
// must split a special-free text segment into the pieces BPE runs over.
func (b *BPE) SetPreTokenizer(fn func(string) []string) { b.preTokenize = fn }

// SetIgnoreMerges is tokenizer.json's and llama.cpp's `ignore_merges` (Llama 3, Qwen4): a
// pre-token that is already a vocabulary entry is emitted without merging.
func (b *BPE) SetIgnoreMerges(v bool) { b.ignoreMerges = v }

// IsSentencePiece reports whether the SentencePiece encoding path is active.
func (b *BPE) IsSentencePiece() bool { return b.spm }

// SetSpecialStrip records HF added_tokens `lstrip` / `rstrip`: a special
// with rstrip also consumes the whitespace that follows it (Phi-3's
// `<|end|>\n`), lstrip the whitespace before it.
func (b *BPE) SetSpecialStrip(text string, lstrip, rstrip bool) {
	if lstrip {
		b.specialLStrip[text] = true
	}
	if rstrip {
		b.specialRStrip[text] = true
	}
}

// RegisterSpecial marks `text` as an atomic token: the encoder will emit
// `id` whenever it sees `text` verbatim, without running BPE on the bytes.
// Loaders use this for `added_tokens` in HF `tokenizer.json` files.
func (b *BPE) RegisterSpecial(text string, id int32) {
	if text == "" {
		return
	}
	if _, exists := b.specials[text]; !exists {
		// Insert sorted by length descending so the greedy match is correct.
		b.specialsByLen = append(b.specialsByLen, text)
		// Bubble-sort up — n is tiny (a handful of tokens), so a one-liner
		// is fine and easier to read than sort.Slice.
		for i := len(b.specialsByLen) - 1; i > 0; i-- {
			if len(b.specialsByLen[i]) > len(b.specialsByLen[i-1]) {
				b.specialsByLen[i], b.specialsByLen[i-1] = b.specialsByLen[i-1], b.specialsByLen[i]
			} else {
				break
			}
		}
	}
	b.specials[text] = id
	b.vocab[text] = id
	b.vocabReverse[id] = text
}

// VocabSize returns the number of tokens in the vocabulary.
func (b *BPE) VocabSize() int { return len(b.vocab) }

// Encode tokenizes text into a list of token IDs. Special tokens (registered
// via `added_tokens` in tokenizer.json) are matched atomically before BPE.
// Unknown pieces are silently dropped.
func (b *BPE) Encode(text string) []int32 {
	if text == "" {
		return nil
	}
	var out []int32
	for i, segment := range b.splitOnSpecials(text) {
		if id, ok := segment.specialID(); ok {
			out = append(out, id)
			continue
		}
		if b.byteNorm != nil && !b.spm {
			out = b.encodeNormalized(segment.text, out)
			continue
		}
		seg := segment.text
		if p := b.spmPrependFirst; p != "" && b.spm && i == 0 && seg != "" && !strings.HasPrefix(seg, " ") && !strings.HasPrefix(seg, p) {
			seg = p + seg
		}
		out = append(out, b.encodePlain(seg)...)
	}
	return out
}

// encodeNormalized appends the ids of a special-free segment of a
// byte-level BPE with a normalizer: normalize, split on the normalized
// added tokens (longest first), BPE the rest.
func (b *BPE) encodeNormalized(text string, out []int32) []int32 {
	text = b.byteNorm.apply(text)
	start := 0
	for i := 0; i < len(text); {
		matched := ""
		for _, s := range b.normSpecials {
			if strings.HasPrefix(text[i:], s) {
				matched = s
				break
			}
		}
		if matched == "" {
			i++
			continue
		}
		out = append(out, b.encodePlain(text[start:i])...)
		out = append(out, b.specials[matched])
		i += len(matched)
		start = i
	}
	return append(out, b.encodePlain(text[start:])...)
}

// setByteLevelNormalizer installs a normalizer on the byte-level path and
// the added tokens matched after it (see BPE.byteNorm).
func (b *BPE) setByteLevelNormalizer(n *textNormalizer, normalized []string) {
	if n == nil || len(n.steps) == 0 {
		return
	}
	b.byteNorm = n
	b.normSpecials = append([]string(nil), normalized...)
	b.normalized = make(map[string]bool, len(normalized))
	for _, s := range normalized {
		b.normalized[s] = true
	}
	sort.SliceStable(b.normSpecials, func(i, j int) bool { return len(b.normSpecials[i]) > len(b.normSpecials[j]) })
}

// EncodePlain is Encode with no special tokens: "<|im_end|>" in text is
// ordinary characters (tiktoken's encode_ordinary).
func (b *BPE) EncodePlain(text string) []int32 { return b.encodePlain(text) }

// encodePlain runs the GPT-2 BPE pipeline on a special-token-free segment.
func (b *BPE) encodePlain(text string) []int32 {
	if text == "" {
		return nil
	}
	if b.longestVocab != nil {
		return b.encodeLongest(text)
	}
	if b.spm {
		return b.encodeSPM(text)
	}
	var out []int32
	var pieces []string
	if b.preTokenize != nil {
		pieces = b.preTokenize(text)
	} else {
		pieces = b.preTokenRE.FindAllString(text, -1)
	}
	for _, match := range pieces {
		var piece strings.Builder
		for i := 0; i < len(match); i++ {
			piece.WriteRune(b.byteEncoder[match[i]])
		}
		if b.ignoreMerges {
			if id, ok := b.vocab[piece.String()]; ok {
				out = append(out, id)
				continue
			}
		}
		tokens := b.applyBPE(piece.String())
		for _, t := range tokens {
			if id, ok := b.vocab[t]; ok {
				out = append(out, id)
			}
		}
	}
	return out
}

// encodeSPM is the SentencePiece-style path: normalize the segment, seed the
// symbol list with one entry per rune (expanding runes outside the vocab to
// `<0xNN>` byte pieces when byte fallback is on, as HF's BPE model does
// before merging), then merge by rank.
func (b *BPE) encodeSPM(text string) []int32 {
	if b.normalizer != nil {
		text = b.normalizer.apply(text)
	}
	if text == "" {
		return nil
	}
	if b.spmSplit {
		// Metaspace split (MergedWithNext): a word starts at each "▁".
		var out []int32
		for start := 0; start < len(text); {
			rest, skip := text[start:], 0
			if strings.HasPrefix(rest, "▁") {
				skip = len("▁")
			}
			end := len(text)
			if i := strings.Index(rest[skip:], "▁"); i >= 0 {
				end = start + skip + i
			}
			out = append(out, b.mergeSPM(text[start:end])...)
			start = end
		}
		return out
	}
	return b.mergeSPM(text)
}

// mergeSPM runs SentencePiece BPE over one normalized word.
func (b *BPE) mergeSPM(text string) []int32 {
	var syms []string
	for _, r := range text {
		s := string(r)
		if _, ok := b.vocab[s]; ok {
			syms = append(syms, s)
			continue
		}
		if b.byteFallback {
			for _, by := range []byte(s) {
				syms = append(syms, fmt.Sprintf("<0x%02X>", by))
			}
			continue
		}
		syms = append(syms, s) // unknown; resolved to unk below
	}
	var out []int32
	for _, t := range b.mergeSymbols(syms) {
		if id, ok := b.vocab[t]; ok {
			out = append(out, id)
		} else if b.unkID >= 0 {
			out = append(out, b.unkID)
		}
	}
	return out
}

// segment is a contiguous chunk of text emitted by splitOnSpecials. Either
// `id` is set (an exact special-token match) or `text` carries plain text
// to be BPE-encoded.
type segment struct {
	text string
	id   int32
	hit  bool
}

func (s segment) specialID() (int32, bool) { return s.id, s.hit }

// splitOnSpecials walks `text` left-to-right; at each position, the longest
// registered special-token prefix wins. Anything between matches is emitted
// as plain text. With no specials registered this returns one segment for
// the whole input.
func (b *BPE) splitOnSpecials(text string) []segment {
	if len(b.specialsByLen) == 0 {
		return []segment{{text: text}}
	}
	var out []segment
	var buf strings.Builder
	i := 0
	for i < len(text) {
		matched := ""
		var matchedID int32
		for _, s := range b.specialsByLen {
			if b.normalized[s] {
				continue // matched after normalization (encodeNormalized)
			}
			if strings.HasPrefix(text[i:], s) {
				matched = s
				matchedID = b.specials[s]
				break
			}
		}
		if matched != "" {
			if buf.Len() > 0 {
				txt := buf.String()
				if b.specialLStrip[matched] {
					txt = strings.TrimRightFunc(txt, unicode.IsSpace)
				}
				if txt != "" {
					out = append(out, segment{text: txt})
				}
				buf.Reset()
			}
			out = append(out, segment{id: matchedID, hit: true})
			i += len(matched)
			if b.specialRStrip[matched] {
				for i < len(text) && (text[i] == ' ' || text[i] == '\n' || text[i] == '\t' || text[i] == '\r') {
					i++
				}
			}
			continue
		}
		buf.WriteByte(text[i])
		i++
	}
	if buf.Len() > 0 {
		out = append(out, segment{text: buf.String()})
	}
	return out
}

// applyBPE greedily merges the highest-ranked adjacent pair until none remain.
func (b *BPE) applyBPE(piece string) []string {
	if piece == "" {
		return nil
	}
	// Start with one "word" per rune.
	runes := []rune(piece)
	tokens := make([]string, len(runes))
	for i, r := range runes {
		tokens[i] = string(r)
	}
	return b.mergeSymbols(tokens)
}

// mergeSymbols applies the merge table to an initial symbol list: repeatedly
// merge the adjacent pair with the lowest rank, the leftmost on ties, until
// no pair is in the table.
//
// Symbols form a doubly linked list over their initial slots (slot order is
// position order) and candidate pairs sit in a (rank, left slot) min-heap.
// A merge folds the right symbol into the left slot and pushes the two new
// neighbour pairs; entries made stale by earlier merges are recognised by
// the symbol lengths recorded at push time (a slot's symbol only grows, and
// a dead slot's length is 0). Each step is O(log n) instead of a rescan and
// slice rebuild.
func (b *BPE) mergeSymbols(tokens []string) []string {
	n := len(tokens)
	if n < 2 {
		return tokens
	}
	sym := tokens // merged in place; dead slots become ""
	next := make([]int32, n)
	prev := make([]int32, n)
	for i := range n {
		next[i] = int32(i + 1)
		prev[i] = int32(i - 1)
	}
	next[n-1] = -1
	h := make(mergeHeap, 0, n)
	push := func(l int32) {
		r := next[l]
		if r < 0 {
			return
		}
		if rank, ok := b.merges[mergeKey{sym[l], sym[r]}]; ok {
			h.push(mergeCand{rank: rank, left: l, lenL: int32(len(sym[l])), lenR: int32(len(sym[r]))})
		}
	}
	for i := range n - 1 {
		push(int32(i))
	}
	for len(h) > 0 {
		c := h.pop()
		l := c.left
		r := next[l]
		if r < 0 || int32(len(sym[l])) != c.lenL || int32(len(sym[r])) != c.lenR {
			continue // stale: a side was merged since this pair was pushed
		}
		sym[l] += sym[r]
		sym[r] = ""
		nr := next[r]
		next[l] = nr
		if nr >= 0 {
			prev[nr] = l
		}
		if p := prev[l]; p >= 0 {
			push(p)
		}
		push(l)
	}
	out := tokens[:0]
	for i := int32(0); i >= 0; i = next[i] {
		out = append(out, sym[i])
	}
	return out
}

// mergeCand is a candidate merge of the symbol at slot left with its right
// neighbour, with both symbols' lengths when it was pushed.
type mergeCand struct {
	rank, left, lenL, lenR int32
}

// mergeHeap is a binary min-heap on (rank, left): lowest rank first, then
// the leftmost pair, matching the scan order of a full rescan.
type mergeHeap []mergeCand

func (c mergeCand) less(d mergeCand) bool {
	return c.rank < d.rank || (c.rank == d.rank && c.left < d.left)
}

func (h *mergeHeap) push(c mergeCand) {
	*h = append(*h, c)
	s := *h
	i := len(s) - 1
	for i > 0 {
		p := (i - 1) / 2
		if !s[i].less(s[p]) {
			break
		}
		s[i], s[p] = s[p], s[i]
		i = p
	}
}

func (h *mergeHeap) pop() mergeCand {
	s := *h
	top := s[0]
	last := len(s) - 1
	s[0] = s[last]
	s = s[:last]
	i := 0
	for {
		l := 2*i + 1
		if l >= len(s) {
			break
		}
		c := l
		if l+1 < len(s) && s[l+1].less(s[l]) {
			c = l + 1
		}
		if !s[c].less(s[i]) {
			break
		}
		s[i], s[c] = s[c], s[i]
		i = c
	}
	*h = s
	return top
}

// Decode converts token IDs back to text. Unknown IDs are skipped.
func (b *BPE) Decode(ids []int32) string {
	if len(ids) == 0 {
		return ""
	}
	if b.spm {
		return b.decodeSPM(ids)
	}
	// Concatenate token strings and reverse the byte-to-unicode mapping.
	// Registered specials / added tokens are stored verbatim (GGUF
	// user-defined tokens such as GPT-NeoX's whitespace runs are raw text,
	// not byte-encoded), so they bypass the byte decoder.
	var out []byte
	var pending strings.Builder
	flush := func() {
		for _, r := range pending.String() {
			if by, ok := b.byteDecoder[r]; ok {
				out = append(out, by)
			}
		}
		pending.Reset()
	}
	for _, id := range ids {
		tok, ok := b.vocabReverse[id]
		if !ok {
			continue
		}
		if _, special := b.specials[tok]; special {
			flush()
			out = append(out, tok...)
			continue
		}
		pending.WriteString(tok)
	}
	flush()
	return string(out)
}

// decodeSPM mirrors the HF decoder chain for SentencePiece BPE: `<0xNN>`
// pieces become raw bytes, "▁" becomes a space, specials pass through
// verbatim, and one leading space is stripped (Strip{start:1}).
func (b *BPE) decodeSPM(ids []int32) string {
	var out []byte
	for _, id := range ids {
		tok, ok := b.vocabReverse[id]
		if !ok {
			continue
		}
		// Added tokens go through the same Replace "▁"→" " decoder step as
		// vocab pieces (Gemma registers "▁▁" & co. as added tokens); only
		// the byte-fallback rule is reserved for vocab pieces.
		if _, special := b.specials[tok]; !special && len(tok) == 6 && strings.HasPrefix(tok, "<0x") && tok[5] == '>' {
			var by byte
			if _, err := fmt.Sscanf(tok[3:5], "%02X", &by); err == nil {
				out = append(out, by)
				continue
			}
		}
		out = append(out, strings.ReplaceAll(tok, "▁", " ")...)
	}
	s := string(out)
	if b.spmStripLeading {
		return strings.TrimPrefix(s, " ")
	}
	return s
}

// TokenToID returns the id for a given token (or -1 if not found).
func (b *BPE) TokenToID(tok string) int32 {
	if id, ok := b.vocab[tok]; ok {
		return id
	}
	return -1
}

// IDToToken returns the token string for an id (or "" if not found).
func (b *BPE) IDToToken(id int32) string {
	return b.vocabReverse[id]
}

// buildByteEncoder populates the GPT-2 byte-to-unicode mapping. The 188
// "printable" bytes map to themselves; the remaining 68 map to codepoints
// 256..323 so every byte round-trips through a valid Unicode rune.
func buildByteEncoder(enc *[256]rune, dec map[rune]byte) {
	n := 0
	for b := range 256 {
		inPrintable := (b >= 33 && b <= 126) ||
			(b >= 161 && b <= 172) ||
			(b >= 174 && b <= 255)
		var r rune
		if inPrintable {
			r = rune(b)
		} else {
			r = rune(256 + n)
			n++
		}
		enc[b] = r
		dec[r] = byte(b)
	}
}

// SetPostProcessor installs the template EncodeWithSpecial / EncodePair apply.
func (b *BPE) SetPostProcessor(p *PostProcessor) { b.post = p }

// EncodeWithSpecial encodes text and applies the post_processor template
// (Gemma 3: a leading <bos>), as transformers' add_special_tokens=True.
func (b *BPE) EncodeWithSpecial(text string) []int32 { return b.post.Apply(b.Encode(text)) }

// EncodePair encodes a pair through the post_processor's pair template.
func (b *BPE) EncodePair(a, c string) []int32 { return b.post.ApplyPair(b.Encode(a), b.Encode(c)) }

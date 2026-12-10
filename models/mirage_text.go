package models

import (
	"container/heap"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Mirage's text side: the SentencePiece-BPE tokenizer and OCR charset kept
// in mirage.cact, the line protocol the decoder writes (S scene, E entity,
// T text line, R relation, V event, an optional <think> block) and its
// assembly into JSON with boxes, scores, masks and read text, and form
// extraction by scoring each candidate answer.

// readMirageCact returns the tokenizer blob (the container's raw entry) and
// the OCR charset (its 306 fp32 code points) from a .cact file.
func readMirageCact(path string) ([]byte, []rune, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("mirage: %w (the tokenizer and OCR charset live in mirage.cact)", err)
	}
	const headerBytes, codebook, record = 48*4 + 4, 28, 44
	start := headerBytes + codebook*4
	if len(b) < start || binary.LittleEndian.Uint32(b) != 0x05E12A84 {
		return nil, nil, fmt.Errorf("mirage: %s is not a .cact file", path)
	}
	n := int(binary.LittleEndian.Uint32(b[4:]))
	if n > 1<<16 || start+n*record > len(b) {
		return nil, nil, fmt.Errorf("mirage: %s: bad directory (%d entries)", path, n)
	}
	var blob []byte
	var charset []rune
	for i := range n {
		r := b[start+i*record:]
		dt, ndim := r[0], int(r[1])
		if ndim > 4 {
			return nil, nil, fmt.Errorf("mirage: %s: entry %d has %d dims", path, i, ndim)
		}
		off, size := binary.LittleEndian.Uint64(r[20:]), binary.LittleEndian.Uint64(r[28:])
		if off+size > uint64(len(b)) || off+size < off {
			return nil, nil, fmt.Errorf("mirage: %s: entry %d outside the file", path, i)
		}
		data := b[off : off+size]
		switch {
		case dt == 4:
			blob = data
		case dt == 2 && ndim == 1 && int(binary.LittleEndian.Uint32(r[4:])) == mirageReaderClass-1:
			charset = charset[:0]
			for j := range mirageReaderClass - 1 {
				v := math.Float32frombits(binary.LittleEndian.Uint32(data[j*4:]))
				if v <= 0 || v != float32(math.Trunc(float64(v))) || v > 0x10FFFF || !utf8.ValidRune(rune(v)) {
					return nil, nil, fmt.Errorf("mirage: %s: charset value %v is not a code point", path, v)
				}
				charset = append(charset, rune(v))
			}
		}
	}
	if blob == nil || charset == nil {
		return nil, nil, fmt.Errorf("mirage: %s holds no tokenizer or charset", path)
	}
	return blob, charset, nil
}

// MirageTokenizer is the SentencePiece-BPE tokenizer of mirage.cact.
type MirageTokenizer struct {
	pieces      []string
	scores      []float32
	types       []byte // 0 normal, 1 unknown, 2 control, 3 user defined, 4 byte
	ids         map[string]int
	byteIDs     [256]int
	markers     []int
	EOS, BOS    int
	pad, unk    int
	dummy, byFb bool
}

// NewMirageTokenizer parses the blob: a 24-byte header (count, pad, eos,
// bos, unk, dummy-prefix and byte-fallback flags), then per piece a score,
// a type, a length and the UTF-8 text.
func NewMirageTokenizer(blob []byte) (*MirageTokenizer, error) {
	if len(blob) < 24 {
		return nil, fmt.Errorf("mirage tokenizer: %d bytes", len(blob))
	}
	le := binary.LittleEndian
	n := int(le.Uint32(blob))
	t := &MirageTokenizer{pad: int(le.Uint32(blob[4:])), EOS: int(le.Uint32(blob[8:])), BOS: int(le.Uint32(blob[12:])),
		unk: int(le.Uint32(blob[16:])), dummy: blob[20] == 1, byFb: blob[21] == 1, ids: map[string]int{}}
	if n <= 0 || n > 1<<20 || max(t.pad, t.EOS, t.BOS, t.unk) >= n {
		return nil, fmt.Errorf("mirage tokenizer: bad header (%d pieces)", n)
	}
	for i := range t.byteIDs {
		t.byteIDs[i] = -1
	}
	at := 24
	for id := range n {
		if at+7 > len(blob) {
			return nil, fmt.Errorf("mirage tokenizer: piece %d is cut off", id)
		}
		score := math.Float32frombits(le.Uint32(blob[at:]))
		kind := blob[at+4]
		ln := int(le.Uint16(blob[at+5:]))
		if at+7+ln > len(blob) || kind > 4 {
			return nil, fmt.Errorf("mirage tokenizer: piece %d is malformed", id)
		}
		p := string(blob[at+7 : at+7+ln])
		at += 7 + ln
		if kind == 4 {
			if v, err := strconv.ParseUint(strings.TrimSuffix(strings.TrimPrefix(p, "<0x"), ">"), 16, 8); err == nil {
				t.byteIDs[v] = id
			}
		}
		t.pieces = append(t.pieces, p)
		t.scores = append(t.scores, score)
		t.types = append(t.types, kind)
		t.ids[p] = id
		if kind == 3 {
			t.markers = append(t.markers, id)
		}
	}
	sort.SliceStable(t.markers, func(i, j int) bool {
		return utf8.RuneCountInString(t.pieces[t.markers[i]]) > utf8.RuneCountInString(t.pieces[t.markers[j]])
	})
	return t, nil
}

// VocabSize is the number of pieces.
func (t *MirageTokenizer) VocabSize() int { return len(t.pieces) }

// LanguageTag is the id of <|code|>.
func (t *MirageTokenizer) LanguageTag(code string) (int, bool) {
	id, ok := t.ids["<|"+code+"|>"]
	return id, ok
}

const mirageSpace = "▁"

// Encode splits on user-defined pieces (longest first), then merges each
// segment by best piece score (leftmost on ties).
func (t *MirageTokenizer) Encode(text string) []int {
	if text == "" {
		return nil
	}
	marked := strings.ReplaceAll(text, " ", mirageSpace)
	if t.dummy {
		marked = mirageSpace + marked
	}
	var out []int
	seg, i := 0, 0
	for i < len(marked) {
		found := -1
		for _, mk := range t.markers {
			if strings.HasPrefix(marked[i:], t.pieces[mk]) {
				found = mk
				break
			}
		}
		if found >= 0 {
			out = t.merge(marked[seg:i], out)
			out = append(out, found)
			i += len(t.pieces[found])
			seg = i
			continue
		}
		_, sz := utf8.DecodeRuneInString(marked[i:])
		i += sz
	}
	return t.merge(marked[seg:], out)
}

type mirageCand struct {
	score             float32
	left, right       int
	leftEnd, rightEnd int
}

type mirageCandHeap []mirageCand

func (h mirageCandHeap) Len() int { return len(h) }
func (h mirageCandHeap) Less(i, j int) bool {
	if h[i].score != h[j].score {
		return h[i].score > h[j].score
	}
	return h[i].left < h[j].left
}
func (h mirageCandHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *mirageCandHeap) Push(x any)   { *h = append(*h, x.(mirageCand)) }
func (h *mirageCandHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}

func (t *MirageTokenizer) merge(seg string, out []int) []int {
	if seg == "" {
		return out
	}
	type sym struct {
		start, end, prev, next int
		alive                  bool
	}
	var syms []sym
	for i := 0; i < len(seg); {
		_, sz := utf8.DecodeRuneInString(seg[i:])
		syms = append(syms, sym{start: i, end: i + sz, prev: len(syms) - 1, next: len(syms) + 1, alive: true})
		i += sz
	}
	syms[len(syms)-1].next = -1
	h := &mirageCandHeap{}
	cand := func(l, r int) {
		if id, ok := t.ids[seg[syms[l].start:syms[r].end]]; ok {
			heap.Push(h, mirageCand{t.scores[id], l, r, syms[l].end, syms[r].end})
		}
	}
	for i := 0; i+1 < len(syms); i++ {
		cand(i, i+1)
	}
	for h.Len() > 0 {
		c := heap.Pop(h).(mirageCand)
		L, R := &syms[c.left], &syms[c.right]
		if !L.alive || !R.alive || L.next != c.right || L.end != c.leftEnd || R.end != c.rightEnd {
			continue
		}
		L.end = R.end
		R.alive = false
		next := R.next
		L.next = next
		if next != -1 {
			syms[next].prev = c.left
		}
		if L.prev != -1 {
			cand(L.prev, c.left)
		}
		if next != -1 {
			cand(c.left, next)
		}
	}
	for i := 0; i != -1; i = syms[i].next {
		p := seg[syms[i].start:syms[i].end]
		if id, ok := t.ids[p]; ok {
			out = append(out, id)
		} else if t.byFb {
			for _, b := range []byte(p) {
				if t.byteIDs[b] >= 0 {
					out = append(out, t.byteIDs[b])
				} else {
					out = append(out, t.unk)
				}
			}
		} else {
			out = append(out, t.unk)
		}
	}
	return out
}

// Decode joins normal and user-defined pieces and byte pieces' bytes.
func (t *MirageTokenizer) Decode(ids []int) string {
	var b []byte
	for _, id := range ids {
		if id < 0 || id >= len(t.pieces) {
			continue
		}
		switch t.types[id] {
		case 4:
			if v, err := strconv.ParseUint(strings.TrimSuffix(strings.TrimPrefix(t.pieces[id], "<0x"), ">"), 16, 8); err == nil {
				b = append(b, byte(v))
			}
		case 0, 3:
			b = append(b, t.pieces[id]...)
		}
	}
	s := strings.ReplaceAll(strings.ToValidUTF8(string(b), "�"), mirageSpace, " ")
	if t.dummy {
		s = strings.TrimPrefix(s, " ")
	}
	return s
}

// --- the line protocol --------------------------------------------------------

func mirageLineRank(line string) int {
	if line == "" {
		return -1
	}
	switch line[0] {
	case 'S':
		return 0
	case 'E':
		if strings.Contains(line, " *") {
			return 1
		}
		return 2
	case 'T':
		return 3
	case 'R':
		return 4
	case 'V':
		return 5
	}
	return -1
}

func mirageLineKey(line string) string {
	if line == "" {
		return line
	}
	switch line[0] {
	case 'S':
		return "S"
	case 'E':
		k, _, _ := strings.Cut(line, " ")
		return k
	}
	return line
}

// mirageGuard stops generation at a line out of order, a repeated line or a
// section beyond maxRank (-1: stop right after the reasoning).
func mirageGuard(text string, maxRank int) string {
	_, after, ok := strings.Cut(text, "</think>")
	if !ok {
		return ""
	}
	if maxRank < 0 {
		return "sections"
	}
	parts := strings.Split(after, "\n")
	partial := parts[len(parts)-1]
	last, seen := math.MinInt, map[string]bool{}
	for _, line := range parts[:len(parts)-1] {
		if line == "" {
			continue
		}
		rank, key := mirageLineRank(line), mirageLineKey(line)
		if rank < 0 || rank < last || seen[key] {
			return "guard"
		}
		seen[key] = true
		last = rank
		if rank > maxRank {
			return "sections"
		}
	}
	if partial != "" {
		entity := partial[0] == 'E'
		rank := mirageLineRank(partial)
		if entity {
			rank = 1
		}
		if rank < 0 || (rank < last && !(entity && last == 2)) {
			return "guard"
		}
		if rank > maxRank {
			return "sections"
		}
	}
	return ""
}

type miragePair struct{ K, V string }

// MirageAttributes is an ordered key / value map (JSON object in order).
type MirageAttributes []miragePair

// MarshalJSON writes the pairs as an object in their order.
func (a MirageAttributes) MarshalJSON() ([]byte, error) {
	b := []byte{'{'}
	for i, p := range a {
		if i > 0 {
			b = append(b, ',')
		}
		k, _ := json.Marshal(p.K)
		v, _ := json.Marshal(p.V)
		b = append(append(append(b, k...), ':'), v...)
	}
	return append(b, '}'), nil
}

func miragePairs(text string) MirageAttributes {
	var out MirageAttributes
	for kv := range strings.SplitSeq(text, ";") {
		kv = strings.TrimSpace(kv)
		if k, v, ok := strings.Cut(kv, "="); ok {
			out = append(out, miragePair{strings.TrimSpace(k), strings.TrimSpace(v)})
		}
	}
	return out
}

type mirageEntity struct {
	id          int
	name        string
	position    *string
	slot        int // -1: none
	description MirageAttributes
}

type mirageParsed struct {
	reasoning   *string
	thinkClosed bool
	scene       MirageAttributes
	entities    []mirageEntity
	texts       []int
	relations   []MirageRelation
	events      []string
}

func mirageEntityLine(line string) (mirageEntity, bool) {
	rest := line[1:]
	idS, rest, ok := strings.Cut(rest, " ")
	if !ok {
		return mirageEntity{}, false
	}
	id, err := strconv.ParseUint(idS, 10, 32)
	if err != nil {
		return mirageEntity{}, false
	}
	e := mirageEntity{id: int(id), slot: -1}
	body := rest
	if i := strings.Index(rest, " {"); i >= 0 {
		desc, ok := strings.CutSuffix(strings.TrimRightFunc(rest[i+2:], isSpace), "}")
		if !ok {
			return mirageEntity{}, false
		}
		body, e.description = rest[:i], miragePairs(desc)
	}
	if i := strings.LastIndex(body, " *"); i >= 0 {
		if k, err := strconv.ParseUint(strings.TrimSpace(body[i+2:]), 10, 64); err == nil {
			body, e.slot = body[:i], int(k)
		}
	}
	if i := strings.Index(body, " @"); i >= 0 {
		p := body[i+2:]
		body, e.position = body[:i], &p
	}
	e.name = body
	return e, body != ""
}

func isSpace(r rune) bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r' || r == '\v' || r == '\f'
}

func mirageParse(text string) mirageParsed {
	var p mirageParsed
	rest := text
	if after, ok := strings.CutPrefix(text, "<think>"); ok {
		think, tail, closed := strings.Cut(after, "</think>")
		p.reasoning = &think
		if !closed {
			return p
		}
		p.thinkClosed, rest = true, tail
	} else {
		p.thinkClosed = true
	}
	last, seen := math.MinInt, map[string]bool{}
	for line := range strings.SplitSeq(rest, "\n") {
		if line == "" {
			continue
		}
		r, k := mirageLineRank(line), mirageLineKey(line)
		if r < 0 || r < last || seen[k] {
			break
		}
		seen[k] = true
		last = r
		switch line[0] {
		case 'S':
			p.scene = miragePairs(strings.TrimLeftFunc(line[1:], isSpace))
		case 'E':
			if e, ok := mirageEntityLine(line); ok {
				p.entities = append(p.entities, e)
			}
		case 'T':
			if k, ok := strings.CutPrefix(strings.TrimSpace(strings.TrimLeft(line, "T")), "*"); ok {
				if v, err := strconv.ParseUint(strings.TrimSpace(k), 10, 64); err == nil {
					p.texts = append(p.texts, int(v))
				}
			}
		case 'R':
			w := strings.Fields(line[1:])
			if len(w) >= 3 {
				s, e1 := strconv.ParseUint(w[0], 10, 32)
				o, e2 := strconv.ParseUint(w[len(w)-1], 10, 32)
				if e1 == nil && e2 == nil {
					p.relations = append(p.relations, MirageRelation{int(s), strings.Join(w[1:len(w)-1], " "), int(o)})
				}
			}
		case 'V':
			p.events = append(p.events, strings.TrimSpace(line[1:]))
		}
	}
	return p
}

// --- describe -------------------------------------------------------------------

// MirageOptions selects what Describe returns (the crate's Options).
type MirageOptions struct {
	Sections      []string // scene, objects, regions, text, relations, events, reasoning (nil: all)
	Fields        []string // bbox, score, mask, position, description (nil: all)
	Conf          float32  // object threshold (0: 0.3)
	TextConf      float32  // text-line threshold (0: 0.3)
	MaxObjects    int      // 0: the config's detections
	MaxTextLines  int      // 0: the config's regions
	MaxTokens     int      // 0: 512
	MaskThreshold float32  // 0: 0.5
	MaskFormat    string   // largest (default), merged, polygons, bitmap
	Language      string   // en (default) and 10 more
}

var mirageSections = []string{"scene", "objects", "regions", "text", "relations", "events", "reasoning"}

// MirageLanguages are the language tags the model knows.
var MirageLanguages = []string{"en", "es", "fr", "pt", "de", "it", "nl", "pl", "ru", "ar", "zh"}

func mirageSectionRank(s string) int {
	switch s {
	case "reasoning":
		return -1
	case "scene":
		return 0
	case "objects":
		return 1
	case "regions":
		return 2
	case "text":
		return 3
	case "relations":
		return 4
	case "events":
		return 5
	}
	return -2
}

func (o *MirageOptions) validate() error {
	for _, s := range o.Sections {
		if mirageSectionRank(s) == -2 {
			return fmt.Errorf("mirage: unknown section %q (want %s)", s, strings.Join(mirageSections, ", "))
		}
	}
	for _, f := range o.Fields {
		switch f {
		case "bbox", "score", "mask", "position", "description", "count":
		default:
			return fmt.Errorf("mirage: unknown field %q", f)
		}
	}
	switch o.MaskFormat {
	case "", "largest", "merged", "polygons", "bitmap":
	default:
		return fmt.Errorf("mirage: unknown mask format %q", o.MaskFormat)
	}
	for _, v := range []float32{o.Conf, o.TextConf, o.MaskThreshold} {
		if v < 0 || v > 1 {
			return fmt.Errorf("mirage: thresholds are in [0, 1], got %v", v)
		}
	}
	if o.Language != "" {
		ok := false
		for _, l := range MirageLanguages {
			ok = ok || l == o.Language
		}
		if !ok {
			return fmt.Errorf("mirage: language %q is not one of %v", o.Language, MirageLanguages)
		}
	}
	return nil
}

func (o *MirageOptions) has(s string) bool {
	if o.Sections == nil {
		return true
	}
	for _, x := range o.Sections {
		if x == s {
			return true
		}
	}
	return false
}

func (o *MirageOptions) wants(f string) bool {
	if o.Fields == nil {
		return true
	}
	for _, x := range o.Fields {
		if x == f {
			return true
		}
	}
	return false
}

func (o *MirageOptions) maxRank() int {
	r := -1
	for _, s := range mirageSections {
		if o.has(s) {
			r = max(r, mirageSectionRank(s))
		}
	}
	return r
}

// MirageObject is an object line with its detection.
type MirageObject struct {
	ID          int              `json:"id"`
	Name        string           `json:"name"`
	BBox        *[4]int          `json:"bbox,omitempty"`
	Score       *float64         `json:"score,omitempty"`
	Mask        any              `json:"mask,omitempty"`
	Position    *string          `json:"position,omitempty"`
	Description MirageAttributes `json:"description,omitempty"`
}

// MirageRegion is an entity with no detection (sky, floor, ...).
type MirageRegion struct {
	ID          int              `json:"id"`
	Name        string           `json:"name"`
	Position    *string          `json:"position,omitempty"`
	Description MirageAttributes `json:"description,omitempty"`
}

// MirageTextLine is a text line read by the reader.
type MirageTextLine struct {
	String string   `json:"string"`
	BBox   *[4]int  `json:"bbox,omitempty"`
	Score  *float64 `json:"score,omitempty"`
}

// MirageRelation is "subject predicate object" between entity ids.
type MirageRelation struct {
	Subject   int    `json:"subject"`
	Predicate string `json:"predicate"`
	Object    int    `json:"object"`
}

// MirageDescription is Describe's result; boxes are 0 to 1000 of the image.
type MirageDescription struct {
	Scene     *MirageAttributes `json:"scene,omitempty"`
	Objects   *[]MirageObject   `json:"objects,omitempty"`
	Regions   *[]MirageRegion   `json:"regions,omitempty"`
	Text      *[]MirageTextLine `json:"text,omitempty"`
	Relations *[]MirageRelation `json:"relations,omitempty"`
	Events    *[]string         `json:"events,omitempty"`
	Reasoning *string           `json:"reasoning,omitempty"`
	// Raw is the decoded line text (not part of the JSON).
	Raw string `json:"-"`
}

// miragePublicBox maps a canvas-fraction box to 0..1000 of the image.
func miragePublicBox(b [4]float32, img *MirageImage) [4]int {
	to := func(v float32, resized int) int {
		return int(math.Round(min(max(float64(v)*mirageCanvas/float64(resized)*1000, 0), 1000)))
	}
	return [4]int{to(b[0], img.W), to(b[1], img.H), to(b[2], img.W), to(b[3], img.H)}
}

func miragePublicScore(s float32) *float64 {
	v := math.Round(float64(s)*1000) / 1000
	return &v
}

// Analysis is an image run through the vision half.
type MirageAnalysis struct {
	Image          *MirageImage
	Enc            *MirageEncoded
	Dense          *MirageDense
	Objects, Texts []MirageProposal
	Cross          *MirageCross
}

// Analyze letterboxes an RGB image, runs the encoder and the dense head,
// finds the proposals and builds the decoder memory.
func (m *Mirage) Analyze(rgb []byte, h, w int, opts *MirageOptions) (*MirageAnalysis, error) {
	img, err := MirageLetterbox(rgb, h, w)
	if err != nil {
		return nil, err
	}
	a := &MirageAnalysis{Image: img}
	if a.Enc, err = m.Encode(img); err != nil {
		return nil, err
	}
	if a.Dense, err = m.Dense(a.Enc); err != nil {
		return nil, err
	}
	o := &iop{}
	head := o.toHost(a.Dense.Head)
	if o.err != nil {
		return nil, o.err
	}
	side := m.Cfg.side()
	valid := mirageValid(img.H, img.W, side)
	conf, tconf := float32(0.3), float32(0.3)
	maxObj, maxText := m.Cfg.Detections, m.Cfg.Regions
	if opts != nil {
		if opts.Conf > 0 {
			conf = opts.Conf
		}
		if opts.TextConf > 0 {
			tconf = opts.TextConf
		}
		if opts.MaxObjects > 0 {
			maxObj = opts.MaxObjects
		}
		if opts.MaxTextLines > 0 {
			maxText = opts.MaxTextLines
		}
	}
	a.Objects = mirageProposals(head, side, false, conf, min(maxObj, 64, m.Cfg.Detections), valid)
	a.Texts = mirageProposals(head, side, true, tconf, min(maxText, 32, m.Cfg.Regions), valid)
	mem, err := m.Memory(a.Enc, a.Dense, a.Objects, a.Texts)
	if err != nil {
		return nil, err
	}
	a.Cross, err = m.Cross(mem)
	return a, err
}

func (m *Mirage) prompt(lang string) ([]int, error) {
	if lang == "" {
		lang = "en"
	}
	tag, ok := m.Tok.LanguageTag(lang)
	if !ok {
		return nil, fmt.Errorf("mirage: the tokenizer has no tag for %q", lang)
	}
	return []int{m.Cfg.BOS, tag}, nil
}

// Describe analyses an RGB image (h x w x 3 bytes) and decodes its
// description.
func (m *Mirage) Describe(rgb []byte, h, w int, opts MirageOptions) (*MirageDescription, error) {
	if err := opts.validate(); err != nil {
		return nil, err
	}
	a, err := m.Analyze(rgb, h, w, &opts)
	if err != nil {
		return nil, err
	}
	prompt, err := m.prompt(opts.Language)
	if err != nil {
		return nil, err
	}
	maxTok := opts.MaxTokens
	if maxTok <= 0 {
		maxTok = 512
	}
	gen, err := m.Generate(a.Cross, prompt, m.absentReferences(len(a.Objects), len(a.Texts)), maxTok, opts.maxRank(), true)
	if err != nil {
		return nil, err
	}
	var protos, coefs []float32
	field := func(b [4]float32) ([]float32, error) {
		if protos == nil {
			var err error
			if protos, coefs, err = m.MaskMaps(a.Enc, a.Dense); err != nil {
				return nil, err
			}
		}
		cy, cx := mirageCoefCell(b)
		return mirageObjectField(protos, coefs[(cy*mirageCoefSide+cx)*mirageMaskRank:][:mirageMaskRank], b), nil
	}
	out, err := m.assemble(gen.Text, a, rgb, h, w, &opts, field)
	if out != nil {
		out.Raw = gen.Text
	}
	return out, err
}

func mirageCoefCell(b [4]float32) (int, int) {
	cell := func(lo, hi float32) int { return min(int(float32(mirageCoefSide)*(lo+hi)/2), mirageCoefSide-1) }
	return cell(b[1], b[3]), cell(b[0], b[2])
}

// mirageObjectField is the object's mask probability on the 128 x 128
// canvas grid: sigmoid(protos · coef) inside the box (and its centre cell).
func mirageObjectField(protos, coef []float32, b [4]float32) []float32 {
	side := float32(mirageFieldSide)
	centre := func(lo, hi float32) int { return min(int(side*(lo+hi)/2), mirageFieldSide-1) }
	cr, cc := centre(b[1], b[3]), centre(b[0], b[2])
	field := make([]float32, mirageFieldSide*mirageFieldSide)
	for r := range mirageFieldSide {
		y := (float32(r) + 0.5) / side
		for c := range mirageFieldSide {
			x := (float32(c) + 0.5) / side
			if (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]) || (r == cr && c == cc) {
				p := protos[(r*mirageFieldSide+c)*mirageMaskRank:][:mirageMaskRank]
				var logit float32
				for k, v := range p {
					logit += v * coef[k]
				}
				field[r*mirageFieldSide+c] = mirageSigmoid(logit)
			}
		}
	}
	return field
}

func (m *Mirage) assemble(text string, a *MirageAnalysis, rgb []byte, h, w int, opts *MirageOptions, field func([4]float32) ([]float32, error)) (*MirageDescription, error) {
	p := mirageParse(text)
	out := &MirageDescription{}
	if opts.has("reasoning") {
		out.Reasoning = p.reasoning
	}
	if p.reasoning != nil && !p.thinkClosed {
		return out, nil
	}
	if opts.has("scene") {
		s := p.scene
		if s == nil {
			s = MirageAttributes{}
		}
		out.Scene = &s
	}
	desc := func(e mirageEntity) MirageAttributes {
		if opts.wants("description") && len(e.description) > 0 {
			return e.description
		}
		return nil
	}
	pos := func(e mirageEntity) *string {
		if opts.wants("position") {
			return e.position
		}
		return nil
	}
	if opts.has("objects") {
		objs := []MirageObject{}
		for _, e := range p.entities {
			if e.slot < 0 || e.slot >= len(a.Objects) {
				continue
			}
			det := a.Objects[e.slot]
			ob := MirageObject{ID: e.id, Name: e.name, Position: pos(e), Description: desc(e)}
			if opts.wants("bbox") {
				b := miragePublicBox(det.Box, a.Image)
				ob.BBox = &b
			}
			if opts.wants("score") {
				ob.Score = miragePublicScore(det.Score)
			}
			if opts.wants("mask") {
				mk, err := m.renderMask(det.Box, a.Image, h, w, opts, field)
				if err != nil {
					return nil, err
				}
				ob.Mask = mk
			}
			objs = append(objs, ob)
		}
		out.Objects = &objs
	}
	if opts.has("regions") {
		regs := []MirageRegion{}
		for _, e := range p.entities {
			if e.slot >= 0 && e.slot < len(a.Objects) {
				continue
			}
			regs = append(regs, MirageRegion{ID: e.id, Name: e.name, Position: pos(e), Description: desc(e)})
		}
		out.Regions = &regs
	}
	if opts.has("text") {
		lines := []MirageTextLine{}
		for _, j := range p.texts {
			if j >= len(a.Texts) || (opts.MaxTextLines > 0 && len(lines) >= opts.MaxTextLines) {
				continue
			}
			det := a.Texts[j]
			pb := miragePublicBox(det.Box, a.Image)
			rect := mirageCropRect(pb, w, h)
			s, err := m.ReadLine(rgb, h, w, rect)
			if err != nil {
				s = ""
			}
			tl := MirageTextLine{String: s}
			if opts.wants("bbox") {
				tl.BBox = &pb
			}
			if opts.wants("score") {
				tl.Score = miragePublicScore(det.Score)
			}
			lines = append(lines, tl)
		}
		out.Text = &lines
	}
	if opts.has("relations") {
		rel := append([]MirageRelation{}, p.relations...)
		out.Relations = &rel
	}
	if opts.has("events") {
		ev := append([]string{}, p.events...)
		out.Events = &ev
	}
	return out, nil
}

// mirageCropRect is a 0..1000 box in pixels (floor / ceil).
func mirageCropRect(b [4]int, w, h int) [4]int {
	lo := func(v, ext int) int { return min(max(int(math.Floor(float64(v)*float64(ext)/1000)), 0), ext) }
	hi := func(v, ext int) int { return min(max(int(math.Ceil(float64(v)*float64(ext)/1000)), 0), ext) }
	return [4]int{lo(b[0], w), lo(b[1], h), hi(b[2], w), hi(b[3], h)}
}

// MirageBitmap is a column-major run-length mask (COCO style).
type MirageBitmap struct {
	Size   [2]int `json:"size"`
	Counts []int  `json:"counts"`
}

func (m *Mirage) renderMask(box [4]float32, img *MirageImage, h, w int, opts *MirageOptions, field func([4]float32) ([]float32, error)) (any, error) {
	b := mirageRound3(box)
	f, err := field(b)
	if err != nil {
		return nil, err
	}
	thr := opts.MaskThreshold
	if thr == 0 {
		thr = 0.5
	}
	if opts.MaskFormat == "bitmap" {
		return mirageRenderBitmap(f, b, img, h, w, thr), nil
	}
	cell := float32(mirageCanvas) / mirageFieldSide
	var rings [][][2]float32
	for _, r := range mirageOuterContours(f, mirageFieldSide, thr) {
		if s := mirageSimplifyRing(r, 0.13); len(s) >= 3 {
			rings = append(rings, s)
		}
	}
	pub := func(ring [][2]float32) []int {
		out := make([]int, 0, 2*len(ring))
		for _, p := range ring {
			x := math.Round(min(max(float64((p[0]+0.5)*cell/float32(img.W)*1000), 0), 1000))
			y := math.Round(min(max(float64((p[1]+0.5)*cell/float32(img.H)*1000), 0), 1000))
			out = append(out, int(x), int(y))
		}
		return out
	}
	switch {
	case opts.MaskFormat == "polygons":
		all := [][]int{}
		for _, r := range rings {
			all = append(all, pub(r))
		}
		return all, nil
	case opts.MaskFormat == "merged" && len(rings) > 0:
		return pub(mirageMergeRings(rings)), nil
	case len(rings) > 0:
		return pub(rings[0]), nil
	}
	return []int{}, nil
}

func mirageRenderBitmap(field []float32, b [4]float32, img *MirageImage, h, w int, thr float32) MirageBitmap {
	toX := func(v float32) float32 { return v * mirageCanvas / float32(img.W) * float32(w) }
	toY := func(v float32) float32 { return v * mirageCanvas / float32(img.H) * float32(h) }
	x0, x1, y0, y1 := toX(b[0]), toX(b[2]), toY(b[1]), toY(b[3])
	last := float32(mirageFieldSide - 1)
	grid := func(pos float32, resized, extent int) float32 {
		return min(max((pos+0.5)*float32(resized)/float32(extent)/4-0.5, 0), last)
	}
	at := func(r, c int) float32 { return field[r*mirageFieldSide+c] }
	var counts []int
	run, state := 0, false
	for j := range w {
		fx := grid(float32(j), img.W, w)
		c0 := int(fx)
		tx := fx - float32(c0)
		c1 := min(c0+1, mirageFieldSide-1)
		for i := range h {
			fy := grid(float32(i), img.H, h)
			r0 := int(fy)
			ty := fy - float32(r0)
			r1 := min(r0+1, mirageFieldSide-1)
			v := (at(r0, c0)*(1-tx)+at(r0, c1)*tx)*(1-ty) + (at(r1, c0)*(1-tx)+at(r1, c1)*tx)*ty
			set := v > thr && float32(j) >= x0 && float32(j) <= x1 && float32(i) >= y0 && float32(i) <= y1
			if set != state {
				counts = append(counts, run)
				run, state = 0, set
			}
			run++
		}
	}
	counts = append(counts, run)
	return MirageBitmap{Size: [2]int{h, w}, Counts: counts}
}

// --- contours -------------------------------------------------------------------

type mirageEdge struct {
	vertical bool
	r, c     int
}

func (a mirageEdge) less(b mirageEdge) bool {
	if a.vertical != b.vertical {
		return !a.vertical
	}
	if a.r != b.r {
		return a.r < b.r
	}
	return a.c < b.c
}

// mirageOuterContours traces the outer rings of the level set field > level
// (marching squares on a zero-padded grid), largest first.
func mirageOuterContours(field []float32, side int, level float32) [][][2]float32 {
	n := side + 2
	at := func(r, c int) float32 {
		if r >= 1 && r <= side && c >= 1 && c <= side {
			return field[(r-1)*side+c-1]
		}
		return 0
	}
	point := func(e mirageEdge) [2]float32 {
		var a, b float32
		if e.vertical {
			a, b = at(e.r, e.c), at(e.r+1, e.c)
		} else {
			a, b = at(e.r, e.c), at(e.r, e.c+1)
		}
		t := float32(0.5)
		if d := b - a; d > 1.1920929e-07 || d < -1.1920929e-07 {
			t = min(max((level-a)/(b-a), 0), 1)
		}
		if e.vertical {
			return [2]float32{float32(e.c) - 1, float32(e.r) - 1 + t}
		}
		return [2]float32{float32(e.c) - 1 + t, float32(e.r) - 1}
	}
	next := map[mirageEdge]mirageEdge{}
	for r := range n - 1 {
		for c := range n - 1 {
			corners := [4][2]int{{r, c}, {r, c + 1}, {r + 1, c + 1}, {r + 1, c}}
			var inside [4]bool
			sum := float32(0)
			for i, k := range corners {
				v := at(k[0], k[1])
				inside[i] = v > level
				sum += v
			}
			edges := [4]mirageEdge{{false, r, c}, {true, r, c + 1}, {false, r + 1, c}, {true, r, c}}
			var enter, leave []int
			for i := range 4 {
				a, b := inside[i], inside[(i+1)%4]
				if !a && b {
					enter = append(enter, i)
				} else if a && !b {
					leave = append(leave, i)
				}
			}
			centre := sum/4 > level
			for _, e := range enter {
				target := -1
				if centre && len(leave) == 2 {
					for i := len(leave) - 1; i >= 0; i-- {
						if leave[i] < e {
							target = leave[i]
							break
						}
					}
					if target < 0 {
						target = leave[len(leave)-1]
					}
				} else {
					for _, l := range leave {
						if l > e {
							target = l
							break
						}
					}
					if target < 0 {
						target = leave[0]
					}
				}
				next[edges[e]] = edges[target]
			}
		}
	}
	starts := make([]mirageEdge, 0, len(next))
	for k := range next {
		starts = append(starts, k)
	}
	sort.Slice(starts, func(i, j int) bool { return starts[i].less(starts[j]) })
	visited := map[mirageEdge]bool{}
	var rings [][][2]float32
	for _, s := range starts {
		if visited[s] {
			continue
		}
		var ring [][2]float32
		e := s
		for !visited[e] {
			visited[e] = true
			ring = append(ring, point(e))
			nx, ok := next[e]
			if !ok {
				break
			}
			e = nx
		}
		if len(ring) >= 3 && mirageArea(ring) < 0 {
			rings = append(rings, ring)
		}
	}
	sort.SliceStable(rings, func(i, j int) bool { return abs32(mirageArea(rings[i])) > abs32(mirageArea(rings[j])) })
	return rings
}

func mirageArea(ring [][2]float32) float32 {
	var s float32
	for i := range ring {
		a, b := ring[i], ring[(i+1)%len(ring)]
		s += a[0]*b[1] - b[0]*a[1]
	}
	return s / 2
}

func mirageChordDist(p, a, b [2]float32) float32 {
	dx, dy := b[0]-a[0], b[1]-a[1]
	l := float32(math.Hypot(float64(dx), float64(dy)))
	if l == 0 {
		return float32(math.Hypot(float64(p[0]-a[0]), float64(p[1]-a[1])))
	}
	return abs32((p[0]-a[0])*dy-(p[1]-a[1])*dx) / l
}

func mirageSimplifyOpen(pts [][2]float32, eps float32) [][2]float32 {
	if len(pts) < 3 {
		return append([][2]float32(nil), pts...)
	}
	a, b := pts[0], pts[len(pts)-1]
	idx, dist := 0, float32(-1)
	for i := 1; i < len(pts)-1; i++ {
		if d := mirageChordDist(pts[i], a, b); d > dist {
			idx, dist = i, d
		}
	}
	if dist > eps {
		left := mirageSimplifyOpen(pts[:idx+1], eps)
		left = left[:len(left)-1]
		return append(left, mirageSimplifyOpen(pts[idx:], eps)...)
	}
	return [][2]float32{a, b}
}

// mirageSimplifyRing is Douglas-Peucker on a closed ring, split at the
// point farthest from the first.
func mirageSimplifyRing(ring [][2]float32, eps float32) [][2]float32 {
	if len(ring) < 4 {
		return append([][2]float32(nil), ring...)
	}
	far := 0
	dist := func(k int) float64 { return math.Hypot(float64(ring[k][0]-ring[0][0]), float64(ring[k][1]-ring[0][1])) }
	for i := range ring {
		if dist(i) >= dist(far) {
			far = i
		}
	}
	first := mirageSimplifyOpen(ring[:far+1], eps)
	second := mirageSimplifyOpen(append(append([][2]float32(nil), ring[far:]...), ring[0]), eps)
	return append(first[:len(first)-1], second[:len(second)-1]...)
}

// mirageMergeRings joins rings into one through their closest points.
func mirageMergeRings(parts [][][2]float32) [][2]float32 {
	merged := append([][2]float32(nil), parts[0]...)
	for _, part := range parts[1:] {
		best, bi, bj := float32(math.Inf(1)), 0, 0
		for i, a := range merged {
			for j, b := range part {
				d := (a[0]-b[0])*(a[0]-b[0]) + (a[1]-b[1])*(a[1]-b[1])
				if d < best {
					best, bi, bj = d, i, j
				}
			}
		}
		out := append([][2]float32(nil), merged[:bi+1]...)
		out = append(out, part[bj:]...)
		out = append(out, part[:bj+1]...)
		merged = append(out, merged[bi:]...)
	}
	return merged
}

// --- forms ------------------------------------------------------------------------

// MirageAnswer is one form field's answer.
type MirageAnswer struct {
	Field         string
	Value         any      // string, number or nil (abstained)
	Probabilities [][2]any // candidate label, probability (choices and counts)
	Probability   *float64 // generated text fields
}

type mirageFormField struct {
	name     string
	kind     string // choice, count, text, box
	options  []any
	labels   []string
	min, max int
	length   int
	source   string
}

func mirageValueText(v any) string {
	switch x := v.(type) {
	case string:
		return x
	case json.Number:
		return x.String()
	}
	b, _ := json.Marshal(v)
	return string(b)
}

func miragePlain(name string) bool {
	return name != "" && !strings.ContainsAny(name, ";|=#@$*\n") && !strings.ContainsFunc(name, func(r rune) bool { return isSpace(r) || r == '\u0085' || r == ' ' })
}

// parseMirageForm reads a JSON-schema-like form: {"field": {"enum": [...]}
// | {"type": "integer", "minimum": a, "maximum": b} | {"type": "string",
// "maxLength": n} | {"type": "string", "format": "box", "x-source": f}}.
// Fields are taken in name order, a box right after its source.
func parseMirageForm(spec []byte) ([]mirageFormField, error) {
	var form map[string]map[string]json.RawMessage
	if err := json.Unmarshal(spec, &form); err != nil {
		return nil, fmt.Errorf("mirage form: %w", err)
	}
	if len(form) == 0 {
		return nil, fmt.Errorf("mirage form: a form needs at least one field")
	}
	names := make([]string, 0, len(form))
	for k := range form {
		names = append(names, k)
	}
	sort.Strings(names)
	var fields []mirageFormField
	var boxes [][2]string
	for _, name := range names {
		if !miragePlain(name) {
			return nil, fmt.Errorf("mirage form: field name %q is empty or has whitespace or one of ; | = # @ $ *", name)
		}
		s := form[name]
		str := func(k string) string {
			var v string
			_ = json.Unmarshal(s[k], &v)
			return v
		}
		f := mirageFormField{name: name}
		if raw, ok := s["enum"]; ok {
			dec := json.NewDecoder(strings.NewReader(string(raw)))
			dec.UseNumber()
			var opts []any
			if err := dec.Decode(&opts); err != nil || len(opts) == 0 || len(opts) > 256 {
				return nil, fmt.Errorf("mirage form: field %q: enum needs 1 to 256 values", name)
			}
			seen := map[string]bool{}
			for _, o := range opts {
				switch o.(type) {
				case string, json.Number:
				default:
					return nil, fmt.Errorf("mirage form: field %q: enum values are strings or numbers", name)
				}
				t := mirageValueText(o)
				if !miragePlain(t) || t == "-" || seen[t] {
					return nil, fmt.Errorf("mirage form: field %q: value %q is repeated, reserved or not plain", name, t)
				}
				seen[t] = true
				f.labels = append(f.labels, t)
			}
			f.kind, f.options = "choice", opts
		} else if ty := str("type"); ty == "integer" {
			bound := func(k, ex string, delta int) (int, bool) {
				var v int
				if json.Unmarshal(s[k], &v) == nil && s[k] != nil {
					return v, true
				}
				if json.Unmarshal(s[ex], &v) == nil && s[ex] != nil {
					return v + delta, true
				}
				return 0, false
			}
			lo, ok1 := bound("minimum", "exclusiveMinimum", 1)
			hi, ok2 := bound("maximum", "exclusiveMaximum", -1)
			if !ok1 || !ok2 {
				return nil, fmt.Errorf("mirage form: field %q: an integer needs minimum and maximum", name)
			}
			if lo > hi || hi-lo >= 256 {
				return nil, fmt.Errorf("mirage form: field %q: range %d..%d is empty or too long", name, lo, hi)
			}
			f.kind, f.min, f.max = "count", lo, hi
			for v := lo; v <= hi; v++ {
				f.labels = append(f.labels, strconv.Itoa(v))
			}
		} else if ty == "string" {
			if _, has := s["format"]; has {
				if str("format") != "box" {
					return nil, fmt.Errorf("mirage form: field %q: only the \"box\" format is supported", name)
				}
				src := str("x-source")
				if src == "" {
					return nil, fmt.Errorf("mirage form: field %q: a box needs x-source, the choice field it follows", name)
				}
				boxes = append(boxes, [2]string{name, src})
				continue
			}
			f.kind, f.length = "text", 60
			var ml int
			if json.Unmarshal(s["maxLength"], &ml) == nil && s["maxLength"] != nil && ml >= 0 {
				f.length = min(ml, 256)
			}
		} else {
			return nil, fmt.Errorf("mirage form: field %q: expected enum, an integer or a string type", name)
		}
		fields = append(fields, f)
	}
	for _, b := range boxes {
		at := -1
		for i, f := range fields {
			if f.name == b[1] && f.kind == "choice" {
				at = i
			}
		}
		if at < 0 {
			return nil, fmt.Errorf("mirage form: field %q: x-source must name a choice field, not %q", b[0], b[1])
		}
		after := at + 1
		for after < len(fields) && fields[after].kind == "box" && fields[after].source == b[1] {
			after++
		}
		f := mirageFormField{name: b[0], kind: "box", source: b[1], length: 60}
		fields = append(fields[:after], append([]mirageFormField{f}, fields[after:]...)...)
	}
	return fields, nil
}

func mirageSpecText(fields []mirageFormField) string {
	parts := make([]string, len(fields))
	for i, f := range fields {
		switch f.kind {
		case "choice":
			parts[i] = f.name + "=" + strings.Join(f.labels, "|") + ";"
		case "count":
			parts[i] = fmt.Sprintf("%s#%d..%d", f.name, f.min, f.max)
		default:
			parts[i] = fmt.Sprintf("%s$%d", f.name, f.length)
		}
	}
	return "? " + strings.Join(parts, " ") + "\n"
}

func mirageLogSoftmax(row []float32) []float32 {
	mx := float32(math.Inf(-1))
	for _, v := range row {
		mx = max(mx, v)
	}
	var s float32
	for _, v := range row {
		s += float32(math.Exp(float64(v - mx)))
	}
	lse := mx + float32(math.Log(float64(s)))
	out := make([]float32, len(row))
	for i, v := range row {
		out[i] = v - lse
	}
	return out
}

// Extract analyses an image and fills a form (JSON, see parseMirageForm):
// choices and counts by scoring every candidate, text fields greedily.
func (m *Mirage) Extract(rgb []byte, h, w int, form []byte, opts MirageOptions) ([]MirageAnswer, error) {
	fields, err := parseMirageForm(form)
	if err != nil {
		return nil, err
	}
	if err := opts.validate(); err != nil {
		return nil, err
	}
	a, err := m.Analyze(rgb, h, w, &opts)
	if err != nil {
		return nil, err
	}
	prompt, err := m.prompt(opts.Language)
	if err != nil {
		return nil, err
	}
	maxTok := opts.MaxTokens
	if maxTok <= 0 {
		maxTok = 512
	}
	return m.extract(a.Cross, prompt, fields, maxTok)
}

func (m *Mirage) extract(cr *MirageCross, prompt []int, fields []mirageFormField, maxTokens int) ([]MirageAnswer, error) {
	s, err := m.NewState()
	if err != nil {
		return nil, err
	}
	vocab := m.Cfg.vocabRows()
	if _, err := m.Forward(s, cr, append(append([]int(nil), prompt...), m.Tok.Encode(mirageSpecText(fields))...), true); err != nil {
		return nil, err
	}
	newline := m.Tok.Encode("\n")
	var answers []MirageAnswer
	for i, f := range fields {
		term := newline
		if i+1 == len(fields) {
			term = []int{m.Tok.EOS}
		}
		logits, err := m.Forward(s, cr, m.Tok.Encode(f.name+"="), true)
		if err != nil {
			return nil, err
		}
		if f.kind == "text" || f.kind == "box" {
			var out []int
			prob := 1.0
			done := false
			for range max(min(f.length, maxTokens), 1) {
				lp := mirageLogSoftmax(logits)
				next := 0
				for j, v := range lp {
					if v > lp[next] {
						next = j
					}
				}
				prob *= math.Exp(float64(lp[next]))
				if len(term) > 0 && term[0] == next {
					done = true
					break
				}
				out = append(out, next)
				if logits, err = m.Forward(s, cr, []int{next}, true); err != nil {
					return nil, err
				}
			}
			_ = done
			if _, err := m.Forward(s, cr, term, true); err != nil {
				return nil, err
			}
			p := prob
			answers = append(answers, MirageAnswer{Field: f.name, Value: m.Tok.Decode(out), Probability: &p})
			continue
		}
		labels := f.labels
		values := make([]any, 0, len(labels)+1)
		if f.kind == "choice" {
			labels = append(append([]string(nil), labels...), "-")
			values = append(values, f.options...)
			values = append(values, nil)
		} else {
			for v := f.min; v <= f.max; v++ {
				values = append(values, v)
			}
		}
		first := mirageLogSoftmax(logits)
		scores := make([]float32, len(labels))
		seqs := make([][]int, len(labels))
		for c, lab := range labels {
			seq := append(m.Tok.Encode(lab), term...)
			seqs[c] = seq
			sc := first[seq[0]]
			if len(seq) > 1 {
				rows, err := m.Forward(s.Clone(), cr, seq[:len(seq)-1], false)
				if err != nil {
					return nil, err
				}
				for t := range len(seq) - 1 {
					sc += mirageLogSoftmax(rows[t*vocab : (t+1)*vocab])[seq[t+1]]
				}
			}
			scores[c] = sc
		}
		mx := float32(math.Inf(-1))
		for _, v := range scores {
			mx = max(mx, v)
		}
		exps := make([]float64, len(scores))
		tot := 0.0
		for c, v := range scores {
			exps[c] = math.Exp(float64(v - mx))
			tot += exps[c]
		}
		best := 0
		ans := MirageAnswer{Field: f.name}
		for c := range exps {
			if exps[c] > exps[best] {
				best = c
			}
			ans.Probabilities = append(ans.Probabilities, [2]any{labels[c], exps[c] / tot})
		}
		ans.Value = values[best]
		if _, err := m.Forward(s, cr, seqs[best], true); err != nil {
			return nil, err
		}
		answers = append(answers, ans)
	}
	return answers, nil
}

// MirageFormJSON renders answers as {"form": {field: {"value": ..,
// "probabilities": {label: p}} | {"value": .., "probability": p}}}.
func MirageFormJSON(answers []MirageAnswer) ([]byte, error) {
	b := []byte(`{"form":{`)
	for i, a := range answers {
		if i > 0 {
			b = append(b, ',')
		}
		k, _ := json.Marshal(a.Field)
		v, err := json.Marshal(a.Value)
		if err != nil {
			return nil, err
		}
		b = append(append(append(append(b, k...), `:{"value":`...), v...), ',')
		if a.Probability != nil {
			p, _ := json.Marshal(*a.Probability)
			b = append(append(b, `"probability":`...), p...)
		} else {
			b = append(b, `"probabilities":{`...)
			for j, lp := range a.Probabilities {
				if j > 0 {
					b = append(b, ',')
				}
				lk, _ := json.Marshal(lp[0])
				pv, _ := json.Marshal(lp[1])
				b = append(append(append(b, lk...), ':'), pv...)
			}
			b = append(b, '}')
		}
		b = append(b, '}')
	}
	return append(b, "}}"...), nil
}

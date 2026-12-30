package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/hub"
	"math"
	"math/rand/v2"
	"sort"
	"time"
	"unicode/utf8"
)

// A Haru conversation as the release's DuplexSession runs it: the prompt
// (a character card as a ChatML system turn, then the voice reference as
// audio on the model's stream), then one user frame in, one model frame
// out. The model is one frame ahead: Start returns frame 0 (from the end
// of the prompt), Step with user frame k returns frame k + 1.

// HaruDRY is the DRY repetition penalty of the text stream (DryConfig).
type HaruDRY struct {
	Multiplier, Base, MaxPenalty            float64
	AllowedLength, Lookback, MaxMatchLength int
}

// DefaultHaruDRY is the release's default.
var DefaultHaruDRY = HaruDRY{Multiplier: 0.8, Base: 1.75, MaxPenalty: 32, AllowedLength: 1, Lookback: 1024, MaxMatchLength: 32}

// HaruOptions are DuplexConfig's.
type HaruOptions struct {
	Guidance    float64 // audio guidance, 1-2 (default 1.5)
	Temperature float64 // text sampling; <= 0 is greedy (default 0.7)
	TopK        int     // default 25
	TopP        float64 // default 1
	DRY         *HaruDRY
	EOPBias     float64 // added to the EOP logit: > 0 makes the model start speaking sooner
	SpeakFirst  bool    // the model opens the conversation
	// ReferenceSeconds keeps the last seconds of the voice reference (180).
	ReferenceSeconds float64
	Seed             uint64
	// Gauss, when set, supplies every normal draw in the release's order
	// (the reference's codec sample: one scale then its noise; per step the
	// user latent's scale and noise; per frame the head's noise): to replay
	// a reference run. Nil draws from Light's generator.
	Gauss func(n int) []float32
}

// DefaultHaruOptions are the release's defaults (DRY on).
func DefaultHaruOptions() HaruOptions {
	d := DefaultHaruDRY
	return HaruOptions{Guidance: 1.5, Temperature: 0.7, TopK: 25, TopP: 1, DRY: &d, ReferenceSeconds: 180}
}

// HaruFrame is one 133 ms frame of the model.
type HaruFrame struct {
	Audio   []float32 // FrameSamples at 24 kHz
	Token   int64
	Text    string    // new text of this frame, "" if none
	Latent  []float32 // the raw codec latent the head produced
	Index   int
	Seconds float64 // compute time
}

// HaruSession is one conversation.
type HaruSession struct {
	m      *Haru
	opts   HaruOptions
	card   string
	ref    []float32
	cache  *KVCache
	enc    HaruCodecState
	dec    HaruCodecState
	rng    *rand.Rand
	token  int64
	latent []float32
	force  int
	banned []int64
	dry    *haruDRYState
	detok  haruDetok
	index  int
	// PromptLength is the number of prompt positions after Start.
	PromptLength int
	// PromptTokens are the prompt's text stream (card, then PAD ... EOP).
	PromptTokens []int64
}

// NewSession starts a conversation with a character card (may be empty) and
// a mono 24 kHz voice reference (may be nil).
func (m *Haru) NewSession(card string, reference []float32, o HaruOptions) *HaruSession {
	if o.Guidance == 0 {
		o.Guidance = m.Cfg.Head.GuidanceScale
	}
	if o.TopP == 0 {
		o.TopP = 1
	}
	if o.ReferenceSeconds == 0 {
		o.ReferenceSeconds = 180
	}
	s := &HaruSession{m: m, opts: o, card: card}
	if lim := int(o.ReferenceSeconds * float64(m.Cfg.SampleRate)); len(reference) > lim {
		reference = reference[len(reference)-lim:]
	}
	s.ref = reference
	seed := o.Seed
	if seed == 0 {
		seed = uint64(time.Now().UnixNano())
	}
	s.rng = rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	s.banned = []int64{m.Cfg.PadID, m.Cfg.EOPID}
	if m.Cfg.EOSID >= 0 {
		s.banned = append(s.banned, m.Cfg.EOSID)
	}
	sort.Slice(s.banned, func(i, j int) bool { return s.banned[i] < s.banned[j] })
	if o.DRY != nil {
		s.dry = &haruDRYState{cfg: *o.DRY, exempt: map[int64]bool{}}
		for _, b := range s.banned {
			s.dry.exempt[b] = true
		}
	}
	s.detok = haruDetok{m: m}
	return s
}

func (s *HaruSession) gauss(n int) ([]float32, error) {
	if s.opts.Gauss != nil {
		v := s.opts.Gauss(n)
		if len(v) != n {
			return nil, fmt.Errorf("haru: the noise source gave %d values, want %d", len(v), n)
		}
		return v, nil
	}
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(s.rng.NormFloat64())
	}
	return v, nil
}

// sampleLatents is VibeVoiceCodec.sample: mean + scale · (std / 0.8) · noise,
// one scale for the whole clip.
func (s *HaruSession) sampleLatents(mean []float32) ([]float32, error) {
	sc, err := s.gauss(1)
	if err != nil {
		return nil, err
	}
	noise, err := s.gauss(len(mean))
	if err != nil {
		return nil, err
	}
	f := sc[0] * float32(s.m.Cfg.Codec.LatentStd/0.8)
	out := make([]float32, len(mean))
	for i := range mean {
		out[i] = mean[i] + f*noise[i]
	}
	return out, nil
}

// SilenceLatent is the codec latent of digital silence (the last of 16
// silent frames).
func (m *Haru) SilenceLatent() ([]float32, error) {
	mean, _, err := m.Codec.Encode(make([]float32, 16*m.Cfg.FrameSamples), nil)
	if err != nil {
		return nil, err
	}
	D := m.Cfg.LatentDim
	return mean[len(mean)-D:], nil
}

// CardTokens are the card as a ChatML system turn.
func (m *Haru) CardTokens(card string) ([]int64, error) {
	if card == "" {
		return nil, nil
	}
	if m.Tok == nil {
		return nil, fmt.Errorf("haru: no tokenizer.json for the card")
	}
	ids := m.Tok.Encode("<|im_start|>system\n" + card + "<|im_end|>\n")
	out := make([]int64, len(ids))
	for i, v := range ids {
		out[i] = int64(v)
	}
	return out, nil
}

// Start runs the prompt and returns frame 0.
func (s *HaruSession) Start() (HaruFrame, error) {
	t0 := time.Now()
	m := s.m
	D := m.Cfg.LatentDim
	var err error
	if s.enc, err = m.Codec.NewEncoderState(); err != nil {
		return HaruFrame{}, err
	}
	if s.dec, err = m.Codec.NewDecoderState(); err != nil {
		return HaruFrame{}, err
	}
	s.cache = NewKVCache(m.LM.NumLayers())
	card, err := m.CardTokens(s.card)
	if err != nil {
		return HaruFrame{}, err
	}
	var refLat []float32
	if len(s.ref) > 0 {
		mean, _, err := m.Codec.Encode(s.ref, nil)
		if err != nil {
			return HaruFrame{}, err
		}
		if refLat, err = s.sampleLatents(mean); err != nil {
			return HaruFrame{}, err
		}
	}
	nRef := len(refLat) / D
	var grid []int64
	if s.opts.SpeakFirst {
		grid = []int64{m.Cfg.PadID, m.Cfg.EOPID}
	}
	if len(card) == 0 && nRef == 0 && len(grid) == 0 {
		grid = []int64{m.Cfg.PadID}
	}
	tokens := append([]int64(nil), card...)
	for i := range nRef {
		if i == nRef-1 {
			tokens = append(tokens, m.Cfg.EOPID)
		} else {
			tokens = append(tokens, m.Cfg.PadID)
		}
	}
	tokens = append(tokens, grid...)
	n, nCard, nGrid := len(tokens), len(card), len(grid)
	model := make([]float32, n*D)
	user := make([]float32, n*D)
	copy(model[nCard*D:], refLat)
	if nGrid > 0 {
		room, err := m.roomTone(s.ref, refLat)
		if err != nil {
			return HaruFrame{}, err
		}
		sil, err := m.SilenceLatent()
		if err != nil {
			return HaruFrame{}, err
		}
		for p := n - nGrid; p < n; p++ {
			copy(model[p*D:], room)
			copy(user[p*D:], sil)
		}
	}
	mMask, uMask := make([]bool, n), make([]bool, n)
	for p := range n {
		mMask[p] = p >= nCard
		uMask[p] = p >= n-nGrid
	}
	if s.opts.SpeakFirst {
		s.force = 1
	}
	var st HaruStep
	const chunk = 512
	for a := 0; a < n; a += chunk {
		b := min(n, a+chunk)
		emb, err := m.Embed(tokens[a:b], model[a*D:b*D], user[a*D:b*D], mMask[a:b], uMask[a:b])
		if err != nil {
			return HaruFrame{}, err
		}
		if st, err = m.Forward(emb, s.cache); err != nil {
			return HaruFrame{}, err
		}
	}
	s.PromptLength, s.PromptTokens = n, tokens
	s.index = 0
	return s.emit(st, t0)
}

// roomTone is the reference's quietest whole frame's latent (its noise
// floor), else the latent of silence.
func (m *Haru) roomTone(ref, refLat []float32) ([]float32, error) {
	F, D := m.Cfg.FrameSamples, m.Cfg.LatentDim
	whole := len(ref) / F
	if len(refLat) == 0 || whole == 0 {
		return m.SilenceLatent()
	}
	best, bestE := 0, math.Inf(1)
	for f := range whole {
		var e float64
		for _, v := range ref[f*F : (f+1)*F] {
			e += float64(v) * float64(v)
		}
		if e /= float64(F); e < bestE {
			best, bestE = f, e
		}
	}
	return refLat[best*D : (best+1)*D], nil
}

// Step consumes one user frame (FrameSamples, 24 kHz) and returns the next
// model frame.
func (s *HaruSession) Step(userAudio []float32) (HaruFrame, error) {
	if s.latent == nil {
		return HaruFrame{}, fmt.Errorf("haru: call Start first")
	}
	m := s.m
	if len(userAudio) != m.Cfg.FrameSamples {
		return HaruFrame{}, fmt.Errorf("haru: a user frame is %d samples, got %d", m.Cfg.FrameSamples, len(userAudio))
	}
	t0 := time.Now()
	mean, next, err := m.Codec.Encode(userAudio, s.enc)
	if err != nil {
		return HaruFrame{}, err
	}
	s.enc = next
	user, err := s.sampleLatents(mean)
	if err != nil {
		return HaruFrame{}, err
	}
	emb, err := m.Embed([]int64{s.token}, s.latent, user, nil, nil)
	if err != nil {
		return HaruFrame{}, err
	}
	st, err := m.Forward(emb, s.cache)
	if err != nil {
		return HaruFrame{}, err
	}
	return s.emit(st, t0)
}

// emit samples the next frame's text token and audio from a backbone pass.
func (s *HaruSession) emit(st HaruStep, t0 time.Time) (HaruFrame, error) {
	m, o := s.m, s.opts
	logits := st.Logits
	if s.dry != nil {
		s.dry.apply(logits)
	}
	f32, err := m.StreamLogitsF32(st.Hidden)
	if err != nil {
		return HaruFrame{}, err
	}
	logits[m.Cfg.PadID], logits[m.Cfg.EOPID] = f32[0], f32[1]
	if o.EOPBias != 0 {
		logits[m.Cfg.EOPID] += float32(o.EOPBias)
	}
	if s.force > 0 {
		for _, b := range s.banned {
			logits[b] = float32(math.Inf(-1))
		}
		s.force--
	}
	token := haruSampleToken(logits, o.Temperature, o.TopK, o.TopP, s.rng)
	noise, err := s.gauss(m.Cfg.LatentDim)
	if err != nil {
		return HaruFrame{}, err
	}
	for i := range noise {
		noise[i] = m.roundAct(noise[i])
	}
	z, err := m.SampleHead(st.Hidden, noise, o.Guidance)
	if err != nil {
		return HaruFrame{}, err
	}
	latent := m.UnscaleLatents(z)
	audio, next, err := m.Codec.Decode(latent, s.dec)
	if err != nil {
		return HaruFrame{}, err
	}
	s.dec = next
	for i, v := range audio {
		audio[i] = min(1, max(-1, v))
	}
	s.token, s.latent = token, latent
	if s.dry != nil {
		s.dry.update(token)
	}
	f := HaruFrame{Audio: audio, Token: token, Text: s.detok.push(token), Latent: latent, Index: s.index,
		Seconds: time.Since(t0).Seconds()}
	s.index++
	return f, nil
}

// haruSampleToken is sample_token: greedy at temperature <= 0, else top-k,
// top-p, one multinomial draw.
func haruSampleToken(logits []float32, temperature float64, topK int, topP float64, rng *rand.Rand) int64 {
	if temperature <= 0 {
		best := 0
		for i, v := range logits {
			if v > logits[best] {
				best = i
			}
		}
		return int64(best)
	}
	idx := haruTopK(logits, topK)
	p := make([]float64, len(idx))
	mx := float64(logits[idx[0]]) / temperature
	var sum float64
	for i, j := range idx {
		p[i] = math.Exp(float64(logits[j])/temperature - mx)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	if topP > 0 && topP < 1 {
		var c float64
		for i := range p {
			if c >= topP {
				p[i] = 0
			}
			c += p[i]
		}
	}
	var total float64
	for _, v := range p {
		total += v
	}
	r := rng.Float64() * total
	for i, v := range p {
		if r < v {
			return int64(idx[i])
		}
		r -= v
	}
	return int64(idx[len(idx)-1])
}

// haruTopK is the indices of the k largest logits (all when k <= 0 or k >=
// the vocabulary), largest first, ties by index: a bounded selection, not a
// sort of the whole vocabulary.
func haruTopK(logits []float32, k int) []int {
	if k <= 0 || k >= len(logits) {
		idx := make([]int, len(logits))
		for i := range idx {
			idx[i] = i
		}
		sort.SliceStable(idx, func(a, b int) bool { return logits[idx[a]] > logits[idx[b]] })
		return idx
	}
	// worse reports whether a ranks below b.
	worse := func(a, b int) bool { return logits[a] < logits[b] || logits[a] == logits[b] && a > b }
	top := make([]int, 0, k) // sorted best first
	for i := range logits {
		if len(top) == k && !worse(top[k-1], i) {
			continue
		}
		j := sort.Search(len(top), func(j int) bool { return worse(top[j], i) })
		if len(top) < k {
			top = append(top, 0)
		}
		copy(top[j+1:], top[j:len(top)-1])
		top[j] = i
	}
	return top
}

// haruDRYState is DryState: the running history of the text stream.
type haruDRYState struct {
	cfg       HaruDRY
	exempt    map[int64]bool
	history   []int64
	penalties map[int64]float64
}

func (d *haruDRYState) update(token int64) {
	if d.exempt[token] {
		return
	}
	d.history = append(d.history, token)
	if extra := len(d.history) - (d.cfg.Lookback + d.cfg.MaxMatchLength + 1); extra > 0 {
		d.history = d.history[extra:]
	}
	d.penalties = map[int64]float64{}
	for t, p := range haruDRYPenalties(d.history, d.cfg) {
		if !d.exempt[t] {
			d.penalties[t] = p
		}
	}
}

func (d *haruDRYState) apply(logits []float32) {
	for t, p := range d.penalties {
		logits[t] -= float32(p)
	}
}

// haruDRYPenalties is dry_penalties.
func haruDRYPenalties(h []int64, c HaruDRY) map[int64]float64 {
	n := len(h)
	if n < max(1, c.AllowedLength) {
		return nil
	}
	longest := map[int64]int{}
	last := h[n-1]
	for j := n - 2; j >= max(0, n-1-c.Lookback); j-- {
		if h[j] != last {
			continue
		}
		length := 1
		for length < c.MaxMatchLength && j-length >= 0 && h[j-length] == h[n-1-length] {
			length++
		}
		if length >= c.AllowedLength {
			cand := h[j+1]
			if length > longest[cand] {
				longest[cand] = length
			}
		}
	}
	out := map[int64]float64{}
	for t, l := range longest {
		out[t] = math.Min(c.MaxPenalty, c.Multiplier*math.Pow(c.Base, float64(l-c.AllowedLength)))
	}
	return out
}

// haruDetok is StreamDetokenizer: a run of PAD / EOP is one space; a
// character split over tokens waits for its last one.
type haruDetok struct {
	m       *Haru
	pending []int32
	inGap   bool
}

func (d *haruDetok) push(token int64) string {
	if token == d.m.Cfg.PadID || token == d.m.Cfg.EOPID {
		if d.inGap {
			return ""
		}
		d.inGap = true
		return " "
	}
	d.inGap = false
	if d.m.Tok == nil {
		return ""
	}
	d.pending = append(d.pending, int32(token))
	text := d.m.Tok.Decode(d.pending)
	if !utf8.ValidString(text) {
		return ""
	}
	d.pending = d.pending[:0]
	return text
}

// HaruTrimSilence is prepare_reference's trim_silence: audio quieter than
// -45 dBFS (20 ms RMS windows) cut from both ends, 0.2 s of margin kept.
func HaruTrimSilence(x []float32, rate int) []float32 {
	w := rate / 50
	n := len(x) / w
	if n == 0 {
		return x
	}
	first, last := -1, -1
	for i := range n {
		var s float64
		for _, v := range x[i*w : (i+1)*w] {
			s += float64(v) * float64(v)
		}
		if 20*math.Log10(math.Sqrt(s/float64(w)+1e-12)) > -45 {
			if first < 0 {
				first = i
			}
			last = i
		}
	}
	if first < 0 {
		return x[:0]
	}
	margin := rate / 5
	return x[max(0, first*w-margin):min(len(x), (last+1)*w+margin)]
}

// IsHaruRepo reports whether repo (a folder or a Hub repo whose name says
// haru) is a Haru checkpoint.
func IsHaruRepo(repo string) bool {
	path := filepath.Join(repo, "config.json")
	if _, err := os.Stat(path); err != nil {
		if !strings.Contains(strings.ToLower(repo), "haru") {
			return false
		}
		if path, err = hub.Download(repo, "main", "config.json"); err != nil {
			return false
		}
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	var c struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &c) == nil && c.ModelType == "haru"
}

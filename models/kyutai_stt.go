package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Kyutai STT (kyutai/stt-1b-en_fr, kyutai/stt-2.6b-en; Kyutai 2025,
// "delayed streams modeling") is streaming speech-to-text built from Moshi's
// parts: every 80 ms of 24 kHz audio is encoded by Mimi into 32 codes, and a
// decoder-only transformer (Moshi's temporal transformer: RMSNorm, fused
// QKV, interleaved RoPE, sliding context, SiLU-gated MLP; no depformer)
// reads the sum of the 32 code embeddings and the previous text token and
// emits one text token per frame. The text stream runs a fixed delay behind
// the audio (0.5 s for the 1B, 2.5 s for the 2.6B), so a word is written
// that long after it was spoken. Token 3 is padding; token 0 ends the
// padding before a word, and its positions give word times.
//
// Inference follows delayed-streams-modeling scripts/stt_from_file_pytorch.py
// with moshi's LMGen: the audio is resampled to 24 kHz (julius), padded to
// whole frames and fed after stt_config.audio_silence_prefix_seconds of
// silence frames and before audio_delay_seconds of them; at the first step
// the LM is fed its initial tokens (text_card, card) instead of the first
// frame's codes, and from then on (the previous step's text token, this
// frame's codes); decoding is greedy.
type KyutaiSTT struct {
	Cfg  KyutaiSTTConfig
	LM   *Moshi
	Mimi *Mimi
	Tok  *tokenizer.SentencePieceModel // nil when the folder has no tokenizer
}

// KyutaiSTTRepo is the default release (English and French, 0.5 s delay).
const KyutaiSTTRepo = "kyutai/stt-1b-en_fr"

// KyutaiSTTConfig is a release's config.json (the `moshi` package's LMModel
// arguments plus stt_config and the file names).
type KyutaiSTTConfig struct {
	Card                  int            `json:"card"`
	NQ                    int            `json:"n_q"`
	DepQ                  int            `json:"dep_q"`
	Delays                []int          `json:"delays"`
	Dim                   int            `json:"dim"`
	TextCard              int            `json:"text_card"`
	ExistingTextPaddingID *int           `json:"existing_text_padding_id"`
	TextPaddingTokenID    *int           `json:"text_padding_token_id"` // the script's padding id (default 3)
	NumHeads              int            `json:"num_heads"`
	NumLayers             int            `json:"num_layers"`
	HiddenScale           float64        `json:"hidden_scale"`
	Causal                *bool          `json:"causal"`
	LayerScale            *float64       `json:"layer_scale"`
	Context               int            `json:"context"`
	MaxPeriod             float64        `json:"max_period"`
	Gating                string         `json:"gating"`
	Norm                  string         `json:"norm"`
	PositionalEmbedding   string         `json:"positional_embedding"`
	CrossAttention        bool           `json:"cross_attention"`
	Conditioners          map[string]any `json:"conditioners"`
	STT                   struct {
		AudioDelaySeconds         *float64 `json:"audio_delay_seconds"`
		AudioSilencePrefixSeconds *float64 `json:"audio_silence_prefix_seconds"`
	} `json:"stt_config"`
	ModelType     string `json:"model_type"`
	MimiName      string `json:"mimi_name"`
	TokenizerName string `json:"tokenizer_name"`
}

// KyutaiSTTEndOfPadding is the text token that closes the padding before a
// word (existing_text_end_padding_id).
const KyutaiSTTEndOfPadding = 0

// PadID is the text padding token (3 in every release).
func (c KyutaiSTTConfig) PadID() int64 {
	if c.TextPaddingTokenID != nil {
		return int64(*c.TextPaddingTokenID)
	}
	return 3
}

// DelaySeconds is how far the text stream runs behind the audio (the
// script's default 5 s when the config gives none).
func (c KyutaiSTTConfig) DelaySeconds() float64 {
	if c.STT.AudioDelaySeconds != nil {
		return *c.STT.AudioDelaySeconds
	}
	return 5
}

// PrefixSeconds is the silence fed before the audio (default 1 s).
func (c KyutaiSTTConfig) PrefixSeconds() float64 {
	if c.STT.AudioSilencePrefixSeconds != nil {
		return *c.STT.AudioSilencePrefixSeconds
	}
	return 1
}

// FrameRate is Mimi's 12.5 Hz.
const kyutaiSTTFrameRate = 12.5

// PrefixFrames and SuffixFrames are the silence frames fed before and
// after the audio: ceil(seconds · 12.5).
func (c KyutaiSTTConfig) PrefixFrames() int {
	return int(math.Ceil(c.PrefixSeconds() * kyutaiSTTFrameRate))
}

func (c KyutaiSTTConfig) SuffixFrames() int {
	return int(math.Ceil(c.DelaySeconds() * kyutaiSTTFrameRate))
}

// OffsetSeconds is subtracted from a token's frame time to give its time in
// the audio: int(prefix frames / 12.5) + delay, as the script computes it.
func (c KyutaiSTTConfig) OffsetSeconds() float64 {
	return float64(int(float64(c.PrefixFrames())/kyutaiSTTFrameRate)) + c.DelaySeconds()
}

// moshi is the LM as a Moshi configuration.
func (c KyutaiSTTConfig) moshi() (MoshiConfig, error) {
	if c.ModelType != "stt" {
		return MoshiConfig{}, fmt.Errorf("kyutai stt: model_type %q, not stt", c.ModelType)
	}
	if c.DepQ != 0 {
		return MoshiConfig{}, fmt.Errorf("kyutai stt: dep_q %d (only the depformer-free STT models)", c.DepQ)
	}
	if len(c.Delays) != c.NQ+1 || slices.ContainsFunc(c.Delays, func(d int) bool { return d != 0 }) {
		return MoshiConfig{}, fmt.Errorf("kyutai stt: delays %v (only all-zero delays over %d streams)", c.Delays, c.NQ+1)
	}
	if c.Gating != "silu" || c.Norm != "rms_norm_f32" || c.PositionalEmbedding != "rope" || c.LayerScale != nil ||
		c.CrossAttention || len(c.Conditioners) > 0 || (c.Causal != nil && !*c.Causal) {
		return MoshiConfig{}, fmt.Errorf("kyutai stt: unsupported architecture (gating %q, norm %q, positional %q, layer_scale %v, cross_attention %v, conditioners %d)",
			c.Gating, c.Norm, c.PositionalEmbedding, c.LayerScale, c.CrossAttention, len(c.Conditioners))
	}
	if c.ExistingTextPaddingID != nil && int64(*c.ExistingTextPaddingID) != c.PadID() {
		return MoshiConfig{}, fmt.Errorf("kyutai stt: existing_text_padding_id %d != text_padding_token_id %d", *c.ExistingTextPaddingID, c.PadID())
	}
	ff := int(c.HiddenScale * float64(c.Dim))
	hidden := 2 * ff / 3 // moshi's gating: (2 · dim_feedforward) // 3 ...
	if ff == 4*c.Dim {
		hidden = 21 * c.Dim / 8 // ... except for exactly 4 · dim
	}
	ctx := c.Context
	if ctx <= 0 {
		ctx = math.MaxInt32
	}
	maxPeriod := c.MaxPeriod
	if maxPeriod == 0 {
		maxPeriod = 10000
	}
	return MoshiConfig{
		Transformer:    MoshiTransformerConfig{Dim: c.Dim, NumHeads: c.NumHeads, NumLayers: c.NumLayers, Hidden: hidden, Context: ctx, RoPE: true, MaxPeriod: maxPeriod},
		TextInVocab:    c.TextCard + 1,
		TextOutVocab:   c.TextCard,
		AudioVocab:     c.Card + 1,
		AudioCodebooks: c.NQ,
	}, nil
}

// ReadKyutaiSTTConfig reads a repo's or folder's config.json.
func ReadKyutaiSTTConfig(repo string) (KyutaiSTTConfig, error) {
	var c KyutaiSTTConfig
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return c, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("kyutai stt config.json: %w", err)
	}
	_, err = c.moshi()
	return c, err
}

// KyutaiSTTOptions tunes LoadKyutaiSTT.
type KyutaiSTTOptions struct {
	// WeightDType is the LM's matmul and embedding weight storage: BF16 (the
	// default: the checkpoint as shipped, widened inside the F32 matmuls),
	// F32, or Q8_0 (GGUF 8-bit blocks, lossy, about half of BF16's memory
	// traffic). Activations are F32 throughout.
	WeightDType dtype.DType
	// Mimi overrides the codec's shapes (default DefaultMimiConfig).
	Mimi *MimiConfig
}

// LoadKyutaiSTT loads a Kyutai STT release (Hub repo or folder): the LM
// from model.safetensors, Mimi from config.json's mimi_name (the moshi
// package's names) and the SentencePiece tokenizer from tokenizer_name.
func LoadKyutaiSTT(repo string, dev device.Device, opts KyutaiSTTOptions) (*KyutaiSTT, error) {
	cfg, err := ReadKyutaiSTTConfig(repo)
	if err != nil {
		return nil, err
	}
	mcfg := DefaultMimiConfig()
	if opts.Mimi != nil {
		mcfg = *opts.Mimi
	}
	if cfg.NQ > mcfg.NumQuantizers {
		return nil, fmt.Errorf("kyutai stt: n_q %d > Mimi's %d codebooks", cfg.NQ, mcfg.NumQuantizers)
	}
	m := &KyutaiSTT{Cfg: cfg}
	mimiPath, err := repoFile(repo, cfg.MimiName)
	if err != nil {
		return nil, err
	}
	if m.Mimi, err = LoadMimiMoshi(mimiPath, mcfg, dev); err != nil {
		return nil, fmt.Errorf("kyutai stt: %s: %w", cfg.MimiName, err)
	}
	if cfg.TokenizerName != "" {
		tp, err := repoFile(repo, cfg.TokenizerName)
		if err != nil {
			return nil, err
		}
		if m.Tok, err = tokenizer.LoadSentencePieceModel(tp); err != nil {
			return nil, err
		}
	}
	lmPath, err := repoFile(repo, "model.safetensors")
	if err != nil {
		return nil, err
	}
	if m.LM, err = loadKyutaiSTTLM(cfg, lmPath, dev, opts.WeightDType); err != nil {
		return nil, err
	}
	return m, nil
}

// loadKyutaiSTTLM reads the LMModel state dict (transformer.layers.N.
// self_attn.in_proj_weight, gating.linear_in / linear_out, normN.alpha,
// emb.K, text_emb, out_norm, text_linear) into a depformer-free Moshi.
func loadKyutaiSTTLM(cfg KyutaiSTTConfig, path string, dev device.Device, wdt dtype.DType) (*Moshi, error) {
	mc, err := cfg.moshi()
	if err != nil {
		return nil, err
	}
	q8 := wdt == dtype.Q8_0
	switch wdt {
	case 0:
		wdt = dtype.BF16
	case dtype.Q8_0:
		wdt = dtype.F32 // quantized after the load
	case dtype.BF16, dtype.F32:
	default:
		return nil, fmt.Errorf("kyutai stt: weight dtype %v (BF16, F32 or Q8_0)", wdt)
	}
	idx, err := openSafetensorsIndex([]string{path})
	if err != nil {
		return nil, err
	}
	defer idx.Close()
	ld := dev
	if q8 {
		ld = device.CPU()
	}
	m, err := NewMoshi(mc, ld)
	if err != nil {
		return nil, err
	}
	lin := func(name string, l *nn.Linear) error {
		w, err := idx.load(name, wdt, ld)
		if err != nil {
			return err
		}
		if err := l.SetWeight(w); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		return nil
	}
	norm := func(name string, n *nn.RMSNorm) error {
		t, err := idx.load(name, dtype.F32, ld)
		if err != nil {
			return err
		}
		if t, err = t.Reshape(t.NumElements()); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if !t.Shape().Equal(n.Weight.Shape()) {
			return fmt.Errorf("%s: shape %v, want %v", name, t.Shape(), n.Weight.Shape())
		}
		n.Weight = t
		return nil
	}
	emb := func(name string, e *nn.Embedding) error {
		w, err := idx.load(name, wdt, ld)
		if err != nil {
			return err
		}
		if !w.Shape().Equal(e.Weight.Shape()) {
			return fmt.Errorf("%s: shape %v, want %v", name, w.Shape(), e.Weight.Shape())
		}
		e.Weight = w
		e.WidenF32 = true
		return nil
	}
	for i, l := range m.Transformer.Layers {
		p := fmt.Sprintf("transformer.layers.%d.", i)
		for _, pr := range []struct {
			name string
			l    *nn.Linear
		}{{"self_attn.in_proj_weight", l.InProj}, {"self_attn.out_proj.weight", l.OutProj},
			{"gating.linear_in.weight", l.GateIn}, {"gating.linear_out.weight", l.GateOut}} {
			if err := lin(p+pr.name, pr.l); err != nil {
				return nil, err
			}
		}
		if err := norm(p+"norm1.alpha", l.Norm1); err != nil {
			return nil, err
		}
		if err := norm(p+"norm2.alpha", l.Norm2); err != nil {
			return nil, err
		}
	}
	if err := emb("text_emb.weight", m.TextEmb); err != nil {
		return nil, err
	}
	for k, e := range m.AudioEmb {
		if err := emb(fmt.Sprintf("emb.%d.weight", k), e); err != nil {
			return nil, err
		}
	}
	if err := norm("out_norm.alpha", m.OutNorm); err != nil {
		return nil, err
	}
	if err := lin("text_linear.weight", m.TextLinear); err != nil {
		return nil, err
	}
	if q8 {
		if _, err := MoveToDeviceQ8(m, dev); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// KyutaiSTTWord is one transcribed word and its time in the audio (seconds).
type KyutaiSTTWord struct {
	Text  string  `json:"text"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

// KyutaiSTTUpdate is what one call to a stream decided: the new text tokens
// (one per frame, padding included), their text as the release's script
// prints it (pieces of the non-padding tokens, "▁" as a space) and the
// words whose end became known.
type KyutaiSTTUpdate struct {
	Tokens []int64
	Text   string
	Words  []KyutaiSTTWord
}

func (u *KyutaiSTTUpdate) add(v KyutaiSTTUpdate) {
	u.Tokens = append(u.Tokens, v.Tokens...)
	u.Text += v.Text
	u.Words = append(u.Words, v.Words...)
}

// KyutaiSTTStream transcribes audio as it arrives: Push takes 24 kHz
// samples in any amounts (PushFrame exactly one 80 ms frame) and returns
// what each completed frame decided; Flush ends the audio (pads the last
// frame, feeds the delay's worth of silence) and returns the rest. Words
// are those of the script's tokens_to_timestamped_text, each reported as
// soon as the end-of-padding token after it arrives.
type KyutaiSTTStream struct {
	m      *KyutaiSTT
	codec  *MimiStream
	cache  *KVCache
	tokens []int64
	buf    []float32
	begun  bool
	done   bool
	bound  int // index of the last end-of-padding token, -1 before any

	// Logits, when set, receives every step's text logits.
	Logits func(step int, row []float32)
}

// NewStream starts a transcription.
func (m *KyutaiSTT) NewStream() *KyutaiSTTStream {
	return &KyutaiSTTStream{m: m, codec: m.Mimi.NewMoshiStream(), cache: NewKVCache(m.Cfg.NumLayers), bound: -1}
}

// FrameSamples is one frame: 1920 samples at 24 kHz (80 ms).
func (m *KyutaiSTT) FrameSamples() int { return m.Mimi.Cfg.HopLength() }

// SampleRate is the audio rate the stream takes (24 kHz).
func (m *KyutaiSTT) SampleRate() int { return m.Mimi.Cfg.SampleRate }

// Tokens returns every text token so far (one per frame, silence frames
// included).
func (s *KyutaiSTTStream) Tokens() []int64 { return s.tokens }

// Push appends samples (24 kHz mono) and runs every frame they complete.
func (s *KyutaiSTTStream) Push(samples []float32) (KyutaiSTTUpdate, error) {
	var u KyutaiSTTUpdate
	if s.done {
		return u, fmt.Errorf("kyutai stt: Push after Flush")
	}
	s.buf = append(s.buf, samples...)
	fs := s.m.FrameSamples()
	for len(s.buf) >= fs {
		v, err := s.PushFrame(s.buf[:fs])
		if err != nil {
			return u, err
		}
		u.add(v)
		s.buf = s.buf[fs:]
	}
	s.buf = slices.Clone(s.buf)
	return u, nil
}

// PushFrame runs one frame of exactly FrameSamples samples (after the
// silence prefix, fed before the first frame).
func (s *KyutaiSTTStream) PushFrame(frame []float32) (KyutaiSTTUpdate, error) {
	if len(frame) != s.m.FrameSamples() {
		return KyutaiSTTUpdate{}, fmt.Errorf("kyutai stt: frame of %d samples, want %d", len(frame), s.m.FrameSamples())
	}
	u, err := s.begin()
	if err != nil {
		return u, err
	}
	v, err := s.frame(frame)
	u.add(v)
	return u, err
}

// begin feeds the silence prefix once.
func (s *KyutaiSTTStream) begin() (KyutaiSTTUpdate, error) {
	var u KyutaiSTTUpdate
	if s.begun {
		return u, nil
	}
	s.begun = true
	silence := make([]float32, s.m.FrameSamples())
	for range s.m.Cfg.PrefixFrames() {
		v, err := s.frame(silence)
		if err != nil {
			return u, err
		}
		u.add(v)
	}
	return u, nil
}

// Flush pads the buffered samples to a whole frame, feeds the silence that
// lets the delayed text catch up and closes the last word.
func (s *KyutaiSTTStream) Flush() (KyutaiSTTUpdate, error) {
	if s.done {
		return KyutaiSTTUpdate{}, nil
	}
	u, err := s.begin()
	if err != nil {
		return u, err
	}
	if len(s.buf) > 0 {
		frame := append(s.buf, make([]float32, s.m.FrameSamples()-len(s.buf))...)
		s.buf = nil
		v, err := s.frame(frame)
		if err != nil {
			return u, err
		}
		u.add(v)
	}
	silence := make([]float32, s.m.FrameSamples())
	for range s.m.Cfg.SuffixFrames() {
		v, err := s.frame(silence)
		if err != nil {
			return u, err
		}
		u.add(v)
	}
	s.done = true
	u.Words = append(u.Words, s.m.lastWord(s.tokens, s.bound)...)
	return u, nil
}

// frame encodes one frame and runs the LM step.
func (s *KyutaiSTTStream) frame(samples []float32) (KyutaiSTTUpdate, error) {
	var u KyutaiSTTUpdate
	dev := s.m.Mimi.dev()
	x, err := tensor.New(slices.Clone(samples), []int{1, 1, len(samples)}, dev)
	if err != nil {
		return u, err
	}
	codesT, err := s.codec.EncodeStep(x, s.m.Cfg.NQ)
	if err != nil {
		return u, err
	}
	if codesT, err = codesT.To(device.CPU()); err != nil {
		return u, err
	}
	if codesT, err = codesT.Contiguous(); err != nil {
		return u, err
	}
	codes := slices.Clone(tensor.MustSlice[int64](codesT))
	tok, _, err := s.StepCodes(codes, -1)
	if err != nil {
		return u, err
	}
	u.Tokens = []int64{tok}
	u.Text = s.m.Piece(tok)
	u.Words = s.closeWord()
	return u, nil
}

// StepCodes runs the LM on one frame's NQ codes (bypassing Mimi) and
// returns the greedy text token and the logits row. prevText ≥ 0 replaces
// the text token fed with them (teacher forcing); by default it is the
// token of the previous step. At the first step the codes are not used:
// the LM is fed its initial tokens, as LMGen does.
func (s *KyutaiSTTStream) StepCodes(codes []int64, prevText int64) (int64, []float32, error) {
	lm := s.m.LM
	cfg := lm.Cfg
	if len(codes) != cfg.AudioCodebooks {
		return 0, nil, fmt.Errorf("kyutai stt: %d codes, want %d", len(codes), cfg.AudioCodebooks)
	}
	step := len(s.tokens)
	text := cfg.TextStartToken()
	in := codes
	if step == 0 {
		in = make([]int64, len(codes))
		for i := range in {
			in[i] = cfg.AudioPadToken()
		}
	} else {
		text = s.tokens[step-1]
	}
	if prevText >= 0 {
		text = prevText
	}
	dev := lm.OutNorm.Weight.Device()
	audio := make([]*tensor.Tensor, len(in))
	for i, c := range in {
		var err error
		if audio[i], err = tensor.New([]int64{c}, []int{1, 1}, dev); err != nil {
			return 0, nil, err
		}
	}
	tt, err := tensor.New([]int64{text}, []int{1, 1}, dev)
	if err != nil {
		return 0, nil, err
	}
	logits, _, err := lm.Forward(tt, audio, s.cache)
	if err != nil {
		return 0, nil, err
	}
	row, err := rowF32(logits)
	if err != nil {
		return 0, nil, err
	}
	if s.Logits != nil {
		s.Logits(step, row)
	}
	tok := int64(Argmax(row))
	s.tokens = append(s.tokens, tok)
	return tok, row, nil
}

// closeWord returns the words of the segment the newest token closed, when
// it is an end-of-padding token after an earlier one.
func (s *KyutaiSTTStream) closeWord() []KyutaiSTTWord {
	j := len(s.tokens) - 1
	if s.tokens[j] != KyutaiSTTEndOfPadding {
		return nil
	}
	prev := s.bound
	s.bound = j
	if prev < 0 {
		return nil
	}
	return s.m.segmentWords(s.tokens, prev+1, float64(j))
}

// Piece is the text the release's script prints for a token: its
// SentencePiece piece with "▁" as a space, nothing for tokens 0 and 3.
func (m *KyutaiSTT) Piece(tok int64) string {
	if tok == KyutaiSTTEndOfPadding || tok == m.Cfg.PadID() || m.Tok == nil {
		return ""
	}
	return strings.ReplaceAll(m.Tok.IDToPiece(int32(tok)), "▁", " ")
}

// decodeIDs is the script's _decode: the tokens above the padding id,
// SentencePiece-decoded.
func (m *KyutaiSTT) decodeIDs(toks []int64) string {
	if m.Tok == nil {
		return ""
	}
	var ids []int32
	for _, t := range toks {
		if t > m.Cfg.PadID() {
			ids = append(ids, int32(t))
		}
	}
	return m.Tok.Decode(ids)
}

// segmentWords is the script's _decode_segment over tokens[start:end] (end
// may be fractional, as the script's last-segment bound can be; the slice
// stops at floor(end)).
func (m *KyutaiSTT) segmentWords(toks []int64, start int, end float64) []KyutaiSTTWord {
	off := m.Cfg.OffsetSeconds()
	ts := func(a, b float64) (float64, float64) {
		return max(0, a/kyutaiSTTFrameRate-off), max(0, b/kyutaiSTTFrameRate-off)
	}
	hi := min(len(toks), int(math.Floor(end)))
	if start >= hi {
		return nil
	}
	text := m.decodeIDs(toks[start:hi])
	words := strings.Fields(text)
	switch len(words) {
	case 0:
		return nil
	case 1:
		a, b := ts(float64(start), end)
		return []KyutaiSTTWord{{Text: text, Start: a, End: b}}
	}
	// Several words without a boundary between them: each gets as many
	// frames as it has tokens, the last one the rest.
	var out []KyutaiSTTWord
	for _, w := range words[:len(words)-1] {
		n := len(m.Tok.Encode(w))
		a, b := ts(float64(start), float64(start+n))
		out = append(out, KyutaiSTTWord{Text: w, Start: a, End: b})
		start += n
	}
	a, b := ts(float64(start), end)
	return append(out, KyutaiSTTWord{Text: words[len(words)-1], Start: a, End: b})
}

// lastWord is the script's handling of the segment after the last
// end-of-padding token: it ends at the first EOS token after it, else at
// the end of the tokens or one second (12.5 frames) later, whichever comes
// first.
func (m *KyutaiSTT) lastWord(toks []int64, bound int) []KyutaiSTTWord {
	if bound < 0 || m.Tok == nil {
		return nil
	}
	start := bound + 1
	end := math.Min(float64(len(toks)), float64(start)+kyutaiSTTFrameRate)
	for i := start; i < len(toks); i++ {
		if toks[i] == int64(m.Tok.EosID) {
			end = float64(i)
			break
		}
	}
	return m.segmentWords(toks, start, end)
}

// KyutaiSTTWords is tokens_to_timestamped_text over a whole token sequence.
func (m *KyutaiSTT) Words(toks []int64) []KyutaiSTTWord {
	var out []KyutaiSTTWord
	bound := -1
	for j, t := range toks {
		if t != KyutaiSTTEndOfPadding {
			continue
		}
		if bound >= 0 {
			out = append(out, m.segmentWords(toks, bound+1, float64(j))...)
		}
		bound = j
	}
	return append(out, m.lastWord(toks, bound)...)
}

// Text is the transcript of a token sequence as the script prints it,
// trimmed.
func (m *KyutaiSTT) Text(toks []int64) string {
	var b strings.Builder
	for _, t := range toks {
		b.WriteString(m.Piece(t))
	}
	return strings.TrimSpace(b.String())
}

// TranscribeKyutaiSTT runs a whole clip of 24 kHz samples through a stream.
func (m *KyutaiSTT) Transcribe(samples []float32) ([]int64, []KyutaiSTTWord, error) {
	s := m.NewStream()
	var words []KyutaiSTTWord
	u, err := s.Push(samples)
	if err != nil {
		return nil, nil, err
	}
	words = append(words, u.Words...)
	if u, err = s.Flush(); err != nil {
		return nil, nil, err
	}
	return s.tokens, append(words, u.Words...), nil
}

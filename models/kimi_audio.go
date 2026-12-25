package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"sort"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Kimi-Audio (moonshotai/Kimi-Audio-7B-Instruct): one Qwen2.5-7B-based
// decoder reads two parallel token streams, an audio stream and a text
// stream, summed per position. Audio input arrives twice: as discrete
// 12.5 Hz GLM-4-Voice tokens in the audio stream and as continuous Whisper
// large-v3 features (4 frames stacked, through an MLP adaptor) added to
// those positions. After layer MimoFrom a second stack of MimoLayers
// ("MIMO") branches off: the main stack ends in the text head, the branch
// in the audio head, which predicts the next audio token AudioDelay steps
// behind the text.

// KimiAudioConfig is the model's config.json (KimiAudioConfig, a Qwen2
// config with the kimia_* fields).
type KimiAudioConfig struct {
	VocabSize         int     `json:"vocab_size"`
	HiddenSize        int     `json:"hidden_size"`
	IntermediateSize  int     `json:"intermediate_size"`
	NumHiddenLayers   int     `json:"num_hidden_layers"`
	NumAttentionHeads int     `json:"num_attention_heads"`
	NumKeyValueHeads  int     `json:"num_key_value_heads"`
	MaxPositions      int     `json:"max_position_embeddings"`
	RopeTheta         float64 `json:"rope_theta"`
	RMSNormEps        float64 `json:"rms_norm_eps"`
	MimoLayers        int     `json:"kimia_mimo_layers"`
	AudioDelay        int     `json:"kimia_mimo_audiodelaytokens"`
	MimoFrom          int     `json:"kimia_mimo_transformer_from_layer_index"`
	NumBaseTokens     int64   `json:"num_base_tokens"`
	TokenOffset       int64   `json:"kimia_token_offset"` // audio token id = TokenOffset + code
	UseWhisperFeature bool    `json:"use_whisper_feature"`
	AdaptorInputDim   int     `json:"kimia_adaptor_input_dim"`
	MediaBegin        int64   `json:"kimia_media_begin"`
	MediaEnd          int64   `json:"kimia_media_end"`
}

// ParseKimiAudioConfig reads config.json.
func ParseKimiAudioConfig(raw []byte) (KimiAudioConfig, error) {
	c := KimiAudioConfig{RopeTheta: 10000, RMSNormEps: 1e-6, UseWhisperFeature: true}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("kimi-audio config: %w", err)
	}
	if c.NumKeyValueHeads == 0 {
		c.NumKeyValueHeads = c.NumAttentionHeads
	}
	if c.HiddenSize == 0 || c.NumHiddenLayers == 0 || c.MimoLayers == 0 || c.NumBaseTokens == 0 {
		return c, fmt.Errorf("kimi-audio config: missing sizes (hidden %d, layers %d, mimo %d, base tokens %d)",
			c.HiddenSize, c.NumHiddenLayers, c.MimoLayers, c.NumBaseTokens)
	}
	if c.MimoFrom < 0 || c.MimoFrom >= c.NumHiddenLayers {
		return c, fmt.Errorf("kimi-audio config: MIMO branch after layer %d of %d", c.MimoFrom, c.NumHiddenLayers)
	}
	return c, nil
}

// KimiAudioTokens are the special token ids (tokenization_kimia.py: the
// special tokens follow the num_base_tokens tiktoken ranks).
type KimiAudioTokens struct {
	MsgEnd, UserMsgStart, AssistantMsgStart int64
	MediaBegin, MediaEnd                    int64
	TextBlank, TextEOS                      int64
	KimiUserMsgStart, KimiAssistantMsgStart int64
	SpeechCT, SpeechCTD                     int64 // end of a user turn: answer in text / in text and speech
}

func kimiAudioTokens(base int64) KimiAudioTokens {
	return KimiAudioTokens{MsgEnd: base + 2, UserMsgStart: base + 3, AssistantMsgStart: base + 4,
		MediaBegin: base + 18, MediaEnd: base + 20, TextBlank: base + 23, TextEOS: base + 24,
		KimiUserMsgStart: base + 27, KimiAssistantMsgStart: base + 28, SpeechCT: base + 32, SpeechCTD: base + 33}
}

// kimiWhisperConfig is whisper-large-v3/config.json (the encoder part).
type kimiWhisperConfig struct {
	NumMelBins   int `json:"num_mel_bins"`
	DModel       int `json:"d_model"`
	Layers       int `json:"encoder_layers"`
	Heads        int `json:"encoder_attention_heads"`
	FFN          int `json:"encoder_ffn_dim"`
	MaxSourcePos int `json:"max_source_positions"`
}

// KimiAudio is the audio-in model: GLM-4-Voice tokenizer, Whisper encoder,
// adaptor and the two-headed decoder. The decoder runs at LM.Cfg.WeightDType;
// the audio encoders and the adaptor at F32.
type KimiAudio struct {
	Cfg KimiAudioConfig
	Tok KimiAudioTokens

	// LM holds the main layers (Blocks[:Cfg.NumHiddenLayers], FinalNorm and
	// the text head LMHead) and the MIMO layers (Blocks[Cfg.NumHiddenLayers:]).
	// Its own forwards would run the two stacks in a row; use Step.
	LM       *Llama
	MimoNorm *nn.RMSNorm
	MimoHead *nn.Linear // the audio head

	Adaptor1, Adaptor2 *nn.Linear // VQAdaptor: Linear, SiLU, Linear, LayerNorm
	AdaptorLN          *nn.LayerNorm

	Whisper *Whisper   // continuous features (encoder only)
	VQ      *WhisperVQ // discrete tokens

	melFilters [][]float32
	sqrt2      *tensor.Tensor
	dev        device.Device
}

// NewKimiAudio allocates the model (weights uninitialised).
func NewKimiAudio(cfg KimiAudioConfig, wcfg kimiWhisperConfig, vqCfg WhisperVQConfig, dev device.Device, weightDT dtype.DType) (*KimiAudio, error) {
	if weightDT != dtype.BF16 {
		weightDT = dtype.F32
	}
	D := cfg.HiddenSize
	if 4*wcfg.DModel != cfg.AdaptorInputDim {
		return nil, fmt.Errorf("kimi-audio: adaptor input %d != 4 x whisper d_model %d", cfg.AdaptorInputDim, wcfg.DModel)
	}
	lm, err := NewLlama(LlamaConfig{
		VocabSize: cfg.VocabSize, HiddenSize: D, IntermediateSize: cfg.IntermediateSize,
		NumLayers: cfg.NumHiddenLayers + cfg.MimoLayers, NumHeads: cfg.NumAttentionHeads, NumKVHeads: cfg.NumKeyValueHeads,
		HeadDim: D / cfg.NumAttentionHeads, MaxPosition: cfg.MaxPositions, RopeBase: cfg.RopeTheta, RmsEps: cfg.RMSNormEps,
		QKVBias: true, WeightDType: weightDT, SkipInit: true, F32Scores: true,
	}, dev)
	if err != nil {
		return nil, err
	}
	m := &KimiAudio{Cfg: cfg, Tok: kimiAudioTokens(cfg.NumBaseTokens), LM: lm, dev: dev,
		melFilters: audio.MelFilterBank(wcfg.NumMelBins, audio.WhisperNFFT, audio.WhisperSampleRate, 0, 8000)}
	if m.Tok.MediaBegin != cfg.MediaBegin || m.Tok.MediaEnd != cfg.MediaEnd {
		return nil, fmt.Errorf("kimi-audio: media tokens %d/%d in config, %d/%d from num_base_tokens",
			cfg.MediaBegin, cfg.MediaEnd, m.Tok.MediaBegin, m.Tok.MediaEnd)
	}
	if m.MimoNorm, err = nn.NewRMSNormWithDType(D, cfg.RMSNormEps, weightDT, dev); err != nil {
		return nil, err
	}
	if m.MimoHead, err = nn.NewLinearEmpty(D, cfg.VocabSize, false, weightDT, dev); err != nil {
		return nil, err
	}
	if m.Adaptor1, err = nn.NewLinearUninit(cfg.AdaptorInputDim, D, true, dtype.F32, dev); err != nil {
		return nil, err
	}
	if m.Adaptor2, err = nn.NewLinearUninit(D, D, true, dtype.F32, dev); err != nil {
		return nil, err
	}
	if m.AdaptorLN, err = nn.NewLayerNorm(D, cfg.RMSNormEps, dev); err != nil {
		return nil, err
	}
	if m.Whisper, err = NewWhisper(whisperEncoderOnly(wcfg.NumMelBins, wcfg.DModel, wcfg.Layers, wcfg.Heads, wcfg.FFN, wcfg.MaxSourcePos), dev); err != nil {
		return nil, err
	}
	if m.VQ, err = NewWhisperVQ(vqCfg, dev); err != nil {
		return nil, err
	}
	s, err := tensor.New([]float32{float32(math.Sqrt2)}, []int{1}, dev)
	if err != nil {
		return nil, err
	}
	if weightDT == dtype.BF16 {
		if s, err = ops.Cast(s, dtype.BF16); err != nil {
			return nil, err
		}
	}
	m.sqrt2 = s
	return m, nil
}

// Device returns the device the weights live on.
func (m *KimiAudio) Device() device.Device { return m.dev }

// NewCache is a KV cache for the main and the MIMO layers.
func (m *KimiAudio) NewCache() *KVCache { return NewKVCache(len(m.LM.Blocks)) }

// WhisperFeatures is Kimi's continuous audio feature: per 30-second
// segment the Whisper encoder output on the zero-padded 30 s mel, cut to
// 4 frames per 12.5 Hz token, then 4 frames stacked: (tokens, 4·d_model)
// F32.
func (m *KimiAudio) WhisperFeatures(samples []float32) (*tensor.Tensor, error) {
	if len(samples) == 0 {
		return nil, fmt.Errorf("KimiAudio.WhisperFeatures: no samples")
	}
	seg := audio.WhisperSampleRate * audio.WhisperChunkSec
	var parts []*tensor.Tensor
	n := 0
	for s := 0; s < len(samples); s += seg {
		cut := samples[s:min(len(samples), s+seg)]
		mel, err := audio.LogMel(cut, m.melFilters)
		if err != nil {
			return nil, err
		}
		f, err := m.WhisperFeaturesMel(mel, len(cut))
		if err != nil {
			return nil, err
		}
		parts = append(parts, f)
		n += f.Dim(0)
	}
	if len(parts) == 1 {
		return parts[0], nil
	}
	return ops.Concat(parts, 0)
}

// WhisperFeaturesMel is WhisperFeatures for one segment of `samples`
// samples given its 30 s mel (NumMelBins × 3000, audio.LogMel).
func (m *KimiAudio) WhisperFeaturesMel(mel []float32, samples int) (*tensor.Tensor, error) {
	tokens := (samples-1)/1280 + 1
	x, err := tensor.New(mel, []int{1, len(m.melFilters), audio.WhisperFrames}, m.dev)
	if err != nil {
		return nil, err
	}
	enc, err := m.Whisper.Encode(x) // (1, 1500, D)
	if err != nil {
		return nil, err
	}
	if enc, err = enc.Narrow(1, 0, 4*tokens); err != nil {
		return nil, err
	}
	if enc, err = autograd.Contiguous(enc); err != nil {
		return nil, err
	}
	return autograd.Reshape(enc, tokens, 4*m.Whisper.Cfg.DModel)
}

// KimiAudioClip is one audio input: its discrete tokens (codes, without
// the token offset) and its continuous features (codes × 4·d_model).
type KimiAudioClip struct {
	Codes   []int64
	Feature *tensor.Tensor
}

// EncodeAudio tokenizes 16 kHz mono audio both ways.
func (m *KimiAudio) EncodeAudio(samples []float32) (KimiAudioClip, error) {
	codes, err := m.VQ.Tokenize(samples)
	if err != nil {
		return KimiAudioClip{}, err
	}
	f, err := m.WhisperFeatures(samples)
	if err != nil {
		return KimiAudioClip{}, err
	}
	if f.Dim(0) != len(codes) {
		return KimiAudioClip{}, fmt.Errorf("KimiAudio.EncodeAudio: %d tokens but %d feature rows", len(codes), f.Dim(0))
	}
	return KimiAudioClip{Codes: codes, Feature: f}, nil
}

// KimiAudioMessage is one chat message. A text message has Text
// (pre-tokenized, no specials); an audio message has Audio; an assistant
// "audio-text" message (a spoken answer with its transcript) has both.
type KimiAudioMessage struct {
	Role  string // "user" or "assistant"
	Text  []int64
	Audio *KimiAudioClip
}

// KimiAudioPrompt is the two-stream prompt: AudioIDs and TextIDs are
// parallel, Continuous marks the positions that receive Features (one per
// audio message, in order).
type KimiAudioPrompt struct {
	AudioIDs, TextIDs []int64
	Continuous        []bool
	Features          []*tensor.Tensor
}

func (p *KimiAudioPrompt) audio(ids ...int64) {
	for _, id := range ids {
		p.AudioIDs = append(p.AudioIDs, id)
		p.Continuous = append(p.Continuous, false)
	}
}

func (p *KimiAudioPrompt) text(ids ...int64) { p.TextIDs = append(p.TextIDs, ids...) }

func (p *KimiAudioPrompt) blanks(id int64, n int) []int64 {
	out := make([]int64, max(n, 0))
	for i := range out {
		out[i] = id
	}
	return out
}

// Prompt builds the prompt as KimiAPromptManager.get_prompt does, ending
// with the assistant turn's start. output is "text" (answer in text) or
// "both" (text and speech); it picks the end-of-turn token after audio.
func (m *KimiAudio) Prompt(msgs []KimiAudioMessage, output string) (*KimiAudioPrompt, error) {
	if output != "text" && output != "both" {
		return nil, fmt.Errorf("KimiAudio.Prompt: output %q, want text or both", output)
	}
	t := m.Tok
	p := &KimiAudioPrompt{}
	prev := ""
	for i, msg := range msgs {
		if msg.Role != "user" && msg.Role != "assistant" {
			return nil, fmt.Errorf("KimiAudio.Prompt: role %q", msg.Role)
		}
		endsTurn := i == len(msgs)-1 || msgs[i+1].Role != msg.Role
		if msg.Role != prev {
			if msg.Role == "user" {
				p.audio(t.KimiUserMsgStart)
			} else {
				p.audio(t.KimiAssistantMsgStart)
			}
			p.text(t.TextBlank)
		}
		prev = msg.Role
		switch {
		case msg.Audio != nil && msg.Text != nil: // audio-text: discrete tokens only
			d := m.Cfg.AudioDelay
			p.audio(p.blanks(t.TextBlank, d)...)
			for _, c := range msg.Audio.Codes {
				p.audio(c + m.Cfg.TokenOffset)
			}
			p.text(msg.Text...)
			p.text(p.blanks(t.TextBlank, d+len(msg.Audio.Codes)-len(msg.Text))...)
		case msg.Audio != nil:
			p.audio(t.MediaBegin)
			for _, c := range msg.Audio.Codes {
				p.AudioIDs = append(p.AudioIDs, c+m.Cfg.TokenOffset)
				p.Continuous = append(p.Continuous, true)
			}
			p.audio(t.MediaEnd)
			p.text(p.blanks(t.TextBlank, len(msg.Audio.Codes)+2)...)
			if endsTurn {
				if output == "text" {
					p.audio(t.SpeechCT)
				} else {
					p.audio(t.SpeechCTD)
				}
				p.text(t.TextBlank)
			}
			if msg.Audio.Feature == nil {
				return nil, fmt.Errorf("KimiAudio.Prompt: audio message %d has no Whisper features", i)
			}
			p.Features = append(p.Features, msg.Audio.Feature)
		case msg.Text != nil:
			p.text(msg.Text...)
			p.audio(p.blanks(t.TextBlank, len(msg.Text))...)
			if msg.Role == "assistant" {
				p.text(t.TextEOS)
				p.audio(t.TextBlank)
			}
		}
		if endsTurn {
			p.audio(t.MsgEnd)
			p.text(t.TextBlank)
		}
		if len(p.AudioIDs) != len(p.TextIDs) {
			return nil, fmt.Errorf("KimiAudio.Prompt: message %d leaves %d audio and %d text positions", i, len(p.AudioIDs), len(p.TextIDs))
		}
	}
	p.audio(t.KimiAssistantMsgStart)
	p.text(t.TextBlank)
	return p, nil
}

// adapt is the VQ adaptor on whisper features (n, AdaptorInputDim).
func (m *KimiAudio) adapt(f *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := m.Adaptor1.Forward(f)
	if err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	if h, err = m.Adaptor2.Forward(h); err != nil {
		return nil, err
	}
	return m.AdaptorLN.Forward(h)
}

// embed is the decoder input: the audio-stream embedding, at continuous
// positions (embedding + adaptor(feature)) · √2, plus the text-stream
// embedding.
func (m *KimiAudio) embed(audioIDs, textIDs []int64, cont []bool, feats []*tensor.Tensor) (*tensor.Tensor, error) {
	T := len(audioIDs)
	if len(textIDs) != T || (cont != nil && len(cont) != T) {
		return nil, fmt.Errorf("KimiAudio: %d audio ids, %d text ids, %d continuous flags", T, len(textIDs), len(cont))
	}
	ids, err := tensor.New(audioIDs, []int{1, T}, m.dev)
	if err != nil {
		return nil, err
	}
	emb, err := m.LM.Embed(ids)
	if err != nil {
		return nil, err
	}
	type run struct{ at, n int }
	var runs []run
	for i := 0; i < T; {
		if cont != nil && cont[i] {
			j := i
			for j < T && cont[j] {
				j++
			}
			runs = append(runs, run{i, j - i})
			i = j
		} else {
			i++
		}
	}
	if len(runs) > 0 && m.Cfg.UseWhisperFeature {
		if len(feats) != len(runs) {
			return nil, fmt.Errorf("KimiAudio: %d continuous runs but %d features", len(runs), len(feats))
		}
		var parts []*tensor.Tensor
		at := 0
		for r, ru := range runs {
			if feats[r].Dim(0) < ru.n {
				return nil, fmt.Errorf("KimiAudio: feature %d has %d rows for %d positions", r, feats[r].Dim(0), ru.n)
			}
			if ru.at > at {
				pre, err := emb.Narrow(1, at, ru.at-at)
				if err != nil {
					return nil, err
				}
				parts = append(parts, pre)
			}
			f, err := feats[r].Narrow(0, 0, ru.n)
			if err != nil {
				return nil, err
			}
			if f, err = autograd.Contiguous(f); err != nil {
				return nil, err
			}
			a, err := m.adapt(f)
			if err != nil {
				return nil, err
			}
			if a.DType() != emb.DType() {
				if a, err = ops.Cast(a, emb.DType()); err != nil {
					return nil, err
				}
			}
			if a, err = autograd.Reshape(a, 1, ru.n, a.Dim(1)); err != nil {
				return nil, err
			}
			e, err := emb.Narrow(1, ru.at, ru.n)
			if err != nil {
				return nil, err
			}
			if e, err = ops.Add(e, a); err != nil {
				return nil, err
			}
			if e, err = ops.Mul(e, m.sqrt2); err != nil {
				return nil, err
			}
			parts = append(parts, e)
			at = ru.at + ru.n
		}
		if at < T {
			post, err := emb.Narrow(1, at, T-at)
			if err != nil {
				return nil, err
			}
			parts = append(parts, post)
		}
		if emb, err = ops.Concat(parts, 1); err != nil {
			return nil, err
		}
	}
	var sum int64
	for _, id := range textIDs {
		sum += id
	}
	if sum == 0 {
		return emb, nil
	}
	tids, err := tensor.New(textIDs, []int{1, T}, m.dev)
	if err != nil {
		return nil, err
	}
	temb, err := m.LM.Embed(tids)
	if err != nil {
		return nil, err
	}
	return ops.Add(emb, temb)
}

// Step runs the decoder on T new positions of the two streams (after the
// cache's positions) and returns F32 text and audio logits, (T, V), or
// (1, V) for the last position with lastOnly. feats are the Whisper
// features of the continuous runs among these positions, in order.
func (m *KimiAudio) Step(audioIDs, textIDs []int64, cont []bool, feats []*tensor.Tensor, cache *KVCache, lastOnly bool) (text, audioLogits *tensor.Tensor, err error) {
	h, err := m.embed(audioIDs, textIDs, cont, feats)
	if err != nil {
		return nil, nil, err
	}
	T := h.Dim(1)
	prior := 0
	if cache != nil {
		if len(cache.K) != len(m.LM.Blocks) {
			return nil, nil, fmt.Errorf("KimiAudio.Step: cache has %d layers, want %d", len(cache.K), len(m.LM.Blocks))
		}
		prior = cache.Len
	}
	if prior+T > m.LM.Cfg.MaxPosition {
		return nil, nil, fmt.Errorf("KimiAudio.Step: %d positions > %d", prior+T, m.LM.Cfg.MaxPosition)
	}
	L := m.Cfg.NumHiddenLayers
	var mimo *tensor.Tensor
	for i := range L {
		if h, err = m.LM.runBlock(m.LM.Blocks[i], h, 1, T, prior, m.dev, cache, i); err != nil {
			return nil, nil, err
		}
		if i == m.Cfg.MimoFrom {
			mimo = h
		}
		prefillGC(m.dev, T, i)
	}
	if h, err = m.LM.FinalNorm.Forward(h); err != nil {
		return nil, nil, err
	}
	for j := range m.Cfg.MimoLayers {
		if mimo, err = m.LM.runBlock(m.LM.Blocks[L+j], mimo, 1, T, prior, m.dev, cache, L+j); err != nil {
			return nil, nil, err
		}
	}
	if mimo, err = m.MimoNorm.Forward(mimo); err != nil {
		return nil, nil, err
	}
	if cache != nil {
		if err := cache.advance(T); err != nil {
			return nil, nil, err
		}
	}
	head := func(x *tensor.Tensor, l *nn.Linear) (*tensor.Tensor, error) {
		if lastOnly {
			if x, err = lastPosition(x); err != nil {
				return nil, err
			}
		}
		y, err := l.Forward(x)
		if err != nil {
			return nil, err
		}
		if y.DType() != dtype.F32 {
			if y, err = ops.Cast(y, dtype.F32); err != nil {
				return nil, err
			}
		}
		return autograd.Reshape(y, y.Dim(1), y.Dim(2))
	}
	if text, err = head(h, m.LM.LMHead); err != nil {
		return nil, nil, err
	}
	if audioLogits, err = head(mimo, m.MimoHead); err != nil {
		return nil, nil, err
	}
	return text, audioLogits, nil
}

// KimiAudioGenerateOptions are KimiAudio.generate's sampling settings.
// Temperature 0 is greedy. Defaults (zero values) give greedy text and
// greedy audio; the reference's defaults are audio temperature 0.8, top-k
// 10, text greedy.
type KimiAudioGenerateOptions struct {
	Output                            string // "text" or "both"
	MaxNewTokens                      int    // <= 0: 7500 (text) or 1500 (both) positions in all, as the reference
	TextTemperature, AudioTemperature float64
	TextTopK, AudioTopK               int
	TextRepetitionPenalty             float64 // > 1 to penalise the last TextRepetitionWindow tokens
	AudioRepetitionPenalty            float64
	TextRepetitionWindow              int // 16 when 0
	AudioRepetitionWindow             int // 64 when 0
	Seed                              int64
	// OnText, when set, receives each text token as it is decided.
	OnText func(id int64)
}

// Generate is KimiAudio._generate_loop: both streams advance one position
// per step; the text stream stops at TextEOS (then pads with blanks), the
// audio stream starts AudioDelay steps late (blank before) and, for
// output "both", ends the loop at MsgEnd or MediaEnd. Returns the raw
// audio-stream tokens (from AudioDelay on) and the text tokens before EOS.
func (m *KimiAudio) Generate(p *KimiAudioPrompt, o KimiAudioGenerateOptions) (audioTokens, textTokens []int64, err error) {
	if o.Output == "" {
		o.Output = "text"
	}
	if o.Output != "text" && o.Output != "both" {
		return nil, nil, fmt.Errorf("KimiAudio.Generate: output %q", o.Output)
	}
	steps := o.MaxNewTokens
	if steps <= 0 {
		if o.Output == "both" {
			steps = 1500 - len(p.AudioIDs)
		} else {
			steps = 7500 - len(p.AudioIDs)
		}
	}
	if o.TextRepetitionWindow == 0 {
		o.TextRepetitionWindow = 16
	}
	if o.AudioRepetitionWindow == 0 {
		o.AudioRepetitionWindow = 64
	}
	rng := rand.New(rand.NewSource(o.Seed))
	t := m.Tok
	cache := m.NewCache()
	var textPrev, audioPrev []int64
	textDone := false
	validText, validAudio := 0, 0
	audioIDs, textIDs, cont, feats := p.AudioIDs, p.TextIDs, p.Continuous, p.Features
	finish := func() ([]int64, []int64) {
		a := audioPrev[min(m.Cfg.AudioDelay, len(audioPrev)):min(validAudio+m.Cfg.AudioDelay, len(audioPrev))]
		return a, textPrev[:validText]
	}
	for i := range steps {
		tl, al, err := m.Step(audioIDs, textIDs, cont, feats, cache, true)
		if err != nil {
			return nil, nil, err
		}
		trow, err := hostRow(tl)
		if err != nil {
			return nil, nil, err
		}
		arow, err := hostRow(al)
		if err != nil {
			return nil, nil, err
		}
		nt := kimiSample(trow, textPrev, o.TextTemperature, o.TextTopK, o.TextRepetitionPenalty, o.TextRepetitionWindow, rng)
		na := kimiSample(arow, audioPrev, o.AudioTemperature, o.AudioTopK, o.AudioRepetitionPenalty, o.AudioRepetitionWindow, rng)
		switch {
		case textDone:
			nt = t.TextBlank
		case nt == t.TextEOS:
			textDone = true
		default:
			validText++
			if o.OnText != nil {
				o.OnText(nt)
			}
		}
		textPrev = append(textPrev, nt)
		if i < m.Cfg.AudioDelay || o.Output == "text" {
			na = t.TextBlank
		} else {
			validAudio++
		}
		audioPrev = append(audioPrev, na)
		audioDone := na == t.MsgEnd || na == t.MediaEnd
		if (o.Output == "text" && textDone) || (o.Output == "both" && audioDone) {
			a, x := finish()
			return a, x, nil
		}
		audioIDs, textIDs, cont, feats = []int64{na}, []int64{nt}, nil, nil
	}
	a, x := finish()
	return a, x, nil
}

// SplitOutput is KimiAudio.generate's post-processing: the audio codes
// (audio-stream tokens at or above the offset, offset removed) and the
// text ids (below the offset, up to the first TextEOS).
func (m *KimiAudio) SplitOutput(audioTokens, textTokens []int64) (codes, text []int64) {
	for _, a := range audioTokens {
		if a >= m.Cfg.TokenOffset {
			codes = append(codes, a-m.Cfg.TokenOffset)
		}
	}
	for _, x := range textTokens {
		if x == m.Tok.TextEOS {
			break
		}
		if x < m.Cfg.TokenOffset {
			text = append(text, x)
		}
	}
	return codes, text
}

// hostRow copies a (1, V) F32 logit row to the host.
func hostRow(x *tensor.Tensor) ([]float32, error) {
	c, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	return tensor.MustSlice[float32](c)[:x.Dim(x.Rank()-1)], nil
}

// kimiSample is KimiASampler: repetition penalty over the recent window,
// log-softmax, then greedy (temperature 0) or temperature + top-k sampling.
func kimiSample(row []float32, recent []int64, temp float64, topK int, penalty float64, window int, rng *rand.Rand) int64 {
	if penalty > 1 && len(recent) > window {
		row = append([]float32(nil), row...)
		orig := make(map[int64]float32)
		for _, id := range recent[len(recent)-window:] {
			if _, ok := orig[id]; !ok {
				orig[id] = row[id]
			}
		}
		for id, s := range orig {
			if s < 0 {
				row[id] = s * float32(penalty)
			} else {
				row[id] = s / float32(penalty)
			}
		}
	}
	if temp <= 1e-6 {
		return int64(argmax(row))
	}
	mx := row[argmax(row)]
	var z float64
	for _, v := range row {
		z += math.Exp(float64(v - mx))
	}
	lz := math.Log(z)
	type cand struct {
		id int
		p  float64
	}
	cands := make([]cand, len(row))
	for i, v := range row {
		cands[i] = cand{i, math.Exp((float64(v-mx) - lz) / temp)}
	}
	if topK > 0 && topK < len(cands) {
		sort.Slice(cands, func(a, b int) bool { return cands[a].p > cands[b].p })
		cands = cands[:topK]
	}
	var total float64
	for _, c := range cands {
		total += c.p
	}
	r := rng.Float64() * total
	for _, c := range cands {
		if r -= c.p; r < 0 {
			return int64(c.id)
		}
	}
	return int64(cands[len(cands)-1].id)
}

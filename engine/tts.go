package engine

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/g2p"
	"github.com/sushvibez/light/models"
)

// DefaultParlerDescription is the voice Parler-TTS speaks in when no
// description is given ("very clear audio" is the model card's tip for the
// cleanest recording).
const DefaultParlerDescription = "A calm female speaker with a clear voice speaks at a moderate pace. The recording is very clear audio with no background noise."

// TTSRequest is one utterance.
type TTSRequest struct {
	Text        string
	Voice       string  // Kokoro: a voice name (or an OpenAI voice name); Parler: a speaker name or an OpenAI voice name, mapped to a description; Breeze: speaker S0..S9
	Description string  // Parler: the voice description (overrides Voice); Breeze: the voice instruction (voice design)
	Speed       float64 // Kokoro only (0: 1)
	Seed        uint64  // sampling seed (Parler, Veena, indic-speak, IndicF5, Breeze)
	Greedy      bool    // argmax decoding (repeats itself on long text; for checks)
	CFGScale    float64 // Breeze: classifier-free guidance of the instruction (0: 1, none; the model card suggests 4)
	// indic-speak: a style label or phrase (an emotion such as ANGER);
	// Description is used when Style is empty.
	Style string
	// IndicF5: the voice to clone, mono samples at RefRate and their
	// transcript (nil: the model card's Punjabi example clip).
	RefAudio []float32
	RefRate  int
	RefText  string
	// Chunk, when set, receives each sentence's audio as soon as it is
	// ready (i counts from 0 over the request).
	Chunk func(i int, text string, audio []float32)
}

// TTS is a loaded text-to-speech model: Kokoro-82M (English, 24 kHz), a
// Parler-TTS checkpoint (Indic Parler-TTS: 21 languages, 44.1 kHz), Veena,
// IndicF5, indic-speak or Breeze TTS 2 (English and Chinese, 24 kHz).
// Speak calls are serialised.
type TTS struct {
	Spec     Spec
	Kind     string // "kokoro" or "parler"
	Rate     int
	Dev      device.Device
	LoadTime time.Duration

	Kokoro *models.Kokoro
	g2p    [2]*g2p.G2P // American, British (loaded for the first b* voice)
	packs  map[string][]float32

	Parler    *models.Parler
	ParlerTok *models.ParlerTokenizers

	Veena *models.Veena

	IndicF5    *models.IndicF5
	f5Ref      []float32 // the card's reference clip, loaded on first use
	f5RefRate  int
	f5RefText  string
	IndicSpeak *models.IndicSpeak

	Breeze *models.BreezeTTS

	mu sync.Mutex
}

// LoadTTS loads spec.Repo (a Hub repo or a folder): a Parler-TTS
// checkpoint when its config.json says model_type parler_tts, IndicF5,
// indic-speak, Veena, Breeze TTS 2 (model_type breeze), Kokoro otherwise.
// spec.Device "" means the CPU.
func LoadTTS(spec Spec) (*TTS, error) {
	t0 := time.Now()
	if spec.Repo == "" {
		spec.Repo = models.KokoroRepo
	}
	if spec.ID == "" {
		spec.ID = spec.Repo
	}
	devName := spec.Device
	if devName == "" {
		devName = "cpu"
	}
	dev, err := pickDevice(devName)
	if err != nil {
		return nil, err
	}
	t := &TTS{Spec: spec, Dev: dev, packs: map[string][]float32{}}
	if cfg, ok, err := models.ReadParlerConfig(spec.Repo); err == nil && ok {
		t.Kind, t.Spec.Family = "parler", "parler"
		if t.ParlerTok, err = models.LoadParlerTokenizers(spec.Repo, "", cfg); err != nil {
			return nil, err
		}
		if err := loadWeights(false, 0, func() (err error) { t.Parler, err = models.LoadParlerFromHF(spec.Repo, dev); return }); err != nil {
			return nil, err
		}
		t.Rate = t.Parler.SampleRate()
	} else if models.IsIndicF5Repo(spec.Repo) {
		// IndicF5: F5-TTS's DiT (F32, 1.4 GB) with its Vocos.
		t.Kind, t.Spec.Family = "indicf5", "indicf5"
		if err := loadWeights(false, 0, func() (err error) { t.IndicF5, err = models.LoadIndicF5(spec.Repo, dev); return }); err != nil {
			return nil, err
		}
		t.Rate = t.IndicF5.Vocos.Cfg.SampleRate
	} else if models.IsIndicSpeakRepo(spec.Repo) {
		// indic-speak: a Llama-3.2-3B decoder writing SNAC codes, decoded
		// by SNAC's quantizer and its own Vocos; 16-bit matmul weights as
		// for Veena.
		t.Kind, t.Spec.Family = "indicspeak", "indicspeak"
		store16, w16 := w16StorageDType(spec.Repo)
		if strings.EqualFold(spec.DType, "f32") {
			w16 = false
		}
		var lm *models.Llama
		if err := loadWeights(w16, store16, func() (err error) { lm, err = models.LoadCausalLMFromHF(spec.Repo, dev, dtype.F32); return }); err != nil {
			return nil, err
		}
		if w16 {
			if _, err := models.StoreWeights16(lm, store16); err != nil {
				return nil, err
			}
		}
		var codec *models.SNAC
		if err := loadWeights(false, 0, func() (err error) { codec, err = models.LoadSNAC(models.SNACRepo, dev); return }); err != nil {
			return nil, err
		}
		if err := loadWeights(false, 0, func() (err error) { t.IndicSpeak, err = models.NewIndicSpeak(spec.Repo, lm, codec, dev); return }); err != nil {
			return nil, err
		}
		t.Rate = codec.Cfg.SamplingRate
	} else if models.IsVeenaRepo(spec.Repo) {
		// Veena: a Llama-3.2-3B decoder writing SNAC codes. Its matmul
		// weights stay at the checkpoint's 16 bits unless spec.DType is
		// f32; the codec is small and F32.
		t.Kind, t.Spec.Family = "veena", "veena"
		store16, w16 := w16StorageDType(spec.Repo)
		if strings.EqualFold(spec.DType, "f32") {
			w16 = false
		}
		var lm *models.Llama
		if err := loadWeights(w16, store16, func() (err error) { lm, err = models.LoadCausalLMFromHF(spec.Repo, dev, dtype.F32); return }); err != nil {
			return nil, err
		}
		if w16 {
			if _, err := models.StoreWeights16(lm, store16); err != nil {
				return nil, err
			}
		}
		var codec *models.SNAC
		if err := loadWeights(false, 0, func() (err error) { codec, err = models.LoadSNAC(models.SNACRepo, dev); return }); err != nil {
			return nil, err
		}
		if t.Veena, err = models.NewVeena(spec.Repo, lm, codec); err != nil {
			return nil, err
		}
		t.Rate = codec.Cfg.SamplingRate
	} else if models.IsBreezeTTSRepo(spec.Repo) {
		// Breeze TTS 2: a T5Gemma 2 text encoder, Qwen3 backbone and depth
		// decoder at 16 bits unless spec.DType is f32; the codec in F32.
		t.Kind, t.Spec.Family = "breeze", "breeze"
		wdt := dtype.BF16
		if strings.EqualFold(spec.DType, "f32") {
			wdt = dtype.F32
		}
		if err := loadWeights(false, 0, func() (err error) { t.Breeze, err = models.LoadBreezeTTS(spec.Repo, dev, wdt); return }); err != nil {
			return nil, err
		}
		if t.Breeze.Tok == nil {
			return nil, fmt.Errorf("tts: %s has no tokenizer.json", spec.Repo)
		}
		t.Rate = t.Breeze.SampleRate()
	} else {
		t.Kind, t.Spec.Family = "kokoro", "kokoro"
		if err := loadWeights(false, 0, func() (err error) { t.Kokoro, err = models.LoadKokoroFromHF(spec.Repo, dev); return }); err != nil {
			return nil, err
		}
		if t.g2p[0], err = g2p.NewEnglish(); err != nil {
			return nil, err
		}
		t.Rate = models.KokoroSampleRate
	}
	t.LoadTime = time.Since(t0)
	return t, nil
}

// Describe is a one-line summary.
func (t *TTS) Describe() string {
	return fmt.Sprintf("%s (%s, %d Hz, %s)", t.Spec.ID, t.Kind, t.Rate, t.Dev)
}

// openAIVoices maps OpenAI's voice names to Kokoro voices and to a
// Parler-TTS speaker sex.
var openAIVoices = map[string]struct {
	kokoro string
	female bool
}{
	"alloy": {"af_alloy", true}, "ash": {"am_adam", false}, "ballad": {"bm_george", false},
	"coral": {"af_bella", true}, "echo": {"am_echo", false}, "fable": {"bm_fable", false},
	"nova": {"af_nova", true}, "onyx": {"am_onyx", false}, "sage": {"af_sarah", true},
	"shimmer": {"af_sky", true}, "verse": {"am_michael", false},
}

// ParlerDescription returns the description a request speaks with: its
// Description, else one built from Voice (an OpenAI voice name gives a
// calm female or male speaker; any other word is taken as one of the
// model's named speakers, e.g. "Divya" or "Rohit" for Indic Parler-TTS),
// else DefaultParlerDescription.
func ParlerDescription(r TTSRequest) string {
	if d := strings.TrimSpace(r.Description); d != "" {
		return d
	}
	v := strings.TrimSpace(r.Voice)
	if v == "" {
		return DefaultParlerDescription
	}
	if o, ok := openAIVoices[strings.ToLower(v)]; ok {
		if o.female {
			return DefaultParlerDescription
		}
		return "A calm male speaker with a clear voice speaks at a moderate pace. The recording is very clear audio with no background noise."
	}
	return v + "'s voice is clear and expressive, at a moderate pace. The recording is very clear audio with no background noise."
}

// KokoroVoice maps an OpenAI voice name to a Kokoro voice; other names
// pass through ("" is af_heart).
func KokoroVoice(v string) string {
	v = strings.TrimSpace(v)
	if v == "" {
		return "af_heart"
	}
	if o, ok := openAIVoices[strings.ToLower(v)]; ok {
		return o.kokoro
	}
	return v
}

// VeenaMaxRunes bounds one Veena chunk: the card's reply budget,
// min(int(runes·1.3)·7 + 21, 700) tokens, reaches its 700-token cap (100
// SNAC frames, about 8.5 s) at about 75 runes.
const VeenaMaxRunes = 72

// VeenaSpeaker maps a request's voice to a Veena speaker: "" is kavya, an
// OpenAI voice name kavya (female) or agastya (male), "<spk_x>" or any
// other name x as given.
func VeenaSpeaker(v string) string {
	v = strings.TrimSpace(v)
	if v == "" {
		return "kavya"
	}
	if o, ok := openAIVoices[strings.ToLower(v)]; ok {
		if o.female {
			return "kavya"
		}
		return "agastya"
	}
	return strings.TrimSuffix(strings.TrimPrefix(v, "<spk_"), ">")
}

// IndicSpeakSpeaker maps a request's voice to an indic-speak speaker
// (voices.md): "" is Kavya, an OpenAI voice name Kavya (female) or Amit
// (male), any other name as given.
func IndicSpeakSpeaker(v string) string {
	v = strings.TrimSpace(v)
	if v == "" {
		return "Kavya"
	}
	if o, ok := openAIVoices[strings.ToLower(v)]; ok {
		if o.female {
			return "Kavya"
		}
		return "Amit"
	}
	return v
}

// IndicSpeakMaxRunes bounds one indic-speak chunk: the 2520-token reply
// budget is about 30 s, and the voices speak about 12 characters a second.
const IndicSpeakMaxRunes = 250

// BreezeSpeaker maps a request's voice to a Breeze TTS 2 speaker token:
// "S0".."S9" (or "[S3]") as given, anything else (an OpenAI voice name, "")
// S0.
func BreezeSpeaker(v string) string {
	v = strings.ToUpper(strings.Trim(strings.TrimSpace(v), "[]"))
	if len(v) == 2 && v[0] == 'S' && v[1] >= '0' && v[1] <= '9' {
		return v
	}
	return "S0"
}

// BreezeMaxRunes bounds one Breeze TTS 2 chunk: a call writes at most 1500
// frames (2 minutes), so only very long sentences are split.
const BreezeMaxRunes = 400

// ParlerMaxRunes bounds one Parler-TTS chunk: the model generates at most
// ~30 s per call and drifts on long inputs, so long sentences are split
// further.
const ParlerMaxRunes = 220

// Speak synthesizes r.Text: Kokoro through its English G2P chunks,
// Parler-TTS one sentence at a time (split at . ! ? । ॥ ؟ ۔ and line ends).
func (t *TTS) Speak(r TTSRequest) ([]float32, error) {
	if strings.TrimSpace(r.Text) == "" {
		return nil, errors.New("tts: nothing to say")
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	var out []float32
	switch t.Kind {
	case "parler":
		desc := t.ParlerTok.DescriptionIDs(ParlerDescription(r))
		for i, s := range SplitSentences(r.Text, ParlerMaxRunes) {
			res, err := t.Parler.Generate(desc, t.ParlerTok.PromptIDs(s), models.ParlerGenOpts{Greedy: r.Greedy, Seed: r.Seed})
			if err != nil {
				return nil, err
			}
			if r.Chunk != nil {
				r.Chunk(i, s, res.Audio)
			}
			out = append(out, res.Audio...)
		}
	case "veena":
		speaker := VeenaSpeaker(r.Voice)
		o := models.VeenaOptions{Sample: models.SampleOpts{Temperature: 0.4, TopP: 0.9}, RepetitionPenalty: 1.05}
		if r.Greedy {
			o.Sample = models.SampleOpts{}
		} else {
			o.Sample.Rng = rand.New(rand.NewPCG(r.Seed, 0x7665656e61))
		}
		for i, s := range SplitSentences(r.Text, VeenaMaxRunes) {
			a, err := t.Veena.Speak(s, speaker, o, models.SNACSeededNoise(r.Seed+uint64(i)))
			if err != nil {
				return nil, fmt.Errorf("tts: %q: %w", s, err)
			}
			if r.Chunk != nil {
				r.Chunk(i, s, a)
			}
			out = append(out, a...)
		}
	case "indicspeak":
		speaker := IndicSpeakSpeaker(r.Voice)
		style := r.Style
		if style == "" {
			style = r.Description
		}
		o := models.VeenaOptions{Sample: models.SampleOpts{Temperature: 0.6, TopP: 0.9, TopK: 50}}
		if r.Greedy {
			o.Sample = models.SampleOpts{}
		} else {
			o.Sample.Rng = rand.New(rand.NewPCG(r.Seed, 0x696e646963))
		}
		for i, s := range SplitSentences(r.Text, IndicSpeakMaxRunes) {
			a, err := t.IndicSpeak.Speak(s, speaker, style, o)
			if err != nil {
				return nil, fmt.Errorf("tts: %q: %w", s, err)
			}
			if r.Chunk != nil {
				r.Chunk(i, s, a)
			}
			out = append(out, a...)
		}
	case "indicf5":
		ref, rate, text := r.RefAudio, r.RefRate, r.RefText
		if ref == nil {
			if t.f5Ref == nil {
				var err error
				if t.f5Ref, t.f5RefRate, t.f5RefText, err = models.LoadIndicF5Prompt(t.Spec.Repo); err != nil {
					return nil, fmt.Errorf("tts: IndicF5's example reference clip: %w", err)
				}
			}
			ref, rate, text = t.f5Ref, t.f5RefRate, t.f5RefText
		}
		o := models.DefaultIndicF5Options()
		o.Seed = r.Seed
		if r.Speed > 0 {
			o.Speed = r.Speed
		}
		a, err := t.IndicF5.Speak(ref, rate, text, r.Text, o)
		if err != nil {
			return nil, err
		}
		if r.Chunk != nil {
			r.Chunk(0, r.Text, a)
		}
		out = a
	case "breeze":
		o := models.DefaultBreezeTTSOptions()
		o.Speaker, o.Instruction, o.CFGScale = BreezeSpeaker(r.Voice), strings.TrimSpace(r.Description), r.CFGScale
		if r.Greedy {
			o.Sample, o.DepthSample = models.SampleOpts{}, models.SampleOpts{}
		} else {
			rng := rand.New(rand.NewPCG(r.Seed, 0x627265657a65))
			o.Sample.Rng, o.DepthSample.Rng = rng, rng
		}
		for i, s := range SplitSentences(r.Text, BreezeMaxRunes) {
			a, err := t.Breeze.Speak(s, o)
			if err != nil {
				return nil, fmt.Errorf("tts: %q: %w", s, err)
			}
			if r.Chunk != nil {
				r.Chunk(i, s, a)
			}
			out = append(out, a...)
		}
	default:
		if r.Speed < 0 {
			return nil, errors.New("tts: speed must be positive")
		}
		speed := r.Speed
		if speed == 0 {
			speed = 1
		}
		name := KokoroVoice(r.Voice)
		pack, ok := t.packs[name]
		if !ok {
			var err error
			if pack, err = models.LoadKokoroVoice(t.Spec.Repo, name); err != nil {
				return nil, err
			}
			t.packs[name] = pack
		}
		gb, _ := g2p.IsBritish("", name) // b* voices speak British English
		k := 0
		if gb {
			k = 1
		}
		if t.g2p[k] == nil {
			var err error
			if t.g2p[k], err = g2p.NewDialect(gb); err != nil {
				return nil, err
			}
		}
		chunks := t.g2p[k].Chunks(r.Text)
		if len(chunks) == 0 {
			return nil, errors.New("tts: nothing to say")
		}
		for i, c := range chunks {
			o, err := t.Kokoro.Synthesize(c.Phonemes, pack, speed)
			if err != nil {
				return nil, err
			}
			if r.Chunk != nil {
				r.Chunk(i, c.Text, o.Audio)
			}
			out = append(out, o.Audio...)
		}
	}
	return out, nil
}

// sentenceEnd reports whether r ends a sentence. ., ! and ? need a space
// (or the end) after them ("3.5", "e.g" stay whole); the danda (।), double
// danda (॥), Arabic question mark (؟) and Urdu full stop (۔) do not.
func sentenceEnd(r rune) (end, needSpace bool) {
	switch r {
	case '.', '!', '?', '…', '。', '！', '？':
		return true, r != '。' && r != '！' && r != '？'
	case '।', '॥', '؟', '۔':
		return true, false
	}
	return false, false
}

func isCloser(r rune) bool {
	switch r {
	case '"', '\'', '”', '’', ')', ']', '»', '*':
		return true
	}
	return false
}

// SentenceSplitter cuts streamed text into sentences as soon as each is
// complete (the voice chat speaks a reply while it is still generating).
type SentenceSplitter struct {
	MaxRunes int // longer sentences are split at a comma or space (0: no limit)
	buf      strings.Builder
}

// Push adds text and returns the sentences it completed.
func (s *SentenceSplitter) Push(text string) []string {
	s.buf.WriteString(text)
	b := s.buf.String()
	var out []string
	start := 0
	for i := 0; i < len(b); {
		r, n := utf8.DecodeRuneInString(b[i:])
		j := i + n
		cut := -1
		if r == '\n' {
			cut = j
		} else if end, needSpace := sentenceEnd(r); end {
			for j < len(b) {
				c, cn := utf8.DecodeRuneInString(b[j:])
				if c == r || isCloser(c) || (r == '.' && c == '.') {
					j += cn
					continue
				}
				break
			}
			switch {
			case !needSpace:
				cut = j
			case j < len(b):
				if c, _ := utf8.DecodeRuneInString(b[j:]); unicode.IsSpace(c) {
					cut = j
				}
			}
			// At the end of the buffer a "." may still be "3.5": wait.
		}
		if cut >= 0 {
			if t := strings.TrimSpace(b[start:cut]); t != "" {
				out = append(out, splitLong(t, s.MaxRunes)...)
			}
			start = cut
		}
		i = j
	}
	rest := b[start:]
	if s.MaxRunes > 0 && utf8.RuneCountInString(rest) > 2*s.MaxRunes {
		parts := splitLong(strings.TrimSpace(rest), s.MaxRunes)
		out = append(out, parts[:len(parts)-1]...)
		rest = parts[len(parts)-1]
	}
	s.buf.Reset()
	s.buf.WriteString(rest)
	return out
}

// Flush returns what is left (the last sentence without its full stop).
func (s *SentenceSplitter) Flush() []string {
	t := strings.TrimSpace(s.buf.String())
	s.buf.Reset()
	if t == "" {
		return nil
	}
	return splitLong(t, s.MaxRunes)
}

// SplitSentences splits text into sentences of at most maxRunes runes
// (0: no limit), longer ones at a comma, semicolon or space.
func SplitSentences(text string, maxRunes int) []string {
	s := SentenceSplitter{MaxRunes: maxRunes}
	return append(s.Push(text), s.Flush()...)
}

func splitLong(t string, maxRunes int) []string {
	var out []string
	for maxRunes > 0 && utf8.RuneCountInString(t) > maxRunes {
		rs := []rune(t)
		cut := -1
		for i := maxRunes; i > maxRunes/3; i-- {
			if strings.ContainsRune(",;:،—", rs[i-1]) {
				cut = i
				break
			}
		}
		if cut < 0 {
			for i := maxRunes; i > maxRunes/3; i-- {
				if unicode.IsSpace(rs[i]) {
					cut = i
					break
				}
			}
		}
		if cut < 0 {
			cut = maxRunes
		}
		out = append(out, strings.TrimSpace(string(rs[:cut])))
		t = strings.TrimSpace(string(rs[cut:]))
	}
	if t != "" {
		out = append(out, t)
	}
	return out
}

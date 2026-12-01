package engine

import (
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"light/device"
	"light/g2p"
	"light/models"
)

// DefaultParlerDescription is the voice Parler-TTS speaks in when no
// description is given ("very clear audio" is the model card's tip for the
// cleanest recording).
const DefaultParlerDescription = "A calm female speaker with a clear voice speaks at a moderate pace. The recording is very clear audio with no background noise."

// TTSRequest is one utterance.
type TTSRequest struct {
	Text        string
	Voice       string  // Kokoro: a voice name (or an OpenAI voice name); Parler: a speaker name or an OpenAI voice name, mapped to a description
	Description string  // Parler: the voice description (overrides Voice)
	Speed       float64 // Kokoro only (0: 1)
	Seed        uint64  // Parler sampling seed
	Greedy      bool    // Parler: argmax decoding (repeats itself on long text; for checks)
	// Chunk, when set, receives each sentence's audio as soon as it is
	// ready (i counts from 0 over the request).
	Chunk func(i int, text string, audio []float32)
}

// TTS is a loaded text-to-speech model: Kokoro-82M (English, 24 kHz) or a
// Parler-TTS checkpoint (Indic Parler-TTS: 21 languages, 44.1 kHz). Speak
// calls are serialised.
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

	mu sync.Mutex
}

// LoadTTS loads spec.Repo (a Hub repo or a folder): a Parler-TTS
// checkpoint when its config.json says model_type parler_tts, Kokoro
// otherwise. spec.Device "" means the CPU (both models are small enough).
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

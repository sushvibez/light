package cli

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/g2p"
	"github.com/sushvibez/light/models"
)

// ttsReq is one utterance's settings.
type ttsReq struct {
	text        string
	phonemes    bool // text is already Kokoro phonemes
	voice       string
	speed       float64
	description string  // Parler-TTS; Breeze TTS 2: the voice instruction
	seed        uint64  // Parler-TTS, Veena, Breeze TTS 2
	cfg         float64 // Breeze TTS 2: guidance of the instruction (0: none)
	tone        string  // Caramel-2
	bestOf      int     // Caramel-2: candidates (1 to 4)
}

// ttsSpeak synthesizes one utterance; it returns 24 kHz samples.
type ttsSpeak func(r ttsReq) ([]float32, error)

// ttsStdin is what the interactive mode reads (tests script it).
var ttsStdin io.Reader = os.Stdin

// cmdTTS speaks text with Kokoro-82M or a Parler-TTS checkpoint (chosen
// by the repo's config.json) into a WAV file, or opens an interactive
// session.
func cmdTTS(args []string) error {
	fs := flag.NewFlagSet("tts", flag.ContinueOnError)
	dev := fs.String("device", "cpu", "cpu, webgpu or gpu (Kokoro is small: the CPU runs faster than real time)")
	repo := fs.String("repo", models.KokoroRepo, "Kokoro weights: a Hub repo or a folder with config.json, the .pth checkpoint and voices/")
	voice := fs.String("voice", "af_heart", "voice: a name from -voices (a = American, b = British English; f / m = female / male), a .pt voice pack, or several averaged (af_bella,af_sky)")
	lang := fs.String("lang", "auto", "Kokoro: en-us or en-gb (misaki's British dictionaries and rules); auto picks en-gb for the b* voices (bf_emma, bm_george, ...)")
	speed := fs.Float64("speed", 1, "speaking rate (above 1 is faster)")
	out := fs.String("o", "speech.wav", "output WAV (16-bit PCM, 24 kHz); the interactive mode numbers its files speech_001.wav, …")
	phon := fs.Bool("phonemes", false, "the text is a phoneme string in Kokoro's alphabet, spoken as is (no G2P)")
	voices := fs.Bool("voices", false, "list the repo's voices and exit")
	verbose := fs.Bool("v", false, "print the phonemes (Kokoro) or sentences (Parler-TTS) of each chunk")
	desc := fs.String("description", "", "Parler-TTS: the voice, in words (default: \""+engine.DefaultParlerDescription+"\"); Indic Parler-TTS also knows named speakers, e.g. \"Divya's voice is ...\"")
	seed := fs.Uint64("seed", 0, "Parler-TTS, Caramel-2 and others: sampling seed (the same seed and text give the same audio)")
	greedy := fs.Bool("greedy", false, "Parler-TTS, Veena, Breeze TTS 2: argmax decoding instead of sampling (for checks; tends to repeat)")
	cfg := fs.Float64("cfg", 0, "Breeze TTS 2: classifier-free guidance of the -description instruction (0 or 1: none; the model card suggests 4)")
	model := fs.String("model", "", "same as -repo")
	refAudio := fs.String("ref-audio", "", "IndicF5: a WAV of the voice to clone (up to 15 s used; default: the model card's Punjabi example clip)")
	refText := fs.String("ref-text", "", "IndicF5: the transcript of -ref-audio (required with it)")
	ref := fs.String("ref", "", "NeuTTS Mini 1: same as -ref-audio (a WAV of the voice to clone; its transcript in -ref-text)")
	style := fs.String("style", "", "indic-speak: a style or emotion for the speaker (e.g. ANGER, HAPPY, or a short phrase); Caramel-2: the tone (normal, thinking, happy, excited, serious, shout)")
	bestOf := fs.Int("best-of", 0, "Caramel-2: draw 1 to 4 candidates (seeds -seed, -seed+1, ...) and keep the one the release's scorer rates best (default 4, as the release; 1 is 4 times faster)")
	stream := fs.Bool("stream", false, "Caramel-2: write the audio as it is generated (one candidate, without the loudness mastering); -o - writes the WAV to stdout for a player")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light tts [flags] [text]\n\nText-to-speech with hexgrad/Kokoro-82M (24 kHz). English text goes through\nLight's port of misaki's G2P (American English; British with -lang en-gb or a b* voice; its\ndictionaries are fetched once into ~/.cache/light/misaki); [word](/phonemes/) overrides a word's\npronunciation. Long text is split at sentence ends. Without text (and with\na terminal) it opens an interactive session; piped input or \"-\" is the text.\n\nWith -repo naming a Parler-TTS checkpoint (ai4bharat/indic-parler-tts: 21\nlanguages incl. Hindi, Tamil, Bengali; 44.1 kHz) the text is spoken as\nwritten in the voice -description gives; -voice NAME is short for a named\nspeaker; -speed and -phonemes do not apply. Text is split at . ! ? । ॥.\n\nWith -repo (or -model) maya-research/Veena (Hindi, English and code-mixed;\na Llama-3.2-3B decoder writing SNAC codes, decoded by hubertsiuzdak/snac_24khz)\n-voice picks the speaker (kavya, agastya, maitri, vinaya); -seed and\n-greedy apply. Sentences longer than about 70 characters are split.\n\nWith -repo ai4bharat/IndicF5 (11 Indian languages, 24 kHz; F5-TTS flow\nmatching) the voice is cloned from -ref-audio and its transcript -ref-text\n(default: the model card's Punjabi clip); -speed and -seed apply.\n\nWith -repo bodhan-ai/indic-speak (22 Indian languages and English; a\nLlama-3.2-3B decoder writing SNAC codes, decoded by its own Vocos) -voice\nis the speaker (default Kavya) and -style an optional style; -seed and\n-greedy apply.\n\nWith -repo BreezeBlue/Breeze-TTS-2 (English and Chinese, 24 kHz; a T5Gemma 2\ntext encoder, Qwen3 backbone and depth decoder writing Qwen3-TTS 12 Hz codes)\n-description is the voice instruction (voice design), -cfg its guidance and\n-voice a speaker token S0..S9; -seed and -greedy apply.\n\nWith -repo naklecha/caramel-2 (expressive English, 48 kHz; credit: Cloudy,\nhttps://cloudy.so) -voice is female or male, -style a tone (normal,\nthinking, happy, excited, serious, shout) and <p:200> / <p:500> / <p:900>\nin the text are pauses; -seed applies. It draws -best-of 4 candidates and\nkeeps the best; -stream writes the audio while it is generated.\n\nWith -model neuphonic/neutts-mini-1 (9 languages, 24 kHz; gated: accept its\nterms on the model page) -voice is a stock voice (-voices lists them;\ndefault amelia) or an .mtv file with -ref-text its transcript; -ref (or\n-ref-audio) clones a voice from a WAV with -ref-text; -lang picks the\nlanguage (default: the voice's); -seed applies. Word timings are printed.\nNumbers are written out in English only: give dates, money and units as words.\n\nWith -model gradium/phonon-31m-en (Phonon S, English, 24 kHz, 31M\nparameters; a Pocket TTS model) -voice is a voice from gradium/phonon-voices\n(-voices lists them; default: the checkpoint's own) or a .safetensors voice\nfile; -seed and -greedy apply.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *model != "" {
		*repo = *model
	}
	if *cfg != 0 && !models.IsBreezeTTSRepo(*repo) {
		return fmt.Errorf("-cfg is Breeze TTS 2's")
	}
	if *ref != "" {
		*refAudio = *ref
	}
	if models.IsNeuTTSMiniRepo(*repo) {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		switch {
		case *voices:
			return neuttsListVoices()
		case *phon || *desc != "" || *greedy || *style != "" || (set["speed"] && *speed != 1):
			return fmt.Errorf("NeuTTS Mini 1 reads the text as written: -voice, -ref and -ref-text pick the voice, -lang the language, -seed the draw")
		case *refAudio != "" && *refText == "":
			return fmt.Errorf("-ref needs -ref-text: what the recording says")
		}
		r := neuttsReq{lang: *lang, refAudio: *refAudio, refText: *refText, seed: *seed}
		if set["voice"] {
			r.voice = *voice
		}
		return cmdTTSNeuTTS(fs, *repo, *out, r)
	}
	if models.IsPhononRepo(*repo) {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		switch {
		case *voices:
			return phononListVoices()
		case *phon || *desc != "" || *style != "" || *refAudio != "" || *refText != "" || (set["speed"] && *speed != 1) || set["lang"]:
			return fmt.Errorf("Phonon reads English text as written: -voice picks the voice (-voices lists them), -seed the draw, -greedy turns sampling off")
		}
		v := ""
		if set["voice"] {
			v = *voice
		}
		return cmdTTSPhonon(fs, *repo, *out, v, *seed, *greedy)
	}
	if models.IsCaramelRepo(*repo) {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		switch {
		case *voices:
			fmt.Println(strings.Join(models.CaramelVoices, "\n"))
			return nil
		case *phon || *desc != "" || *refAudio != "" || *refText != "" || *greedy:
			return fmt.Errorf("Caramel-2 reads the text as written: -voice picks the voice, -style the tone (%s)", strings.Join(models.CaramelToneNames(), ", "))
		case set["speed"] && *speed != 1:
			return fmt.Errorf("Caramel-2 has no -speed: pick a -style, or put <p:200> / <p:500> / <p:900> pauses in the text")
		}
		v := ""
		if set["voice"] {
			v = *voice
			if v == "female" || v == "male" {
				v = "caramel-2-" + v
			}
		}
		switch {
		case *stream && *bestOf > 1:
			return fmt.Errorf("-stream speaks one candidate: leave out -best-of")
		case *bestOf == 0 && *stream:
			*bestOf = 1
		case *bestOf == 0:
			*bestOf = 4
		case *bestOf < 1 || *bestOf > 4:
			return fmt.Errorf("-best-of is 1 to 4")
		}
		return cmdTTSCaramel(fs, *repo, *dev, *out, *stream, models.CaramelRequest{Voice: v, Tone: *style, Seed: *seed, BestOf: *bestOf})
	}
	if *bestOf != 0 || *stream {
		return fmt.Errorf("-best-of and -stream are Caramel-2's")
	}
	if models.IsIndicF5Repo(*repo) || models.IsIndicSpeakRepo(*repo) {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		f5 := models.IsIndicF5Repo(*repo)
		name := map[bool]string{true: "IndicF5", false: "indic-speak"}[f5]
		switch {
		case *voices:
			return fmt.Errorf("%s has no voice list", name)
		case *phon:
			return fmt.Errorf("-phonemes is Kokoro's: %s reads the text as written", name)
		case *desc != "":
			return fmt.Errorf("-description is Parler-TTS's")
		case !f5 && set["speed"] && *speed != 1:
			return fmt.Errorf("indic-speak has no -speed")
		case !f5 && (*refAudio != "" || *refText != ""):
			return fmt.Errorf("-ref-audio and -ref-text are IndicF5's")
		case f5 && *style != "":
			return fmt.Errorf("-style is indic-speak's: IndicF5 takes the style of -ref-audio")
		case f5 && (*refAudio == "") != (*refText == ""):
			return fmt.Errorf("-ref-audio and -ref-text go together")
		}
		v := ""
		if set["voice"] {
			v = *voice
		}
		var x ttsExtra
		x.style, x.speed = *style, *speed
		if *refAudio != "" {
			a, rate, err := audio.ReadWAV(*refAudio)
			if err != nil {
				return err
			}
			x.refAudio, x.refRate, x.refText = a, rate, *refText
		}
		return cmdTTSParler(fs, *repo, *dev, *out, ttsReq{voice: v, seed: *seed}, *greedy, *verbose, x)
	}
	if models.IsVeenaRepo(*repo) {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		switch {
		case *voices:
			fmt.Println(strings.Join(models.VeenaSpeakers, "\n"))
			return nil
		case *phon:
			return fmt.Errorf("-phonemes is Kokoro's: Veena reads the text as written")
		case set["speed"] && *speed != 1:
			return fmt.Errorf("Veena has no -speed")
		case *desc != "":
			return fmt.Errorf("-description is Parler-TTS's: Veena picks a speaker with -voice")
		}
		v := ""
		if set["voice"] {
			v = *voice
		}
		return cmdTTSParler(fs, *repo, *dev, *out, ttsReq{voice: v, seed: *seed}, *greedy, *verbose, ttsExtra{})
	}
	if models.IsBreezeTTSRepo(*repo) {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		switch {
		case *voices:
			return fmt.Errorf("Breeze TTS 2 has no voice list: -voice picks a speaker token S0..S9, -description describes the voice")
		case *phon:
			return fmt.Errorf("-phonemes is Kokoro's: Breeze TTS 2 reads the text as written")
		case set["speed"] && *speed != 1:
			return fmt.Errorf("Breeze TTS 2 has no -speed: describe the pace in -description")
		case *cfg < 0:
			return fmt.Errorf("-cfg must not be negative")
		case *style != "" || *refAudio != "" || *refText != "":
			return fmt.Errorf("-style is indic-speak's, -ref-audio and -ref-text IndicF5's: Breeze TTS 2 takes the voice from -description")
		}
		v := ""
		if set["voice"] {
			v = *voice
		}
		return cmdTTSParler(fs, *repo, *dev, *out, ttsReq{voice: v, description: *desc, seed: *seed, cfg: *cfg}, *greedy, *verbose, ttsExtra{})
	}
	if models.IsParlerRepo(*repo) {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		switch {
		case *voices:
			return fmt.Errorf("Parler-TTS has no voice list: describe the voice with -description (or -voice NAME for a named speaker)")
		case *phon:
			return fmt.Errorf("-phonemes is Kokoro's: Parler-TTS reads the text as written")
		case set["speed"] && *speed != 1:
			return fmt.Errorf("Parler-TTS has no -speed: describe the pace in -description (\"... speaks slowly ...\")")
		}
		v := ""
		if set["voice"] {
			v = *voice
		}
		return cmdTTSParler(fs, *repo, *dev, *out, ttsReq{voice: v, description: *desc, seed: *seed}, *greedy, *verbose, ttsExtra{})
	}
	if *voices {
		names, err := models.KokoroVoices(*repo)
		if err != nil {
			return err
		}
		fmt.Println(strings.Join(names, "\n"))
		return nil
	}
	text, interactive, err := ttsText(fs)
	if err != nil {
		return err
	}
	if *speed <= 0 {
		return fmt.Errorf("-speed must be positive")
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadKokoroFromHF(*repo, d)
	if err != nil {
		return err
	}
	if _, err := g2p.IsBritish(*lang, *voice); err != nil {
		return err
	}
	var gs [2]*g2p.G2P // American, British
	needG2P := func(voice string) (*g2p.G2P, error) {
		gb, err := g2p.IsBritish(*lang, voice)
		if err != nil {
			return nil, err
		}
		k := 0
		if gb {
			k = 1
		}
		if gs[k] == nil {
			if gs[k], err = g2p.NewDialect(gb); err != nil {
				return nil, err
			}
		}
		return gs[k], nil
	}
	if !*phon || interactive {
		if _, err := needG2P(*voice); err != nil {
			return err
		}
	}
	packs := map[string][]float32{}
	speak := func(r ttsReq) ([]float32, error) {
		pack, ok := packs[r.voice]
		if !ok {
			if pack, err = models.LoadKokoroVoice(*repo, r.voice); err != nil {
				return nil, err
			}
			packs[r.voice] = pack
		}
		var chunks []g2p.Chunk
		if r.phonemes {
			chunks = phonemeChunks(r.text)
		} else {
			g, err := needG2P(r.voice)
			if err != nil {
				return nil, err
			}
			chunks = g.Chunks(r.text)
		}
		if len(chunks) == 0 {
			return nil, fmt.Errorf("nothing to say")
		}
		var samples []float32
		for _, c := range chunks {
			if *verbose {
				fmt.Fprintf(os.Stderr, "%s\n", c.Phonemes)
			}
			o, err := m.Synthesize(c.Phonemes, pack, r.speed)
			if err != nil {
				return nil, err
			}
			samples = append(samples, o.Audio...)
		}
		return samples, nil
	}
	fmt.Fprintf(os.Stderr, "loaded Kokoro (%s) in %.1f s\n", devName(d), time.Since(t0).Seconds())
	if lang := strings.TrimSpace(*voice); len(lang) > 0 && lang[0] != 'a' && lang[0] != 'b' && !strings.HasSuffix(lang, ".pt") {
		fmt.Fprintf(os.Stderr, "note: %s is not an English voice; the G2P is English\n", lang)
	}
	req := ttsReq{phonemes: *phon, voice: *voice, speed: *speed}
	if interactive {
		s := &ttsSession{speak: speak, req: req, base: *out, msg: os.Stderr}
		return s.run(ttsStdin, ttsStdin == os.Stdin)
	}
	req.text = text
	t1 := time.Now()
	samples, err := speak(req)
	if err != nil {
		return err
	}
	if err := writeWAV(*out, samples); err != nil {
		return err
	}
	sec := float64(len(samples)) / models.KokoroSampleRate
	el := time.Since(t1).Seconds()
	fmt.Fprintf(os.Stderr, "wrote %s: %.2f s of audio in %.2f s (%.2fx real time)\n", *out, sec, el, sec/max(el, 1e-9))
	return nil
}

func writeWAV(path string, samples []float32) error {
	return writeWAVAt(path, samples, models.KokoroSampleRate)
}

func writeWAVAt(path string, samples []float32, rate int) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := audio.WriteWAV16(f, samples, rate); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// phonemeChunks splits a raw phoneme string at spaces into pieces of at
// most g2p.MaxPhonemes characters.
func phonemeChunks(ps string) []g2p.Chunk {
	var out []g2p.Chunk
	var cur []rune
	flush := func() {
		if s := strings.TrimSpace(string(cur)); s != "" {
			out = append(out, g2p.Chunk{Text: s, Phonemes: s})
		}
		cur = cur[:0]
	}
	for _, w := range strings.Fields(ps) {
		r := []rune(w)
		if len(cur)+1+len(r) > g2p.MaxPhonemes {
			flush()
		}
		for len(r) > g2p.MaxPhonemes {
			cur = append(cur, r[:g2p.MaxPhonemes]...)
			flush()
			r = r[g2p.MaxPhonemes:]
		}
		if len(cur) > 0 {
			cur = append(cur, ' ')
		}
		cur = append(cur, r...)
	}
	flush()
	return out
}

// ttsSession is light tts's interactive mode: the model stays loaded and
// each line is text to speak or a command.
type ttsSession struct {
	speak  ttsSpeak
	req    ttsReq
	parler bool // Parler-TTS: /description and /seed; no /speed or /phonemes
	veena  bool // Veena: /voice is a speaker, /seed; no /speed, /phonemes or /description
	breeze bool // Breeze TTS 2: /description is the instruction, /voice a speaker, /seed; no /speed or /phonemes
	// caramel: Caramel-2: /voice, /tone, /seed and /best
	caramel bool
	rate    int    // output rate (0: Kokoro's 24 kHz)
	base    string // -o or /o: outputs are <stem>_001.wav, …
	exact   bool   // /o: write the next file to base itself if free
	n       int
	msg     io.Writer
	busy    atomic.Bool
}

const ttsParlerHelp = `Type text to speak it into a WAV file. Commands:
  /description TEXT  the voice, in words (/description alone shows it)
  /voice NAME        a named speaker (short for a description)
  /seed N            sampling seed
  /o NAME.wav        the next file's path (later ones are NAME_001.wav, …)
  /help              this list
  /q                 quit (also /quit, /exit, Ctrl-D, Ctrl-C at the prompt)`

const ttsVeenaHelp = `Type text to speak it into a WAV file. Commands:
  /voice NAME  the speaker (kavya, agastya, maitri, vinaya)
  /seed N      sampling seed
  /o NAME.wav  the next file's path (later ones are NAME_001.wav, …)
  /help        this list
  /q           quit (also /quit, /exit, Ctrl-D, Ctrl-C at the prompt)`

const ttsBreezeHelp = `Type text to speak it into a WAV file. Commands:
  /description TEXT  the voice instruction (/description - clears it)
  /voice S0..S9      the speaker token
  /seed N            sampling seed
  /o NAME.wav        the next file's path (later ones are NAME_001.wav, …)
  /help              this list
  /q                 quit (also /quit, /exit, Ctrl-D, Ctrl-C at the prompt)`

const ttsCaramelHelp = `Type text to speak it into a WAV file (<p:200> / <p:500> / <p:900> are pauses). Commands:
  /voice female|male  the voice
  /tone NAME          normal, thinking, happy, excited, serious or shout (/style too)
  /seed N             the first candidate's seed
  /best N             candidates to draw and pick from (1 to 4)
  /o NAME.wav         the next file's path (later ones are NAME_001.wav, …)
  /help               this list
  /q                  quit (also /quit, /exit, Ctrl-D, Ctrl-C at the prompt)`

// caramelSettings is the Caramel-2 session's current settings.
func (s *ttsSession) caramelSettings() string {
	return fmt.Sprintf("voice %s, tone %s, seed %d, best of %d", s.req.voice, s.req.tone, s.req.seed, s.req.bestOf)
}

// caramelCommand handles Caramel-2's session commands; it reports whether
// name was one (the rest, /o and /q, are the common ones).
func (s *ttsSession) caramelCommand(name, arg string) bool {
	bad := func(usage string) { fmt.Fprintf(s.msg, "usage: %s\n", usage) }
	switch name {
	case "/help", "/?":
		fmt.Fprintln(s.msg, ttsCaramelHelp)
	case "/voice":
		if arg != "" {
			v := arg
			if v == "female" || v == "male" {
				v = "caramel-2-" + v
			}
			if !slices.Contains(models.CaramelVoices, v) {
				bad("/voice female|male")
				return true
			}
			s.req.voice = v
		}
		fmt.Fprintln(s.msg, s.caramelSettings())
	case "/tone", "/style":
		if arg != "" {
			if _, ok := models.CaramelTones[arg]; !ok {
				bad("/tone " + strings.Join(models.CaramelToneNames(), "|"))
				return true
			}
			s.req.tone = arg
		}
		fmt.Fprintln(s.msg, s.caramelSettings())
	case "/seed":
		v, err := strconv.ParseUint(arg, 10, 64)
		if err != nil {
			bad("/seed N")
			return true
		}
		s.req.seed = v
		fmt.Fprintln(s.msg, s.caramelSettings())
	case "/best":
		v, err := strconv.Atoi(arg)
		if err != nil || v < 1 || v > 4 {
			bad("/best N (1 to 4)")
			return true
		}
		s.req.bestOf = v
		fmt.Fprintln(s.msg, s.caramelSettings())
	case "/speed", "/phonemes", "/description":
		fmt.Fprintln(s.msg, "Caramel-2 reads the text as written: /voice, /tone, /seed and /best set the speech")
	default:
		return false
	}
	return true
}

const ttsHelp = `Type text to speak it into a WAV file. Commands:
  /voice NAME  the voice (light tts -voices lists them; a,b averages two)
  /speed X     speaking rate (1 is normal, above 1 faster)
  /phonemes    toggle: lines are Kokoro phonemes, spoken as is
  /o NAME.wav  the next file's path (later ones are NAME_001.wav, …)
  /help        this list
  /q           quit (also /quit, /exit, Ctrl-D, Ctrl-C at the prompt)`

func (s *ttsSession) output() string {
	if s.exact {
		s.exact = false
		if _, err := os.Stat(s.base); errors.Is(err, os.ErrNotExist) {
			return s.base
		}
	}
	ext := filepath.Ext(s.base)
	stem := strings.TrimSuffix(s.base, ext)
	if ext == "" {
		ext = ".wav"
	}
	for {
		s.n++
		p := fmt.Sprintf("%s_%03d%s", stem, s.n, ext)
		if _, err := os.Stat(p); errors.Is(err, os.ErrNotExist) {
			return p
		}
	}
}

func (s *ttsSession) run(in io.Reader, signals bool) error {
	if signals {
		sig := make(chan os.Signal, 1)
		signal.Notify(sig, os.Interrupt)
		defer signal.Stop(sig)
		go func() {
			for range sig {
				if s.busy.Load() {
					fmt.Fprintln(s.msg, "\ninterrupted")
					os.Exit(130)
				}
				fmt.Fprintln(s.msg)
				os.Exit(0)
			}
		}()
	}
	if s.caramel {
		fmt.Fprintf(s.msg, "%s\ntype text, /help for commands, /q to quit\n", s.caramelSettings())
	} else if s.veena {
		fmt.Fprintf(s.msg, "speaker %s; type text, /help for commands, /q to quit\n", engine.VeenaSpeaker(s.req.voice))
	} else if s.breeze {
		fmt.Fprintf(s.msg, "speaker %s, instruction %q; type text, /help for commands, /q to quit\n", engine.BreezeSpeaker(s.req.voice), s.req.description)
	} else if s.parler {
		fmt.Fprintf(s.msg, "voice: %s\ntype text, /help for commands, /q to quit\n", engine.ParlerDescription(engine.TTSRequest{Voice: s.req.voice, Description: s.req.description}))
	} else {
		fmt.Fprintf(s.msg, "voice %s, speed %g; type text, /help for commands, /q to quit\n", s.req.voice, s.req.speed)
	}
	r := bufio.NewReader(in)
	for {
		fmt.Fprint(s.msg, "tts> ")
		line, err := r.ReadString('\n')
		if err != nil && (err != io.EOF || line == "") {
			fmt.Fprintln(s.msg)
			if err == io.EOF {
				return nil
			}
			return err
		}
		text := strings.TrimSpace(line)
		switch {
		case text == "":
		case strings.HasPrefix(text, "/") && !strings.HasPrefix(text, "//"):
			if s.command(text) {
				return nil
			}
		default:
			s.say(text)
		}
	}
}

func (s *ttsSession) command(line string) bool {
	f := strings.Fields(line)
	name, arg := f[0], strings.TrimSpace(strings.TrimPrefix(line, f[0]))
	bad := func(usage string) { fmt.Fprintf(s.msg, "usage: %s\n", usage) }
	if s.caramel && s.caramelCommand(name, arg) {
		return false
	}
	switch name {
	case "/q", "/quit", "/exit":
		return true
	case "/help", "/?":
		if s.veena {
			fmt.Fprintln(s.msg, ttsVeenaHelp)
		} else if s.breeze {
			fmt.Fprintln(s.msg, ttsBreezeHelp)
		} else if s.parler {
			fmt.Fprintln(s.msg, ttsParlerHelp)
		} else {
			fmt.Fprintln(s.msg, ttsHelp)
		}
	case "/description":
		if s.breeze {
			if arg == "-" {
				s.req.description = ""
			} else if arg != "" {
				s.req.description = arg
			}
			fmt.Fprintf(s.msg, "instruction %q\n", s.req.description)
			break
		}
		if s.veena {
			fmt.Fprintln(s.msg, "/description is for Parler-TTS; Veena picks a speaker with /voice")
			break
		}
		if !s.parler {
			fmt.Fprintln(s.msg, "/description is for Parler-TTS; Kokoro picks a voice with /voice")
			break
		}
		if arg != "" {
			s.req.description = arg
		}
		fmt.Fprintf(s.msg, "voice: %s\n", engine.ParlerDescription(engine.TTSRequest{Voice: s.req.voice, Description: s.req.description}))
	case "/seed":
		v, err := strconv.ParseUint(arg, 10, 64)
		if !(s.parler || s.veena || s.breeze) || err != nil {
			bad("/seed N (Parler-TTS, Veena, Breeze TTS 2)")
			break
		}
		s.req.seed = v
		fmt.Fprintf(s.msg, "seed %d\n", v)
	case "/voice":
		if s.parler && arg != "" {
			s.req.voice, s.req.description = arg, ""
			fmt.Fprintf(s.msg, "voice: %s\n", engine.ParlerDescription(engine.TTSRequest{Voice: arg}))
			break
		}
		if arg == "" {
			fmt.Fprintf(s.msg, "voice %s\n", s.req.voice)
			break
		}
		s.req.voice = arg
		fmt.Fprintf(s.msg, "voice %s\n", arg)
	case "/speed":
		if s.veena || s.breeze {
			fmt.Fprintln(s.msg, "this model has no speed setting")
			break
		}
		if s.parler {
			fmt.Fprintln(s.msg, "Parler-TTS has no speed: describe the pace with /description")
			break
		}
		v, err := strconv.ParseFloat(arg, 64)
		if err != nil || v <= 0 {
			bad("/speed X (X > 0)")
			break
		}
		s.req.speed = v
		fmt.Fprintf(s.msg, "speed %g\n", v)
	case "/phonemes":
		if s.parler || s.veena || s.breeze {
			fmt.Fprintln(s.msg, "/phonemes is Kokoro's: this model reads the text as written")
			break
		}
		s.req.phonemes = !s.req.phonemes
		if s.req.phonemes {
			fmt.Fprintln(s.msg, "lines are phonemes")
		} else {
			fmt.Fprintln(s.msg, "lines are text")
		}
	case "/o":
		if arg == "" {
			bad("/o NAME.wav")
			break
		}
		s.base, s.exact, s.n = arg, true, 0
	default:
		fmt.Fprintf(s.msg, "unknown command %s (/help lists them)\n", name)
	}
	return false
}

// say speaks one line; errors are reported, not returned, so the session
// survives them.
func (s *ttsSession) say(text string) {
	r := s.req
	r.text = strings.TrimPrefix(text, "/") // "//..." speaks a line starting with "/"
	s.busy.Store(true)
	defer s.busy.Store(false)
	err := func() (err error) {
		defer func() {
			if v := recover(); v != nil {
				err = fmt.Errorf("%v", v)
			}
		}()
		t1 := time.Now()
		samples, err := s.speak(r)
		if err != nil {
			return err
		}
		rate := s.rate
		if rate == 0 {
			rate = models.KokoroSampleRate
		}
		out := s.output()
		if err := writeWAVAt(out, samples, rate); err != nil {
			return err
		}
		abs, _ := filepath.Abs(out)
		fmt.Fprintf(s.msg, "%.2f s of audio in %.2f s: %s\n", float64(len(samples))/float64(rate), time.Since(t1).Seconds(), abs)
		return nil
	}()
	if err != nil {
		fmt.Fprintln(s.msg, "error:", err)
	}
}

// ttsExtra holds the IndicF5 and indic-speak settings of light tts.
type ttsExtra struct {
	style    string // indic-speak
	speed    float64
	refAudio []float32 // IndicF5
	refRate  int
	refText  string
}

// cmdTTSParler is light tts for a Parler-TTS, Veena, IndicF5,
// indic-speak or Breeze TTS 2 checkpoint (text from the arguments, stdin
// or the interactive session, as for Kokoro).
func cmdTTSParler(fs *flag.FlagSet, repo, dev, out string, req ttsReq, greedy, verbose bool, x ttsExtra) error {
	text, interactive, err := ttsText(fs)
	if err != nil {
		return err
	}
	t0 := time.Now()
	t, err := engine.LoadTTS(engine.Spec{Repo: repo, Device: dev})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", t.Describe(), time.Since(t0).Seconds())
	speak := func(r ttsReq) ([]float32, error) {
		tr := engine.TTSRequest{Text: r.text, Voice: r.voice, Description: r.description, Seed: r.seed, Greedy: greedy, CFGScale: r.cfg,
			Style: x.style, RefAudio: x.refAudio, RefRate: x.refRate, RefText: x.refText}
		if t.Kind == "indicf5" {
			tr.Speed = x.speed
		}
		tr.Chunk = func(i int, s string, a []float32) {
			if verbose {
				fmt.Fprintf(os.Stderr, "[%d] %.2f s: %s\n", i+1, float64(len(a))/float64(t.Rate), s)
			}
		}
		return t.Speak(tr)
	}
	if interactive {
		s := &ttsSession{speak: speak, req: req, base: out, msg: os.Stderr, parler: t.Kind == "parler", veena: t.Kind != "parler" && t.Kind != "breeze", breeze: t.Kind == "breeze", rate: t.Rate}
		return s.run(ttsStdin, ttsStdin == os.Stdin)
	}
	req.text = text
	t1 := time.Now()
	samples, err := speak(req)
	if err != nil {
		return err
	}
	if err := writeWAVAt(out, samples, t.Rate); err != nil {
		return err
	}
	sec := float64(len(samples)) / float64(t.Rate)
	el := time.Since(t1).Seconds()
	fmt.Fprintf(os.Stderr, "wrote %s: %.2f s of audio in %.2f s (%.2fx real time)\n", out, sec, el, sec/max(el, 1e-9))
	return nil
}

// ttsText is the text to speak: the arguments, stdin for "-" or piped
// input; empty (interactive) when there is none and stdin is a terminal.
func ttsText(fs *flag.FlagSet) (string, bool, error) {
	for _, a := range fs.Args() {
		if name, _, _ := strings.Cut(strings.TrimLeft(a, "-"), "="); strings.HasPrefix(a, "-") && name != "" && fs.Lookup(name) != nil {
			return "", false, fmt.Errorf("flag %s after the text: flags go first (light tts [flags] text)", a)
		}
	}
	text := strings.Join(fs.Args(), " ")
	if text == "-" {
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			return "", false, err
		}
		text = string(b)
	}
	if strings.TrimSpace(text) == "" && ttsStdin == os.Stdin {
		// Piped input is the text; a terminal opens the session.
		if st, err := os.Stdin.Stat(); err == nil && st.Mode()&os.ModeCharDevice == 0 {
			b, err := io.ReadAll(os.Stdin)
			if err != nil {
				return "", false, err
			}
			if text = string(b); strings.TrimSpace(text) == "" {
				return "", false, fmt.Errorf("no text on stdin")
			}
		}
	}
	return text, strings.TrimSpace(text) == "", nil
}

// cmdTTSCaramel speaks one text with Caramel-2 into a 48 kHz WAV, or
// opens an interactive session.
func cmdTTSCaramel(fs *flag.FlagSet, repo, dev, out string, stream bool, r models.CaramelRequest) error {
	text, interactive, err := ttsText(fs)
	if err != nil {
		return err
	}
	if interactive && stream {
		return fmt.Errorf("-stream needs the text")
	}
	d, err := engine.PickDevice(dev)
	if err != nil {
		return err
	}
	t0 := time.Now()
	c, err := models.LoadCaramelTTS(repo, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded Caramel-2 (%s) in %.1f s\n", devName(d), time.Since(t0).Seconds())
	speak := func(q ttsReq) ([]float32, error) {
		res, err := c.SpeakBest(models.CaramelRequest{Text: q.text, Voice: q.voice, Tone: q.tone, Seed: q.seed, BestOf: q.bestOf})
		if err != nil {
			return nil, err
		}
		if n := len(res.Candidates); n > 1 {
			fmt.Fprintf(os.Stderr, "kept candidate %d of %d (score %.3f)\n", res.Best+1, n, res.Candidates[res.Best].Score.Total)
		}
		return models.CaramelMaster(res.Samples, models.CaramelSampleRate), nil
	}
	if interactive {
		if r.Voice == "" {
			r.Voice = models.CaramelVoices[0]
		}
		if r.Tone == "" {
			r.Tone = "normal"
		}
		req := ttsReq{voice: r.Voice, tone: r.Tone, seed: r.Seed, bestOf: r.BestOf}
		s := &ttsSession{speak: speak, req: req, base: out, msg: os.Stderr, caramel: true, rate: models.CaramelSampleRate}
		return s.run(ttsStdin, ttsStdin == os.Stdin)
	}
	t1 := time.Now()
	var samples []float32
	if stream {
		r.Text = text
		n, err := caramelStream(c, r, out, t1)
		if err != nil {
			return err
		}
		samples = make([]float32, n)
	} else {
		if samples, err = speak(ttsReq{text: text, voice: r.Voice, tone: r.Tone, seed: r.Seed, bestOf: r.BestOf}); err != nil {
			return err
		}
		if err := writeWAVAt(out, samples, models.CaramelSampleRate); err != nil {
			return err
		}
	}
	sec := float64(len(samples)) / models.CaramelSampleRate
	el := time.Since(t1).Seconds()
	fmt.Fprintf(os.Stderr, "wrote %s: %.2f s of audio in %.2f s (%.2fx real time)\n", out, sec, el, sec/max(el, 1e-9))
	return nil
}

// caramelStream writes the utterance's WAV (16-bit, 48 kHz) as SpeakStream
// hands over chunks: to stdout for "-" (its sizes say "unknown"), else to
// the file, whose sizes are set at the end. It returns the sample count.
func caramelStream(c *models.CaramelTTS, r models.CaramelRequest, out string, t0 time.Time) (int, error) {
	var w io.Writer = os.Stdout
	var f *os.File
	if out != "-" {
		var err error
		if f, err = os.Create(out); err != nil {
			return 0, err
		}
		defer f.Close()
		w = f
	}
	ww := &wavStreamWriter{w: w, rate: models.CaramelSampleRate}
	first := true
	err := c.SpeakStream(r, func(x []float32) error {
		if first {
			first = false
			fmt.Fprintf(os.Stderr, "first audio after %.2f s\n", time.Since(t0).Seconds())
		}
		return ww.write(x)
	})
	if err == nil && f != nil {
		err = ww.finish(f)
	}
	return ww.n, err
}

// wavStreamWriter writes mono 16-bit PCM as it comes: a header whose sizes
// are 0xFFFFFFFF ("unknown", as streamed WAVs carry) until finish sets them.
type wavStreamWriter struct {
	w    io.Writer
	rate int
	n    int // samples written
}

func (s *wavStreamWriter) write(x []float32) error {
	var buf bytes.Buffer
	if s.n == 0 {
		if err := audio.WriteWAV16(&buf, nil, s.rate); err != nil {
			return err
		}
		b := buf.Bytes()
		binary.LittleEndian.PutUint32(b[4:], 0xFFFFFFFF)
		binary.LittleEndian.PutUint32(b[40:], 0xFFFFFFFF)
	}
	for _, v := range x {
		q := int16(math.Round(float64(max(-1, min(1, v))) * 32767))
		buf.WriteByte(byte(q))
		buf.WriteByte(byte(uint16(q) >> 8))
	}
	s.n += len(x)
	_, err := s.w.Write(buf.Bytes())
	return err
}

// finish sets the header's sizes in f.
func (s *wavStreamWriter) finish(f io.WriterAt) error {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], uint32(36+2*s.n))
	if _, err := f.WriteAt(b[:], 4); err != nil {
		return err
	}
	binary.LittleEndian.PutUint32(b[:], uint32(2*s.n))
	_, err := f.WriteAt(b[:], 40)
	return err
}

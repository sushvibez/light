package cli

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

// voiceDeps are the three stages of a voice-chat turn (tests fake them).
type voiceDeps struct {
	transcribe func(path string) (string, error)
	chat       func(ctx context.Context, msgs []engine.Message, onDelta func(string)) (string, error)
	speak      func(text string) ([]float32, error)
	rate       int
}

// voiceSession is light voice: each turn is a WAV file (transcribed) or a
// typed line; the reply streams from the chat model and is spoken
// sentence by sentence while it is still being written.
type voiceSession struct {
	deps    voiceDeps
	system  string
	history []engine.Message
	outDir  string
	turn    int
	play    func(path string) error // nil: no playback
	record  string                  // command recording a turn into {out}
	out     io.Writer               // transcript and reply text
	msg     io.Writer               // timings, errors
}

// voiceTurnResult is one turn's files and timings.
type voiceTurnResult struct {
	User, Reply string
	Sentences   []string
	Chunks      []string // numbered WAVs, in order
	Combined    string
	FirstAudio  time.Duration // from the start of the reply to the first sentence's audio
	AudioSec    float64
}

var mdNoise = regexp.MustCompile("(\\*\\*|__|`+|^#+\\s*|^\\s*[-*•]\\s+)")

// speakable drops markdown a chat model may emit (emphasis, code ticks,
// heading and bullet marks) so the TTS does not read it out.
func speakable(s string) string {
	var lines []string
	for _, l := range strings.Split(s, "\n") {
		lines = append(lines, mdNoise.ReplaceAllString(l, ""))
	}
	return strings.TrimSpace(strings.Join(lines, " "))
}

// thinkFilter drops a reasoning model's <think>…</think> blocks from a
// streamed reply (tags may arrive split across deltas), so they are not
// spoken; an unclosed block drops the rest.
type thinkFilter struct {
	in      bool
	pending string // a possible tag prefix held back
}

func (f *thinkFilter) Push(delta string) string {
	s := f.pending + delta
	f.pending = ""
	var out strings.Builder
	for s != "" {
		tag := "<think>"
		if f.in {
			tag = "</think>"
		}
		if i := strings.Index(s, tag); i >= 0 {
			if !f.in {
				out.WriteString(s[:i])
			}
			s, f.in = s[i+len(tag):], !f.in
			continue
		}
		// Hold back a tail that may start the tag.
		keep := 0
		for k := min(len(tag)-1, len(s)); k > 0; k-- {
			if strings.HasPrefix(tag, s[len(s)-k:]) {
				keep = k
				break
			}
		}
		if !f.in {
			out.WriteString(s[:len(s)-keep])
		}
		f.pending = s[len(s)-keep:]
		break
	}
	return out.String()
}

// Flush returns a held-back tail that turned out not to be a tag.
func (f *thinkFilter) Flush() string {
	s := f.pending
	f.pending = ""
	if f.in {
		return ""
	}
	return s
}

// doTurn runs one turn from input (a .wav path or text).
func (v *voiceSession) doTurn(ctx context.Context, input string) (*voiceTurnResult, error) {
	res := &voiceTurnResult{}
	user := strings.TrimSpace(input)
	if strings.HasSuffix(strings.ToLower(user), ".wav") {
		if _, err := os.Stat(user); err == nil {
			t0 := time.Now()
			text, err := v.deps.transcribe(user)
			if err != nil {
				return nil, fmt.Errorf("transcribe %s: %w", user, err)
			}
			fmt.Fprintf(v.msg, "[stt %.1f s]\n", time.Since(t0).Seconds())
			user = strings.TrimSpace(text)
		}
	}
	if user == "" {
		return nil, errors.New("nothing heard")
	}
	res.User = user
	fmt.Fprintf(v.out, "you: %s\n", user)
	v.turn++
	if err := os.MkdirAll(v.outDir, 0o755); err != nil {
		return nil, err
	}
	msgs := append([]engine.Message(nil), v.history...)
	if v.system != "" && len(msgs) == 0 {
		msgs = append(msgs, engine.Message{Role: "system", Content: v.system})
	}
	msgs = append(msgs, engine.Message{Role: "user", Content: user})

	// TTS and playback run beside the chat model: each completed sentence
	// is spoken and written (and queued for the player) at once.
	sentences := make(chan string, 64)
	var all []float32
	var ttsErr error
	start := time.Now()
	var wg sync.WaitGroup
	var playWG sync.WaitGroup
	playQ := make(chan string, 64)
	if v.play != nil {
		playWG.Add(1)
		go func() {
			defer playWG.Done()
			for p := range playQ {
				if err := v.play(p); err != nil {
					fmt.Fprintf(v.msg, "[play: %v]\n", err)
				}
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		defer close(playQ)
		for s := range sentences {
			if ttsErr != nil {
				continue
			}
			a, err := v.deps.speak(s)
			if err != nil {
				ttsErr = err
				continue
			}
			if res.FirstAudio == 0 {
				res.FirstAudio = time.Since(start)
			}
			p := filepath.Join(v.outDir, fmt.Sprintf("reply_%03d_%02d.wav", v.turn, len(res.Chunks)+1))
			if err := writeWAVAt(p, a, v.deps.rate); err != nil {
				ttsErr = err
				continue
			}
			res.Chunks = append(res.Chunks, p)
			res.Sentences = append(res.Sentences, s)
			all = append(all, a...)
			if v.play != nil {
				playQ <- p
			}
		}
	}()
	split := engine.SentenceSplitter{MaxRunes: engine.ParlerMaxRunes}
	var think thinkFilter // a reasoning model's thoughts are printed, not spoken
	send := func(ss []string) {
		for _, s := range ss {
			if s = speakable(s); s != "" {
				sentences <- s
			}
		}
	}
	fmt.Fprint(v.out, "assistant: ")
	reply, err := v.deps.chat(ctx, msgs, func(delta string) {
		fmt.Fprint(v.out, delta)
		send(split.Push(think.Push(delta)))
	})
	fmt.Fprintln(v.out)
	send(split.Push(think.Flush()))
	send(split.Flush())
	close(sentences)
	wg.Wait()
	playWG.Wait()
	if err != nil {
		return nil, err
	}
	if ttsErr != nil {
		return nil, fmt.Errorf("tts: %w", ttsErr)
	}
	res.Reply = strings.TrimSpace(reply)
	v.history = append(msgs, engine.Message{Role: "assistant", Content: res.Reply})
	if len(all) > 0 {
		res.Combined = filepath.Join(v.outDir, fmt.Sprintf("reply_%03d.wav", v.turn))
		if err := writeWAVAt(res.Combined, all, v.deps.rate); err != nil {
			return nil, err
		}
		res.AudioSec = float64(len(all)) / float64(v.deps.rate)
	}
	abs, _ := filepath.Abs(res.Combined)
	fmt.Fprintf(v.msg, "[%d sentences, %.1f s of audio, first audio after %.1f s, turn %.1f s: %s]\n",
		len(res.Chunks), res.AudioSec, res.FirstAudio.Seconds(), time.Since(start).Seconds(), abs)
	return res, nil
}

const voiceHelp = `Each line is a turn: a path to a WAV file (transcribed) or typed text.
  (empty line)  record a turn with -record's command
  /reset        forget the conversation
  /help         this list
  /q            quit (also Ctrl-D)`

// run reads turns from in until EOF or /q.
func (v *voiceSession) run(ctx context.Context, in io.Reader) error {
	r := bufio.NewReader(in)
	for {
		fmt.Fprint(v.msg, "voice> ")
		line, err := r.ReadString('\n')
		if err != nil && (err != io.EOF || line == "") {
			fmt.Fprintln(v.msg)
			if err == io.EOF {
				return nil
			}
			return err
		}
		line = strings.TrimSpace(line)
		switch line {
		case "/q", "/quit", "/exit":
			return nil
		case "/help", "/?":
			fmt.Fprintln(v.msg, voiceHelp)
			continue
		case "/reset":
			v.history = nil
			fmt.Fprintln(v.msg, "conversation cleared")
			continue
		case "":
			if v.record == "" {
				continue
			}
			p, err := v.recordTurn()
			if err != nil {
				fmt.Fprintln(v.msg, "record:", err)
				continue
			}
			line = p
		}
		if _, err := v.doTurn(ctx, line); err != nil {
			fmt.Fprintln(v.msg, "error:", err)
		}
	}
}

// recordTurn runs the -record command with {out} replaced by the turn's
// WAV path.
func (v *voiceSession) recordTurn() (string, error) {
	if err := os.MkdirAll(v.outDir, 0o755); err != nil {
		return "", err
	}
	p := filepath.Join(v.outDir, fmt.Sprintf("input_%03d.wav", v.turn+1))
	cmdline := strings.ReplaceAll(v.record, "{out}", p)
	fmt.Fprintf(v.msg, "[recording: %s]\n", cmdline)
	var c *exec.Cmd
	if runtime.GOOS == "windows" {
		c = exec.Command("cmd", "/C", cmdline)
	} else {
		c = exec.Command("sh", "-c", cmdline)
	}
	c.Stdin, c.Stdout, c.Stderr = os.Stdin, os.Stderr, os.Stderr
	if err := c.Run(); err != nil {
		return "", err
	}
	return p, nil
}

// findPlayer returns a function playing a WAV file to the end through an
// external player, or nil when none is found.
func findPlayer() (func(string) error, string) {
	type cand struct {
		bin  string
		args func(string) []string
	}
	cands := []cand{
		{"ffplay", func(p string) []string { return []string{"-nodisp", "-autoexit", "-loglevel", "quiet", p} }},
		{"paplay", func(p string) []string { return []string{p} }},
		{"aplay", func(p string) []string { return []string{"-q", p} }},
		{"afplay", func(p string) []string { return []string{p} }},
		{"play", func(p string) []string { return []string{"-q", p} }},
	}
	if runtime.GOOS == "windows" {
		cands = append(cands, cand{"powershell", func(p string) []string {
			return []string{"-NoProfile", "-Command", "(New-Object Media.SoundPlayer '" + strings.ReplaceAll(p, "'", "''") + "').PlaySync()"}
		}})
	}
	for _, c := range cands {
		if bin, err := exec.LookPath(c.bin); err == nil {
			c := c
			return func(p string) error { return exec.Command(bin, c.args(p)...).Run() }, c.bin
		}
	}
	return nil, ""
}

const voiceSystem = "You are a friendly voice assistant. Answer in a few short spoken sentences, in the language the user speaks, without markdown, lists or emoji."

// cmdVoice is a spoken conversation: STT → chat model → TTS per sentence.
func cmdVoice(args []string) error {
	fs := flag.NewFlagSet("voice", flag.ContinueOnError)
	var mf modelFlags
	mf.register(fs)
	chatModel := fs.String("chat", "", "chat model (see `light list`; any Light chat model)")
	sttRepo := fs.String("stt", "openai/whisper-large-v3", "speech-to-text: a Whisper or Qwen3-ASR repo or folder")
	sttDev := fs.String("stt-device", "", "device for the speech-to-text model (default: -device)")
	lang := fs.String("lang", "", "spoken language for the STT (hi, ta, bn, en, …; default: detected)")
	ttsRepo := fs.String("tts", models.ParlerRepo, "text-to-speech: a Parler-TTS repo (Indic Parler-TTS: 21 languages) or hexgrad/Kokoro-82M (English)")
	ttsDev := fs.String("tts-device", "cpu", "device for the text-to-speech model")
	desc := fs.String("description", "", "Parler-TTS voice description (default: \""+engine.DefaultParlerDescription+"\")")
	voice := fs.String("voice", "", "Kokoro voice, or a Parler-TTS named speaker")
	seed := fs.Uint64("seed", 0, "Parler-TTS sampling seed")
	system := fs.String("system", voiceSystem, "system prompt")
	maxTok := fs.Int("max-tokens", 256, "most tokens per reply")
	temp := fs.Float64("temp", 0.7, "chat sampling temperature")
	outDir := fs.String("o", "voice", "folder for the replies: reply_NNN_KK.wav per sentence and reply_NNN.wav per turn")
	play := fs.Bool("play", false, "play each sentence as it is ready (ffplay, paplay, aplay, afplay, sox play; PowerShell on Windows)")
	record := fs.String("record", "", "command that records one turn into {out} (an empty line at the prompt runs it), e.g.\n  Linux:   arecord -q -f S16_LE -r 16000 -c 1 -d 5 {out}\n  sox:     sox -d -r 16000 -c 1 -b 16 {out} trim 0 5\n  ffmpeg:  ffmpeg -loglevel quiet -f alsa -i default -t 5 -ac 1 -ar 16000 {out}   (avfoundation on macOS, dshow on Windows)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light voice -chat <model> [flags] [turn ...]\n\nA spoken conversation: each turn is a WAV file (transcribed with -stt) or\ntyped text; the chat model's reply streams to the terminal and is spoken\nsentence by sentence (-tts) while it is still being written, into numbered\nWAVs (and to the speakers with -play). Arguments are turns; without them it\nreads one turn per line from stdin. Light has no microphone input of its\nown: -record runs a recorder (arecord / sox / ffmpeg) for each turn.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *chatModel == "" {
		fs.Usage()
		return errors.New("missing -chat <model>")
	}
	entries, err := catalog()
	if err != nil {
		return err
	}
	e, err := resolve(entries, *chatModel, chatKinds)
	if err != nil {
		return err
	}
	rt := engine.NewRuntime()
	if _, err := loadMeasured(rt, mf.spec(e)); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "chat: %s\n", rt.Describe())
	opts := engine.GenOpts{MaxTokens: *maxTok, Temperature: float32(*temp), TopP: 0.9, TopK: 40}

	var tr *engine.Transcriber
	transcribe := func(path string) (string, error) {
		if tr == nil {
			d := *sttDev
			if d == "" {
				d = mf.device
			}
			fmt.Fprintf(os.Stderr, "loading %s …\n", *sttRepo)
			var err error
			if tr, err = engine.LoadTranscriber(engine.Spec{ID: *sttRepo, Repo: *sttRepo, Device: d}); err != nil {
				return "", err
			}
		}
		samples, rate, err := audio.ReadWAV(path)
		if err != nil {
			return "", err
		}
		res, err := tr.Transcribe(samples, rate, models.TranscribeOpts{Language: *lang})
		if err != nil {
			return "", err
		}
		return res.Text, nil
	}
	tts, err := engine.LoadTTS(engine.Spec{Repo: *ttsRepo, Device: *ttsDev})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "tts: %s\n", tts.Describe())
	v := &voiceSession{
		deps: voiceDeps{
			transcribe: transcribe,
			chat: func(ctx context.Context, msgs []engine.Message, onDelta func(string)) (string, error) {
				text, _, err := rt.Generate(ctx, msgs, opts, onDelta)
				return text, err
			},
			speak: func(text string) ([]float32, error) {
				return tts.Speak(engine.TTSRequest{Text: text, Voice: *voice, Description: *desc, Seed: *seed})
			},
			rate: tts.Rate,
		},
		system: *system, outDir: *outDir, record: *record, out: os.Stdout, msg: os.Stderr,
	}
	if *play {
		p, name := findPlayer()
		if p == nil {
			fmt.Fprintln(os.Stderr, "no audio player found (ffplay, paplay, aplay, afplay, play); writing WAVs only")
		} else {
			fmt.Fprintf(os.Stderr, "playing through %s\n", name)
			v.play = p
		}
	}
	ctx := context.Background()
	if fs.NArg() > 0 {
		for _, a := range fs.Args() {
			if _, err := v.doTurn(ctx, a); err != nil {
				return err
			}
		}
		return nil
	}
	fmt.Fprintln(os.Stderr, "type a line or a .wav path per turn; /help for commands, /q to quit")
	return v.run(ctx, os.Stdin)
}

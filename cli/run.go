package cli

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"image"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/video"
)

// specUsage documents -spec of run and serve.
const specUsage = "speculative decoding with the checkpoint's own draft head (Qwen3.5, Qwen3.8): off, auto, or 1 to 3 drafts per step; needs memory for the head (41 MB for 0.8B, 849 MB for 27B) (default: off; MiMo has its own, on for -temp 0)"

// modelFlags are the load options shared by run and serve.
type modelFlags struct{ device, dtype string }

func (f *modelFlags) register(fs *flag.FlagSet) {
	fs.StringVar(&f.device, "device", "", "gpu (CUDA), webgpu (any GPU through wgpu-native) or cpu (default: CUDA when present, else cpu)")
	fs.StringVar(&f.dtype, "dtype", "", "f32, bf16, w16 (the checkpoint's 16-bit weights under F32 compute) or q8_0 (weights quantized to Q8_0 at load: half of w16's memory, slightly lossy) for safetensors weights; WebGPU computes in F32, so bf16 / f16 there mean 16-bit storage (default: bf16 on the GPU, w16 on the CPU and WebGPU)")
}

// spec is e's load spec with the flags applied. Safetensors models on the
// CPU and every model on WebGPU default to w16 (F32 compute over the
// checkpoint's 16-bit weights); CUDA keeps the catalog's dtype.
func (f *modelFlags) spec(e engine.Entry) engine.Spec {
	s := e.Spec
	s.Device = f.device
	if s.Device == "" && !device.CUDAAvailable() {
		s.Device = "cpu"
	}
	switch {
	case f.dtype != "":
		s.DType = f.dtype
	case s.Device == "webgpu", s.Device == "cpu" && (e.Kind == "safetensors" || e.Kind == "pytorch"):
		// F32 compute over the checkpoint's 16-bit weights: F32's answers in
		// half the memory, and on the CPU a little faster than f32.
		s.DType = "w16"
	}
	return s
}

func cmdRun(args []string) error {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	var mf modelFlags
	mf.register(fs)
	temp := fs.Float64("temp", 0.7, "sampling temperature (0: greedy)")
	topP := fs.Float64("top-p", 0.9, "nucleus sampling mass")
	topK := fs.Int("top-k", 40, "sample from the k most likely tokens (0: all)")
	maxTok := fs.Int("max-tokens", 1024, "most tokens per reply")
	seed := fs.Uint64("seed", 0, "sampling seed (0: random)")
	system := fs.String("system", "", "system prompt")
	noThink := fs.Bool("no-think", false, "answer without reasoning first (models whose chat template has the switch: Qwen3, Nemotron 3, ...)")
	effort := fs.String("effort", "", "how much to reason, for models with levels (Qwen4: xhigh, high, low, off)")
	spec := fs.String("spec", "", specUsage)
	verbose := fs.Bool("verbose", false, "print timing after each reply")
	loops := fs.Int("loops", 0, "loop count of a looped model (Nemotron Dory2.0: 1-4, default the config's; also LIGHT_DORY_LOOPS)")
	var imagePaths stringList
	fs.Var(&imagePaths, "image", "attach an image (PNG, JPEG, GIF) to the prompt; repeatable (vision models: Qwen3.5, Qwen4, Qwen3-VL, Gemma 4, Ministral 3, Qwen2.5-Omni, Qwen3-Omni, LLaVA 1.5 / 1.6, Pixtral 12B, PaliGemma 1 / 2, Moondream 2)")
	var videoPaths stringList
	fs.Var(&videoPaths, "video", "attach a video (any format ffmpeg reads; ffmpeg and ffprobe on PATH) to the prompt; repeatable (Muse Glimmer 1.5 and Qwen3-Omni, which sample about 2 frames a second)")
	videoSound := fs.Bool("video-sound", true, "Qwen3-Omni: also hear each -video's sound track, interleaved with its frames by time")
	var audioPaths stringList
	fs.Var(&audioPaths, "audio", "attach a WAV file to the prompt (audio models: Qwen2.5-Omni and Qwen3-Omni, repeatable; Kimi-Audio, one clip, the prompt then an instruction such as \"Please transcribe the audio.\", or none for a spoken question; Haru, the user's side of a call, answered frame by frame into -speak, the prompt being the character card)")
	speak := fs.String("speak", "", "also speak the reply into this WAV file (Qwen2.5-Omni and Qwen3-Omni, 24 kHz; Kimi-Audio)")
	speakFirst := fs.Bool("speak-first", false, "Haru: the model opens the conversation")
	speaker := fs.String("speaker", "", "voice for -speak (Qwen2.5-Omni: Chelsie, Ethan; Qwen3-Omni: ethan, chelsie, aiden; default the first; Haru: a WAV of the voice, 3 s to 3 min of one speaker)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light run [flags] <model> [prompt]\n\nWith a prompt argument or piped stdin, prints one reply and exits;\notherwise starts an interactive chat.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		fs.Usage()
		return errors.New("missing model")
	}
	if *loops > 0 {
		os.Setenv(models.Dory2LoopsEnv, strconv.Itoa(*loops))
	}
	// Moondream 2 answers one question (about one -image, or none) with its
	// own pipeline: its sampling defaults unless -temp / -top-p are given.
	if name := fs.Arg(0); models.IsMoondreamRepo(name) {
		if len(imagePaths) > 1 || len(audioPaths) > 0 || *speak != "" {
			return errors.New("Moondream 2 takes at most one -image and a question")
		}
		mt, mp := 0.5, 0.3
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "temp":
				mt = *temp
			case "top-p":
				mp = *topP
			}
		})
		q := strings.Join(fs.Args()[1:], " ")
		if q == "" {
			return errors.New("Moondream 2: give the question after the model (light vision -model moondream captions, detects and points)")
		}
		img := ""
		if len(imagePaths) == 1 {
			img = imagePaths[0]
		}
		return runMoondream(moondreamRequest{repo: name, device: mf.device, task: "query", text: q, image: img,
			temp: mt, topP: mp, seed: *seed, maxTokens: *maxTok})
	}
	// Kimi-Audio and Qwen3-Omni (audio in, text and speech out) run their
	// own one-shot pipelines, outside the chat engine; -audio and -speak
	// dispatch by the model.
	// Haru (full-duplex speech to speech) answers a recording with the
	// release's offline inference: -audio in, -speak out, -speaker the voice.
	if name := fs.Arg(0); models.IsHaruRepo(name) {
		if len(audioPaths) != 1 || len(imagePaths) > 0 {
			return errors.New("Haru takes one -audio recording (the user's side of the call), no -image")
		}
		r := haruRun{model: name, card: strings.Join(fs.Args()[1:], " "), userPath: audioPaths[0], voicePath: *speaker,
			out: *speak, mf: mf, seed: *seed, verbose: *verbose, speakFirst: *speakFirst}
		if *system != "" {
			r.card = *system
		}
		fs.Visit(func(f *flag.Flag) {
			if f.Name == "temp" {
				r.temp, r.tempSet = *temp, true
			}
		})
		return r.run()
	}
	if name := fs.Arg(0); engine.IsKimiAudio(name) {
		if len(audioPaths) > 1 {
			return errors.New("Kimi-Audio takes one -audio clip")
		}
		if *speaker != "" || len(imagePaths) > 0 {
			return errors.New("-speaker and -image are for Qwen3-Omni; Kimi-Audio takes audio and text, in one voice")
		}
		textTemp := 0.0
		fs.Visit(func(f *flag.Flag) {
			if f.Name == "temp" {
				textTemp = *temp
			}
		})
		var clip string
		if len(audioPaths) == 1 {
			clip = audioPaths[0]
		}
		return kimiAudioRun{model: name, instruction: strings.Join(fs.Args()[1:], " "), audioPath: clip,
			speechOut: *speak, mf: mf, textTemp: textTemp, maxTokens: *maxTok, seed: *seed, verbose: *verbose}.run()
	}
	if name := fs.Arg(0); len(audioPaths) > 0 || *speak != "" || strings.Contains(strings.ToLower(name), "omni") {
		if models.IsQwen3OmniRepo(name) {
			return runOmni(omniRequest{repo: name, device: mf.device, dtype: mf.dtype, system: *system,
				prompt: strings.Join(fs.Args()[1:], " "), images: imagePaths, audios: audioPaths, videos: videoPaths,
				videoSound: *videoSound, speak: *speak,
				speaker: *speaker, maxTokens: *maxTok, temp: *temp, topP: *topP, topK: *topK, seed: *seed})
		}
		if mt, _ := models.HFModelType(name); mt == "qwen2_5_omni" {
			// Qwen2.5-Omni: the chat engine hears -audio and sees -image;
			// -speak runs the release's talker and token2wav as well.
			if *speak != "" {
				return runOmni25(omni25Request{repo: name, device: mf.device, dtype: mf.dtype, system: *system,
					prompt: strings.Join(fs.Args()[1:], " "), images: imagePaths, audios: audioPaths, speak: *speak,
					speaker: *speaker, maxTokens: *maxTok, temp: *temp, topP: *topP, topK: *topK, seed: *seed})
			}
			if len(videoPaths) > 0 {
				return errors.New("Qwen2.5-Omni in light run takes -image and -audio; -video is not wired yet")
			}
		} else if len(audioPaths) > 0 || *speak != "" {
			return fmt.Errorf("-audio and -speak need an audio model (Qwen2.5-Omni, Qwen3-Omni, Kimi-Audio); %s is not one", name)
		}
	}
	entries, err := catalog()
	if err != nil {
		return err
	}
	e, err := resolveChat(entries, fs.Arg(0))
	if err != nil {
		return err
	}
	// The prompt is the arguments after the model, or else piped stdin
	// (stdin is not read when a prompt is given: an open pipe that never
	// closes would block).
	prompt := strings.Join(fs.Args()[1:], " ")
	if prompt == "" {
		if st, err := os.Stdin.Stat(); err == nil && st.Mode()&os.ModeCharDevice == 0 {
			in, err := io.ReadAll(os.Stdin)
			if err != nil {
				return err
			}
			prompt = strings.TrimSpace(string(in))
			if prompt == "" {
				return errors.New("empty prompt on stdin")
			}
		}
	}
	oneShot := prompt != "" || len(audioPaths) > 0 // a clip alone is a spoken question

	rt := engine.NewRuntime()
	if err := rt.SetSpeculate(*spec); err != nil {
		return err
	}
	opts := engine.GenOpts{MaxTokens: *maxTok, Temperature: float32(*temp), TopP: float32(*topP), TopK: *topK, Seed: *seed, NoThink: *noThink, Effort: *effort}
	if oneShot {
		m, err := loadMeasured(rt, mf.spec(e))
		if err != nil {
			return err
		}
		var msgs []engine.Message
		if *system != "" {
			msgs = append(msgs, engine.Message{Role: "system", Content: *system})
		}
		c := &chat{rt: rt, opts: opts, verbose: *verbose, onStats: func(st engine.Stats) { recordReply(m, st, "run") }}
		user := engine.Message{Role: "user", Content: prompt}
		for _, p := range imagePaths {
			img, err := engine.LoadImage(p)
			if err != nil {
				return err
			}
			user.Images = append(user.Images, img)
		}
		for _, p := range audioPaths {
			clip, err := engine.LoadAudio(p)
			if err != nil {
				return err
			}
			user.Audios = append(user.Audios, clip)
		}
		for _, p := range videoPaths {
			v, err := loadVideo(p)
			if err != nil {
				return err
			}
			user.Videos = append(user.Videos, v)
		}
		_, err = c.reply(append(msgs, user))
		return err
	}
	sh := newShell(rt, mf, opts, *system, *verbose)
	if err := sh.load(e); err != nil {
		return err
	}
	fmt.Fprintln(os.Stderr, "/help for commands, Ctrl-D to quit.")
	return sh.run()
}

// loadVideo probes a clip for Message.Videos; the model decodes only the
// frames it samples.
func loadVideo(path string) (engine.Video, error) {
	in, err := video.Probe(path)
	if err != nil {
		return engine.Video{}, err
	}
	return engine.Video{FPS: in.FPS, Total: in.Frames, Source: videoFile{path, in}}, nil
}

// videoFile decodes a clip's frames with ffmpeg.
type videoFile struct {
	path string
	info video.Info
}

func (f videoFile) ReadFrames(idx []int) ([]image.Image, error) {
	return video.ReadFrameIndices(f.path, f.info.Width, f.info.Height, idx)
}

// defaultOpts are `light run`'s flag defaults, used by the bare shell.
var defaultOpts = engine.GenOpts{MaxTokens: 1024, Temperature: 0.7, TopP: 0.9, TopK: 40}

// cmdShell is `light` with no arguments: the interactive shell, no model
// loaded yet.
func cmdShell() error {
	sh := newShell(engine.NewRuntime(), modelFlags{}, defaultOpts, "", false)
	fmt.Fprintln(os.Stderr, "Light — /model <name> loads a chat model, /model lists them, /help for all commands, Ctrl-D to quit.")
	return sh.run()
}

// chat streams replies and lets Ctrl-C stop the current one.
type chat struct {
	rt      *engine.Runtime
	opts    engine.GenOpts
	onStats func(engine.Stats) // called after each completed reply (the perf table)
	verbose bool

	mu     sync.Mutex
	cancel context.CancelFunc
}

// reply generates the assistant's answer to msgs, streaming it to stdout.
func (c *chat) reply(msgs []engine.Message) (string, error) {
	ctx, cancel := context.WithCancel(context.Background())
	c.mu.Lock()
	c.cancel = cancel
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		c.cancel = nil
		c.mu.Unlock()
		cancel()
	}()
	out := bufio.NewWriter(os.Stdout)
	text, st, err := c.rt.Generate(ctx, msgs, c.opts, func(delta string) {
		out.WriteString(delta)
		out.Flush()
	})
	out.WriteString("\n")
	out.Flush()
	if err != nil {
		return text, err
	}
	if c.onStats != nil && st.Stop != "cancel" {
		c.onStats(st)
	}
	if st.Stop == "cancel" {
		fmt.Fprintln(os.Stderr, "[stopped]")
	}
	if c.verbose {
		line := fmt.Sprintf("[%d prompt tokens in %.0f ms; %d tokens at %.1f tok/s; stop: %s", st.PromptTokens, st.PrefillMS, st.Tokens, st.TokPerSec, st.Stop)
		if st.Drafted > 0 {
			line += fmt.Sprintf("; %d / %d drafts accepted", st.Accepted, st.Drafted)
			if st.DraftsOff {
				line += ", then plain decoding (faster here)"
			}
		}
		fmt.Fprintln(os.Stderr, line+"]")
	}
	return text, nil
}

// interrupt stops the reply in progress; it reports whether there was one.
func (c *chat) interrupt() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cancel == nil {
		return false
	}
	c.cancel()
	return true
}

// readMessage reads one line, or a block between lines holding only `"""`.
func readMessage(in *bufio.Reader) (string, error) {
	line, err := in.ReadString('\n')
	if err != nil && (err != io.EOF || line == "") {
		return "", err
	}
	line = strings.TrimRight(line, "\r\n")
	if strings.TrimSpace(line) != `"""` {
		return line, nil
	}
	var b strings.Builder
	for {
		fmt.Fprint(os.Stderr, "... ")
		l, err := in.ReadString('\n')
		l = strings.TrimRight(l, "\r\n")
		if strings.TrimSpace(l) == `"""` {
			return b.String(), nil
		}
		if b.Len() > 0 {
			b.WriteString("\n")
		}
		b.WriteString(l)
		if err != nil {
			return b.String(), nil
		}
	}
}

// stringList is a repeatable string flag.
type stringList []string

func (s *stringList) String() string     { return strings.Join(*s, ",") }
func (s *stringList) Set(v string) error { *s = append(*s, v); return nil }

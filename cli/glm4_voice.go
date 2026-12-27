package cli

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tokenizer"
)

const (
	glm4VoiceSpeechSystem = "User will provide you with a speech instruction. Do it step by step. First, think about the instruction and respond in a interleaved manner, with 13 text token followed by 26 audio tokens. "
	glm4VoiceTextSystem   = "User will provide you with a text instruction. Do it step by step. First, think about the instruction and respond in a interleaved manner, with 13 text token followed by 26 audio tokens."
)

// loadGLM4VoiceText loads glm-4-voice-9b's text tokenizer: tokenizer.model
// (tiktoken ranks) and the added tokens of tokenizer_config.json, the
// speech tokens among them.
func loadGLM4VoiceText(repo string) (*tokenizer.BPE, error) {
	p, err := hub.Download(repo, "main", "tokenizer.model")
	if err != nil {
		return nil, err
	}
	f, err := os.Open(p)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := tokenizer.LoadTiktoken(f, tokenizer.GLM4PreTokenPattern, nil)
	if err != nil {
		return nil, err
	}
	cp, err := hub.Download(repo, "main", "tokenizer_config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(cp)
	if err != nil {
		return nil, err
	}
	var tc struct {
		Added map[string]struct {
			Content string `json:"content"`
		} `json:"added_tokens_decoder"`
	}
	if err := json.Unmarshal(raw, &tc); err != nil {
		return nil, fmt.Errorf("tokenizer_config.json: %w", err)
	}
	for id, t := range tc.Added {
		n, err := strconv.Atoi(id)
		if err != nil {
			return nil, fmt.Errorf("tokenizer_config.json: id %q", id)
		}
		b.RegisterSpecial(t.Content, int32(n))
	}
	return b, nil
}

func glm4VoiceIDs(ids []int32) []int64 {
	out := make([]int64, len(ids))
	for i, v := range ids {
		out[i] = int64(v)
	}
	return out
}

// glm4VoiceSpeechText is a spoken turn as web_demo.py writes it:
// <|begin_of_audio|><|audio_k|>…<|end_of_audio|>.
func glm4VoiceSpeechText(codes []int) string {
	var b strings.Builder
	b.WriteString("<|begin_of_audio|>")
	for _, c := range codes {
		fmt.Fprintf(&b, "<|audio_%d|>", c)
	}
	b.WriteString("<|end_of_audio|>")
	return b.String()
}

// glm4VoiceTurnText is web_demo.py's inputs for a turn: the history (the
// earlier turns' inputs and their replies as text, "" at first) stripped,
// the system prompt unless the history has one, then the user turn.
func glm4VoiceTurnText(history, system, user string) string {
	in := strings.TrimSpace(history)
	if !strings.Contains(in, "<|system|>") {
		in += "<|system|>\n" + system
	}
	return in + "<|user|>\n" + user + "<|assistant|>streaming_transcription\n"
}

// glm4VoicePrompt is a turn's text as ChatGLM4Tokenizer encodes it for
// model_server.py: [gMASK]<sop> then the text, special tokens included.
func glm4VoicePrompt(tk *tokenizer.BPE, text string) []int64 {
	return append([]int64{models.GLM4VoiceGMask, models.GLM4VoiceSop}, glm4VoiceIDs(tk.Encode(text))...)
}

// glm4VoiceReplyText is a reply as the next turn's history holds it
// (web_demo.py's complete_text): every generated token decoded, the
// speech tokens as <|audio_k|>.
func glm4VoiceReplyText(tk *tokenizer.BPE, reply []int64) string {
	ids := make([]int32, len(reply))
	for i, v := range reply {
		ids[i] = int32(v)
	}
	return tk.Decode(ids)
}

// glm4VoiceOut names turn i's WAV: out for the first, out-2.wav, … after.
func glm4VoiceOut(out string, i int) string {
	if i == 0 {
		return out
	}
	ext := filepath.Ext(out)
	return strings.TrimSuffix(out, ext) + "-" + strconv.Itoa(i+1) + ext
}

// cmdGLM4Voice is spoken (or typed) chat with GLM-4-Voice: speech tokens
// in, interleaved text and speech tokens out, the speech decoded as it
// comes (web_demo.py's streamed decode) into a WAV per turn.
func cmdGLM4Voice(args []string) error {
	fs := flag.NewFlagSet("glm4-voice", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	lmRepo := fs.String("lm", models.GLM4VoiceRepo, "the GLM-4-Voice LM (repo or folder)")
	tokRepo := fs.String("tokenizer", models.GLM4VoiceTokenizerRepo, "the speech tokenizer (repo or folder)")
	decRepo := fs.String("decoder", models.GLM4VoiceDecoderRepo, "the speech decoder (repo or folder)")
	f32 := fs.Bool("f32", false, "LM weights at F32 (36 GB) instead of BF16")
	text := fs.String("text", "", "a typed question (the first turn) instead of a WAV file")
	out := fs.String("o", "glm4-voice-reply.wav", "the spoken reply (22.05 kHz WAV; - for stdout, one turn only); later turns add -2, -3, …")
	offline := fs.Bool("offline", false, "decode each reply in one pass when it is complete (AudioDecoder.offline_inference) instead of streaming it")
	cudaPhase := fs.Bool("cuda-phase", false, "sum the vocoder's sine phase as torch does on CUDA (the release on a GPU) instead of as on the CPU")
	maxTok := fs.Int("max-tokens", 2000, "most generated tokens per reply")
	temp := fs.Float64("temp", 0.2, "sampling temperature (0: greedy)")
	topP := fs.Float64("top-p", 0.8, "nucleus sampling")
	seed := fs.Uint64("seed", 0, "sampling and decoder seed (0: random)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light glm4-voice [flags] <question.wav | typed question> ... | -text <question>\n\nSpoken chat with GLM-4-Voice (Chinese and English), one turn per argument: a WAV\nfile (resampled to 16 kHz) becomes 12.5 Hz speech tokens, other arguments are\ntyped turns. The 9B LM replies with interleaved text and speech tokens; the text\nis printed and the speech decoded into a WAV as it comes, in growing chunks\n(25, 50, 100, 150, 200 tokens) as GLM-4-Voice's web demo does. Later turns see\nthe earlier ones. Weights: zai-org/glm-4-voice-9b (glm-4-voice licence: academic\nuse free, commercial use after registration), -tokenizer, -decoder.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	turns := fs.Args()
	if *text != "" {
		turns = append([]string{*text}, turns...)
	}
	if len(turns) == 0 {
		fs.Usage()
		return errors.New("want a WAV file or a typed question")
	}
	if *out == "-" && len(turns) > 1 {
		return errors.New("-o - takes one turn")
	}
	spoken := make([]bool, len(turns))
	for i, a := range turns {
		if i == 0 && *text != "" {
			continue
		}
		if st, err := os.Stat(a); err == nil && !st.IsDir() {
			spoken[i] = true
		} else if strings.EqualFold(filepath.Ext(a), ".wav") {
			return fmt.Errorf("%s: no such file", a)
		}
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	if *seed == 0 {
		*seed = rand.Uint64()
	}
	tk, err := loadGLM4VoiceText(*lmRepo)
	if err != nil {
		return err
	}
	users := make([]string, len(turns))
	var vq *models.WhisperVQ
	for i, a := range turns {
		if !spoken[i] {
			users[i] = a
			continue
		}
		samples, rate, err := audio.ReadWAV(a)
		if err != nil {
			return err
		}
		if rate != audio.WhisperSampleRate {
			if samples, err = audio.Resample(samples, rate, audio.WhisperSampleRate); err != nil {
				return err
			}
		}
		if vq == nil {
			fmt.Fprintf(os.Stderr, "loading %s …\n", *tokRepo)
			if vq, err = models.LoadGLM4VoiceTokenizer(*tokRepo, d); err != nil {
				return err
			}
		}
		codes, err := vq.Tokenize(samples)
		if err != nil {
			return err
		}
		speech := make([]int, len(codes))
		for j, c := range codes {
			speech[j] = int(c)
		}
		users[i] = glm4VoiceSpeechText(speech)
		fmt.Fprintf(os.Stderr, "%s: %.1f s, %d speech tokens\n", a, float64(len(samples))/audio.WhisperSampleRate, len(codes))
	}
	vq = nil

	fmt.Fprintf(os.Stderr, "loading %s …\n", *decRepo)
	dec, err := models.LoadGLM4VoiceDecoder(*decRepo, d)
	if err != nil {
		return err
	}
	dec.HiFT.CUDAPhase = *cudaPhase
	wdt := dtype.BF16
	if *f32 {
		wdt = dtype.F32
	}
	fmt.Fprintf(os.Stderr, "loading %s …\n", *lmRepo)
	lm, err := models.LoadGLM4VoiceLM(*lmRepo, d, wdt)
	if err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(*seed, *seed^1))
	history := ""
	for i := range turns {
		system := glm4VoiceTextSystem
		if spoken[i] {
			system = glm4VoiceSpeechSystem
		}
		input := glm4VoiceTurnText(history, system, users[i])
		prompt := glm4VoicePrompt(tk, input)
		if len(turns) > 1 {
			fmt.Fprintf(os.Stderr, "turn %d: %d prompt tokens\n", i+1, len(prompt))
		}
		path := glm4VoiceOut(*out, i)
		t0 := time.Now()
		var (
			f   *os.File
			ww  *wavStreamWriter
			wav int
		)
		emit := func(x []float32) error {
			if len(x) == 0 {
				return nil
			}
			if ww == nil {
				fmt.Fprintf(os.Stderr, "\n(first audio after %.1f s)\n", time.Since(t0).Seconds())
				var w io.Writer = os.Stdout
				if path != "-" {
					if f, err = os.Create(path); err != nil {
						return err
					}
					w = f
				}
				ww = &wavStreamWriter{w: w, rate: models.GLM4VoiceSampleRate}
			}
			wav += len(x)
			return ww.write(x)
		}
		dseed := *seed + uint64(i)
		stream := dec.NewStream(dseed)
		opts := models.GLM4VoiceGenOpts{
			MaxTokens: *maxTok, Audio0: models.GLM4VoiceAudio0,
			Stop:   []int64{models.GLM4VoiceUser, models.GLM4VoiceEndOfText, models.GLM4VoiceObservation},
			Sample: models.SampleOpts{Temperature: float32(*temp), TopP: float32(*topP), Rng: rng},
			OnText: func(id int64) error {
				fmt.Print(tk.Decode([]int32{int32(id)}))
				return nil
			},
		}
		if !*offline {
			opts.OnSpeech = func(chunk []int, final bool) error {
				var x []float32
				var err error
				if len(chunk) > 0 {
					x, err = stream.Decode(chunk, final)
				} else if final {
					x, err = stream.Flush()
				}
				if err != nil {
					return err
				}
				return emit(x)
			}
		}
		rep, err := models.GenerateGLM4Voice(lm, prompt, opts)
		if err != nil {
			if f != nil {
				f.Close()
			}
			return err
		}
		fmt.Println()
		if *offline && len(rep.Speech) > 0 {
			x, err := dec.Synthesize(rep.Speech, dseed)
			if err != nil {
				return err
			}
			if err := emit(x); err != nil {
				return err
			}
		}
		if f != nil {
			err := ww.finish(f)
			if cerr := f.Close(); err == nil {
				err = cerr
			}
			if err != nil {
				return err
			}
		}
		if wav == 0 {
			fmt.Fprintf(os.Stderr, "%d text tokens and no speech\n", len(rep.Text))
		} else {
			fmt.Fprintf(os.Stderr, "%d text and %d speech tokens; wrote %s (%.1f s)\n", len(rep.Text), len(rep.Speech), path, float64(wav)/models.GLM4VoiceSampleRate)
		}
		history = input + glm4VoiceReplyText(tk, rep.Tokens)
	}
	return nil
}

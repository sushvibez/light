package cli

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"strconv"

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

// glm4VoicePrompt is web_demo.py's first turn as ChatGLM4Tokenizer encodes it:
// [gMASK]<sop><|system|>\n{system}<|user|>\n{user}<|assistant|>streaming_transcription\n
func glm4VoicePrompt(tk *tokenizer.BPE, system string, user []int64) []int64 {
	prompt := []int64{models.GLM4VoiceGMask, models.GLM4VoiceSop}
	prompt = append(prompt, glm4VoiceIDs(tk.Encode("<|system|>\n"+system+"<|user|>\n"))...)
	prompt = append(prompt, user...)
	return append(prompt, glm4VoiceIDs(tk.Encode("<|assistant|>streaming_transcription\n"))...)
}

// cmdGLM4Voice is one spoken (or typed) turn with GLM-4-Voice: speech
// tokens in, interleaved text and speech tokens out, decoded to a WAV.
func cmdGLM4Voice(args []string) error {
	fs := flag.NewFlagSet("glm4-voice", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	lmRepo := fs.String("lm", models.GLM4VoiceRepo, "the GLM-4-Voice LM (repo or folder)")
	tokRepo := fs.String("tokenizer", models.GLM4VoiceTokenizerRepo, "the speech tokenizer (repo or folder)")
	decRepo := fs.String("decoder", models.GLM4VoiceDecoderRepo, "the speech decoder (repo or folder)")
	f32 := fs.Bool("f32", false, "LM weights at F32 (36 GB) instead of BF16")
	text := fs.String("text", "", "a typed question instead of a WAV file")
	out := fs.String("o", "glm4-voice-reply.wav", "the spoken reply (22.05 kHz WAV)")
	maxTok := fs.Int("max-tokens", 2000, "most generated tokens")
	temp := fs.Float64("temp", 0.2, "sampling temperature (0: greedy)")
	topP := fs.Float64("top-p", 0.8, "nucleus sampling")
	seed := fs.Uint64("seed", 0, "sampling and decoder seed (0: random)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light glm4-voice [flags] <question.wav> | -text <question>\n\nOne turn of spoken chat with GLM-4-Voice (Chinese and English): the question\n(any WAV, resampled to 16 kHz) becomes 12.5 Hz speech tokens, the 9B LM replies\nwith interleaved text and speech tokens, the text is printed and the speech\ndecoded to a WAV. Weights: zai-org/glm-4-voice-9b (glm-4-voice licence:\nacademic use free, commercial use after registration), -tokenizer, -decoder.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if (fs.NArg() == 1) == (*text != "") {
		fs.Usage()
		return errors.New("want one WAV file or -text")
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
	var user []int64
	system := glm4VoiceTextSystem
	if *text != "" {
		user = glm4VoiceIDs(tk.Encode(*text))
	} else {
		samples, rate, err := audio.ReadWAV(fs.Arg(0))
		if err != nil {
			return err
		}
		if rate != audio.WhisperSampleRate {
			if samples, err = audio.Resample(samples, rate, audio.WhisperSampleRate); err != nil {
				return err
			}
		}
		fmt.Fprintf(os.Stderr, "loading %s …\n", *tokRepo)
		vq, err := models.LoadGLM4VoiceTokenizer(*tokRepo, d)
		if err != nil {
			return err
		}
		codes, err := vq.Tokenize(samples)
		if err != nil {
			return err
		}
		speech := make([]int, len(codes))
		for i, c := range codes {
			speech[i] = int(c)
		}
		user = models.GLM4VoiceSpeechPrompt(speech, models.GLM4VoiceAudio0, models.GLM4VoiceBeginAudio, models.GLM4VoiceEndAudio)
		system = glm4VoiceSpeechSystem
		fmt.Fprintf(os.Stderr, "%d speech tokens\n", len(codes))
	}
	prompt := glm4VoicePrompt(tk, system, user)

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
	rep, err := models.GenerateGLM4Voice(lm, prompt, models.GLM4VoiceGenOpts{
		MaxTokens: *maxTok, Audio0: models.GLM4VoiceAudio0,
		Stop:   []int64{models.GLM4VoiceUser, models.GLM4VoiceEndOfText, models.GLM4VoiceObservation},
		Sample: models.SampleOpts{Temperature: float32(*temp), TopP: float32(*topP), Rng: rng},
		OnText: func(id int64) error {
			fmt.Print(tk.Decode([]int32{int32(id)}))
			return nil
		},
	})
	if err != nil {
		return err
	}
	fmt.Println()
	lm = nil
	if len(rep.Speech) == 0 {
		return errors.New("the reply has no speech tokens")
	}
	fmt.Fprintf(os.Stderr, "%d text and %d speech tokens; loading %s …\n", len(rep.Text), len(rep.Speech), *decRepo)
	dec, err := models.LoadGLM4VoiceDecoder(*decRepo, d)
	if err != nil {
		return err
	}
	wav, err := dec.Synthesize(rep.Speech, *seed)
	if err != nil {
		return err
	}
	w, err := os.Create(*out)
	if err != nil {
		return err
	}
	if err := audio.WriteWAV16(w, wav, models.GLM4VoiceSampleRate); err != nil {
		w.Close()
		return err
	}
	if err := w.Close(); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s (%.1f s)\n", *out, float64(len(wav))/models.GLM4VoiceSampleRate)
	return nil
}

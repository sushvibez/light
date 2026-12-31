package cli

import (
	"fmt"
	"image"
	"math/rand/v2"
	"os"
	"slices"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tokenizer"
)

// omni25Request is one `light run -speak` turn on a Qwen2.5-Omni
// checkpoint (text replies without -speak go through the chat engine).
type omni25Request struct {
	repo, device, dtype string
	system, prompt      string
	images, audios      []string
	speak, speaker      string // speak: WAV path for the spoken reply
	maxTokens           int
	temp, topP          float64
	topK                int
	seed                uint64
}

// omni25Prompt is the processor's chat template for one user turn: the
// pictures, then the clips, then the text.
func omni25Prompt(system, prompt string, images, clips int) string {
	var b strings.Builder
	b.WriteString("<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n")
	for range images {
		b.WriteString("<|vision_bos|><|IMAGE|><|vision_eos|>")
	}
	for range clips {
		b.WriteString("<|audio_bos|><|AUDIO|><|audio_eos|>")
	}
	b.WriteString(prompt + "<|im_end|>\n<|im_start|>assistant\n")
	return b.String()
}

// runOmni25 answers one prompt with Qwen2.5-Omni and speaks the reply:
// the thinker's text (streamed), then the talker's codec tokens and
// token2wav into a 24 kHz WAV. The system prompt defaults to the
// release's, the one its voices were trained with.
func runOmni25(r omni25Request) error {
	dev, err := engine.PickDevice(r.device)
	if err != nil {
		return err
	}
	dt := dtype.BF16
	switch strings.ToLower(r.dtype) {
	case "f32":
		dt = dtype.F32
	case "", "bf16", "w16":
		if !device.IsCUDA(dev) {
			dt = dtype.F32 // F32 compute off CUDA
		}
	default:
		return fmt.Errorf("light run: Qwen2.5-Omni with -speak takes -dtype f32 or bf16, not %q", r.dtype)
	}
	tp, err := hub.Download(r.repo, "main", "tokenizer.json")
	if err != nil {
		return fmt.Errorf("qwen2.5-omni tokenizer: %w", err)
	}
	f, err := os.Open(tp)
	if err != nil {
		return err
	}
	tok, err := tokenizer.LoadBPE(f)
	f.Close()
	if err != nil {
		return fmt.Errorf("qwen2.5-omni tokenizer: %w", err)
	}
	var imgs []image.Image
	for _, p := range r.images {
		img, err := engine.LoadImage(p)
		if err != nil {
			return err
		}
		imgs = append(imgs, img)
	}
	var clips [][]float32
	for _, p := range r.audios {
		c, err := engine.LoadAudio(p)
		if err != nil {
			return err
		}
		clips = append(clips, c)
	}
	voices, err := models.LoadQwen25OmniSpeakers(r.repo)
	if err != nil {
		return err
	}
	names := make([]string, 0, len(voices))
	for n := range voices {
		names = append(names, n)
	}
	slices.Sort(names) // Chelsie, Ethan: Chelsie is the release's default
	spk := voices[names[0]]
	if r.speaker != "" {
		for _, n := range names {
			if strings.EqualFold(n, r.speaker) {
				spk = voices[n]
			}
		}
		if !strings.EqualFold(spk.Name, r.speaker) {
			return fmt.Errorf("light run: Qwen2.5-Omni has the voices %s, not %q", strings.Join(names, ", "), r.speaker)
		}
	}
	fmt.Fprintf(os.Stderr, "loading %s …\n", r.repo)
	m, err := models.LoadQwen25Omni(r.repo, dev, dt, models.Qwen25OmniLoadOpts{Speech: true, NoVision: len(imgs) == 0})
	if err != nil {
		return err
	}
	system := r.system
	if system == "" {
		system = models.Qwen25OmniSystem
	}
	var ids []int64
	for _, id := range tok.Encode(omni25Prompt(system, r.prompt, len(imgs), len(clips))) {
		ids = append(ids, int64(id))
	}
	in, err := m.ExpandPrompt(ids, clips, imgs)
	if err != nil {
		return err
	}
	so := models.SampleOpts{Temperature: float32(r.temp), TopK: r.topK, TopP: float32(r.topP)}
	if r.temp > 0 {
		seed := r.seed
		if seed == 0 {
			seed = rand.Uint64()
		}
		so.Rng = rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	}
	var gen []int32
	printed := ""
	text, err := m.Generate(in, models.Qwen25OmniGenOpts{MaxTokens: r.maxTokens, Sample: so, KeepStates: true,
		OnToken: func(id int64) bool {
			if slices.Contains(m.Cfg.EOS, id) {
				return true
			}
			gen = append(gen, int32(id))
			s := tok.Decode(gen)
			if strings.HasPrefix(s, printed) && !strings.HasSuffix(s, "\ufffd") {
				fmt.Print(s[len(printed):])
				printed = s
			}
			return true
		}})
	fmt.Println()
	if err != nil {
		return err
	}
	to := models.Qwen25OmniTalkOpts{Sample: models.Qwen25OmniTalkerDefaultSample()}
	to.Sample.Rng = so.Rng
	if r.temp == 0 {
		to.Sample = models.SampleOpts{}
	}
	wav, codes, err := m.Speak(in, text, spk, to, models.Qwen25OmniT2WOpts{Seed: r.seed})
	if err != nil {
		return err
	}
	rate := m.T2W.SampleRate
	if err := writeWAVAt(r.speak, wav, rate); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "[%s: %d codec tokens, %.1f s of speech: %s]\n", spk.Name, len(codes), float64(len(wav))/float64(rate), r.speak)
	return nil
}

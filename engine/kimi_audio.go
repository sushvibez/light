package engine

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tokenizer"
)

// KimiAudio is a loaded Kimi-Audio (moonshotai/Kimi-Audio-7B-Instruct):
// speech recognition, questions about audio and spoken answers. Detok is
// set when it was loaded for speech output.
type KimiAudio struct {
	Model    *models.KimiAudio
	Detok    *models.KimiDetokenizer
	Tok      *tokenizer.BPE
	LoadTime time.Duration
}

// kimiAudioPattern is tokenization_kimia.py's pat_str.
const kimiAudioPattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

// kimiAudioSpecials are tokenization_kimia.py's special tokens in id order
// after the tiktoken ranks: the named ones, then reserved tokens up to 421.
func kimiAudioSpecials(base int32) map[string]int32 {
	r := func(i int) string { return fmt.Sprintf("<|reserved_token_%d|>", i) }
	names := []string{"[BOS]", "[EOS]", "<|im_msg_end|>", "<|im_user_msg_start|>", "<|im_assistant_msg_start|>",
		r(0), r(1), r(2), r(3), "[EOT]", r(4), r(5), r(6), r(7), r(8), r(9), r(10), r(11),
		"<|im_media_begin|>", r(12), "<|im_media_end|>", r(13), r(14), "<|im_kimia_text_blank|>", "<|im_kimia_text_eos|>",
		r(15), r(16), "<|im_kimia_user_msg_start|>", "<|im_kimia_assistant_msg_start|>", r(17), r(18), r(19),
		"<|im_kimia_speech_ct_id|>", "<|im_kimia_speech_ctd_id|>"}
	for i := 20; len(names) < 421; i++ {
		names = append(names, r(i))
	}
	out := make(map[string]int32, len(names))
	for i, n := range names {
		out[n] = base + int32(i)
	}
	return out
}

// loadKimiAudioTokenizer reads tiktoken.model with the special tokens
// after its base ranks (num_base_tokens of config.json).
func loadKimiAudioTokenizer(path string, base int32) (*tokenizer.BPE, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return tokenizer.LoadTiktoken(f, kimiAudioPattern, kimiAudioSpecials(base))
}

// IsKimiAudio reports whether repo (a Hub id or a local folder) is a
// Kimi-Audio checkpoint: its config.json names MoonshotKimiaForCausalLM.
// A Hub id is only looked up when it names Kimi-Audio.
func IsKimiAudio(repo string) bool {
	path := filepath.Join(repo, "config.json")
	if _, err := os.Stat(path); err != nil {
		if !strings.Contains(strings.ToLower(repo), "kimi-audio") {
			return false
		}
		if path, err = hub.Download(repo, "main", "config.json"); err != nil {
			return false
		}
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	var c struct {
		Architectures []string `json:"architectures"`
	}
	return json.Unmarshal(raw, &c) == nil && slices.Contains(c.Architectures, "MoonshotKimiaForCausalLM")
}

// LoadKimiAudio loads the model, its speech tokenizer (THUDM/
// glm-4-voice-tokenizer) and the text tokenizer; with speech, also the
// detokenizer and vocoder. Spec.DType picks the decoder precision (bf16
// default, f32); the audio encoders run at F32.
func LoadKimiAudio(spec Spec, speech bool) (*KimiAudio, error) {
	t0 := time.Now()
	dev, err := pickDevice(spec.Device)
	if err != nil {
		return nil, err
	}
	dt := dtype.BF16
	if strings.EqualFold(spec.DType, "f32") {
		dt = dtype.F32
	}
	k := &KimiAudio{}
	if k.Model, err = models.LoadKimiAudioFromHF(spec.Repo, models.KimiAudioTokenizerRepo, dev, dt); err != nil {
		return nil, err
	}
	tp, err := hub.Download(spec.Repo, "main", "tiktoken.model")
	if err != nil {
		return nil, err
	}
	if k.Tok, err = loadKimiAudioTokenizer(tp, int32(k.Model.Cfg.NumBaseTokens)); err != nil {
		return nil, err
	}
	if speech {
		if k.Detok, err = models.LoadKimiDetokenizerFromHF(spec.Repo, dev); err != nil {
			return nil, err
		}
	}
	k.LoadTime = time.Since(t0)
	return k, nil
}

// KimiAudioReply is one answer: the text, and for a spoken answer the
// 24 kHz speech.
type KimiAudioReply struct {
	Text       string
	Speech     []float32
	SpeechRate int
	Tokens     int
	Elapsed    time.Duration
}

// KimiAudioOpts are the sampling settings (the release's defaults: text
// greedy, audio temperature 0.8 with top-k 10).
type KimiAudioOpts struct {
	MaxTokens        int
	TextTemperature  float64
	TextTopK         int
	AudioTemperature float64
	AudioTopK        int
	Seed             int64
	OnText           func(delta string)
}

// Reply answers one user turn: the optional text instruction (for
// recognition, e.g. "Please transcribe the audio.") followed by the audio
// (mono samples at rate). With speech the answer is spoken as well
// (needs Detok).
func (k *KimiAudio) Reply(instruction string, samples []float32, rate int, speech bool, o KimiAudioOpts) (*KimiAudioReply, error) {
	t0 := time.Now()
	if speech && k.Detok == nil {
		return nil, fmt.Errorf("kimi-audio: loaded without the detokenizer")
	}
	s16, err := audio.Resample(samples, rate, audio.WhisperSampleRate)
	if err != nil {
		return nil, err
	}
	clip, err := k.Model.EncodeAudio(s16)
	if err != nil {
		return nil, err
	}
	var msgs []models.KimiAudioMessage
	if strings.TrimSpace(instruction) != "" {
		msgs = append(msgs, models.KimiAudioMessage{Role: "user", Text: kimiInt64(k.Tok.EncodePlain(instruction))})
	}
	msgs = append(msgs, models.KimiAudioMessage{Role: "user", Audio: &clip})
	output := "text"
	if speech {
		output = "both"
	}
	p, err := k.Model.Prompt(msgs, output)
	if err != nil {
		return nil, err
	}
	var shown []int64
	gen := models.KimiAudioGenerateOptions{Output: output, MaxNewTokens: o.MaxTokens, Seed: o.Seed,
		TextTemperature: o.TextTemperature, TextTopK: o.TextTopK, AudioTemperature: o.AudioTemperature, AudioTopK: o.AudioTopK}
	if o.OnText != nil {
		prev := ""
		gen.OnText = func(id int64) {
			if id >= k.Model.Cfg.TokenOffset {
				return
			}
			shown = append(shown, id)
			s := k.Tok.Decode(toInt32(shown))
			if strings.HasPrefix(s, prev) && !strings.HasSuffix(s, "�") {
				o.OnText(s[len(prev):])
				prev = s
			}
		}
	}
	audioToks, textToks, err := k.Model.Generate(p, gen)
	if err != nil {
		return nil, err
	}
	codes, text := k.Model.SplitOutput(audioToks, textToks)
	r := &KimiAudioReply{Text: k.Tok.Decode(toInt32(text)), Tokens: len(textToks)}
	if speech {
		if r.Speech, err = k.Detok.Detokenize(codes); err != nil {
			return nil, err
		}
		r.SpeechRate = 24000
	}
	r.Elapsed = time.Since(t0)
	return r, nil
}

func kimiInt64(ids []int32) []int64 {
	out := make([]int64, len(ids))
	for i, v := range ids {
		out[i] = int64(v)
	}
	return out
}

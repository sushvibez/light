package models

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"unicode/utf8"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// VeenaRepo is Maya Research's Veena (Apache 2.0): Hindi and English TTS
// from a Llama-3.2-3B decoder that writes SNAC 24 kHz codes.
const VeenaRepo = "maya-research/Veena"

// VeenaSpeakers are the voices the model card lists (the tokenizer also
// has <spk_apsara>, <spk_charu>, <spk_ishana>, <spk_kyra>, <spk_mohini>,
// <spk_varun>, <spk_soumya>).
var VeenaSpeakers = []string{"kavya", "agastya", "maitri", "vinaya"}

// VeenaTokens is the token contract of an Orpheus-style SNAC TTS decoder
// (Veena's model card): control tokens sit just above the text vocabulary
// and each SNAC frame is 7 tokens, token i of a frame in its own band
// AudioOffset + i·CodebookSize + code. The 7 tokens map to SNAC's three
// levels as [l0, l1a, l2a, l2b, l1b, l2c, l2d].
type VeenaTokens struct {
	StartOfSpeech, EndOfSpeech int64
	StartOfHuman, EndOfHuman   int64
	StartOfAI, EndOfAI         int64
	AudioOffset                int64
	CodebookSize               int64
}

// VeenaTokensFor lays the contract out above a text vocabulary of
// textVocab ids (Llama 3: 128256) with codebooks of codebook entries.
func VeenaTokensFor(textVocab, codebook int64) VeenaTokens {
	return VeenaTokens{
		StartOfSpeech: textVocab + 1, EndOfSpeech: textVocab + 2,
		StartOfHuman: textVocab + 3, EndOfHuman: textVocab + 4,
		StartOfAI: textVocab + 5, EndOfAI: textVocab + 6,
		AudioOffset: textVocab + 10, CodebookSize: codebook,
	}
}

// DefaultVeenaTokens is Veena's contract (START_OF_SPEECH 128257 ...,
// AUDIO_CODE_BASE_OFFSET 128266, 4096-entry codebooks).
var DefaultVeenaTokens = VeenaTokensFor(128256, 4096)

// Prompt wraps the tokenized "<spk_NAME> text" as the card does:
// [START_OF_HUMAN] text [END_OF_HUMAN] [START_OF_AI] [START_OF_SPEECH].
func (v VeenaTokens) Prompt(text []int64) []int64 {
	p := append([]int64{v.StartOfHuman}, text...)
	return append(p, v.EndOfHuman, v.StartOfAI, v.StartOfSpeech)
}

// IsAudio reports whether a token is one of the 7·CodebookSize code tokens.
func (v VeenaTokens) IsAudio(t int64) bool {
	return t >= v.AudioOffset && t < v.AudioOffset+7*v.CodebookSize
}

// veenaLevel maps a frame's token position to its SNAC level.
var veenaLevel = [7]int{0, 1, 2, 2, 1, 2, 2}

// SNACCodes de-interleaves a reply into SNAC codes (levels 0, 1, 2 with
// 1, 2 and 4 codes per frame), as decode_snac_tokens: tokens outside the
// audio bands are dropped and position i of each frame is taken from band
// i. The card gives up on a reply whose audio tokens do not fill whole
// frames; here the partial last frame is dropped instead. A code from
// the wrong band (a value outside the codebook) is an error, as there.
func (v VeenaTokens) SNACCodes(reply []int64) ([][]int, error) {
	var audio []int64
	for _, t := range reply {
		if v.IsAudio(t) {
			audio = append(audio, t)
		}
	}
	audio = audio[:len(audio)/7*7]
	if len(audio) == 0 {
		return nil, fmt.Errorf("veena: no audio tokens in the reply")
	}
	codes := make([][]int, 3)
	for f := 0; f < len(audio); f += 7 {
		for i := range 7 {
			c := audio[f+i] - v.AudioOffset - int64(i)*v.CodebookSize
			if c < 0 || c >= v.CodebookSize {
				return nil, fmt.Errorf("veena: frame %d token %d (%d) is outside its codebook band", f/7, i, audio[f+i])
			}
			lv := veenaLevel[i]
			codes[lv] = append(codes[lv], int(c))
		}
	}
	return codes, nil
}

// VeenaMaxTokens is the card's reply budget for a text:
// min(int(len(text)·1.3)·7 + 21, 700), len counting code points.
func VeenaMaxTokens(text string) int {
	return min(int(float64(utf8.RuneCountInString(text))*1.3)*7+21, 700)
}

// VeenaOptions controls generation.
type VeenaOptions struct {
	MaxTokens         int        // 0: VeenaMaxTokens of the text
	Sample            SampleOpts // the card: temperature 0.4, top_p 0.9
	RepetitionPenalty float32    // the card: 1.05 (0 or 1: none)
}

// GenerateVeena continues a prompt (VeenaTokens.Prompt) until END_OF_SPEECH
// or END_OF_AI and returns the reply without the stop token. The
// repetition penalty is transformers': every id already in the sequence
// has its logit divided by the penalty (multiplied when negative) before
// temperature and top-p.
func GenerateVeena(m *Llama, v VeenaTokens, prompt []int64, o VeenaOptions) ([]int64, error) {
	return generateUntil(m, prompt, func(t int64) bool { return t == v.EndOfSpeech || t == v.EndOfAI }, o)
}

// generateUntil continues a prompt until stop accepts a token (left out of
// the reply) or o.MaxTokens tokens, with transformers' repetition penalty.
func generateUntil(m *Llama, prompt []int64, stop func(int64) bool, o VeenaOptions) ([]int64, error) {
	if o.MaxTokens <= 0 {
		return nil, fmt.Errorf("generate: MaxTokens must be positive")
	}
	dev := m.scaleDev
	cache := NewKVCache(m.NumLayers())
	logits, err := Prefill(m, prompt, cache, dev)
	if err != nil {
		return nil, err
	}
	seen := map[int64]bool{}
	for _, t := range prompt {
		seen[t] = true
	}
	V := m.VocabSize()
	var reply []int64
	for len(reply) < o.MaxTokens {
		row, err := kHost(logits)
		if err != nil {
			return nil, err
		}
		row = row[:V]
		if p := o.RepetitionPenalty; p != 0 && p != 1 {
			for t := range seen {
				if t >= 0 && int(t) < V {
					if row[t] < 0 {
						row[t] *= p
					} else {
						row[t] /= p
					}
				}
			}
		}
		next := int64(SampleLogits(row, o.Sample))
		if stop(next) {
			break
		}
		reply = append(reply, next)
		seen[next] = true
		x, err := tensor.New([]int64{next}, []int{1, 1}, dev)
		if err != nil {
			return nil, err
		}
		if logits, err = m.ForwardWithCache(x, cache); err != nil {
			return nil, err
		}
	}
	return reply, nil
}

// Veena is a loaded Veena checkpoint with its tokenizer and SNAC codec.
type Veena struct {
	LM     *Llama
	Tok    tokenizer.Tokenizer
	SNAC   *SNAC
	Tokens VeenaTokens
}

// IsVeenaRepo reports whether repo looks like an Orpheus-style SNAC TTS
// Llama with Veena's speaker tokens: config.json model_type llama with
// room for the 7 SNAC bands, and <spk_...> tokens in tokenizer_config.json.
func IsVeenaRepo(repo string) bool {
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return false
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return false
	}
	var head struct {
		ModelType string `json:"model_type"`
		Vocab     int64  `json:"vocab_size"`
	}
	if json.Unmarshal(raw, &head) != nil || head.ModelType != "llama" {
		return false
	}
	if head.Vocab < DefaultVeenaTokens.AudioOffset+7*DefaultVeenaTokens.CodebookSize {
		return false
	}
	p, err = repoFile(repo, "tokenizer_config.json")
	if err != nil {
		return false
	}
	raw, err = os.ReadFile(p)
	return err == nil && strings.Contains(string(raw), "<spk_")
}

// LoadVeena loads the decoder (weightDT F32 or BF16), its tokenizer and
// the SNAC codec (snacRepo "" is SNACRepo).
func LoadVeena(repo, snacRepo string, dev device.Device, weightDT dtype.DType) (*Veena, error) {
	if snacRepo == "" {
		snacRepo = SNACRepo
	}
	lm, err := LoadCausalLMFromHF(repo, dev, weightDT)
	if err != nil {
		return nil, err
	}
	codec, err := LoadSNAC(snacRepo, dev)
	if err != nil {
		return nil, err
	}
	return NewVeena(repo, lm, codec)
}

// NewVeena pairs a loaded decoder and codec with repo's tokenizer.
func NewVeena(repo string, lm *Llama, codec *SNAC) (*Veena, error) {
	tp, err := repoFile(repo, "tokenizer.json")
	if err != nil {
		return nil, err
	}
	if _, err := repoFile(repo, "tokenizer_config.json"); err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(tp)
	if err != nil {
		return nil, err
	}
	if tok.TokenToID("<spk_kavya>") < 0 {
		return nil, fmt.Errorf("veena: %s's tokenizer has no speaker tokens", repo)
	}
	return &Veena{LM: lm, Tok: tok, SNAC: codec, Tokens: DefaultVeenaTokens}, nil
}

// PromptIDs tokenizes "<spk_NAME> text" without special tokens.
func (v *Veena) PromptIDs(text, speaker string) []int64 {
	ids := v.Tok.Encode("<spk_" + speaker + "> " + text)
	out := make([]int64, len(ids))
	for i, id := range ids {
		out[i] = int64(id)
	}
	return out
}

// Speak synthesizes one utterance at 24 kHz. o.MaxTokens 0 uses the
// card's budget for the text; noise feeds SNAC's noise blocks (nil: a
// fixed seed).
func (v *Veena) Speak(text, speaker string, o VeenaOptions, noise SNACNoise) ([]float32, error) {
	if o.MaxTokens == 0 {
		o.MaxTokens = VeenaMaxTokens(text)
	}
	reply, err := GenerateVeena(v.LM, v.Tokens, v.Tokens.Prompt(v.PromptIDs(text, speaker)), o)
	if err != nil {
		return nil, err
	}
	codes, err := v.Tokens.SNACCodes(reply)
	if err != nil {
		return nil, err
	}
	audio, err := v.SNAC.Decode(codes, noise)
	if err != nil {
		return nil, err
	}
	for i, x := range audio { // the card clamps to [-1, 1]
		audio[i] = min(max(x, -1), 1)
	}
	return audio, nil
}

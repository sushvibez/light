package models

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// IndicSpeakRepo is Bodhan AI's indic-speak (Indic Open Model License,
// gated): a Llama-3.2-3B decoder writing SNAC 24 kHz codes for 22 Indian
// languages and English, decoded by SNAC's quantizer and a fine-tuned
// Vocos instead of SNAC's decoder.
const IndicSpeakRepo = "bodhan-ai/indic-speak"

// IndicSpeakTokens is indic-speak's token contract (inference.py and
// token_contract.md): the prompt's special tokens and the SNAC audio band,
// 7 tokens per frame, position i of a frame at AudioOffset + i·CodebookSize
// + code ([c0, c1a, c2a, c2b, c1b, c2c, c2d]).
type IndicSpeakTokens struct {
	BOS, EOT, EOS             int64 // <|begin_of_text|>, <|eot_id|>, <|end_of_text|> (the second stop token)
	StartOfHuman, EndOfHuman  int64
	StartOfAI, StartOfSpeech  int64
	EndOfSpeech               int64
	SpeakerOpen, SpeakerClose int64 // <|speaker> <speaker|>
	StyleOpen, StyleClose     int64 // <|style> <style|>
	AudioOffset, CodebookSize int64 // <|snac_0|>, 4096
}

// IndicSpeakTokensFrom looks the contract's tokens up by name, as
// inference.py does (convert_tokens_to_ids).
func IndicSpeakTokensFrom(id func(string) int64, eos int64, codebook int64) (IndicSpeakTokens, error) {
	v := IndicSpeakTokens{EOS: eos, CodebookSize: codebook}
	for _, x := range []struct {
		dst  *int64
		name string
	}{{&v.BOS, "<|begin_of_text|>"}, {&v.EOT, "<|eot_id|>"}, {&v.StartOfHuman, "<|start_of_human|>"},
		{&v.EndOfHuman, "<|end_of_human|>"}, {&v.StartOfAI, "<|start_of_ai|>"}, {&v.StartOfSpeech, "<|start_of_speech|>"},
		{&v.EndOfSpeech, "<|end_of_speech|>"}, {&v.SpeakerOpen, "<|speaker>"}, {&v.SpeakerClose, "<speaker|>"},
		{&v.StyleOpen, "<|style>"}, {&v.StyleClose, "<style|>"}, {&v.AudioOffset, "<|snac_0|>"}} {
		if *x.dst = id(x.name); *x.dst < 0 {
			return v, fmt.Errorf("indic-speak: the tokenizer has no %s", x.name)
		}
	}
	return v, nil
}

// Prompt is inference.py's build_prompt: enc encodes a string without
// special tokens.
//
//	<|start_of_human|> <|begin_of_text|> [<|speaker>NAME<speaker|>]
//	[\n <|style>LABEL<style|>] [\n] TEXT <|eot_id|> <|end_of_human|>
//	<|start_of_ai|> <|start_of_speech|>
func (v IndicSpeakTokens) Prompt(enc func(string) []int64, text, speaker, style string) []int64 {
	nl := enc("\n")
	var blocks [][]int64
	if s := strings.TrimSpace(speaker); s != "" {
		blocks = append(blocks, append(append([]int64{v.SpeakerOpen}, enc(s)...), v.SpeakerClose))
	}
	if s := strings.TrimSpace(style); s != "" {
		blocks = append(blocks, append(append([]int64{v.StyleOpen}, enc(s)...), v.StyleClose))
	}
	p := []int64{v.StartOfHuman, v.BOS}
	for i, b := range blocks {
		if i > 0 {
			p = append(p, nl...)
		}
		p = append(p, b...)
	}
	if len(blocks) > 0 {
		p = append(p, nl...)
	}
	p = append(p, enc(text)...)
	return append(p, v.EOT, v.EndOfHuman, v.StartOfAI, v.StartOfSpeech)
}

// IsAudio reports whether t is one of the 7·CodebookSize code tokens.
func (v IndicSpeakTokens) IsAudio(t int64) bool {
	return t >= v.AudioOffset && t < v.AudioOffset+7*v.CodebookSize
}

// SNACCodes is inference.py's ids_to_codes: the audio tokens up to the
// first other token, whole frames only, frames with a code outside its
// band dropped, de-interleaved into SNAC's three levels.
func (v IndicSpeakTokens) SNACCodes(reply []int64) ([][]int, error) {
	n := 0
	for n < len(reply) && v.IsAudio(reply[n]) {
		n++
	}
	if n/7 == 0 {
		return nil, fmt.Errorf("indic-speak: the model emitted no complete SNAC frame")
	}
	codes := make([][]int, 3)
	for f := 0; f+7 <= n; f += 7 {
		var c [7]int64
		ok := true
		for i := range 7 {
			c[i] = reply[f+i] - v.AudioOffset - int64(i)*v.CodebookSize
			ok = ok && c[i] >= 0 && c[i] < v.CodebookSize
		}
		if !ok {
			continue
		}
		codes[0] = append(codes[0], int(c[0]))
		codes[1] = append(codes[1], int(c[1]), int(c[4]))
		codes[2] = append(codes[2], int(c[2]), int(c[3]), int(c[5]), int(c[6]))
	}
	if len(codes[0]) == 0 {
		return nil, fmt.Errorf("indic-speak: no in-range SNAC frame")
	}
	return codes, nil
}

// GenerateIndicSpeak continues a prompt until <|end_of_speech|> or
// <|end_of_text|> (inference.py's eos_token_id) and returns the reply
// without the stop token.
func GenerateIndicSpeak(m *Llama, v IndicSpeakTokens, prompt []int64, o VeenaOptions) ([]int64, error) {
	return generateUntil(m, prompt, func(t int64) bool { return t == v.EndOfSpeech || t == v.EOS }, o)
}

// IndicSpeakMaxTokens is inference.py's default reply budget (about 30 s
// at 82 tokens a second).
const IndicSpeakMaxTokens = 2520

// ---------------------------------------------------------------------------
// The Vocos decoder on SNAC latents (vocos/model.py)

// SNACVocos is indic-speak's VocosDecoder: SNAC's latent z_q (latent_dim,
// T) through a stem convolution, ConvNeXt blocks at the latent rate,
// nearest upsampling by Upsample, a convolution, more ConvNeXt blocks, a
// LayerNorm and an iSTFT head (one frame replicate-padded, magnitude
// exp(min(x, 6)), centred torch.istft): 512·T samples at 24 kHz.
type SNACVocos struct {
	Upsample, NFFT, Hop int
	dev                 device.Device

	stem, up  *kConv
	pre, post []*vocosBlock
	final     *kLN
	out       *kLinear
}

// readIndicSpeakVocosYAML reads the model: section of vocos/config.yaml
// (upsample, hop, head_type, noise_inject).
func readIndicSpeakVocosYAML(path string) (map[string]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	out := map[string]string{}
	in := false
	sc := bufio.NewScanner(bytes.NewReader(raw))
	for sc.Scan() {
		line := sc.Text()
		if strings.TrimSpace(line) == "" {
			continue
		}
		if !strings.HasPrefix(line, " ") {
			in = strings.TrimSpace(line) == "model:"
			continue
		}
		if k, v, ok := strings.Cut(strings.TrimSpace(line), ":"); in && ok {
			out[k] = strings.TrimSpace(v)
		}
	}
	return out, sc.Err()
}

// LoadSNACVocos loads vocos/best.pt (the EMA weights, else the live ones)
// with the sizes in its weights and vocos/config.yaml's model section.
func LoadSNACVocos(ckpt, configYAML string, dev device.Device) (*SNACVocos, error) {
	hf, err := pth.Load(ckpt, "ema", device.CPU())
	if err != nil {
		if hf, err = pth.Load(ckpt, "vocos", device.CPU()); err != nil {
			return nil, err
		}
	}
	for k := range hf {
		switch {
		case strings.HasPrefix(k, "head.model."):
			return nil, fmt.Errorf("indic-speak vocos: the time-domain head is not supported (iSTFT only)")
		case strings.HasPrefix(k, "noise_post.") || strings.HasPrefix(k, "noise_head."):
			return nil, fmt.Errorf("indic-speak vocos: noise injection is not supported")
		}
	}
	l := &kokoroLoader{hf: hf, dev: dev}
	d := &SNACVocos{dev: dev}
	if d.stem, err = l.conv("stem.", 1, 3, 1); err != nil {
		return nil, err
	}
	if d.up, err = l.conv("up_conv.", 1, 3, 1); err != nil {
		return nil, err
	}
	blocks := func(p string) ([]*vocosBlock, error) {
		var out []*vocosBlock
		for i := 0; l.has(p + strconv.Itoa(i) + ".dwconv.weight"); i++ {
			q := p + strconv.Itoa(i) + "."
			b := &vocosBlock{}
			var err error
			if b.dw, err = l.dwConv(q+"dwconv.", 3, 1); err != nil {
				return nil, err
			}
			if b.norm, err = l.ln(q+"norm.", "weight", "bias", 1e-6); err != nil {
				return nil, err
			}
			if b.pw1, err = l.linear(q + "pwconv1."); err != nil {
				return nil, err
			}
			if b.pw2, err = l.linear(q + "pwconv2."); err != nil {
				return nil, err
			}
			if b.gamma, err = l.tensor(q + "gamma"); err != nil {
				return nil, err
			}
			out = append(out, b)
		}
		return out, nil
	}
	if d.pre, err = blocks("pre."); err != nil {
		return nil, err
	}
	if d.post, err = blocks("post."); err != nil {
		return nil, err
	}
	if d.final, err = l.ln("final_norm.", "weight", "bias", 1e-6); err != nil {
		return nil, err
	}
	if d.out, err = l.linear("head.out."); err != nil {
		return nil, err
	}
	d.NFFT = d.out.wt.Dim(1) - 2
	cfg := map[string]string{}
	if configYAML != "" {
		if cfg, err = readIndicSpeakVocosYAML(configYAML); err != nil {
			return nil, err
		}
	}
	if v := cfg["head_type"]; v != "" && v != "istft" {
		return nil, fmt.Errorf("indic-speak vocos: head_type %s is not supported (istft)", v)
	}
	if n, err := strconv.Atoi(cfg["hop"]); err == nil {
		d.Hop = n
	} else {
		d.Hop = d.NFFT / 4
	}
	if n, err := strconv.Atoi(cfg["upsample"]); err == nil {
		d.Upsample = n
	} else {
		d.Upsample = 512 / d.Hop
	}
	if d.Upsample*d.Hop != 512 {
		return nil, fmt.Errorf("indic-speak vocos: upsample %d x hop %d is not SNAC's 512 samples per latent step", d.Upsample, d.Hop)
	}
	return d, nil
}

// Decode turns a latent (1, latent_dim, T) into 512·T samples.
func (d *SNACVocos) Decode(z *tensor.Tensor) ([]float32, error) {
	x, err := d.stem.forward(z) // (1, D, T)
	if err != nil {
		return nil, err
	}
	D, T := x.Dim(1), x.Dim(2)
	h, err := transposeC(x)
	if err != nil {
		return nil, err
	}
	if h, err = h.Reshape(T, D); err != nil {
		return nil, err
	}
	for _, b := range d.pre {
		if h, err = b.forward(h); err != nil {
			return nil, err
		}
	}
	// repeat_interleave along time: (T, D) -> (T, U·D) -> (T·U, D).
	reps := make([]*tensor.Tensor, d.Upsample)
	for i := range reps {
		reps[i] = h
	}
	if h, err = ops.Concat(reps, 1); err != nil {
		return nil, err
	}
	T *= d.Upsample
	if h, err = h.Reshape(T, D); err != nil {
		return nil, err
	}
	c, err := transposeC(h)
	if err != nil {
		return nil, err
	}
	if c, err = c.Reshape(1, D, T); err != nil {
		return nil, err
	}
	if c, err = d.up.forward(c); err != nil {
		return nil, err
	}
	if h, err = transposeC(c); err != nil {
		return nil, err
	}
	if h, err = h.Reshape(T, D); err != nil {
		return nil, err
	}
	for _, b := range d.post {
		if h, err = b.forward(h); err != nil {
			return nil, err
		}
	}
	if h, err = d.final.forward(h); err != nil {
		return nil, err
	}
	last, err := h.Narrow(0, T-1, 1)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Concat([]*tensor.Tensor{h, last}, 0); err != nil { // F.pad(·, (0, 1), "replicate")
		return nil, err
	}
	y, err := d.out.forward(h) // (T+1, n_fft+2)
	if err != nil {
		return nil, err
	}
	spec, err := kHost(y)
	if err != nil {
		return nil, err
	}
	out := istftMag(spec, T+1, d.NFFT, d.Hop, true, func(v float32) float64 {
		return float64(float32(math.Exp(float64(min(v, 6)))))
	})
	for i, v := range out {
		if math.IsNaN(float64(v)) {
			return nil, fmt.Errorf("indic-speak vocos: NaN at sample %d", i)
		}
	}
	return out, nil
}

// ---------------------------------------------------------------------------
// The model

// IndicSpeak is a loaded indic-speak checkpoint: the decoder, its
// tokenizer, SNAC (its quantizer) and the Vocos decoder.
type IndicSpeak struct {
	LM     *Llama
	Tok    tokenizer.Tokenizer
	SNAC   *SNAC
	Vocos  *SNACVocos
	Tokens IndicSpeakTokens
}

// IsIndicSpeakRepo reports whether repo looks like indic-speak: a llama
// config.json with room for the SNAC band and a vocos/config.yaml.
func IsIndicSpeakRepo(repo string) bool {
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
	if json.Unmarshal(raw, &head) != nil || head.ModelType != "llama" || head.Vocab < 128266+7*4096 {
		return false
	}
	_, err = repoFile(repo, "vocos/config.yaml")
	return err == nil
}

// LoadIndicSpeak loads the decoder (weightDT F32 or BF16), its tokenizer,
// SNAC (snacRepo "" is SNACRepo) and vocos/best.pt.
func LoadIndicSpeak(repo, snacRepo string, dev device.Device, weightDT dtype.DType) (*IndicSpeak, error) {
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
	return NewIndicSpeak(repo, lm, codec, dev)
}

// NewIndicSpeak pairs a loaded decoder and SNAC with repo's tokenizer and
// Vocos.
func NewIndicSpeak(repo string, lm *Llama, codec *SNAC, dev device.Device) (*IndicSpeak, error) {
	tp, err := repoFile(repo, "tokenizer.json")
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(tp)
	if err != nil {
		return nil, err
	}
	eos := int64(tok.TokenToID("<|end_of_text|>"))
	v, err := IndicSpeakTokensFrom(func(s string) int64 { return int64(tok.TokenToID(s)) }, eos, int64(codec.Cfg.CodebookSize))
	if err != nil {
		return nil, err
	}
	ck, err := repoFile(repo, "vocos/best.pt")
	if err != nil {
		return nil, err
	}
	yaml, _ := repoFile(repo, "vocos/config.yaml")
	voc, err := LoadSNACVocos(ck, yaml, dev)
	if err != nil {
		return nil, err
	}
	return &IndicSpeak{LM: lm, Tok: tok, SNAC: codec, Vocos: voc, Tokens: v}, nil
}

// Encode tokenizes s without special tokens.
func (s *IndicSpeak) Encode(text string) []int64 {
	ids := s.Tok.Encode(text)
	out := make([]int64, len(ids))
	for i, id := range ids {
		out[i] = int64(id)
	}
	return out
}

// PromptIDs is build_prompt with the model's tokenizer.
func (s *IndicSpeak) PromptIDs(text, speaker, style string) []int64 {
	return s.Tokens.Prompt(s.Encode, text, speaker, style)
}

// Decode turns a reply into 24 kHz samples: ids_to_codes, SNAC's
// from_codes, the Vocos, clamped to [-1, 1].
func (s *IndicSpeak) Decode(reply []int64) ([]float32, error) {
	codes, err := s.Tokens.SNACCodes(reply)
	if err != nil {
		return nil, err
	}
	z, err := s.SNAC.FromCodes(codes)
	if err != nil {
		return nil, err
	}
	a, err := s.Vocos.Decode(z)
	if err != nil {
		return nil, err
	}
	for i, x := range a {
		a[i] = min(max(x, -1), 1)
	}
	return a, nil
}

// Speak synthesizes one utterance at 24 kHz (o.MaxTokens 0:
// IndicSpeakMaxTokens).
func (s *IndicSpeak) Speak(text, speaker, style string, o VeenaOptions) ([]float32, error) {
	if o.MaxTokens == 0 {
		o.MaxTokens = IndicSpeakMaxTokens
	}
	reply, err := GenerateIndicSpeak(s.LM, s.Tokens, s.PromptIDs(text, speaker, style), o)
	if err != nil {
		return nil, err
	}
	return s.Decode(reply)
}

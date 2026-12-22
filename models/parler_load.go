package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// ParlerRepo is Indic Parler-TTS (AI4Bharat, Apache-2.0; gated: accept its
// terms on the Hub once).
const ParlerRepo = "ai4bharat/indic-parler-tts"

// repoFile returns the local path of a repo file (a folder is read in
// place).
func repoFile(repo, name string) (string, error) {
	if isLocalDir(repo) {
		p := filepath.Join(repo, name)
		if _, err := os.Stat(p); err != nil {
			return "", err
		}
		return p, nil
	}
	return hub.Download(repo, "main", name)
}

// ReadParlerConfig reads a repo's config.json; ok is false when it is not
// a Parler-TTS checkpoint.
func ReadParlerConfig(repo string) (cfg ParlerConfig, ok bool, err error) {
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return cfg, false, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return cfg, false, err
	}
	var head struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &head); err != nil {
		return cfg, false, fmt.Errorf("parler: %s: %w", p, err)
	}
	if head.ModelType != "parler_tts" {
		return cfg, false, nil
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, false, fmt.Errorf("parler: %s: %w", p, err)
	}
	return cfg, true, nil
}

// IsParlerRepo reports whether repo (a Hub repo or a folder) holds a
// Parler-TTS checkpoint, reading only its config.json.
func IsParlerRepo(repo string) bool {
	_, ok, err := ReadParlerConfig(repo)
	return err == nil && ok
}

// LoadParlerFromHF loads a Parler-TTS checkpoint (config.json,
// generation_config.json, model.safetensors) from a Hub repo or a folder,
// in F32.
func LoadParlerFromHF(repo string, dev device.Device) (*Parler, error) {
	cfg, ok, err := ReadParlerConfig(repo)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("parler: %s is not a Parler-TTS checkpoint (model_type parler_tts)", repo)
	}
	d := cfg.Decoder
	switch {
	case d.RopeEmbeddings:
		return nil, fmt.Errorf("parler: rotary position embeddings are not supported (sinusoidal only)")
	case cfg.PromptCrossAttention:
		return nil, fmt.Errorf("parler: prompt_cross_attention is not supported")
	case d.NumKVHeads != 0 && d.NumKVHeads != d.NumHeads, d.NumCrossKVHeads != 0 && d.NumCrossKVHeads != d.NumHeads:
		return nil, fmt.Errorf("parler: grouped key / value heads are not supported")
	case d.Activation != "" && d.Activation != "gelu":
		return nil, fmt.Errorf("parler: activation %q not supported (gelu)", d.Activation)
	case d.NumHeads == 0 || d.HiddenSize%d.NumHeads != 0:
		return nil, fmt.Errorf("parler: bad decoder config %+v", d)
	}
	hf, err := loadCheckpointTensors(repo)
	if err != nil {
		return nil, err
	}
	m, err := buildParler(cfg, hf, dev)
	if err != nil {
		return nil, err
	}
	m.MaxLength, m.Temperature, m.TopK = 2610, 1, 50
	if p, err := repoFile(repo, "generation_config.json"); err == nil {
		var g struct {
			MaxLength   int      `json:"max_length"`
			Temperature *float64 `json:"temperature"`
			TopK        *int     `json:"top_k"`
		}
		if raw, err := os.ReadFile(p); err == nil && json.Unmarshal(raw, &g) == nil {
			if g.MaxLength > 0 {
				m.MaxLength = g.MaxLength
			}
			if g.Temperature != nil {
				m.Temperature = *g.Temperature
			}
			if g.TopK != nil {
				m.TopK = *g.TopK
			}
		}
	}
	return m, nil
}

func parlerHost(hf map[string]*tensor.Tensor, name string) ([]float32, []int, error) {
	t, ok := hf[name]
	if !ok {
		return nil, nil, fmt.Errorf("parler: missing tensor %q", name)
	}
	var err error
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, nil, err
		}
	}
	v, err := kHost(t)
	delete(hf, name)
	return v, t.Shape().Dims(), err
}

func buildParler(cfg ParlerConfig, hf map[string]*tensor.Tensor, dev device.Device) (*Parler, error) {
	d := cfg.Decoder
	D := d.HiddenSize
	NH := d.NumHeads
	m := &Parler{Cfg: cfg, dev: dev, scale: 1 / math.Sqrt(float64(D/NH))}
	var err error
	if m.Text, err = LoadT5EncoderTensors(cfg.TextEncoder.T5Config, hf, "text_encoder.", dev, dtype.F32); err != nil {
		return nil, err
	}
	if cfg.TextEncoder.DModel != D {
		if m.Proj, err = nn.NewLinearUninit(cfg.TextEncoder.DModel, D, true, dtype.F32, dev); err != nil {
			return nil, err
		}
		if err := copyExactCast(m.Proj.W, hf, "enc_to_dec_proj.weight"); err != nil {
			return nil, err
		}
		if err := copyExactCast(m.Proj.B, hf, "enc_to_dec_proj.bias"); err != nil {
			return nil, err
		}
	}
	if m.promptEmb, _, err = parlerHost(hf, "embed_prompts.weight"); err != nil {
		return nil, err
	}
	if len(m.promptEmb) != cfg.VocabSize*D {
		return nil, fmt.Errorf("parler: embed_prompts has %d values, want %d×%d", len(m.promptEmb), cfg.VocabSize, D)
	}
	p := "decoder.model.decoder."
	for k := range d.NumCodebooks {
		e, dims, err := parlerHost(hf, p+"embed_tokens."+strconv.Itoa(k)+".weight")
		if err != nil {
			return nil, err
		}
		if len(dims) != 2 || dims[0] != d.VocabSize+1 || dims[1] != D {
			return nil, fmt.Errorf("parler: embed_tokens.%d is %v, want (%d, %d)", k, dims, d.VocabSize+1, D)
		}
		m.codeEmb = append(m.codeEmb, e...)
	}
	if _, ok := hf[p+"embed_positions.weights"]; ok {
		if m.pos, _, err = parlerHost(hf, p+"embed_positions.weights"); err != nil {
			return nil, err
		}
	} else {
		m.pos = parlerSinusoids(d.MaxPositions, D)
	}
	if len(m.pos) < d.MaxPositions*D {
		return nil, fmt.Errorf("parler: %d position values, want %d×%d", len(m.pos), d.MaxPositions, D)
	}
	lin := func(name string, in, out int) (*nn.Linear, error) {
		l, err := nn.NewLinearUninit(in, out, false, dtype.F32, dev)
		if err != nil {
			return nil, err
		}
		return l, copyExactCast(l.W, hf, name)
	}
	ln := func(name string) (*nn.LayerNorm, error) {
		n, err := nn.NewLayerNorm(D, 1e-5, dev)
		if err != nil {
			return nil, err
		}
		if err := copyExactCast(n.Gamma, hf, name+".weight"); err != nil {
			return nil, err
		}
		return n, copyExactCast(n.Beta, hf, name+".bias")
	}
	for i := range d.NumLayers {
		lp := p + "layers." + strconv.Itoa(i) + "."
		l := &parlerLayer{}
		for _, n := range []struct {
			dst  **nn.LayerNorm
			name string
		}{{&l.selfLN, "self_attn_layer_norm"}, {&l.crossLN, "encoder_attn_layer_norm"}, {&l.finalLN, "final_layer_norm"}} {
			if *n.dst, err = ln(lp + n.name); err != nil {
				return nil, err
			}
		}
		for _, n := range []struct {
			dst     **nn.Linear
			name    string
			in, out int
		}{
			{&l.sq, "self_attn.q_proj", D, D}, {&l.sk, "self_attn.k_proj", D, D}, {&l.sv, "self_attn.v_proj", D, D}, {&l.so, "self_attn.out_proj", D, D},
			{&l.cq, "encoder_attn.q_proj", D, D}, {&l.ck, "encoder_attn.k_proj", D, D}, {&l.cv, "encoder_attn.v_proj", D, D}, {&l.co, "encoder_attn.out_proj", D, D},
			{&l.fc1, "fc1", D, d.FFNDim}, {&l.fc2, "fc2", d.FFNDim, D},
		} {
			if *n.dst, err = lin(lp+n.name+".weight", n.in, n.out); err != nil {
				return nil, err
			}
		}
		m.layers = append(m.layers, l)
	}
	if m.norm, err = ln(p + "layer_norm"); err != nil {
		return nil, err
	}
	NV := d.NumCodebooks * d.VocabSize
	if m.heads, err = nn.NewLinearUninit(D, NV, false, dtype.F32, dev); err != nil {
		return nil, err
	}
	if _, ok := hf["decoder.lm_heads.weight"]; ok {
		if err := copyExactCast(m.heads.W, hf, "decoder.lm_heads.weight"); err != nil {
			return nil, err
		}
	} else {
		var w []float32
		for k := range d.NumCodebooks {
			h, _, err := parlerHost(hf, "decoder.lm_heads."+strconv.Itoa(k)+".weight")
			if err != nil {
				return nil, err
			}
			w = append(w, h...)
		}
		t, err := tensor.New(w, []int{NV, D}, device.CPU())
		if err != nil {
			return nil, err
		}
		if err := m.heads.W.CopyFrom(t); err != nil {
			return nil, err
		}
	}
	if m.DAC, err = LoadDACTensors(cfg.Audio, hf, "audio_encoder.", dev); err != nil {
		return nil, err
	}
	m.Cfg.Audio = m.DAC.Cfg
	return m, nil
}

// parlerSinusoids is ParlerTTSSinusoidalPositionalEmbedding's table:
// [cos(p·f), sin(p·f)] with f_i = exp(−i·ln(10000)/(D/2−1)).
func parlerSinusoids(n, D int) []float32 {
	half := D / 2
	out := make([]float32, n*D)
	e := math.Log(10000) / float64(half-1)
	for p := range n {
		for i := range half {
			f := float32(math.Exp(float64(i) * -e))
			a := float64(float32(p) * f)
			out[p*D+i] = float32(math.Cos(a))
			out[p*D+half+i] = float32(math.Sin(a))
		}
	}
	return out
}

// ParlerTokenizers are the two tokenizers of a Parler-TTS repo: the
// prompt's (the repo's own tokenizer.json; Indic Parler-TTS: a 90k
// SentencePiece BPE with byte fallback, <s> prepended) and the
// description's (the T5 encoder's, google/flan-t5-large: </s> appended).
type ParlerTokenizers struct {
	Prompt tokenizer.Tokenizer
	Desc   tokenizer.Tokenizer
	bos    int32
}

// LoadParlerTokenizers reads both tokenizers; descRepo overrides the
// description tokenizer's repo (default: the config's text encoder).
func LoadParlerTokenizers(repo, descRepo string, cfg ParlerConfig) (*ParlerTokenizers, error) {
	p, err := repoFile(repo, "tokenizer.json")
	if err != nil {
		return nil, err
	}
	pt, err := tokenizer.Load(p)
	if err != nil {
		return nil, err
	}
	if descRepo == "" {
		descRepo = cfg.TextEncoder.NameOrPath
	}
	if descRepo == "" {
		return nil, fmt.Errorf("parler: the config names no text encoder; pass the description tokenizer's repo")
	}
	dp, err := repoFile(descRepo, "tokenizer.json")
	if err != nil {
		return nil, fmt.Errorf("parler: description tokenizer: %w", err)
	}
	dt, err := tokenizer.Load(dp)
	if err != nil {
		return nil, err
	}
	bos := pt.TokenToID("<s>")
	return &ParlerTokenizers{Prompt: pt, Desc: dt, bos: bos}, nil
}

// PromptIDs tokenizes the text to speak (<s> first).
func (t *ParlerTokenizers) PromptIDs(text string) []int {
	var out []int
	if t.bos >= 0 {
		out = append(out, int(t.bos))
	}
	for _, id := range t.Prompt.Encode(text) {
		out = append(out, int(id))
	}
	return out
}

// DescriptionIDs tokenizes the voice description (</s> last).
func (t *ParlerTokenizers) DescriptionIDs(text string) []int {
	var ids []int32
	if te, ok := t.Desc.(tokenizer.TemplateEncoder); ok {
		ids = te.EncodeWithSpecial(text)
	} else {
		ids = t.Desc.Encode(text)
		if eos := t.Desc.TokenToID("</s>"); eos >= 0 {
			ids = append(ids, eos)
		}
	}
	out := make([]int, len(ids))
	for i, v := range ids {
		out[i] = int(v)
	}
	return out
}

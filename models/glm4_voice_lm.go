package models

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
)

// GLM-4-Voice's language model (zai-org/glm-4-voice-9b): GLM-4-9B in the
// original chatglm layout (fused query_key_value with biases, fused SwiGLU
// dense_h_to_4h, 32 / 2 heads of 128, RoPE on the first half of each head
// in interleaved pairs) with the vocabulary grown by the speech tokens:
// <|audio_0|> … <|audio_16383|> are ids 152353 … 168736 (padded to
// 168960). Replies interleave 13 text tokens and 26 speech tokens.

// GLM4VoiceRepo is the released LM.
const GLM4VoiceRepo = "zai-org/glm-4-voice-9b"

// GLM-4-Voice token ids (tokenizer_config.json of glm-4-voice-9b).
const (
	GLM4VoiceEndOfText   = 151329 // <|endoftext|>
	GLM4VoiceGMask       = 151331 // [gMASK]
	GLM4VoiceSop         = 151333 // <sop>
	GLM4VoiceSystem      = 151335 // <|system|>
	GLM4VoiceUser        = 151336 // <|user|>
	GLM4VoiceAssistant   = 151337 // <|assistant|>
	GLM4VoiceObservation = 151338 // <|observation|>
	GLM4VoiceBeginAudio  = 151343 // <|begin_of_audio|>
	GLM4VoiceEndAudio    = 151344 // <|end_of_audio|>
	GLM4VoiceAudio0      = 152353 // <|audio_0|>
)

// glm4vChatGLMConfig is the chatglm config.json of glm-4-voice-9b.
type glm4vChatGLMConfig struct {
	ModelType      string  `json:"model_type"`
	NumLayers      int     `json:"num_layers"`
	PaddedVocab    int     `json:"padded_vocab_size"`
	Hidden         int     `json:"hidden_size"`
	FFN            int     `json:"ffn_hidden_size"`
	KVChannels     int     `json:"kv_channels"`
	Heads          int     `json:"num_attention_heads"`
	MultiQuery     bool    `json:"multi_query_attention"`
	Groups         int     `json:"multi_query_group_num"`
	QKVBias        bool    `json:"add_qkv_bias"`
	LinearBias     bool    `json:"add_bias_linear"`
	RMSNorm        bool    `json:"rmsnorm"`
	PostLayerNorm  bool    `json:"post_layer_norm"`
	ResidualPostLN bool    `json:"apply_residual_connection_post_layernorm"`
	RopeRatio      float64 `json:"rope_ratio"`
	SeqLength      int     `json:"seq_length"`
	Eps            float64 `json:"layernorm_epsilon"`
	TieWordEmbed   bool    `json:"tie_word_embeddings"`
}

func (c glm4vChatGLMConfig) llama() (LlamaConfig, error) {
	switch {
	case c.ModelType != "chatglm":
		return LlamaConfig{}, fmt.Errorf("glm4-voice: model_type %q, want chatglm", c.ModelType)
	case !c.RMSNorm || !c.PostLayerNorm || c.ResidualPostLN || c.LinearBias:
		return LlamaConfig{}, fmt.Errorf("glm4-voice: only the GLM-4 block (RMSNorm, final norm, no linear biases) is supported")
	}
	kv := c.Heads
	if c.MultiQuery {
		kv = c.Groups
	}
	hd := c.KVChannels
	if hd == 0 {
		hd = c.Hidden / c.Heads
	}
	ratio := c.RopeRatio
	if ratio == 0 {
		ratio = 1
	}
	return LlamaConfig{
		VocabSize: c.PaddedVocab, HiddenSize: c.Hidden, IntermediateSize: c.FFN, NumLayers: c.NumLayers,
		NumHeads: c.Heads, NumKVHeads: kv, HeadDim: hd, MaxPosition: c.SeqLength, RopeBase: 10000 * ratio,
		RmsEps: c.Eps, TieEmbed: c.TieWordEmbed, QKVBias: c.QKVBias, PartialRotary: 0.5,
		// The release runs SDPA, whose BF16 kernels keep the scores in F32.
		F32Scores: true,
	}, nil
}

// glm4vChatGLMToHF renames chatglm tensors to the HF glm layout loadGLMWeights
// reads; query_key_value (weights and biases) is split into q / k / v.
func glm4vChatGLMToHF(hf map[string]*tensor.Tensor, cfg LlamaConfig) error {
	move := func(from, to string) error {
		t, ok := hf[from]
		if !ok {
			return fmt.Errorf("glm4-voice: missing tensor %q", from)
		}
		delete(hf, from)
		hf[to] = t
		return nil
	}
	rows := []int{cfg.NumHeads * cfg.HeadDim, cfg.NumKVHeads * cfg.HeadDim, cfg.NumKVHeads * cfg.HeadDim}
	split := func(from string, to []string) error {
		t, ok := hf[from]
		if !ok {
			return fmt.Errorf("glm4-voice: missing tensor %q", from)
		}
		if t.Dim(0) != rows[0]+rows[1]+rows[2] {
			return fmt.Errorf("glm4-voice: %s has %d rows, want %d", from, t.Dim(0), rows[0]+rows[1]+rows[2])
		}
		off := 0
		for i, name := range to {
			v, err := t.Narrow(0, off, rows[i])
			if err != nil {
				return err
			}
			if hf[name], err = v.Contiguous(); err != nil {
				return err
			}
			off += rows[i]
		}
		delete(hf, from)
		return nil
	}
	if err := move("transformer.embedding.word_embeddings.weight", "model.embed_tokens.weight"); err != nil {
		return err
	}
	if err := move("transformer.encoder.final_layernorm.weight", "model.norm.weight"); err != nil {
		return err
	}
	if !cfg.TieEmbed {
		if err := move("transformer.output_layer.weight", "lm_head.weight"); err != nil {
			return err
		}
	}
	for i := range cfg.NumLayers {
		p := "transformer.encoder.layers." + strconv.Itoa(i) + "."
		q := "model.layers." + strconv.Itoa(i) + "."
		for _, mv := range [][2]string{
			{"input_layernorm.weight", "input_layernorm.weight"},
			{"post_attention_layernorm.weight", "post_attention_layernorm.weight"},
			{"self_attention.dense.weight", "self_attn.o_proj.weight"},
			{"mlp.dense_h_to_4h.weight", "mlp.gate_up_proj.weight"},
			{"mlp.dense_4h_to_h.weight", "mlp.down_proj.weight"},
		} {
			if err := move(p+mv[0], q+mv[1]); err != nil {
				return err
			}
		}
		parts := []string{"q_proj", "k_proj", "v_proj"}
		names := func(suffix string) []string {
			out := make([]string, 3)
			for j, n := range parts {
				out[j] = q + "self_attn." + n + suffix
			}
			return out
		}
		if err := split(p+"self_attention.query_key_value.weight", names(".weight")); err != nil {
			return err
		}
		if cfg.QKVBias {
			if err := split(p+"self_attention.query_key_value.bias", names(".bias")); err != nil {
				return err
			}
		}
	}
	return nil
}

// LoadGLM4VoiceLM loads glm-4-voice-9b (or a folder in its chatglm layout)
// as a *Llama; weightDT is dtype.F32 or dtype.BF16.
func LoadGLM4VoiceLM(repo string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c glm4vChatGLMConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("glm4-voice config: %w", err)
	}
	cfg, err := c.llama()
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	cfg.SkipInit = true
	hf, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadGLM4VoiceLM: %w", err)
	}
	delete(hf, "transformer.rotary_pos_emb.inv_freq")
	if err := glm4vChatGLMToHF(hf, cfg); err != nil {
		return nil, err
	}
	return loadGLMWeights(cfg, hf, dev)
}

// GLM4VoiceSpeechPrompt is the user turn of a spoken question:
// <|begin_of_audio|><|audio_k|>…<|end_of_audio|> for the speech tokens.
func GLM4VoiceSpeechPrompt(speech []int, audio0, begin, end int64) []int64 {
	ids := make([]int64, 0, len(speech)+2)
	ids = append(ids, begin)
	for _, s := range speech {
		ids = append(ids, audio0+int64(s))
	}
	return append(ids, end)
}

// GLM4VoiceReply is one generated reply split by kind.
type GLM4VoiceReply struct {
	Tokens []int64 // everything generated, up to the stop token
	Text   []int64 // the text tokens (ids below <|audio_0|>)
	Speech []int   // the speech tokens (id − <|audio_0|>)
}

// GLM4VoiceGenOpts controls GenerateGLM4Voice.
type GLM4VoiceGenOpts struct {
	MaxTokens int
	Sample    SampleOpts
	Audio0    int64   // id of <|audio_0|> (GLM4VoiceAudio0)
	Stop      []int64 // stop ids (<|user|>; the model's eos ids)
	// OnSpeech, if set, receives the speech tokens in web_demo.py's chunks
	// while the LM still runs: once Blocks[i] of them are pending (the last
	// entry repeating), they go out as the next token arrives, final when
	// that token stops the reply; what is left goes out at the end, final
	// (empty when nothing is left).
	OnSpeech func(chunk []int, final bool) error
	OnText   func(id int64) error
	Blocks   []int // nil: GLM4VoiceStreamBlocks
}

// GenerateGLM4Voice continues prompt (already holding the reply's start,
// "<|assistant|>streaming_transcription\n") and splits the reply into its
// text and speech tokens, as web_demo.py does.
func GenerateGLM4Voice(m *Llama, prompt []int64, opts GLM4VoiceGenOpts) (*GLM4VoiceReply, error) {
	dev := m.scaleDev
	cache := NewKVCache(m.NumLayers())
	stop := map[int64]bool{}
	for _, s := range opts.Stop {
		stop[s] = true
	}
	rep := &GLM4VoiceReply{}
	ch := &glm4vChunker{blocks: opts.Blocks, on: opts.OnSpeech}
	if len(prompt) == 0 {
		return nil, fmt.Errorf("glm4-voice: empty prompt")
	}
	logits, err := Prefill(m, prompt, cache, dev)
	if err != nil {
		return nil, err
	}
	V := m.VocabSize()
	for len(rep.Tokens) < opts.MaxTokens {
		row, err := kHost(logits)
		if err != nil {
			return nil, err
		}
		next := int64(SampleLogits(row[:V], opts.Sample))
		if err := ch.arrive(stop[next]); err != nil {
			return nil, err
		}
		if stop[next] {
			break
		}
		rep.Tokens = append(rep.Tokens, next)
		if next >= opts.Audio0 {
			rep.Speech = append(rep.Speech, int(next-opts.Audio0))
			ch.pending = append(ch.pending, int(next-opts.Audio0))
		} else {
			rep.Text = append(rep.Text, next)
			if opts.OnText != nil {
				if err := opts.OnText(next); err != nil {
					return nil, err
				}
			}
		}
		x, err := tensor.New([]int64{next}, []int{1, 1}, dev)
		if err != nil {
			return nil, err
		}
		if logits, err = m.ForwardWithCache(x, cache); err != nil {
			return nil, err
		}
	}
	if err := ch.end(); err != nil {
		return nil, err
	}
	return rep, nil
}

// GLM4VoiceTokenizerRepo is the released speech tokenizer.
const GLM4VoiceTokenizerRepo = "zai-org/glm-4-voice-tokenizer"

// LoadGLM4VoiceTokenizer loads a glm-4-voice-tokenizer repo or folder
// (config.json, model.safetensors) as the WhisperVQ speech tokenizer
// (models/kimi_audio_vq.go, shared with Kimi-Audio) at F32.
func LoadGLM4VoiceTokenizer(repo string, dev device.Device) (*WhisperVQ, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	cfg, err := ParseWhisperVQConfig(raw)
	if err != nil {
		return nil, err
	}
	q, err := NewWhisperVQ(cfg, dev)
	if err != nil {
		return nil, err
	}
	hf, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadGLM4VoiceTokenizer: %w", err)
	}
	if err := q.LoadWeights(hf); err != nil {
		return nil, err
	}
	return q, nil
}

// glm4vChunker is web_demo.py's chunking of the reply's speech tokens for
// the streamed decode.
type glm4vChunker struct {
	blocks  []int // nil: GLM4VoiceStreamBlocks
	on      func(chunk []int, final bool) error
	pending []int
	sent    int
	done    bool
}

// arrive is web_demo.py's check as a token arrives, before it is used:
// the pending tokens go out once there are a block of them, final when the
// token ends the reply.
func (c *glm4vChunker) arrive(stop bool) error {
	b := c.blocks
	if len(b) == 0 {
		b = GLM4VoiceStreamBlocks
	}
	if c.on == nil || c.done || len(c.pending) == 0 || len(c.pending) < b[min(c.sent, len(b)-1)] {
		return nil
	}
	return c.emit(stop)
}

// end sends what is left (maybe nothing), final, unless a final chunk
// went out already.
func (c *glm4vChunker) end() error {
	if c.on == nil || c.done {
		return nil
	}
	return c.emit(true)
}

func (c *glm4vChunker) emit(final bool) error {
	err := c.on(c.pending, final)
	c.pending, c.done = nil, final
	c.sent++
	return err
}

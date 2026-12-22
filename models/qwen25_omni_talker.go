package models

import (
	"fmt"
	"math"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen25OmniTalkerConfig is the talker_config.
type Qwen25OmniTalkerConfig struct {
	LM            LlamaConfig // hidden 896, codec vocabulary 8448
	EmbeddingSize int         // the thinker's width: codec embeddings and its states
	CodecStart    int64       // 8293 (suppressed)
	CodecEnd      int64       // 8294
	CodecPad      int64       // 8292
	CodecMask     int64       // 8296
	TextStart     int64       // 151860
	TextEnd       int64       // 151861
	TextPad       int64       // 151859
}

// Qwen25OmniTalker is Qwen2_5OmniTalkerForConditionalGeneration: the
// thinker's states plus codec embeddings (EmbeddingSize wide) through a
// projection into a Qwen2 decoder whose head scores codec tokens.
type Qwen25OmniTalker struct {
	Cfg      Qwen25OmniTalkerConfig
	CodecEmb *nn.Embedding // (codec vocab, EmbeddingSize) F32
	Proj     *nn.Linear    // thinker_to_talker_proj, F32
	LM       *Llama        // LMHead = codec_head; its own token table is unused

	dev device.Device
}

// Qwen25OmniSpeaker is one entry of spk_dict.pt.
type Qwen25OmniSpeaker struct {
	Name   string
	BOS    int64          // the talker's text-start token for this voice
	Cond   *tensor.Tensor // (1, enc_emb_dim) speaker vector
	RefMel *tensor.Tensor // (1, T, mel) reference mel
}

// Qwen25OmniTalkOpts controls codec decoding.
type Qwen25OmniTalkOpts struct {
	MaxCodes          int        // 0: 4096
	Sample            SampleOpts // zero value: greedy (HF samples: temperature 0.9, top-k 40, top-p 0.8)
	RepetitionPenalty float64    // 0: 1.05
	EOS               []int64    // nil: codec pad and end (8292, 8294)
	// Logits, when set, sees each step's raw codec logits (before the
	// repetition penalty and suppression).
	Logits func(step int, row []float32)
}

// Qwen25OmniTalkerDefaultSample is generate()'s talker sampling.
func Qwen25OmniTalkerDefaultSample() SampleOpts {
	return SampleOpts{Temperature: 0.9, TopK: 40, TopP: 0.8}
}

func (t *Qwen25OmniTalker) codec(ids ...int64) (*tensor.Tensor, error) {
	tok, err := tensor.New(slices.Clone(ids), []int{1, len(ids)}, t.dev)
	if err != nil {
		return nil, err
	}
	return t.CodecEmb.Forward(tok) // (1, n, E)
}

// step projects (1, n, E) talker inputs and runs the decoder at pos.
func (t *Qwen25OmniTalker) step(e *tensor.Tensor, pos [3][]int64, cache *KVCache) ([]float32, error) {
	h, err := t.Proj.Forward(e)
	if err != nil {
		return nil, err
	}
	if act := t.LM.TokenEmb.Weight.DType(); act != h.DType() {
		if h, err = ops.Cast(h, act); err != nil {
			return nil, err
		}
	}
	logits, err := llamaForwardMRoPE(t.LM, h, pos, cache)
	if err != nil {
		return nil, err
	}
	return lastRow(logits)
}

// thinkerRows is (rows) thinker vectors as one F32 (1, n, D) tensor.
func thinkerRows(parts ...*tensor.Tensor) (*tensor.Tensor, error) {
	var rs []*tensor.Tensor
	for _, p := range parts {
		r, err := p.Reshape(1, p.NumElements()/p.Dim(p.Rank()-1), p.Dim(p.Rank()-1))
		if err != nil {
			return nil, err
		}
		if r.DType() != dtype.F32 {
			if r, err = ops.Cast(r, dtype.F32); err != nil {
				return nil, err
			}
		}
		rs = append(rs, r)
	}
	if len(rs) == 1 {
		return rs[0], nil
	}
	return ops.Concat(rs, 1)
}

// Talk runs the talker on a thinker generation (Generate with KeepStates)
// of prompt in, returning the codec tokens before EOS.
func (m *Qwen25Omni) Talk(in *Qwen25OmniInput, text *Qwen25OmniText, spk *Qwen25OmniSpeaker, o Qwen25OmniTalkOpts) ([]int64, error) {
	t := m.Talker
	if t == nil {
		return nil, fmt.Errorf("qwen2.5-omni: no talker loaded")
	}
	if len(text.Hidden) == 0 || len(text.Hidden) != len(text.Embeds) {
		return nil, fmt.Errorf("qwen2.5-omni: the talker needs the thinker's states of at least one fed-back token (Generate with KeepStates, two or more tokens)")
	}
	if o.MaxCodes <= 0 {
		o.MaxCodes = 4096
	}
	if o.RepetitionPenalty == 0 {
		o.RepetitionPenalty = 1.05
	}
	if o.EOS == nil {
		o.EOS = []int64{t.Cfg.CodecPad, t.Cfg.CodecEnd}
	}
	embed := func(ids ...int64) (*tensor.Tensor, error) {
		tok, err := tensor.New(slices.Clone(ids), []int{1, len(ids)}, m.dev)
		if err != nil {
			return nil, err
		}
		return m.LM.Embed(tok)
	}
	ids := in.IDs
	T := len(ids)
	// The prompt: the thinker's final states plus its token embeddings, the
	// media rows' embeddings zeroed.
	mask := make([]float32, T)
	for i, id := range ids {
		if id != m.Cfg.AudioTokenID && id != m.Cfg.ImageTokenID && id != m.Cfg.VideoTokenID {
			mask[i] = 1
		}
	}
	mk, err := tensor.New(mask, []int{1, T, 1}, m.dev)
	if err != nil {
		return nil, err
	}
	pe, err := embed(ids...)
	if err != nil {
		return nil, err
	}
	if pe, err = thinkerRows(pe); err != nil {
		return nil, err
	}
	if pe, err = ops.Mul(pe, mk); err != nil {
		return nil, err
	}
	ph, err := thinkerRows(text.Prefill.Hidden)
	if err != nil {
		return nil, err
	}
	prompt, err := ops.Add(ph, pe)
	if err != nil {
		return nil, err
	}
	// reply[i] = hidden + embedding of generated token i fed back.
	var reply []*tensor.Tensor
	for i := range text.Hidden {
		r, err := ops.Add(text.Hidden[i], text.Embeds[i])
		if err != nil {
			return nil, err
		}
		if r, err = thinkerRows(r); err != nil {
			return nil, err
		}
		reply = append(reply, r)
	}
	tail, err := embed(t.Cfg.TextEnd, t.Cfg.TextPad, spk.BOS)
	if err != nil {
		return nil, err
	}
	if tail, err = thinkerRows(tail); err != nil {
		return nil, err
	}
	row := func(x *tensor.Tensor, i int) (*tensor.Tensor, error) {
		r, err := x.Narrow(1, i, 1)
		if err != nil {
			return nil, err
		}
		return r.Contiguous()
	}
	eosE, err := row(tail, 0)
	if err != nil {
		return nil, err
	}
	padE, err := row(tail, 1)
	if err != nil {
		return nil, err
	}
	bosE, err := row(tail, 2)
	if err != nil {
		return nil, err
	}
	cz, err := t.codec(t.Cfg.CodecPad, t.Cfg.CodecStart)
	if err != nil {
		return nil, err
	}
	cPad, err := row(cz, 0)
	if err != nil {
		return nil, err
	}
	cBos, err := row(cz, 1)
	if err != nil {
		return nil, err
	}
	if bosE, err = ops.Add(bosE, cPad); err != nil {
		return nil, err
	}
	first, err := ops.Add(reply[0], cBos)
	if err != nil {
		return nil, err
	}
	prefix, err := ops.Concat([]*tensor.Tensor{prompt, bosE, first}, 1)
	if err != nil {
		return nil, err
	}
	queue := append(reply[1:len(reply):len(reply)], eosE, padE)

	textIDs := append(slices.Clone(ids), spk.BOS, text.IDs[0])
	pos, delta, err := m.Cfg.RopeIndex(&Qwen25OmniInput{IDs: textIDs, Audio: in.Audio, Images: in.Images, Videos: in.Videos, UseAudioInVideo: in.UseAudioInVideo})
	if err != nil {
		return nil, err
	}
	cache := NewKVCache(t.LM.Cfg.NumLayers)
	logits, err := t.step(prefix, pos, cache)
	if err != nil {
		return nil, err
	}
	seen := map[int64]bool{t.Cfg.CodecMask: true, t.Cfg.CodecPad: true, t.Cfg.CodecStart: true}
	var codes []int64
	for len(codes) < o.MaxCodes {
		if o.Logits != nil {
			o.Logits(len(codes), logits)
		}
		for id := range seen {
			if id >= 0 && int(id) < len(logits) {
				if v := logits[id]; v < 0 {
					logits[id] = float32(float64(v) * o.RepetitionPenalty)
				} else {
					logits[id] = float32(float64(v) / o.RepetitionPenalty)
				}
			}
		}
		if s := t.Cfg.CodecStart; s >= 0 && int(s) < len(logits) {
			logits[s] = float32(math.Inf(-1))
		}
		code := int64(SampleLogits(logits, o.Sample))
		if slices.Contains(o.EOS, code) {
			break
		}
		codes = append(codes, code)
		seen[code] = true
		if len(codes) == o.MaxCodes {
			break
		}
		ce, err := t.codec(code)
		if err != nil {
			return codes, err
		}
		if ce, err = ops.Add(ce, queue[0]); err != nil {
			return codes, err
		}
		if len(queue) > 1 {
			queue = queue[1:]
		}
		if logits, err = t.step(ce, decodePos(cache.Len, delta), cache); err != nil {
			return codes, err
		}
	}
	return codes, nil
}

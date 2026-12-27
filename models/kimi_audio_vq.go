package models

import (
	"encoding/json"
	"fmt"
	"math"
	"strconv"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// WhisperVQConfig is the GLM-4-Voice speech tokenizer's config.json
// (THUDM/glm-4-voice-tokenizer, WhisperVQEncoder): a Whisper encoder with
// causal convolutions, cut after QuantizePosition layers, average-pooled
// PoolingKernel frames to 12.5 Hz and quantized against a codebook.
type WhisperVQConfig struct {
	NumMelBins         int  `json:"num_mel_bins"`
	DModel             int  `json:"d_model"`
	EncoderHeads       int  `json:"encoder_attention_heads"`
	EncoderFFN         int  `json:"encoder_ffn_dim"`
	MaxSourcePositions int  `json:"max_source_positions"`
	CausalConvolution  bool `json:"encoder_causal_convolution"`
	CausalAttention    bool `json:"encoder_causal_attention"`
	PoolingKernel      int  `json:"pooling_kernel_size"`
	PoolingPosition    int  `json:"pooling_position"`
	PoolingType        string
	QuantizePosition   int `json:"quantize_position"`
	CausalBlockSize    int `json:"quantize_causal_block_size"`
	VocabSize          int `json:"quantize_vocab_size"`
}

// ParseWhisperVQConfig reads the tokenizer's config.json.
func ParseWhisperVQConfig(raw []byte) (WhisperVQConfig, error) {
	var c WhisperVQConfig
	var extra struct {
		PoolingType string `json:"pooling_type"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("whisper-vq config: %w", err)
	}
	if err := json.Unmarshal(raw, &extra); err != nil {
		return c, err
	}
	c.PoolingType = extra.PoolingType
	switch {
	case c.QuantizePosition <= 0 || c.VocabSize <= 0:
		return c, fmt.Errorf("whisper-vq config: no quantizer (quantize_position %d, vocab %d)", c.QuantizePosition, c.VocabSize)
	case c.PoolingKernel <= 0 || c.PoolingPosition != c.QuantizePosition || c.PoolingType != "avg":
		return c, fmt.Errorf("whisper-vq config: only average pooling right before the quantizer is supported (pooling %q k=%d at %d, quantize at %d)",
			c.PoolingType, c.PoolingKernel, c.PoolingPosition, c.QuantizePosition)
	case !c.CausalConvolution || c.CausalAttention:
		return c, fmt.Errorf("whisper-vq config: expected causal convolutions and block-causal attention")
	}
	return c, nil
}

// SamplesPerToken is the hop of one token in 16 kHz samples (conv stride 2
// × pooling × the 160-sample mel hop): 1280 for 12.5 Hz.
func (c WhisperVQConfig) SamplesPerToken() int { return 2 * c.PoolingKernel * audio.WhisperHop }

// WhisperVQ is the GLM-4-Voice speech tokenizer used by Kimi-Audio (and
// GLM-4-Voice) for its discrete audio tokens. The encoder runs at F32.
type WhisperVQ struct {
	Cfg      WhisperVQConfig
	Enc      *Whisper       // conv stem, positions and the first QuantizePosition layers
	Codebook *tensor.Tensor // (VocabSize, DModel)

	codeSq  []float32 // |c|² per code
	filters [][]float32
}

// NewWhisperVQ allocates the tokenizer (weights uninitialised).
func NewWhisperVQ(cfg WhisperVQConfig, dev device.Device) (*WhisperVQ, error) {
	enc, err := NewWhisper(whisperEncoderOnly(cfg.NumMelBins, cfg.DModel, cfg.QuantizePosition, cfg.EncoderHeads, cfg.EncoderFFN, cfg.MaxSourcePositions), dev)
	if err != nil {
		return nil, err
	}
	cb, err := tensor.Zeros(dtype.F32, []int{cfg.VocabSize, cfg.DModel}, dev)
	if err != nil {
		return nil, err
	}
	return &WhisperVQ{Cfg: cfg, Enc: enc, Codebook: cb, filters: audio.MelFilterBank(cfg.NumMelBins, audio.WhisperNFFT, audio.WhisperSampleRate, 0, 8000)}, nil
}

// whisperEncoderOnly is the WhisperConfig of a Whisper encoder without a
// usable decoder (one-row embeddings, no decoder layers).
func whisperEncoderOnly(mels, d, layers, heads, ffn, positions int) WhisperConfig {
	return WhisperConfig{VocabSize: 1, NumMelBins: mels, DModel: d, EncoderLayers: layers, EncoderHeads: heads,
		EncoderFFN: ffn, DecoderHeads: heads, MaxSourcePos: positions, MaxTargetPos: 1, ActivationIsErf: true}
}

// loadWhisperEncoderWeights copies a HF Whisper encoder's tensors (prefix
// "model.encoder.") into m: convolutions, positions, len(m.EncLayers)
// layers and, when withNorm, the final layer norm.
func loadWhisperEncoderWeights(m *Whisper, hf map[string]*tensor.Tensor, prefix string, withNorm bool) error {
	cp := func(dst *tensor.Tensor, name string) error { return copyExactCast(dst, hf, prefix+name) }
	for _, p := range []struct {
		t    *tensor.Tensor
		name string
	}{{m.Conv1W, "conv1.weight"}, {m.Conv1B, "conv1.bias"}, {m.Conv2W, "conv2.weight"}, {m.Conv2B, "conv2.bias"},
		{m.EncPos, "embed_positions.weight"}} {
		if err := cp(p.t, p.name); err != nil {
			return err
		}
	}
	if withNorm {
		if err := cp(m.EncNorm.Gamma, "layer_norm.weight"); err != nil {
			return err
		}
		if err := cp(m.EncNorm.Beta, "layer_norm.bias"); err != nil {
			return err
		}
	}
	for i, l := range m.EncLayers {
		p := "layers." + strconv.Itoa(i) + "."
		for _, x := range []struct {
			t    *tensor.Tensor
			name string
		}{
			{l.LN1.Gamma, "self_attn_layer_norm.weight"}, {l.LN1.Beta, "self_attn_layer_norm.bias"},
			{l.Attn.Q.W, "self_attn.q_proj.weight"}, {l.Attn.Q.B, "self_attn.q_proj.bias"},
			{l.Attn.K.W, "self_attn.k_proj.weight"},
			{l.Attn.V.W, "self_attn.v_proj.weight"}, {l.Attn.V.B, "self_attn.v_proj.bias"},
			{l.Attn.O.W, "self_attn.out_proj.weight"}, {l.Attn.O.B, "self_attn.out_proj.bias"},
			{l.LN2.Gamma, "final_layer_norm.weight"}, {l.LN2.Beta, "final_layer_norm.bias"},
			{l.FC1.W, "fc1.weight"}, {l.FC1.B, "fc1.bias"}, {l.FC2.W, "fc2.weight"}, {l.FC2.B, "fc2.bias"},
		} {
			if err := cp(x.t, p+x.name); err != nil {
				return err
			}
		}
	}
	return nil
}

// LoadWeights fills the tokenizer from a GLM-4-Voice tokenizer checkpoint:
// the released WhisperVQEncoder's own tensor names (conv1.weight, ...), or
// the same under "model.encoder." as a full WhisperVQ model saves them.
// Layers past QuantizePosition and the final layer norm are not used.
func (q *WhisperVQ) LoadWeights(hf map[string]*tensor.Tensor) error {
	prefix := "model.encoder."
	if _, ok := hf["conv1.weight"]; ok {
		prefix = ""
	}
	if err := loadWhisperEncoderWeights(q.Enc, hf, prefix, false); err != nil {
		return err
	}
	if err := copyExactCast(q.Codebook, hf, prefix+"codebook.weight"); err != nil {
		return err
	}
	cb, err := q.Codebook.To(device.CPU())
	if err != nil {
		return err
	}
	v := tensor.MustSlice[float32](cb)
	D := q.Cfg.DModel
	q.codeSq = make([]float32, q.Cfg.VocabSize)
	for i := range q.codeSq {
		var s float32
		for _, x := range v[i*D : (i+1)*D] {
			s += x * x
		}
		q.codeSq[i] = s
	}
	return nil
}

// VQMel is the tokenizer's feature-extractor mel for one segment: the
// samples zero-padded to a multiple of SamplesPerToken, then the
// (NumMelBins × frames) log-mel. Returns the mel and its frame count.
func (q *WhisperVQ) VQMel(seg []float32) ([]float32, int, error) {
	step := q.Cfg.SamplesPerToken()
	padded := make([]float32, (len(seg)+step-1)/step*step)
	copy(padded, seg)
	return audio.LogMelFrames(padded, q.filters)
}

// VQSegment is one 30-second segment of a clip as extract_speech_token
// feeds it to the encoder: its mel (NumMelBins × Frames) and its unpadded
// length.
type VQSegment struct {
	Mel     []float32
	Frames  int
	Samples int
}

// SegmentMels cuts 16 kHz audio into 30-second segments as
// extract_speech_token does and returns their mels. The segments run in
// batches of 128, each zero-padded to the batch's longest (rounded up to a
// token's samples): the last segment of a long clip gets the zeros of a
// full 30 s, which its last mel frames see.
func (q *WhisperVQ) SegmentMels(samples []float32) ([]VQSegment, error) {
	if len(samples) == 0 {
		return nil, fmt.Errorf("WhisperVQ: no samples")
	}
	seg := audio.WhisperSampleRate * audio.WhisperChunkSec
	var segs [][]float32
	for s := 0; s < len(samples); s += seg {
		segs = append(segs, samples[s:min(len(samples), s+seg)])
	}
	step := q.Cfg.SamplesPerToken()
	var out []VQSegment
	for b := 0; b < len(segs); b += 128 {
		batch := segs[b:min(len(segs), b+128)]
		longest := 0
		for _, s := range batch {
			longest = max(longest, (len(s)+step-1)/step*step)
		}
		for _, s := range batch {
			padded := make([]float32, longest)
			copy(padded, s)
			mel, frames, err := audio.LogMelFrames(padded, q.filters)
			if err != nil {
				return nil, err
			}
			out = append(out, VQSegment{Mel: mel, Frames: frames, Samples: len(s)})
		}
	}
	return out, nil
}

// Tokenize returns the discrete speech tokens of 16 kHz mono audio, one per
// SamplesPerToken samples (rounded up), segment by segment (SegmentMels).
func (q *WhisperVQ) Tokenize(samples []float32) ([]int64, error) {
	segs, err := q.SegmentMels(samples)
	if err != nil {
		return nil, fmt.Errorf("WhisperVQ.Tokenize: %w", err)
	}
	var out []int64
	for _, s := range segs {
		codes, err := q.TokenizeMel(s.Mel, s.Frames, s.Samples)
		if err != nil {
			return nil, err
		}
		out = append(out, codes...)
	}
	return out, nil
}

// TokenizeMel tokenizes one segment from its VQMel spectrogram
// (NumMelBins × frames); samples is the segment's unpadded length.
func (q *WhisperVQ) TokenizeMel(mel []float32, frames, samples int) ([]int64, error) {
	cfg := q.Cfg
	m := q.Enc
	dev := m.Device()
	if len(mel) != cfg.NumMelBins*frames || frames%(2*cfg.PoolingKernel) != 0 {
		return nil, fmt.Errorf("WhisperVQ.TokenizeMel: %d values for %d frames (a multiple of %d)", len(mel), frames, 2*cfg.PoolingKernel)
	}
	x, err := tensor.New(mel, []int{1, cfg.NumMelBins, frames}, dev)
	if err != nil {
		return nil, err
	}
	// Causal convolutions: two zero frames on the left, none on the right.
	for _, cv := range []struct {
		w, b   *tensor.Tensor
		stride int
	}{{m.Conv1W, m.Conv1B, 1}, {m.Conv2W, m.Conv2B, 2}} {
		if x, err = padLeft(x, 2, 2); err != nil {
			return nil, err
		}
		if x, err = ops.Conv1d(x, cv.w, cv.b, cv.stride, 0); err != nil {
			return nil, err
		}
		if x, err = ops.GeluErf(x); err != nil {
			return nil, err
		}
	}
	T, D := x.Dim(2), cfg.DModel
	if T > cfg.MaxSourcePositions {
		return nil, fmt.Errorf("WhisperVQ: %d frames > %d positions", T, cfg.MaxSourcePositions)
	}
	if x, err = autograd.Permute(x, 0, 2, 1); err != nil {
		return nil, err
	}
	if x, err = autograd.Contiguous(x); err != nil {
		return nil, err
	}
	pos, err := m.EncPos.Narrow(0, 0, T)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, pos); err != nil {
		return nil, err
	}
	// Block-causal attention over the valid frames: a frame sees every
	// earlier frame and its whole block of CausalBlockSize frames.
	valid := (samples + 2*audio.WhisperHop - 1) / (2 * audio.WhisperHop)
	negInf := float32(math.Inf(-1))
	md := make([]float32, T*T)
	for i := range T {
		for j := range T {
			if j >= valid || (j > i && j/cfg.CausalBlockSize != i/cfg.CausalBlockSize) {
				md[i*T+j] = negInf
			}
		}
	}
	mask, err := tensor.New(md, []int{T, T}, dev)
	if err != nil {
		return nil, err
	}
	for _, l := range m.EncLayers {
		h, err := l.LN1.Forward(x)
		if err != nil {
			return nil, err
		}
		if h, err = m.attend(l.Attn, h, h, 1, T, T, cfg.EncoderHeads, mask); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, h); err != nil {
			return nil, err
		}
		if h, err = l.LN2.Forward(x); err != nil {
			return nil, err
		}
		if h, err = m.mlp(l.FC1, l.FC2, h); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, h); err != nil {
			return nil, err
		}
	}
	// Average pooling (AvgPool1d): frames are a multiple of the kernel.
	K := cfg.PoolingKernel
	if T%K != 0 {
		return nil, fmt.Errorf("WhisperVQ: %d frames not a multiple of the pooling kernel %d", T, K)
	}
	if x, err = autograd.Reshape(x, T/K, K, D); err != nil {
		return nil, err
	}
	var pooled *tensor.Tensor
	for k := range K {
		s, err := x.Narrow(1, k, 1)
		if err != nil {
			return nil, err
		}
		if pooled == nil {
			pooled = s
		} else if pooled, err = ops.Add(pooled, s); err != nil {
			return nil, err
		}
	}
	inv, err := tensor.New([]float32{1 / float32(K)}, []int{1}, dev)
	if err != nil {
		return nil, err
	}
	if pooled, err = ops.Mul(pooled, inv); err != nil {
		return nil, err
	}
	if pooled, err = autograd.Reshape(pooled, T/K, D); err != nil {
		return nil, err
	}
	// Nearest code: argmin |c|² − 2 x·c (|x|² is the same for every code).
	cbT, err := autograd.Transpose(q.Codebook, 0, 1)
	if err != nil {
		return nil, err
	}
	if cbT, err = autograd.Contiguous(cbT); err != nil {
		return nil, err
	}
	dots, err := autograd.MatMul(pooled, cbT)
	if err != nil {
		return nil, err
	}
	if dots, err = dots.To(device.CPU()); err != nil {
		return nil, err
	}
	dv := tensor.MustSlice[float32](dots)
	n := (samples-1)/cfg.SamplesPerToken() + 1
	V := cfg.VocabSize
	codes := make([]int64, n)
	for i := range n {
		row := dv[i*V : (i+1)*V]
		best, bestD := 0, float32(math.Inf(1))
		for c, d := range row {
			if dist := q.codeSq[c] - 2*d; dist < bestD {
				best, bestD = c, dist
			}
		}
		codes[i] = int64(best)
	}
	return codes, nil
}

// padLeft prepends n zero columns along dim of x.
func padLeft(x *tensor.Tensor, dim, n int) (*tensor.Tensor, error) {
	dims := x.Shape().Dims()
	dims[dim] = n
	z, err := tensor.Zeros(x.DType(), dims, x.Device())
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{z, x}, dim)
}

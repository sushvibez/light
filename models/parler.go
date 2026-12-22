package models

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// ParlerDecoderConfig is config.json's "decoder" (ParlerTTSDecoderConfig).
type ParlerDecoderConfig struct {
	VocabSize       int    `json:"vocab_size"` // per codebook: codes + EOS/PAD + BOS (+ unused)
	MaxPositions    int    `json:"max_position_embeddings"`
	NumLayers       int    `json:"num_hidden_layers"`
	FFNDim          int    `json:"ffn_dim"`
	NumHeads        int    `json:"num_attention_heads"`
	NumKVHeads      int    `json:"num_key_value_heads"`
	NumCrossKVHeads int    `json:"num_cross_attention_key_value_heads"`
	Activation      string `json:"activation_function"`
	HiddenSize      int    `json:"hidden_size"`
	ScaleEmbedding  bool   `json:"scale_embedding"`
	NumCodebooks    int    `json:"num_codebooks"`
	PadTokenID      int    `json:"pad_token_id"`
	BosTokenID      int    `json:"bos_token_id"`
	EosTokenID      int    `json:"eos_token_id"`
	RopeEmbeddings  bool   `json:"rope_embeddings"`
	FusedLMHeads    bool   `json:"use_fused_lm_heads"`
}

// ParlerTextEncoderConfig is the T5 description encoder's config; NameOrPath
// names the repo of its tokenizer (google/flan-t5-large for Indic
// Parler-TTS).
type ParlerTextEncoderConfig struct {
	T5Config
	NameOrPath string `json:"_name_or_path"`
}

// ParlerConfig is a ParlerTTSForConditionalGeneration config.json.
type ParlerConfig struct {
	VocabSize            int                     `json:"vocab_size"` // prompt tokenizer
	DecoderStartTokenID  int                     `json:"decoder_start_token_id"`
	PadTokenID           int                     `json:"pad_token_id"`
	PromptCrossAttention bool                    `json:"prompt_cross_attention"`
	TextEncoder          ParlerTextEncoderConfig `json:"text_encoder"`
	Decoder              ParlerDecoderConfig     `json:"decoder"`
	Audio                DACConfig               `json:"audio_encoder"`
}

// Parler is Parler-TTS (ParlerTTSForConditionalGeneration): a T5 encoder
// reads the voice description, the prompt's token embeddings are prepended
// to the decoder input, and a pre-LayerNorm transformer decoder (self
// attention, cross attention to the description, GELU MLP, sinusoidal
// positions) predicts the next frame of every DAC codebook at once, with
// codebook k delayed by k frames. The DAC decoder turns the codes into
// audio (44.1 kHz for Indic Parler-TTS).
type Parler struct {
	Cfg  ParlerConfig
	Text *T5Encoder
	Proj *nn.Linear // enc_to_dec_proj when the widths differ, else nil
	DAC  *DAC

	promptEmb []float32 // (VocabSize, D) host
	codeEmb   []float32 // (NCB, V+1, D) host
	pos       []float32 // (MaxPositions, D) host
	layers    []*parlerLayer
	norm      *nn.LayerNorm
	heads     *nn.Linear // (NCB·V, D)
	scale     float64
	dev       device.Device

	// MaxLength is generation_config.json's max_length (frames + 1).
	MaxLength int
	// Temperature and TopK are the sampling defaults (generation_config.json,
	// else transformers' 1.0 and 50).
	Temperature float64
	TopK        int
}

type parlerLayer struct {
	selfLN, crossLN, finalLN *nn.LayerNorm
	sq, sk, sv, so           *nn.Linear
	cq, ck, cv, co           *nn.Linear
	fc1, fc2                 *nn.Linear
}

// FrameRate is the codes' frame rate (sampling rate / hop).
func (m *Parler) FrameRate() float64 {
	return float64(m.Cfg.Audio.SamplingRate) / float64(m.Cfg.Audio.HopLength())
}

// SampleRate is the output sampling rate.
func (m *Parler) SampleRate() int { return m.Cfg.Audio.SamplingRate }

// Device is where the model runs.
func (m *Parler) Device() device.Device { return m.dev }

// parlerState is one utterance's decoder state: the description's cross
// attention keys / values per layer and the self-attention cache.
type parlerState struct {
	crossKT, crossV []*tensor.Tensor // (NH, HD, S), (NH, S, HD)
	// fusedStep's: the same as (1, NH, S, HD), and the index S-1 (I64).
	crossK4, crossV4 []*tensor.Tensor
	crossLast        *tensor.Tensor
	buf              *parlerBufs
	kv               *KVCache
	pos              int // next position
}

// EncodeDescription runs the T5 encoder (and enc_to_dec_proj) on the
// description ids (with their </s>), returning (1, S, D).
func (m *Parler) EncodeDescription(ids []int) (*tensor.Tensor, error) {
	data := make([]int64, len(ids))
	for i, v := range ids {
		data[i] = int64(v)
	}
	t, err := tensor.New(data, []int{1, len(ids)}, m.dev)
	if err != nil {
		return nil, err
	}
	h, err := m.Text.Forward(t)
	if err != nil {
		return nil, err
	}
	if m.Proj != nil {
		return m.Proj.Forward(h)
	}
	return h, nil
}

func (m *Parler) newState(enc *tensor.Tensor) (*parlerState, error) {
	cfg := m.Cfg.Decoder
	NH := cfg.NumHeads
	HD := cfg.HiddenSize / NH
	S := enc.Dim(1)
	st := &parlerState{kv: NewKVCache(len(m.layers))}
	fused := m.fusedStepOK()
	if fused {
		var err error
		if st.crossLast, err = tensor.New([]int64{int64(S - 1)}, []int{1}, m.dev); err != nil {
			return nil, err
		}
		if st.buf, err = m.newBufs(); err != nil {
			return nil, err
		}
	}
	for _, l := range m.layers {
		k, err := l.ck.Forward(enc)
		if err != nil {
			return nil, err
		}
		v, err := l.cv.Forward(enc)
		if err != nil {
			return nil, err
		}
		if k, err = parlerHeads(k, S, NH, HD); err != nil { // (NH, S, HD)
			return nil, err
		}
		if v, err = parlerHeads(v, S, NH, HD); err != nil {
			return nil, err
		}
		if fused {
			k4, err := k.Reshape(1, NH, S, HD)
			if err != nil {
				return nil, err
			}
			v4, err := v.Reshape(1, NH, S, HD)
			if err != nil {
				return nil, err
			}
			st.crossK4, st.crossV4 = append(st.crossK4, k4), append(st.crossV4, v4)
		}
		kT, err := k.Transpose(1, 2)
		if err != nil {
			return nil, err
		}
		if kT, err = kT.Contiguous(); err != nil {
			return nil, err
		}
		st.crossKT = append(st.crossKT, kT)
		st.crossV = append(st.crossV, v)
	}
	return st, nil
}

// parlerHeads turns (1, T, NH·HD) into contiguous (NH, T, HD).
func parlerHeads(x *tensor.Tensor, T, NH, HD int) (*tensor.Tensor, error) {
	x, err := x.Reshape(T, NH, HD)
	if err != nil {
		return nil, err
	}
	if x, err = x.Permute(1, 0, 2); err != nil {
		return nil, err
	}
	return x.Contiguous()
}

// parlerMerge turns (NH, T, HD) into (1, T, NH·HD).
func parlerMerge(x *tensor.Tensor) (*tensor.Tensor, error) {
	NH, T, HD := x.Dim(0), x.Dim(1), x.Dim(2)
	x, err := x.Permute(1, 0, 2)
	if err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return x.Reshape(1, T, NH*HD)
}

// attend is softmax(scale·q·kT + mask)·v for q (NH, T, HD), kT (NH, HD, L),
// v (NH, L, HD), possibly strided.
func (m *Parler) attend(q, kT, v, mask *tensor.Tensor) (*tensor.Tensor, error) {
	s, err := autograd.MatMul(q, kT)
	if err != nil {
		return nil, err
	}
	if s, err = ops.Affine(s, m.scale, 0); err != nil {
		return nil, err
	}
	if mask != nil {
		if s, err = ops.Add(s, mask); err != nil {
			return nil, err
		}
	}
	if s, err = ops.Softmax(s, -1); err != nil {
		return nil, err
	}
	return autograd.MatMul(s, v)
}

// embed builds the decoder input on the host: the prompt rows (if any)
// then one row per frame of codes (NCB, T) (summed codebook embeddings),
// plus the sinusoidal positions from st.pos, as (1, rows, D).
func (m *Parler) embed(st *parlerState, prompt []int, frames [][]int) (*tensor.Tensor, error) {
	cfg := m.Cfg.Decoder
	D := cfg.HiddenSize
	T := 0
	if len(frames) > 0 {
		T = len(frames[0])
	}
	rows := len(prompt) + T
	if st.pos+rows > cfg.MaxPositions {
		return nil, fmt.Errorf("parler: %d positions exceed max_position_embeddings %d", st.pos+rows, cfg.MaxPositions)
	}
	x := make([]float32, rows*D)
	for i, id := range prompt {
		if id < 0 || id >= m.Cfg.VocabSize {
			return nil, fmt.Errorf("parler: prompt id %d outside the vocabulary (%d)", id, m.Cfg.VocabSize)
		}
		copy(x[i*D:(i+1)*D], m.promptEmb[id*D:(id+1)*D])
	}
	V1 := cfg.VocabSize + 1
	scale := float32(1)
	if cfg.ScaleEmbedding {
		scale = float32(math.Sqrt(float64(D)))
	}
	for t := range T {
		row := x[(len(prompt)+t)*D : (len(prompt)+t+1)*D]
		for k := range cfg.NumCodebooks {
			id := frames[k][t]
			if id < 0 || id >= V1 {
				return nil, fmt.Errorf("parler: code %d outside the embedding (%d)", id, V1)
			}
			e := m.codeEmb[(k*V1+id)*D : (k*V1+id+1)*D]
			for d := range D {
				row[d] += e[d]
			}
		}
		if scale != 1 {
			for d := range D {
				row[d] *= scale
			}
		}
	}
	for r := range rows {
		p := m.pos[(st.pos+r)*D : (st.pos+r+1)*D]
		row := x[r*D : (r+1)*D]
		for d := range D {
			row[d] += p[d]
		}
	}
	if st.buf != nil && rows == 1 { // fusedStep's input buffer
		h, err := tensor.New(x, []int{1, 1, D}, device.CPU())
		if err != nil {
			return nil, err
		}
		return st.buf.x, st.buf.x.CopyFrom(h)
	}
	return tensor.New(x, []int{1, rows, D}, m.dev)
}

// forward runs the decoder over x (1, T, D) at st.pos, appending to the
// cache, and returns the final-norm hidden states (1, T, D).
func (m *Parler) forward(st *parlerState, x *tensor.Tensor) (*tensor.Tensor, error) {
	cfg := m.Cfg.Decoder
	NH := cfg.NumHeads
	HD := cfg.HiddenSize / NH
	T := x.Dim(1)
	prior := st.pos
	var mask *tensor.Tensor
	var err error
	if T > 1 {
		if mask, err = causalMaskF32(T, prior, m.dev); err != nil {
			return nil, err
		}
	}
	for i, l := range m.layers {
		h, err := l.selfLN.Forward(x)
		if err != nil {
			return nil, err
		}
		var qkv [3]*tensor.Tensor
		for j, lin := range []*nn.Linear{l.sq, l.sk, l.sv} {
			y, err := lin.Forward(h)
			if err != nil {
				return nil, err
			}
			if qkv[j], err = parlerHeads(y, T, NH, HD); err != nil {
				return nil, err
			}
		}
		k4, err := qkv[1].Reshape(1, NH, T, HD)
		if err != nil {
			return nil, err
		}
		v4, err := qkv[2].Reshape(1, NH, T, HD)
		if err != nil {
			return nil, err
		}
		kAll, vAll, err := st.kv.appendKV(i, k4, v4)
		if err != nil {
			return nil, err
		}
		kf, err := foldBatchHeads(kAll)
		if err != nil {
			return nil, err
		}
		vf, err := foldBatchHeads(vAll)
		if err != nil {
			return nil, err
		}
		kT, err := kf.Transpose(1, 2)
		if err != nil {
			return nil, err
		}
		if m.dev.Kind() != device.KindCUDA {
			if kT, err = kT.Contiguous(); err != nil {
				return nil, err
			}
		}
		a, err := m.attend(qkv[0], kT, vf, mask)
		if err != nil {
			return nil, fmt.Errorf("parler: layer %d self attention: %w", i, err)
		}
		if a, err = parlerMerge(a); err != nil {
			return nil, err
		}
		if a, err = l.so.Forward(a); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, a); err != nil {
			return nil, err
		}
		if h, err = l.crossLN.Forward(x); err != nil {
			return nil, err
		}
		q, err := l.cq.Forward(h)
		if err != nil {
			return nil, err
		}
		if q, err = parlerHeads(q, T, NH, HD); err != nil {
			return nil, err
		}
		if a, err = m.attend(q, st.crossKT[i], st.crossV[i], nil); err != nil {
			return nil, fmt.Errorf("parler: layer %d cross attention: %w", i, err)
		}
		if a, err = parlerMerge(a); err != nil {
			return nil, err
		}
		if a, err = l.co.Forward(a); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, a); err != nil {
			return nil, err
		}
		if h, err = l.finalLN.Forward(x); err != nil {
			return nil, err
		}
		if h, err = l.fc1.Forward(h); err != nil {
			return nil, err
		}
		if h, err = ops.GeluErf(h); err != nil {
			return nil, err
		}
		if h, err = l.fc2.Forward(h); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, h); err != nil {
			return nil, err
		}
	}
	if err := st.kv.advance(T); err != nil {
		return nil, err
	}
	st.pos += T
	return m.norm.Forward(x)
}

// logits applies the fused heads to row r of h (1, T, D): NCB rows of V.
func (m *Parler) logits(h *tensor.Tensor, r int) ([][]float32, error) {
	row, err := h.Narrow(1, r, 1)
	if err != nil {
		return nil, err
	}
	if row, err = row.Contiguous(); err != nil {
		return nil, err
	}
	lg, err := m.heads.Forward(row)
	if err != nil {
		return nil, err
	}
	return m.splitLogits(lg)
}

// splitLogits reads one position's fused logits back as NCB rows of V.
func (m *Parler) splitLogits(lg *tensor.Tensor) ([][]float32, error) {
	cfg := m.Cfg.Decoder
	flat, err := kHost(lg)
	if err != nil {
		return nil, err
	}
	out := make([][]float32, cfg.NumCodebooks)
	for k := range out {
		out[k] = flat[k*cfg.VocabSize : (k+1)*cfg.VocabSize]
	}
	return out, nil
}

// ParlerGenOpts controls one generation.
type ParlerGenOpts struct {
	// MaxLength bounds the delayed sequence (frames + codebooks); 0 uses
	// the model's.
	MaxLength int
	// Greedy picks the most likely code; otherwise codes are sampled with
	// Temperature and TopK (0: the model's defaults) from Seed.
	Greedy      bool
	Temperature float64
	TopK        int
	Seed        uint64
	// Logits, when set, edits each step's raw logits (NCB rows) before
	// the EOS rule (tests replay the reference's extra processors).
	Logits func(step int, logits [][]float32)
	// Progress, when set, is called after each step with the frames so
	// far; returning false stops generation there.
	Progress func(step int) bool
}

// ParlerResult is one utterance: the undelayed codes (NCB rows of frames
// that DAC decodes) and the audio.
type ParlerResult struct {
	Seq   [][]int // the raw delayed sequences, BOS first (NCB rows)
	Codes [][]int // frames with every code inside the codebook
	Audio []float32
}

// Generate speaks prompt ids (with their <s>) in the voice the description
// ids (with their </s>) describe, as ParlerTTSForConditionalGeneration.
// generate does: the delay pattern, ParlerTTSLogitsProcessor (codebook k
// may end only once codebooks below it have), each codebook stopping at
// its first EOS, then the pattern undone and frames holding a special
// code dropped before DAC decoding.
func (m *Parler) Generate(desc, prompt []int, o ParlerGenOpts) (*ParlerResult, error) {
	enc, err := m.EncodeDescription(desc)
	if err != nil {
		return nil, err
	}
	seq, err := m.generateCodes(enc, prompt, o)
	if err != nil {
		return nil, err
	}
	res := &ParlerResult{Seq: seq, Codes: m.undelay(seq, o.maxLength(m))}
	if len(res.Codes[0]) == 0 {
		res.Audio = []float32{0}
		return res, nil
	}
	if res.Audio, err = m.DAC.Decode(res.Codes); err != nil {
		return nil, err
	}
	return res, nil
}

func (o ParlerGenOpts) maxLength(m *Parler) int {
	if o.MaxLength > 0 {
		return o.MaxLength
	}
	return m.MaxLength
}

func (m *Parler) generateCodes(enc *tensor.Tensor, prompt []int, o ParlerGenOpts) ([][]int, error) {
	cfg := m.Cfg.Decoder
	NCB := cfg.NumCodebooks
	L := o.maxLength(m)
	if L < 2*NCB-1 {
		return nil, fmt.Errorf("parler: max length %d is below 2·codebooks−1 (%d)", L, 2*NCB-1)
	}
	if len(prompt)+L > cfg.MaxPositions {
		L = cfg.MaxPositions - len(prompt)
	}
	greedy := o.Greedy
	temp, topK := o.Temperature, o.TopK
	if temp <= 0 {
		temp = m.Temperature
	}
	if topK <= 0 {
		topK = m.TopK
	}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	st, err := m.newState(enc)
	if err != nil {
		return nil, err
	}
	bos, pad, eos := m.Cfg.DecoderStartTokenID, cfg.PadTokenID, cfg.EosTokenID
	seq := make([][]int, NCB)
	for k := range seq {
		seq[k] = []int{bos}
	}
	finished := make([]bool, NCB)
	firstOpen := 0 // ParlerTTSLogitsProcessor.first_codebooks_unfinished
	frame := make([][]int, NCB)
	for step := 0; len(seq[0]) < L; step++ {
		t := len(seq[0]) - 1
		for k := range NCB {
			id := seq[k][t]
			switch {
			case t <= k:
				id = bos
			case t-k >= L-NCB+1:
				id = pad
			}
			frame[k] = []int{id}
		}
		var p []int
		if step == 0 {
			p = prompt
		}
		x, err := m.embed(st, p, frame)
		if err != nil {
			return nil, err
		}
		var lg [][]float32
		if step > 0 && st.crossLast != nil {
			lg, err = m.fusedStep(st, x)
		} else {
			var h *tensor.Tensor
			if h, err = m.forward(st, x); err == nil {
				lg, err = m.logits(h, h.Dim(1)-1)
			}
		}
		if err != nil {
			return nil, err
		}
		if o.Logits != nil {
			o.Logits(step, lg)
		}
		hasEOS := false
		for _, v := range seq[firstOpen] {
			if v == eos {
				hasEOS = true
				break
			}
		}
		if hasEOS && firstOpen < NCB-1 {
			firstOpen++
		}
		for k := firstOpen + 1; k < NCB; k++ {
			lg[k][eos] = float32(math.Inf(-1))
		}
		done := true
		for k := range NCB {
			var tok int
			if greedy {
				tok = parlerArgmax(lg[k])
			} else {
				tok = sampleTopK(lg[k], temp, topK, rng)
			}
			if finished[k] {
				tok = pad
			}
			seq[k] = append(seq[k], tok)
			if tok == eos {
				finished[k] = true
			}
			done = done && finished[k]
		}
		if o.Progress != nil && !o.Progress(step) {
			break
		}
		if done {
			break
		}
	}
	return seq, nil
}

// undelay applies the delay mask of a maxLength-long generation (BOS
// before codebook k's start, PAD in the closing triangle), takes each
// codebook's T−NCB aligned frames and keeps the frames whose codes all
// lie inside the codebook.
func (m *Parler) undelay(seq [][]int, maxLength int) [][]int {
	cfg := m.Cfg.Decoder
	NCB := cfg.NumCodebooks
	T := len(seq[0])
	n := max(T-NCB, 0)
	codes := make([][]int, NCB)
	keep := make([]bool, n)
	for i := range keep {
		keep[i] = true
	}
	for k := range NCB {
		codes[k] = make([]int, n)
		for i := range n {
			j := k + 1 + i
			v := seq[k][j]
			if j-k >= maxLength-NCB+1 {
				v = cfg.PadTokenID
			}
			codes[k][i] = v
			if v < 0 || v >= m.Cfg.Audio.CodebookSize {
				keep[i] = false
			}
		}
	}
	for k := range NCB {
		out := codes[k][:0]
		for i, v := range codes[k] {
			if keep[i] {
				out = append(out, v)
			}
		}
		codes[k] = out
	}
	return codes
}

func parlerArgmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

// sampleTopK samples from softmax(logits / temp) restricted to the values
// at least the k-th largest (transformers' TopKLogitsWarper keeps ties).
func sampleTopK(logits []float32, temp float64, k int, rng *rand.Rand) int {
	n := len(logits)
	thr := math.Inf(-1)
	if k > 0 && k < n {
		// A min-heap of the k largest so far: its root is the k-th largest.
		h := make([]float64, 0, k)
		for _, v := range logits {
			x := float64(float32(float64(v) / temp))
			if len(h) < k {
				h = append(h, x)
				for i := len(h) - 1; i > 0 && h[i] < h[(i-1)/2]; i = (i - 1) / 2 {
					h[i], h[(i-1)/2] = h[(i-1)/2], h[i]
				}
			} else if x > h[0] {
				h[0] = x
				for i := 0; ; {
					c := 2*i + 1
					if c+1 < k && h[c+1] < h[c] {
						c++
					}
					if c >= k || h[i] <= h[c] {
						break
					}
					h[i], h[c] = h[c], h[i]
					i = c
				}
			}
		}
		thr = h[0]
	}
	mx := math.Inf(-1)
	for _, v := range logits {
		x := float64(v) / temp
		if x >= thr && x > mx {
			mx = x
		}
	}
	if math.IsInf(mx, -1) {
		return parlerArgmax(logits)
	}
	p := make([]float64, n)
	var sum float64
	for i, v := range logits {
		x := float64(v) / temp
		if x < thr || math.IsInf(x, -1) {
			continue
		}
		p[i] = math.Exp(x - mx)
		sum += p[i]
	}
	u := rng.Float64() * sum
	for i, w := range p {
		if u < w {
			return i
		}
		u -= w
	}
	for i := n - 1; i >= 0; i-- {
		if p[i] > 0 {
			return i
		}
	}
	return parlerArgmax(logits)
}

// teacherForce runs the decoder once over the prompt and the delayed
// frames (NCB rows of T codes) and returns every position's logits,
// (P+T) rows of NCB·V, as the reference's full forward does.
func (m *Parler) teacherForce(desc, prompt []int, frames [][]int) ([][]float32, error) {
	enc, err := m.EncodeDescription(desc)
	if err != nil {
		return nil, err
	}
	st, err := m.newState(enc)
	if err != nil {
		return nil, err
	}
	x, err := m.embed(st, prompt, frames)
	if err != nil {
		return nil, err
	}
	h, err := m.forward(st, x)
	if err != nil {
		return nil, err
	}
	var out [][]float32
	for r := range h.Dim(1) {
		lg, err := m.logits(h, r)
		if err != nil {
			return nil, err
		}
		var flat []float32
		for _, row := range lg {
			flat = append(flat, row...)
		}
		out = append(out, flat)
	}
	return out, nil
}

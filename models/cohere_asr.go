package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0, 2B, and -nano, 450M;
// transformers' CohereAsrV2ForConditionalGeneration): a Conformer encoder
// with rotary attention, per-head QK RMSNorm, SwiGLU feed-forwards and
// RMSNorm (8x SiLU depthwise-separable conv subsampling as FastConformer's),
// a linear bridge, and a pre-RMSNorm Transformer decoder (causal GQA
// self-attention with RoPE and QK norm, cross-attention with QK norm, SwiGLU)
// whose output head is the tied embedding. Two auxiliary heads time the
// words: a CTC head on an early encoder block (80 ms frames) and a word
// boundary head (dilated convs over a later block and the log-mel features,
// 10 ms frames). Weights load under the release's checkpoint names.

// CohereASRConfig is config.json of a cohere_asr_v2 checkpoint.
type CohereASRConfig struct {
	ModelType string `json:"model_type"`
	Encoder   struct {
		Hidden      int        `json:"hidden_size"`
		Layers      int        `json:"num_hidden_layers"`
		Heads       int        `json:"num_attention_heads"`
		FFN         int        `json:"intermediate_size"`
		HiddenAct   string     `json:"hidden_act"`
		MLPBias     *bool      `json:"mlp_bias"`
		ConvBias    *bool      `json:"convolution_bias"`
		ConvKernel  int        `json:"conv_kernel_size"`
		SubFactor   int        `json:"subsampling_factor"`
		SubChannels int        `json:"subsampling_conv_channels"`
		SubKernel   int        `json:"subsampling_conv_kernel_size"`
		SubStride   int        `json:"subsampling_conv_stride"`
		SubAct      string     `json:"subsampler_hidden_act"`
		NumMelBins  int        `json:"num_mel_bins"`
		RMSEps      float64    `json:"rms_norm_eps"`
		HeadDim     int        `json:"head_dim"`
		Rope        ropeParams `json:"rope_parameters"`
	} `json:"encoder_config"`
	Decoder struct {
		Vocab   int        `json:"vocab_size"`
		Hidden  int        `json:"hidden_size"`
		FFN     int        `json:"intermediate_size"`
		Layers  int        `json:"num_hidden_layers"`
		Heads   int        `json:"num_attention_heads"`
		KVHeads int        `json:"num_key_value_heads"`
		HeadDim int        `json:"head_dim"`
		RMSEps  float64    `json:"rms_norm_eps"`
		MaxPos  int        `json:"max_position_embeddings"`
		Rope    ropeParams `json:"rope_parameters"`
	} `json:"decoder_config"`
	Align struct {
		TimestampLayer int    `json:"word_timestamp_layer"`
		Vocab          int    `json:"vocab_size"`
		BoundaryLayer  int    `json:"word_boundary_layer"`
		Hidden         int    `json:"hidden_size"`
		Kernel         int    `json:"kernel_size"`
		Dilations      []int  `json:"word_boundary_dilations"`
		Act            string `json:"hidden_act"`
	} `json:"alignment_head_config"`
	EOS          int64 `json:"eos_token_id"`
	DecoderStart int64 `json:"decoder_start_token_id"`
}

type ropeParams struct {
	Type  string  `json:"rope_type"`
	Theta float64 `json:"rope_theta"`
}

func (c *CohereASRConfig) defaults() error {
	e := &c.Encoder
	setInt := func(p *int, v int) {
		if *p == 0 {
			*p = v
		}
	}
	setInt(&e.Hidden, 1280)
	setInt(&e.Layers, 48)
	setInt(&e.Heads, 8)
	setInt(&e.FFN, 3840)
	setInt(&e.ConvKernel, 9)
	setInt(&e.SubFactor, 8)
	setInt(&e.SubChannels, 256)
	setInt(&e.SubKernel, 3)
	setInt(&e.SubStride, 2)
	setInt(&e.NumMelBins, 128)
	if e.HeadDim == 0 {
		e.HeadDim = e.Hidden / e.Heads
	}
	if e.RMSEps == 0 {
		e.RMSEps = 2.44140625e-10
	}
	d := &c.Decoder
	setInt(&d.Vocab, 16384)
	setInt(&d.Hidden, 1024)
	setInt(&d.FFN, 3072)
	setInt(&d.Layers, 8)
	setInt(&d.Heads, 8)
	setInt(&d.KVHeads, 4)
	setInt(&d.HeadDim, 128)
	setInt(&d.MaxPos, 4096)
	if d.RMSEps == 0 {
		d.RMSEps = 2.44140625e-10
	}
	a := &c.Align
	setInt(&a.TimestampLayer, 8)
	setInt(&a.Vocab, 14965)
	setInt(&a.BoundaryLayer, 24)
	setInt(&a.Hidden, 256)
	setInt(&a.Kernel, 5)
	if a.Dilations == nil {
		a.Dilations = []int{1, 2, 4, 8}
	}
	if c.EOS == 0 {
		c.EOS = 3
	}
	if c.DecoderStart == 0 {
		c.DecoderStart = 13764
	}
	for _, r := range []ropeParams{e.Rope, d.Rope} {
		if r.Type != "" && r.Type != "default" {
			return fmt.Errorf("cohere_asr_v2: rope_type %q (only default)", r.Type)
		}
	}
	if e.Rope.Theta == 0 {
		e.Rope.Theta = 10000
	}
	if d.Rope.Theta == 0 {
		d.Rope.Theta = 10000
	}
	for _, act := range []string{e.HiddenAct, e.SubAct} {
		if act != "" && act != "silu" {
			return fmt.Errorf("cohere_asr_v2: activation %q (only silu)", act)
		}
	}
	if a.Act != "" && a.Act != "gelu" {
		return fmt.Errorf("cohere_asr_v2: alignment head activation %q (only gelu)", a.Act)
	}
	if e.SubStride != 2 {
		return fmt.Errorf("cohere_asr_v2: subsampling stride %d (only 2)", e.SubStride)
	}
	if a.TimestampLayer < 0 || a.TimestampLayer >= e.Layers || a.BoundaryLayer < 0 || a.BoundaryLayer >= e.Layers {
		return fmt.Errorf("cohere_asr_v2: alignment layers %d / %d outside the %d encoder blocks", a.TimestampLayer, a.BoundaryLayer, e.Layers)
	}
	if a.Kernel%2 == 0 {
		return fmt.Errorf("cohere_asr_v2: word boundary kernel %d must be odd", a.Kernel)
	}
	if d.Heads%d.KVHeads != 0 {
		return fmt.Errorf("cohere_asr_v2: %d decoder heads not a multiple of %d KV heads", d.Heads, d.KVHeads)
	}
	return nil
}

// cohereEncLayer is one Macaron Conformer block, pre-RMSNorm.
type cohereEncLayer struct {
	NormFF1, NormAttn, NormConv, NormFF2 *tensor.Tensor // RMSNorm weights (D,)
	FF1, FF2                             [3]*nn.Linear  // gate, up, down
	Q, K, V, O                           *nn.Linear
	QNorm, KNorm                         *tensor.Tensor // (head_dim,)
	conv                                 conformerLayer // PW1, DW, DWB, PW2
}

type cohereDecLayer struct {
	NormSelf, NormCross, NormFF *tensor.Tensor
	Q, K, V, O                  *nn.Linear
	QNorm, KNorm                *tensor.Tensor
	CQ, CK, CV, CO              *nn.Linear
	CQNorm, CKNorm              *tensor.Tensor
	Gate, Up, Down              *nn.Linear
}

// CohereASR is a loaded Cohere Transcribe 2 checkpoint (F32 weights).
type CohereASR struct {
	Cfg     CohereASRConfig
	sub     *Conformer // the subsampling stages only
	enc     []*cohereEncLayer
	encNorm *tensor.Tensor
	bridge  *nn.Linear
	embed   *nn.Embedding // (V, Dd), also the output head
	head    *nn.Linear
	dec     []*cohereDecLayer
	decNorm *tensor.Tensor
	// alignment heads
	ctc        *nn.Linear     // word timestamp (CTC) head
	encProj    *nn.Linear     // boundary head projection of the encoder block
	subframe   []float32      // (subsampling factor, Hb)
	melProj    []*nn.Linear   // kernel-5 conv over the log-mel, one linear per tap
	melProjB   *tensor.Tensor // (Hb,)
	blocks     []cohereBoundaryBlock
	classifier *nn.Linear
	dev        device.Device
	nParams    int
}

type cohereBoundaryBlock struct {
	normW, normB *tensor.Tensor
	taps         []*nn.Linear // dilated conv, one linear per tap
	tapsB        *tensor.Tensor
	pw           *nn.Linear
	dilation     int
}

// Device returns the device the weights live on.
func (m *CohereASR) Device() device.Device { return m.dev }

// ParamCount counts the loaded weights.
func (m *CohereASR) ParamCount() int { return m.nParams }

// ReadCohereASRConfig reads config.json of a repo or folder.
func ReadCohereASRConfig(repo string) (CohereASRConfig, error) {
	var c CohereASRConfig
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return c, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("config.json: %w", err)
	}
	if c.ModelType != "cohere_asr_v2" {
		return c, fmt.Errorf("config.json: model_type %q, not cohere_asr_v2", c.ModelType)
	}
	return c, c.defaults()
}

// LoadCohereASR loads a cohere_asr_v2 repo or folder (model.safetensors under
// the release's names) onto dev in F32. Under nn.WithWeightStorage16 every
// matmul weight and the embedding table stay at the 16-bit dtype instead
// (the encoder's and decoders' straight from the checkpoint when it is in
// that dtype, the rest narrowed after the load) with F32 compute: for the
// release's BF16 checkpoint the F32 model's numbers in half the memory.
func LoadCohereASR(repo string, dev device.Device) (*CohereASR, error) {
	cfg, err := ReadCohereASRConfig(repo)
	if err != nil {
		return nil, err
	}
	hf, err := loadRepoSafetensors(repo)
	if err != nil {
		return nil, err
	}
	m, err := newCohereASR(cfg, hf, dev)
	if err != nil {
		return nil, err
	}
	if dt := nn.WeightStorageDType(dtype.F32, 2); dt != dtype.F32 {
		if _, err := StoreWeights16(m, dt); err != nil {
			return nil, err
		}
	}
	return m, nil
}

func newCohereASR(cfg CohereASRConfig, hf map[string]*tensor.Tensor, dev device.Device) (*CohereASR, error) {
	e, d, a := cfg.Encoder, cfg.Decoder, cfg.Align
	var err error
	w := &conformerWeights{hf: hf, dev: dev}
	m := &CohereASR{Cfg: cfg, dev: dev}
	m.sub = &Conformer{Cfg: ConformerConfig{
		NumMelBins: e.NumMelBins, Hidden: e.Hidden, SubsamplingFactor: e.SubFactor,
		SubsamplingChannels: e.SubChannels, SubsamplingKernel: e.SubKernel, SubsamplingSiLU: true,
	}, dev: dev, xscale: 1}
	if err = m.sub.loadSubsampling(w, "encoder.pre_encode."); err != nil {
		return nil, err
	}
	vec := func(name string, n int) (*tensor.Tensor, error) { return w.tensor(name, n) }
	bias := func(p *bool) bool { return p == nil || *p }
	D, HD := e.Hidden, e.HeadDim
	for i := range e.Layers {
		p := fmt.Sprintf("encoder.layers.%d.", i)
		l := &cohereEncLayer{}
		for _, n := range []struct {
			dst  **tensor.Tensor
			name string
			n    int
		}{{&l.NormFF1, "norm_feed_forward1.weight", D}, {&l.NormAttn, "norm_self_att.weight", D}, {&l.NormConv, "norm_conv.weight", D},
			{&l.NormFF2, "norm_feed_forward2.weight", D}, {&l.QNorm, "self_attn.q_norm.weight", HD}, {&l.KNorm, "self_attn.k_norm.weight", HD}} {
			if *n.dst, err = vec(p+n.name, n.n); err != nil {
				return nil, err
			}
		}
		mb := bias(e.MLPBias)
		for j, ff := range []string{"feed_forward1.", "feed_forward2."} {
			dst := &l.FF1
			if j == 1 {
				dst = &l.FF2
			}
			if dst[0], err = w.linear(p+ff+"gate_proj", D, e.FFN, mb); err != nil {
				return nil, err
			}
			if dst[1], err = w.linear(p+ff+"up_proj", D, e.FFN, mb); err != nil {
				return nil, err
			}
			if dst[2], err = w.linear(p+ff+"down_proj", e.FFN, D, mb); err != nil {
				return nil, err
			}
		}
		H := e.Heads
		if l.Q, err = w.linear(p+"self_attn.linear_q", D, H*HD, false); err != nil {
			return nil, err
		}
		if l.K, err = w.linear(p+"self_attn.linear_k", D, H*HD, false); err != nil {
			return nil, err
		}
		if l.V, err = w.linear(p+"self_attn.linear_v", D, H*HD, false); err != nil {
			return nil, err
		}
		if l.O, err = w.linear(p+"self_attn.linear_out", H*HD, D, true); err != nil {
			return nil, err
		}
		if err = w.convModule(&l.conv, p+"conv.", "batch_norm", D, e.ConvKernel, bias(e.ConvBias)); err != nil {
			return nil, err
		}
		m.enc = append(m.enc, l)
	}
	if m.encNorm, err = vec("encoder.final_norm.weight", D); err != nil {
		return nil, err
	}
	dp := "transf_decoder._decoder."
	Dd := d.Hidden
	if m.bridge, err = w.linear(dp+"encoder_bridge", D, Dd, false); err != nil {
		return nil, err
	}
	emb, err := w.tensor(dp+"embedding.token_embedding.weight", d.Vocab, Dd)
	if err != nil {
		return nil, err
	}
	if m.embed, err = nn.NewEmbeddingFromWeight(emb); err != nil {
		return nil, err
	}
	if m.head, err = nn.NewLinearPlaceholder(Dd, d.Vocab, false, dev); err != nil {
		return nil, err
	}
	if err = m.head.SetWeight(emb); err != nil {
		return nil, err
	}
	if m.decNorm, err = vec(dp+"final_norm.weight", Dd); err != nil {
		return nil, err
	}
	H, KH, DH := d.Heads, d.KVHeads, d.HeadDim
	for i := range d.Layers {
		p := fmt.Sprintf("%slayers.%d.", dp, i)
		l := &cohereDecLayer{}
		for _, n := range []struct {
			dst  **tensor.Tensor
			name string
			n    int
		}{{&l.NormSelf, "self_norm.weight", Dd}, {&l.NormCross, "cross_norm.weight", Dd}, {&l.NormFF, "ffn_norm.weight", Dd},
			{&l.QNorm, "self_attention.q_norm.weight", DH}, {&l.KNorm, "self_attention.k_norm.weight", DH},
			{&l.CQNorm, "cross_attention.q_norm.weight", DH}, {&l.CKNorm, "cross_attention.k_norm.weight", DH}} {
			if *n.dst, err = vec(p+n.name, n.n); err != nil {
				return nil, err
			}
		}
		for _, f := range []struct {
			dst     **nn.Linear
			name    string
			in, out int
		}{
			{&l.Q, "self_attention.q_proj", Dd, H * DH}, {&l.K, "self_attention.k_proj", Dd, KH * DH},
			{&l.V, "self_attention.v_proj", Dd, KH * DH}, {&l.O, "self_attention.o_proj", H * DH, Dd},
			{&l.CQ, "cross_attention.q_proj", Dd, H * DH}, {&l.CK, "cross_attention.k_proj", Dd, H * DH},
			{&l.CV, "cross_attention.v_proj", Dd, H * DH}, {&l.CO, "cross_attention.o_proj", H * DH, Dd},
			{&l.Gate, "ffn.gate_proj", Dd, d.FFN}, {&l.Up, "ffn.up_proj", Dd, d.FFN}, {&l.Down, "ffn.down_proj", d.FFN, Dd},
		} {
			if *f.dst, err = w.linear(p+f.name, f.in, f.out, false); err != nil {
				return nil, err
			}
		}
		m.dec = append(m.dec, l)
	}
	// Alignment heads (optional: a checkpoint without aux_ctc transcribes only).
	ctcName := fmt.Sprintf("aux_ctc.heads.%d.net.1", a.TimestampLayer)
	if w.has(ctcName + ".weight") {
		if m.ctc, err = w.linear(ctcName, D, a.Vocab, true); err != nil {
			return nil, err
		}
		bp := "aux_ctc.boundary_head."
		Hb, K := a.Hidden, a.Kernel
		if m.encProj, err = w.linear(bp+"enc_proj", D, Hb, true); err != nil {
			return nil, err
		}
		if m.subframe, err = w.host(bp+"sub", e.SubFactor*Hb); err != nil {
			return nil, err
		}
		if m.melProj, err = convTaps(w, bp+"mel_proj.weight", Hb, e.NumMelBins, 5); err != nil {
			return nil, err
		}
		if m.melProjB, err = vec(bp+"mel_proj.bias", Hb); err != nil {
			return nil, err
		}
		for i, dil := range a.Dilations {
			p := fmt.Sprintf("%sblocks.%d.", bp, i)
			b := cohereBoundaryBlock{dilation: dil}
			if b.normW, err = vec(p+"norm.weight", Hb); err != nil {
				return nil, err
			}
			if b.normB, err = vec(p+"norm.bias", Hb); err != nil {
				return nil, err
			}
			if b.taps, err = convTaps(w, p+"conv.weight", Hb, Hb, K); err != nil {
				return nil, err
			}
			if b.tapsB, err = vec(p+"conv.bias", Hb); err != nil {
				return nil, err
			}
			if b.pw, err = w.linear(p+"pw", Hb, Hb, true); err != nil {
				return nil, err
			}
			m.blocks = append(m.blocks, b)
		}
		if m.classifier, err = w.linear(bp+"out", Hb, 2, true); err != nil {
			return nil, err
		}
	}
	m.nParams = w.n
	return m, nil
}

// convTaps splits a Conv1d weight (out, in, k) into k linears (out × in).
func convTaps(w *conformerWeights, name string, out, in, k int) ([]*nn.Linear, error) {
	v, err := w.host(name, out*in*k)
	if err != nil {
		return nil, err
	}
	taps := make([]*nn.Linear, k)
	for j := range k {
		col := make([]float32, out*in)
		for o := range out {
			for i := range in {
				col[o*in+i] = v[(o*in+i)*k+j]
			}
		}
		t, err := tensor.New(col, []int{out, in}, w.dev)
		if err != nil {
			return nil, err
		}
		if taps[j], err = nn.NewLinearPlaceholder(in, out, false, w.dev); err != nil {
			return nil, err
		}
		if err = taps[j].SetWeight(t); err != nil {
			return nil, err
		}
	}
	return taps, nil
}

// SubsampledLen is the encoder frame count for `frames` feature frames.
func (m *CohereASR) SubsampledLen(frames int) int { return m.sub.Cfg.SubsampledLen(frames) }

// CohereEncoding is one encoder pass: the final (normed) output and the
// outputs of the two blocks the alignment heads read (before the final norm).
type CohereEncoding struct {
	Out       *tensor.Tensor // (T', Hidden)
	Timestamp *tensor.Tensor // block word_timestamp_layer
	Boundary  *tensor.Tensor // block word_boundary_layer
}

// Encode runs the encoder on (NumMelBins × frames) row-major features (the
// valid frames of CohereASRFeatures).
func (m *CohereASR) Encode(mel []float32, frames int) (*CohereEncoding, error) {
	F := m.Cfg.Encoder.NumMelBins
	if frames <= 0 || len(mel) != F*frames {
		return nil, fmt.Errorf("CohereASR.Encode: %d values for %d frames of %d bins", len(mel), frames, F)
	}
	tm := make([]float32, frames*F)
	for b := range F {
		for t := range frames {
			tm[t*F+b] = mel[b*frames+t]
		}
	}
	x, err := tensor.New(tm, []int{1, 1, frames, F}, m.dev)
	if err != nil {
		return nil, err
	}
	if x, err = m.sub.subsample(x); err != nil {
		return nil, err
	}
	T := x.Dim(0)
	pos := make([]int64, T)
	for i := range pos {
		pos[i] = int64(i)
	}
	posT, err := tensor.New(pos, []int{T}, m.dev)
	if err != nil {
		return nil, err
	}
	res := &CohereEncoding{}
	for i, l := range m.enc {
		if x, err = m.encBlock(l, x, posT); err != nil {
			return nil, err
		}
		if i == m.Cfg.Align.TimestampLayer {
			res.Timestamp = x
		}
		if i == m.Cfg.Align.BoundaryLayer {
			res.Boundary = x
		}
	}
	if res.Out, err = ops.RMSNorm(x, m.encNorm, m.Cfg.Encoder.RMSEps); err != nil {
		return nil, err
	}
	return res, nil
}

func cohereSwiGLU(x *tensor.Tensor, gate, up, down *nn.Linear) (*tensor.Tensor, error) {
	g, err := gate.Forward(x)
	if err != nil {
		return nil, err
	}
	if g, err = ops.SiLU(g); err != nil {
		return nil, err
	}
	u, err := up.Forward(x)
	if err != nil {
		return nil, err
	}
	if g, err = ops.Mul(g, u); err != nil {
		return nil, err
	}
	return down.Forward(g)
}

func (m *CohereASR) encBlock(l *cohereEncLayer, x, pos *tensor.Tensor) (*tensor.Tensor, error) {
	eps := m.Cfg.Encoder.RMSEps
	ff := func(x, norm *tensor.Tensor, f [3]*nn.Linear) (*tensor.Tensor, error) {
		h, err := ops.RMSNorm(x, norm, eps)
		if err != nil {
			return nil, err
		}
		if h, err = cohereSwiGLU(h, f[0], f[1], f[2]); err != nil {
			return nil, err
		}
		if h, err = ops.Affine(h, 0.5, 0); err != nil {
			return nil, err
		}
		return ops.Add(x, h)
	}
	x, err := ff(x, l.NormFF1, l.FF1)
	if err != nil {
		return nil, err
	}
	h, err := ops.RMSNorm(x, l.NormAttn, eps)
	if err != nil {
		return nil, err
	}
	e := m.Cfg.Encoder
	if h, err = selfAttention(h, l.Q, l.K, l.V, l.O, l.QNorm, l.KNorm, pos, e.Heads, e.Heads, e.HeadDim, e.Rope.Theta, eps); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, h); err != nil {
		return nil, err
	}
	if h, err = ops.RMSNorm(x, l.NormConv, eps); err != nil {
		return nil, err
	}
	if h, err = (&Conformer{Cfg: ConformerConfig{Hidden: e.Hidden}}).convModule(&l.conv, h); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, h); err != nil {
		return nil, err
	}
	return ff(x, l.NormFF2, l.FF2)
}

// qkHeads projects x (T, D) to (H, T, hd), RMS-normed per head when norm is
// set, rotated by RoPE when pos is set.
func qkHeads(x *tensor.Tensor, lin *nn.Linear, norm, pos *tensor.Tensor, H, hd int, theta, eps float64) (*tensor.Tensor, error) {
	T := x.Dim(0)
	y, err := lin.Forward(x)
	if err != nil {
		return nil, err
	}
	if y, err = autograd.Reshape(y, T, H, hd); err != nil {
		return nil, err
	}
	if norm != nil {
		if y, err = ops.RMSNorm(y, norm, eps); err != nil {
			return nil, err
		}
	}
	if y, err = autograd.Permute(y, 1, 0, 2); err != nil {
		return nil, err
	}
	if y, err = autograd.Contiguous(y); err != nil {
		return nil, err
	}
	if pos != nil {
		if y, err = ops.RoPE(y, pos, theta); err != nil {
			return nil, err
		}
	}
	return y, nil
}

// attendHeads is softmax(q kᵀ / √hd) v over (H, Tq, hd) queries and
// (KH, Tk, hd) keys and values (GQA: each KV head serves H/KH query heads),
// returned as (Tq, H·hd).
func attendHeads(q, k, v *tensor.Tensor, H, KH, hd int) (*tensor.Tensor, error) {
	Tq, Tk := q.Dim(1), k.Dim(1)
	var err error
	if KH != H {
		if k, err = repeatKV(k, H/KH, 1, KH, Tk, hd); err != nil {
			return nil, err
		}
		if v, err = repeatKV(v, H/KH, 1, KH, Tk, hd); err != nil {
			return nil, err
		}
		if k, err = autograd.Reshape(k, H, Tk, hd); err != nil {
			return nil, err
		}
		if v, err = autograd.Reshape(v, H, Tk, hd); err != nil {
			return nil, err
		}
	}
	kT, err := autograd.Transpose(k, 1, 2)
	if err != nil {
		return nil, err
	}
	if kT, err = autograd.Contiguous(kT); err != nil {
		return nil, err
	}
	s, err := autograd.MatMul(q, kT)
	if err != nil {
		return nil, err
	}
	if s, err = ops.Affine(s, 1/math.Sqrt(float64(hd)), 0); err != nil {
		return nil, err
	}
	if s, err = ops.Softmax(s, -1); err != nil {
		return nil, err
	}
	ctx, err := autograd.MatMul(s, v) // (H, Tq, hd)
	if err != nil {
		return nil, err
	}
	if ctx, err = autograd.Permute(ctx, 1, 0, 2); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Contiguous(ctx); err != nil {
		return nil, err
	}
	return autograd.Reshape(ctx, Tq, H*hd)
}

// selfAttention is bidirectional attention with per-head QK RMSNorm before
// RoPE (the encoder's), on (T, D).
func selfAttention(x *tensor.Tensor, Q, K, V, O *nn.Linear, qn, kn, pos *tensor.Tensor, H, KH, hd int, theta, eps float64) (*tensor.Tensor, error) {
	q, err := qkHeads(x, Q, qn, pos, H, hd, theta, eps)
	if err != nil {
		return nil, err
	}
	k, err := qkHeads(x, K, kn, pos, KH, hd, theta, eps)
	if err != nil {
		return nil, err
	}
	v, err := qkHeads(x, V, nil, nil, KH, hd, theta, eps)
	if err != nil {
		return nil, err
	}
	ctx, err := attendHeads(q, k, v, H, KH, hd)
	if err != nil {
		return nil, err
	}
	return O.Forward(ctx)
}

// CohereDecoderState is the decoder's KV cache: self-attention keys and
// values per layer, and the cross-attention keys and values of one encoding.
type CohereDecoderState struct {
	k, v   []*tensor.Tensor // (KH, L, hd)
	ck, cv []*tensor.Tensor // (H, T', hd)
	pos    int
}

// NewDecoderState projects an encoding for the decoder's cross-attention.
func (m *CohereASR) NewDecoderState(enc *tensor.Tensor) (*CohereDecoderState, error) {
	d := m.Cfg.Decoder
	mem, err := m.bridge.Forward(enc)
	if err != nil {
		return nil, err
	}
	s := &CohereDecoderState{k: make([]*tensor.Tensor, len(m.dec)), v: make([]*tensor.Tensor, len(m.dec))}
	for _, l := range m.dec {
		k, err := qkHeads(mem, l.CK, l.CKNorm, nil, d.Heads, d.HeadDim, 0, d.RMSEps)
		if err != nil {
			return nil, err
		}
		v, err := qkHeads(mem, l.CV, nil, nil, d.Heads, d.HeadDim, 0, d.RMSEps)
		if err != nil {
			return nil, err
		}
		s.ck, s.cv = append(s.ck, k), append(s.cv, v)
	}
	return s, nil
}

// Step feeds one token at the state's next position and returns the logits
// over the vocabulary.
func (m *CohereASR) Step(s *CohereDecoderState, tok int64) ([]float32, error) {
	d := m.Cfg.Decoder
	ids, err := tensor.New([]int64{tok}, []int{1}, m.dev)
	if err != nil {
		return nil, err
	}
	x, err := m.embed.Forward(ids)
	if err != nil {
		return nil, err
	}
	pos, err := tensor.New([]int64{int64(s.pos)}, []int{1}, m.dev)
	if err != nil {
		return nil, err
	}
	for i, l := range m.dec {
		h, err := ops.RMSNorm(x, l.NormSelf, d.RMSEps)
		if err != nil {
			return nil, err
		}
		q, err := qkHeads(h, l.Q, l.QNorm, pos, d.Heads, d.HeadDim, d.Rope.Theta, d.RMSEps)
		if err != nil {
			return nil, err
		}
		k, err := qkHeads(h, l.K, l.KNorm, pos, d.KVHeads, d.HeadDim, d.Rope.Theta, d.RMSEps)
		if err != nil {
			return nil, err
		}
		v, err := qkHeads(h, l.V, nil, nil, d.KVHeads, d.HeadDim, 0, d.RMSEps)
		if err != nil {
			return nil, err
		}
		if s.k[i] != nil {
			if k, err = ops.Concat([]*tensor.Tensor{s.k[i], k}, 1); err != nil {
				return nil, err
			}
			if v, err = ops.Concat([]*tensor.Tensor{s.v[i], v}, 1); err != nil {
				return nil, err
			}
		}
		s.k[i], s.v[i] = k, v
		ctx, err := attendHeads(q, k, v, d.Heads, d.KVHeads, d.HeadDim)
		if err != nil {
			return nil, err
		}
		if h, err = l.O.Forward(ctx); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, h); err != nil {
			return nil, err
		}
		if h, err = ops.RMSNorm(x, l.NormCross, d.RMSEps); err != nil {
			return nil, err
		}
		if q, err = qkHeads(h, l.CQ, l.CQNorm, nil, d.Heads, d.HeadDim, 0, d.RMSEps); err != nil {
			return nil, err
		}
		if ctx, err = attendHeads(q, s.ck[i], s.cv[i], d.Heads, d.Heads, d.HeadDim); err != nil {
			return nil, err
		}
		if h, err = l.CO.Forward(ctx); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, h); err != nil {
			return nil, err
		}
		if h, err = ops.RMSNorm(x, l.NormFF, d.RMSEps); err != nil {
			return nil, err
		}
		if h, err = cohereSwiGLU(h, l.Gate, l.Up, l.Down); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, h); err != nil {
			return nil, err
		}
	}
	s.pos++
	if x, err = ops.RMSNorm(x, m.decNorm, d.RMSEps); err != nil {
		return nil, err
	}
	logits, err := m.head.Forward(x)
	if err != nil {
		return nil, err
	}
	return kHost(logits)
}

// Generate decodes greedily after prompt (the decoder start token and the
// task tokens, CohereASRTokens.Prompt) until EOS or maxNew new tokens
// (0: up to the 512 tokens of generation_config.json). onStep, when set, gets
// each step's logits (the step that produced token i of the result).
// Returns the new tokens, EOS included when reached.
func (m *CohereASR) Generate(enc *tensor.Tensor, prompt []int64, maxNew int, onStep func([]float32)) ([]int64, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("CohereASR.Generate: empty prompt")
	}
	if maxNew <= 0 {
		maxNew = cohereASRMaxLength - len(prompt)
	}
	s, err := m.NewDecoderState(enc)
	if err != nil {
		return nil, err
	}
	var logits []float32
	for _, t := range prompt {
		if logits, err = m.Step(s, t); err != nil {
			return nil, err
		}
	}
	var out []int64
	for len(out) < maxNew {
		if onStep != nil {
			onStep(logits)
		}
		best := 0
		for i, v := range logits {
			if v > logits[best] {
				best = i
			}
		}
		out = append(out, int64(best))
		if int64(best) == m.Cfg.EOS || len(out) == maxNew {
			break
		}
		if logits, err = m.Step(s, int64(best)); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// cohereASRMaxLength is generation_config.json's max_length (prompt included).
const cohereASRMaxLength = 512

// WordTimestampLogits is the CTC head over the encoder frames: (T', Va).
func (m *CohereASR) WordTimestampLogits(e *CohereEncoding) ([]float32, error) {
	if m.ctc == nil {
		return nil, fmt.Errorf("cohere_asr_v2: checkpoint has no word timestamp head")
	}
	y, err := m.ctc.Forward(e.Timestamp)
	if err != nil {
		return nil, err
	}
	return kHost(y)
}

// WordBoundaryLogits is the word boundary head: word-start and word-end
// logits per spectrogram frame, (frames, 2) row-major, from the encoding of
// mel (NumMelBins × frames, the features Encode took).
func (m *CohereASR) WordBoundaryLogits(e *CohereEncoding, mel []float32, frames int) ([]float32, error) {
	if m.ctc == nil {
		return nil, fmt.Errorf("cohere_asr_v2: checkpoint has no word boundary head")
	}
	F, Hb, sf := m.Cfg.Encoder.NumMelBins, m.Cfg.Align.Hidden, m.Cfg.Encoder.SubFactor
	// encoder frames → spectrogram frames: each frame repeated sf times plus
	// a learned sub-frame embedding, cut (or zero-padded) to `frames`
	p, err := m.encProj.Forward(e.Boundary)
	if err != nil {
		return nil, err
	}
	ph, err := kHost(p)
	if err != nil {
		return nil, err
	}
	Te := e.Boundary.Dim(0)
	up := make([]float32, frames*Hb)
	for f := range min(frames, Te*sf) {
		src, sub := ph[(f/sf)*Hb:(f/sf+1)*Hb], m.subframe[(f%sf)*Hb:(f%sf+1)*Hb]
		for c := range Hb {
			up[f*Hb+c] = src[c] + sub[c]
		}
	}
	tm := make([]float32, frames*F)
	for b := range F {
		for t := range frames {
			tm[t*F+b] = mel[b*frames+t]
		}
	}
	melT, err := tensor.New(tm, []int{frames, F}, m.dev)
	if err != nil {
		return nil, err
	}
	mp, err := convTime(melT, m.melProj, m.melProjB, 1)
	if err != nil {
		return nil, err
	}
	x, err := tensor.New(up, []int{frames, Hb}, m.dev)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, mp); err != nil {
		return nil, err
	}
	for _, b := range m.blocks {
		h, err := cohereGroupNorm1(x, b.normW, b.normB)
		if err != nil {
			return nil, err
		}
		if h, err = convTime(h, b.taps, b.tapsB, b.dilation); err != nil {
			return nil, err
		}
		if h, err = ops.GeluErf(h); err != nil {
			return nil, err
		}
		if h, err = b.pw.Forward(h); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, h); err != nil {
			return nil, err
		}
	}
	y, err := m.classifier.Forward(x)
	if err != nil {
		return nil, err
	}
	return kHost(y)
}

// convTime is a same-padded Conv1d along time on (T, Cin) rows: one linear
// per tap over the zero-padded input shifted by tap·dilation, then the bias.
func convTime(x *tensor.Tensor, taps []*nn.Linear, b *tensor.Tensor, dilation int) (*tensor.Tensor, error) {
	T, k := x.Dim(0), len(taps)
	pad := dilation * (k / 2)
	xp, err := ops.Pad(x, 0, pad, pad)
	if err != nil {
		return nil, err
	}
	var acc *tensor.Tensor
	for j, tap := range taps {
		v, err := narrowContig(xp, 0, j*dilation, T)
		if err != nil {
			return nil, err
		}
		if v, err = tap.Forward(v); err != nil {
			return nil, err
		}
		if acc != nil {
			if v, err = ops.Add(acc, v); err != nil {
				return nil, err
			}
		}
		acc = v
	}
	return ops.Add(acc, b)
}

// cohereGroupNorm1 is GroupNorm with one group (statistics over all of (T, C)) and
// a per-channel affine, on (T, C) rows; eps 1e-5.
func cohereGroupNorm1(x, w, b *tensor.Tensor) (*tensor.Tensor, error) {
	T, C := x.Dim(0), x.Dim(1)
	xt, err := transposeContig(x, 0, 1) // (C, T)
	if err != nil {
		return nil, err
	}
	if xt, err = xt.Reshape(1, C, T, 1); err != nil {
		return nil, err
	}
	y, err := ops.GroupNorm(xt, w, b, 1, 1e-5)
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(C, T); err != nil {
		return nil, err
	}
	return transposeContig(y, 0, 1)
}

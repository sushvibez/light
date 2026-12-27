package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Florence-2 (microsoft/Florence-2-base 0.23B and -large 0.77B, MIT): a
// DaViT image encoder, a projector to the language model's width and a
// BART encoder-decoder. The image's tokens go in front of the task
// prompt's in the BART encoder; the decoder writes the answer, with boxes
// as <loc_0> .. <loc_999> tokens (florence2_tasks.go turns tasks into
// prompts and answers into text, boxes or quads).
//
// DaViT stages: a strided convolution embeds the stage (LayerNorm after it
// on the first stage, before it on the others), then blocks of a spatial
// half (3 x 3 depthwise convolution as a residual, windowed self-attention
// over non-overlapping windows, the last ones zero-padded; depthwise
// convolution again; MLP) and a channel half (the same with grouped
// channel attention: each group's channels attend to each other over all
// tokens). The projector adds learned 2-D (column, row) and cosine
// temporal position embeddings, prepends the mean token, and projects
// with a LayerNorm. BART is post-LayerNorm with learned positions (offset
// 2), exact GELU and the LM head tied to the token embeddings (plus
// final_logits_bias in the original checkpoints).
//
// Both checkpoint layouts load: microsoft/Florence-2-* (the remote code's
// names) and florence-community/Florence-2-* (transformers' Florence2).
type Florence2 struct {
	Cfg Florence2Config

	Stages []*florence2Stage

	Proj               *nn.Linear // image_projection, no bias
	ProjNorm           idolNorm
	posRow, posCol     []float32 // (P, C/2), (P, C - C/2) on the host
	temporal0          []float32 // pos_idx_to_embed[0] (C)
	posW, posC, maxPos int       // C, column width, rows of each table

	embHost        *tensor.Tensor // shared (V, D) on the host (file dtype)
	EncPos, DecPos *tensor.Tensor // (P + 2, D)
	EncEmbNorm     idolNorm
	DecEmbNorm     idolNorm
	Enc, Dec       []*florence2BartLayer
	LMHead         *nn.Linear // tied to the shared embedding, bias = final_logits_bias
	dev            device.Device
}

// Florence2Config is what the port reads from config.json (either layout).
type Florence2Config struct {
	PatchSize, PatchStride, PatchPadding []int
	PatchPrenorm                         []bool
	Dims, Heads, Groups, Depths          []int
	Window                               int

	DModel, EncLayers, DecLayers, EncHeads, DecHeads, VocabSize int
	BOS, EOS, Pad, DecoderStart                                 int
	ForcedBOS, ForcedEOS                                        int // -1: none
	NoRepeatNgram, NumBeams                                     int
	LengthPenalty                                               float64 // beam search (default 1)
	EarlyStopping                                               string  // beam search: "false" (default), "true" or "never"
	ScaleEmbedding                                              bool
}

type florence2Stage struct {
	W, B         *tensor.Tensor // patch embedding convolution
	Stride, Pad  int
	Norm         idolNorm
	PreNorm      bool
	Blocks       []*florence2Block // spatial, channel, spatial, channel ...
	Heads, Group int
}

// florence2Block is one half of a DaViT block: spatial (window attention,
// Heads heads) or channel (channel attention, Heads groups).
type florence2Block struct {
	Channel      bool
	Heads        int
	DW1, DW2     *florence2DW
	Norm1, Norm2 idolNorm
	QKV, Proj    *nn.Linear
	FC1, FC2     *nn.Linear
}

// florence2DW is a 3 x 3 depthwise convolution (padding 1) on
// channel-last maps: nine shifted copies scaled per channel.
type florence2DW struct {
	Taps [9]*tensor.Tensor // (C,) per (ky, kx)
	B    *tensor.Tensor    // (C,)
}

// florence2BartLayer is a BART encoder layer, or with Cross a decoder layer.
type florence2BartLayer struct {
	Self, Cross                   *florence2BartAttn
	SelfNorm, CrossNorm, LastNorm idolNorm
	FC1, FC2                      *nn.Linear
}

type florence2BartAttn struct {
	Q, K, V, O *nn.Linear
	Heads      int
}

const florence2Eps = 1e-5

// LoadFlorence2Config reads config.json (microsoft's dim_embed or
// transformers' embed_dim).
func LoadFlorence2Config(path string) (Florence2Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Florence2Config{}, err
	}
	var j struct {
		Text struct {
			DModel          int             `json:"d_model"`
			EncLayers       int             `json:"encoder_layers"`
			DecLayers       int             `json:"decoder_layers"`
			EncHeads        int             `json:"encoder_attention_heads"`
			DecHeads        int             `json:"decoder_attention_heads"`
			Vocab           int             `json:"vocab_size"`
			BOS             *int            `json:"bos_token_id"`
			EOS             *int            `json:"eos_token_id"`
			Pad             *int            `json:"pad_token_id"`
			DecStart        *int            `json:"decoder_start_token_id"`
			ForcedBOS       *int            `json:"forced_bos_token_id"`
			ForcedEOS       *int            `json:"forced_eos_token_id"`
			NoRepeat        int             `json:"no_repeat_ngram_size"`
			NumBeams        int             `json:"num_beams"`
			LengthPenalty   *float64        `json:"length_penalty"`
			EarlyStopping   json.RawMessage `json:"early_stopping"`
			Act             string          `json:"activation_function"`
			Scale           bool            `json:"scale_embedding"`
			NormalizeBefore bool            `json:"normalize_before"`
			FinalNorm       bool            `json:"add_final_layer_norm"`
		} `json:"text_config"`
		Vision struct {
			DimEmbed     []int    `json:"dim_embed"`
			EmbedDim     []int    `json:"embed_dim"`
			NumHeads     []int    `json:"num_heads"`
			NumGroups    []int    `json:"num_groups"`
			Depths       []int    `json:"depths"`
			PatchSize    []int    `json:"patch_size"`
			PatchStride  []int    `json:"patch_stride"`
			PatchPadding []int    `json:"patch_padding"`
			PatchPrenorm []bool   `json:"patch_prenorm"`
			Window       int      `json:"window_size"`
			Sources      []string `json:"image_feature_source"`
		} `json:"vision_config"`
	}
	if err := json.Unmarshal(raw, &j); err != nil {
		return Florence2Config{}, fmt.Errorf("florence2: %s: %w", path, err)
	}
	t, v := j.Text, j.Vision
	or := func(p *int, d int) int {
		if p == nil {
			return d
		}
		return *p
	}
	c := Florence2Config{
		PatchSize: v.PatchSize, PatchStride: v.PatchStride, PatchPadding: v.PatchPadding, PatchPrenorm: v.PatchPrenorm,
		Dims: v.DimEmbed, Heads: v.NumHeads, Groups: v.NumGroups, Depths: v.Depths, Window: v.Window,
		DModel: t.DModel, EncLayers: t.EncLayers, DecLayers: t.DecLayers, EncHeads: t.EncHeads, DecHeads: t.DecHeads,
		VocabSize: t.Vocab, BOS: or(t.BOS, 0), EOS: or(t.EOS, 2), Pad: or(t.Pad, 1), DecoderStart: or(t.DecStart, 2),
		ForcedBOS: or(t.ForcedBOS, -1), ForcedEOS: or(t.ForcedEOS, -1), NoRepeatNgram: t.NoRepeat, NumBeams: t.NumBeams,
		ScaleEmbedding: t.Scale, LengthPenalty: 1, EarlyStopping: "false",
	}
	beamCfg := func(lp *float64, es json.RawMessage) {
		if lp != nil {
			c.LengthPenalty = *lp
		}
		switch string(es) {
		case "true", "false":
			c.EarlyStopping = string(es)
		case `"never"`:
			c.EarlyStopping = "never"
		}
	}
	beamCfg(t.LengthPenalty, t.EarlyStopping)
	// transformers' layout (florence-community/) keeps the generation
	// settings in generation_config.json only (forced_eos_token_id among
	// them); generate() reads that file first, so its values win.
	if raw, err := os.ReadFile(filepath.Join(filepath.Dir(path), "generation_config.json")); err == nil {
		var g struct {
			BOS           *int            `json:"bos_token_id"`
			EOS           *int            `json:"eos_token_id"`
			Pad           *int            `json:"pad_token_id"`
			DecStart      *int            `json:"decoder_start_token_id"`
			ForcedBOS     *int            `json:"forced_bos_token_id"`
			ForcedEOS     *int            `json:"forced_eos_token_id"`
			NoRepeat      *int            `json:"no_repeat_ngram_size"`
			NumBeams      *int            `json:"num_beams"`
			LengthPenalty *float64        `json:"length_penalty"`
			EarlyStopping json.RawMessage `json:"early_stopping"`
		}
		if json.Unmarshal(raw, &g) == nil {
			c.BOS, c.EOS, c.Pad, c.DecoderStart = or(g.BOS, c.BOS), or(g.EOS, c.EOS), or(g.Pad, c.Pad), or(g.DecStart, c.DecoderStart)
			c.ForcedBOS, c.ForcedEOS = or(g.ForcedBOS, c.ForcedBOS), or(g.ForcedEOS, c.ForcedEOS)
			c.NoRepeatNgram, c.NumBeams = or(g.NoRepeat, c.NoRepeatNgram), or(g.NumBeams, c.NumBeams)
			beamCfg(g.LengthPenalty, g.EarlyStopping)
		}
	}
	if c.Dims == nil {
		c.Dims = v.EmbedDim
	}
	n := len(c.Dims)
	switch {
	case n == 0 || len(c.Heads) != n || len(c.Groups) != n || len(c.Depths) != n || len(c.PatchSize) != n ||
		len(c.PatchStride) != n || len(c.PatchPadding) != n || len(c.PatchPrenorm) != n || c.Window <= 0:
		return c, fmt.Errorf("florence2: %s: incomplete vision_config", path)
	case c.DModel <= 0 || c.EncHeads <= 0 || c.DecHeads <= 0 || c.DModel%c.EncHeads != 0 || c.DModel%c.DecHeads != 0:
		return c, fmt.Errorf("florence2: %s: bad text_config (d_model %d, heads %d / %d)", path, c.DModel, c.EncHeads, c.DecHeads)
	case t.Act != "" && t.Act != "gelu":
		return c, fmt.Errorf("florence2: activation %q not supported (gelu)", t.Act)
	case t.NormalizeBefore || t.FinalNorm:
		return c, fmt.Errorf("florence2: pre-LayerNorm BART not supported")
	case v.Sources != nil && !slices.Equal(v.Sources, []string{"spatial_avg_pool", "temporal_avg_pool"}):
		return c, fmt.Errorf("florence2: image_feature_source %v not supported", v.Sources)
	}
	return c, nil
}

// Florence2ImageProcessor is Florence-2's CLIPImageProcessor: dir's
// preprocessor_config.json (a bicubic resize to 768 x 768, no crop,
// ImageNet mean and std in the checkpoints), with those as the defaults.
func Florence2ImageProcessor(dir string) (ImageProcessorConfig, error) {
	c, err := LoadImageProcessor(dir, "")
	if err != nil {
		return c, err
	}
	if c.Size == nil {
		c.Size = map[string]int{"height": 768, "width": 768}
	}
	if c.ImageMean == nil || c.ImageStd == nil {
		c.ImageMean, c.ImageStd = imagenetDefMean, imagenetDefStd
	}
	return c, nil
}

// --- loading -----------------------------------------------------------------

var florence2ConvProj = regexp.MustCompile(`^(vision_tower\.convs\.\d+)\.proj\.`)

// florence2Key maps a checkpoint name of either layout to transformers'
// Florence2ForConditionalGeneration name without its "model." prefix.
// microsoft's image_projection (a bare (in, out) matrix) is handled by the
// loader.
func florence2Key(k string) string {
	k = strings.TrimPrefix(k, "model.")
	switch {
	case strings.HasPrefix(k, "vision_tower."):
		k = florence2ConvProj.ReplaceAllString(k, "${1}.conv.")
		k = strings.Replace(k, ".fn.dw.", ".", 1)
		k = strings.Replace(k, "window_attn.norm.", "norm1.", 1)
		k = strings.Replace(k, "channel_attn.norm.", "norm1.", 1)
		k = strings.Replace(k, "_attn.fn.", "_attn.", 1)
		k = strings.Replace(k, "ffn.norm.", "norm2.", 1)
		k = strings.Replace(k, "ffn.fn.net.", "ffn.", 1)
	case strings.HasPrefix(k, "language_model.model."):
		k = "language_model." + strings.TrimPrefix(k, "language_model.model.")
	case k == "language_model.final_logits_bias":
		k = "final_logits_bias"
	case strings.HasPrefix(k, "image_pos_embed."):
		k = "multi_modal_projector.image_position_embed." + strings.TrimPrefix(k, "image_pos_embed.")
	case strings.HasPrefix(k, "image_proj_norm.") || strings.HasPrefix(k, "visual_temporal_embed."):
		k = "multi_modal_projector." + k
	}
	return k
}

// LoadFlorence2 loads a Florence-2 checkpoint (a folder with config.json
// and model.safetensors, or the .safetensors file with config.json beside
// it) onto dev at F32.
func LoadFlorence2(path string, dev device.Device) (*Florence2, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	dir, file := path, filepath.Join(path, "model.safetensors")
	if !st.IsDir() {
		dir, file = filepath.Dir(path), path
	}
	cfg, err := LoadFlorence2Config(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	l, err := newIdolLoader(file)
	if err != nil {
		return nil, err
	}
	l.dev = dev
	hf := make(map[string]*tensor.Tensor, len(l.hf))
	for k, t := range l.hf {
		if k == "image_projection" { // microsoft: x @ W, (in, out)
			if t, err = florence2Transpose(t); err != nil {
				return nil, err
			}
			k = "multi_modal_projector.image_projection.weight"
		}
		hf[florence2Key(k)] = t
	}
	l.hf = hf
	m := &Florence2{Cfg: cfg, dev: dev}

	norm := func(name string) idolNorm {
		return idolNorm{W: l.param(name + ".weight"), B: l.param(name + ".bias"), Eps: florence2Eps}
	}
	for s := range cfg.Dims {
		p := fmt.Sprintf("vision_tower.convs.%d", s)
		st := &florence2Stage{W: l.param(p + ".conv.weight"), B: l.param(p + ".conv.bias"), Stride: cfg.PatchStride[s],
			Pad: cfg.PatchPadding[s], Norm: norm(p + ".norm"), PreNorm: cfg.PatchPrenorm[s]}
		for i := range cfg.Depths[s] {
			for _, half := range []string{"spatial_block", "channel_block"} {
				q := fmt.Sprintf("vision_tower.blocks.%d.%d.%s", s, i, half)
				attn := q + ".window_attn"
				b := &florence2Block{Heads: cfg.Heads[s]}
				if half == "channel_block" {
					attn, b.Channel, b.Heads = q+".channel_attn", true, cfg.Groups[s]
				}
				b.DW1, b.DW2 = l.florence2DW(q+".conv1"), l.florence2DW(q+".conv2")
				b.Norm1, b.Norm2 = norm(q+".norm1"), norm(q+".norm2")
				b.QKV, b.Proj = l.linear(attn+".qkv"), l.linear(attn+".proj")
				b.FC1, b.FC2 = l.linear(q+".ffn.fc1"), l.linear(q+".ffn.fc2")
				st.Blocks = append(st.Blocks, b)
			}
		}
		m.Stages = append(m.Stages, st)
	}
	const mp = "multi_modal_projector."
	m.Proj = l.linear(mp + "image_projection")
	m.ProjNorm = norm(mp + "image_proj_norm")
	m.posRow = l.host(mp + "image_position_embed.row_embeddings.weight")
	m.posCol = l.host(mp + "image_position_embed.column_embeddings.weight")
	m.posW = cfg.Dims[len(cfg.Dims)-1]
	m.posC = m.posW - m.posW/2
	if l.err == nil {
		m.maxPos = len(m.posRow) / (m.posW / 2)
		if len(m.posCol) != m.maxPos*m.posC {
			l.err = fmt.Errorf("florence2: position tables %d and %d values for width %d", len(m.posRow), len(m.posCol), m.posW)
		}
	}
	if _, ok := l.hf[mp+"visual_temporal_embed.pos_idx_to_embed"]; ok {
		if t := l.host(mp + "visual_temporal_embed.pos_idx_to_embed"); l.err == nil {
			m.temporal0 = t[:m.posW]
		}
	} else { // a buffer: sin at even, cos at odd channels; position 0
		m.temporal0 = make([]float32, m.posW)
		for i := 1; i < m.posW; i += 2 {
			m.temporal0[i] = 1
		}
	}

	m.embHost = l.hf["language_model.shared.weight"]
	if m.embHost == nil {
		return nil, fmt.Errorf("florence2: missing language_model.shared.weight")
	}
	shared := l.param("language_model.shared.weight")
	m.EncPos = l.param("language_model.encoder.embed_positions.weight")
	m.DecPos = l.param("language_model.decoder.embed_positions.weight")
	m.EncEmbNorm = norm("language_model.encoder.layernorm_embedding")
	m.DecEmbNorm = norm("language_model.decoder.layernorm_embedding")
	attn := func(p string, heads int) *florence2BartAttn {
		return &florence2BartAttn{Q: l.linear(p + ".q_proj"), K: l.linear(p + ".k_proj"), V: l.linear(p + ".v_proj"),
			O: l.linear(p + ".out_proj"), Heads: heads}
	}
	for i := range cfg.EncLayers {
		p := fmt.Sprintf("language_model.encoder.layers.%d", i)
		m.Enc = append(m.Enc, &florence2BartLayer{Self: attn(p+".self_attn", cfg.EncHeads), SelfNorm: norm(p + ".self_attn_layer_norm"),
			FC1: l.linear(p + ".fc1"), FC2: l.linear(p + ".fc2"), LastNorm: norm(p + ".final_layer_norm")})
	}
	for i := range cfg.DecLayers {
		p := fmt.Sprintf("language_model.decoder.layers.%d", i)
		m.Dec = append(m.Dec, &florence2BartLayer{Self: attn(p+".self_attn", cfg.DecHeads), SelfNorm: norm(p + ".self_attn_layer_norm"),
			Cross: attn(p+".encoder_attn", cfg.DecHeads), CrossNorm: norm(p + ".encoder_attn_layer_norm"),
			FC1: l.linear(p + ".fc1"), FC2: l.linear(p + ".fc2"), LastNorm: norm(p + ".final_layer_norm")})
	}
	if l.err != nil {
		return nil, fmt.Errorf("florence2: %w", l.err)
	}
	if m.LMHead, err = nn.NewLinearTied(shared, false, dev); err != nil {
		return nil, err
	}
	if _, ok := l.hf["final_logits_bias"]; ok {
		b := l.host("final_logits_bias")
		if l.err != nil {
			return nil, l.err
		}
		if len(b) != shared.Dim(0) {
			return nil, fmt.Errorf("florence2: final_logits_bias has %d values for %d tokens", len(b), shared.Dim(0))
		}
		if m.LMHead.B, err = tensor.New(b, []int{len(b)}, dev); err != nil {
			return nil, err
		}
	}
	m.Cfg.VocabSize = shared.Dim(0)
	return m, nil
}

// florence2Transpose is a host (in, out) matrix as an (out, in) F32 one.
func florence2Transpose(t *tensor.Tensor) (*tensor.Tensor, error) {
	if t.Rank() != 2 {
		return nil, fmt.Errorf("florence2: image_projection %v is not a matrix", t.Shape())
	}
	f, err := t.Contiguous()
	if err == nil && f.DType() != dtype.F32 {
		f, err = ops.Cast(f, dtype.F32)
	}
	if err != nil {
		return nil, err
	}
	v := tensor.MustSlice[float32](f)
	I, O := t.Dim(0), t.Dim(1)
	out := make([]float32, I*O)
	for i := range I {
		for o := range O {
			out[o*I+i] = v[i*O+o]
		}
	}
	return tensor.New(out, []int{O, I}, device.CPU())
}

// florence2DW loads a depthwise 3 x 3 convolution (C, 1, 3, 3) as taps.
func (l *idolLoader) florence2DW(name string) *florence2DW {
	if l.err != nil {
		return nil
	}
	t, ok := l.hf[name+".weight"]
	if !ok {
		l.err = fmt.Errorf("missing %s.weight", name)
		return nil
	}
	d := t.Shape().Dims()
	if len(d) != 4 || d[1] != 1 || d[2] != 3 || d[3] != 3 {
		l.err = fmt.Errorf("%s: weight %v is not a 3 x 3 depthwise kernel", name, d)
		return nil
	}
	C := d[0]
	w := l.host(name + ".weight")
	dw := &florence2DW{B: l.param(name + ".bias")}
	for k := range 9 {
		tap := make([]float32, C)
		for c := range C {
			tap[c] = w[c*9+k]
		}
		if l.err == nil {
			dw.Taps[k], l.err = tensor.New(tap, []int{C}, l.dev)
		}
	}
	return dw
}

// --- vision ------------------------------------------------------------------

func (o *iop) f2cont(t *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return t.Contiguous() })
}

// forward is the depthwise convolution on x (B, H, W, C).
func (d *florence2DW) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	H, W := x.Dim(1), x.Dim(2)
	p := o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 1, 1, 1) })
	p = o.do(func() (*tensor.Tensor, error) { return ops.Pad(p, 2, 1, 1) })
	var acc *tensor.Tensor
	for ky := range 3 {
		for kx := range 3 {
			s := o.mul(o.f2cont(o.narrow(o.narrow(p, 1, ky, H), 2, kx, W)), d.Taps[ky*3+kx])
			if acc == nil {
				acc = s
			} else {
				acc = o.add(acc, s)
			}
		}
	}
	return o.add(acc, d.B)
}

// windowAttn is Florence2VisionWindowAttention on x (B, H, W, C).
func (b *florence2Block) windowAttn(o *iop, x *tensor.Tensor, ws int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, H, W, C := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	pr, pb := (ws-W%ws)%ws, (ws-H%ws)%ws
	if pb > 0 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 1, 0, pb) })
	}
	if pr > 0 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, 0, pr) })
	}
	Hp, Wp := H+pb, W+pr
	nh, nw, N := Hp/ws, Wp/ws, ws*ws
	Bw := B * nh * nw
	win := o.reshape(o.perm(o.reshape(x, B, nh, ws, nw, ws, C), 0, 1, 3, 2, 4, 5), Bw, N, C)
	D := C / b.Heads
	qkv := o.perm(o.reshape(o.lin(b.QKV, win), Bw, N, 3, b.Heads, D), 2, 0, 3, 1, 4) // (3, Bw, h, N, D)
	q := o.reshape(o.narrow(qkv, 0, 0, 1), Bw, b.Heads, N, D)
	k := o.reshape(o.narrow(qkv, 0, 1, 1), Bw, b.Heads, N, D)
	v := o.reshape(o.narrow(qkv, 0, 2, 1), Bw, b.Heads, N, D)
	a := o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, nil, 1/math.Sqrt(float64(D))) })
	a = o.lin(b.Proj, o.reshape(o.perm(a, 0, 2, 1, 3), Bw, N, C))
	h := o.reshape(o.perm(o.reshape(a, B, nh, nw, ws, ws, C), 0, 1, 3, 2, 4, 5), B, Hp, Wp, C)
	if pb > 0 || pr > 0 {
		h = o.reshape(o.narrow(o.narrow(h, 1, 0, H), 2, 0, W), B, H, W, C)
	}
	return h
}

// channelAttn is Florence2VisionChannelAttention on x (B, H, W, C): per
// group, the channels attend to each other across all tokens (scale
// tokens^-1/2).
func (b *florence2Block) channelAttn(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, H, W, C := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	N, g := H*W, b.Heads
	c := C / g
	qkv := o.perm(o.reshape(o.lin(b.QKV, o.reshape(x, B, N, C)), B, N, 3, g, c), 2, 0, 3, 4, 1) // (3, B, g, c, N)
	q := o.reshape(o.narrow(qkv, 0, 0, 1), B, g, c, N)
	k := o.reshape(o.narrow(qkv, 0, 1, 1), B, g, c, N)
	v := o.reshape(o.narrow(qkv, 0, 2, 1), B, g, c, N)
	a := o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, nil, 1/math.Sqrt(float64(N))) })
	a = o.reshape(o.perm(a, 0, 3, 1, 2), B, N, C) // (B, N, g, c)
	return o.reshape(o.lin(b.Proj, a), B, H, W, C)
}

func (b *florence2Block) forward(o *iop, x *tensor.Tensor, ws int) *tensor.Tensor {
	x = o.add(x, b.DW1.forward(o, x))
	h := o.ln(x, b.Norm1.W, b.Norm1.B, b.Norm1.Eps)
	if b.Channel {
		h = b.channelAttn(o, h)
	} else {
		h = b.windowAttn(o, h, ws)
	}
	x = o.add(x, h)
	x = o.add(x, b.DW2.forward(o, x))
	h = o.ln(x, b.Norm2.W, b.Norm2.B, b.Norm2.Eps)
	return o.add(x, o.lin(b.FC2, o.un(ops.GeluErf, o.lin(b.FC1, h))))
}

// VisionForward runs DaViT on pixel values (B, 3, H, W): the last stage,
// channel-last (B, h, w, C).
func (m *Florence2) VisionForward(px *tensor.Tensor) (*tensor.Tensor, error) {
	if px.Rank() != 4 || px.Dim(1) != 3 {
		return nil, fmt.Errorf("florence2: pixel values %v, want (B, 3, H, W)", px.Shape())
	}
	o := &iop{}
	toNHWC := func(x *tensor.Tensor) *tensor.Tensor {
		if o.err != nil {
			return nil
		}
		return o.reshape(o.perm(x, 0, 2, 3, 1), x.Dim(0), x.Dim(2), x.Dim(3), x.Dim(1))
	}
	toNCHW := func(x *tensor.Tensor) *tensor.Tensor {
		if o.err != nil {
			return nil
		}
		return o.reshape(o.perm(x, 0, 3, 1, 2), x.Dim(0), x.Dim(3), x.Dim(1), x.Dim(2))
	}
	x := toNHWC(px) // channel-last between stages
	for _, st := range m.Stages {
		if st.PreNorm {
			x = o.ln(x, st.Norm.W, st.Norm.B, st.Norm.Eps)
		}
		x = toNCHW(x)
		x = o.do(func() (*tensor.Tensor, error) {
			return ops.Conv2d(x, st.W, st.B, [2]int{st.Stride, st.Stride}, [2]int{st.Pad, st.Pad})
		})
		x = toNHWC(x)
		if !st.PreNorm {
			x = o.ln(x, st.Norm.W, st.Norm.B, st.Norm.Eps)
		}
		for _, b := range st.Blocks {
			x = b.forward(o, x, m.Cfg.Window)
		}
	}
	return x, o.err
}

// ImageFeatures is the vision tower and projector: (B, 1 + h·w, D) for
// pixel values (B, 3, H, W) — the mean token, then each token of the last
// stage with its 2-D and temporal position embeddings, projected.
func (m *Florence2) ImageFeatures(px *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := m.VisionForward(px)
	if err != nil {
		return nil, err
	}
	B, h, w, C := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	if h > m.maxPos || w > m.maxPos {
		return nil, fmt.Errorf("florence2: %d x %d image tokens exceed the %d position embeddings", h, w, m.maxPos)
	}
	half := C / 2
	pos := make([]float32, h*w*C)
	for y := range h {
		for xx := range w {
			p := pos[(y*w+xx)*C:]
			copy(p[:m.posC], m.posCol[xx*m.posC:(xx+1)*m.posC])
			copy(p[m.posC:C], m.posRow[y*half:(y+1)*half])
			for c := range C {
				p[c] += m.temporal0[c]
			}
		}
	}
	o := &iop{}
	pt := o.do(func() (*tensor.Tensor, error) { return tensor.New(pos, []int{1, h * w, C}, m.dev) })
	t := o.add(o.reshape(x, B, h*w, C), pt)
	mean := o.do(func() (*tensor.Tensor, error) { return ops.Mean(t, ops.ReduceOptions{Axes: []int{1}, KeepDims: true}) })
	t = o.lin(m.Proj, o.cat(1, mean, t))
	return o.ln(t, m.ProjNorm.W, m.ProjNorm.B, m.ProjNorm.Eps), o.err
}

// --- BART --------------------------------------------------------------------

// Embed looks token ids up in the shared embedding: (1, len, D).
func (m *Florence2) Embed(ids []int32) (*tensor.Tensor, error) {
	D := m.Cfg.DModel
	out := make([]float32, len(ids)*D)
	V := m.embHost.Dim(0)
	for i, id := range ids {
		if id < 0 || int(id) >= V {
			return nil, fmt.Errorf("florence2: token %d outside the %d-token vocabulary", id, V)
		}
		r, err := m.embHost.Narrow(0, int(id), 1)
		if err == nil {
			r, err = r.Contiguous()
		}
		if err == nil && r.DType() != dtype.F32 {
			r, err = ops.Cast(r, dtype.F32)
		}
		if err != nil {
			return nil, err
		}
		copy(out[i*D:(i+1)*D], tensor.MustSlice[float32](r))
	}
	if m.Cfg.ScaleEmbedding {
		s := float32(math.Sqrt(float64(D)))
		for i := range out {
			out[i] *= s
		}
	}
	return tensor.New(out, []int{1, len(ids), D}, m.dev)
}

// split is (B, S, D) -> (B, heads, S, D/heads).
func (a *florence2BartAttn) split(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, S, D := x.Dim(0), x.Dim(1), x.Dim(2)
	return o.reshape(o.perm(o.reshape(x, B, S, a.Heads, D/a.Heads), 0, 2, 1, 3), B, a.Heads, S, D/a.Heads)
}

// attend is softmax(q kᵀ / √d + mask) v through the output projection.
func (a *florence2BartAttn) attend(o *iop, q, k, v, mask *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, Hh, S, hd := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	r := o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, mask, 1/math.Sqrt(float64(hd))) })
	return o.lin(a.O, o.reshape(o.perm(r, 0, 2, 1, 3), B, S, Hh*hd))
}

func (l *florence2BartLayer) ffn(o *iop, x *tensor.Tensor) *tensor.Tensor {
	h := o.add(x, o.lin(l.FC2, o.un(ops.GeluErf, o.lin(l.FC1, x))))
	return o.ln(h, l.LastNorm.W, l.LastNorm.B, l.LastNorm.Eps)
}

// Encode runs the BART encoder on the image features (1, n, D) followed
// by the prompt's token ids (<s> ... </s>): (1, n + len(ids), D).
func (m *Florence2) Encode(feats *tensor.Tensor, ids []int32) (*tensor.Tensor, error) {
	emb, err := m.Embed(ids)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	x := emb
	if feats != nil {
		x = o.cat(1, feats, emb)
	}
	if o.err != nil {
		return nil, o.err
	}
	S := x.Dim(1)
	if S+2 > m.EncPos.Dim(0) {
		return nil, fmt.Errorf("florence2: %d encoder tokens exceed %d positions", S, m.EncPos.Dim(0)-2)
	}
	x = o.add(x, o.f2cont(o.narrow(m.EncPos, 0, 2, S)))
	x = o.ln(x, m.EncEmbNorm.W, m.EncEmbNorm.B, m.EncEmbNorm.Eps)
	for _, l := range m.Enc {
		a := l.Self.attend(o, l.Self.split(o, o.lin(l.Self.Q, x)), l.Self.split(o, o.lin(l.Self.K, x)), l.Self.split(o, o.lin(l.Self.V, x)), nil)
		x = o.ln(o.add(x, a), l.SelfNorm.W, l.SelfNorm.B, l.SelfNorm.Eps)
		x = l.ffn(o, x)
	}
	return x, o.err
}

// Florence2Cache holds the decoder's self-attention keys and values per
// layer, and the cross-attention ones projected once from the encoder.
type Florence2Cache struct {
	K, V           []*tensor.Tensor // (1, heads, Len, hd)
	CrossK, CrossV []*tensor.Tensor
	Len            int
}

// Decode runs the decoder on ids after the cache's tokens (a new cache
// when nil) and returns the logits (1, len(ids), V).
func (m *Florence2) Decode(enc *tensor.Tensor, c *Florence2Cache, ids []int32) (*tensor.Tensor, error) {
	if c == nil {
		return nil, fmt.Errorf("florence2: nil cache")
	}
	emb, err := m.Embed(ids)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	S, past := len(ids), c.Len
	if past+S+2 > m.DecPos.Dim(0) {
		return nil, fmt.Errorf("florence2: %d decoder tokens exceed %d positions", past+S, m.DecPos.Dim(0)-2)
	}
	if c.CrossK == nil {
		for _, l := range m.Dec {
			c.CrossK = append(c.CrossK, l.Cross.split(o, o.lin(l.Cross.K, enc)))
			c.CrossV = append(c.CrossV, l.Cross.split(o, o.lin(l.Cross.V, enc)))
			c.K, c.V = append(c.K, nil), append(c.V, nil)
		}
	}
	var mask *tensor.Tensor
	if S > 1 {
		mask = o.do(func() (*tensor.Tensor, error) { return nn.SlidingWindowMask(S, past+S, past+S, m.dev) })
	}
	x := o.add(emb, o.f2cont(o.narrow(m.DecPos, 0, 2+past, S)))
	x = o.ln(x, m.DecEmbNorm.W, m.DecEmbNorm.B, m.DecEmbNorm.Eps)
	for i, l := range m.Dec {
		k, v := l.Self.split(o, o.lin(l.Self.K, x)), l.Self.split(o, o.lin(l.Self.V, x))
		if c.K[i] != nil {
			k, v = o.cat(2, c.K[i], k), o.cat(2, c.V[i], v)
		}
		c.K[i], c.V[i] = k, v
		a := l.Self.attend(o, l.Self.split(o, o.lin(l.Self.Q, x)), k, v, mask)
		x = o.ln(o.add(x, a), l.SelfNorm.W, l.SelfNorm.B, l.SelfNorm.Eps)
		a = l.Cross.attend(o, l.Cross.split(o, o.lin(l.Cross.Q, x)), c.CrossK[i], c.CrossV[i], nil)
		x = o.ln(o.add(x, a), l.CrossNorm.W, l.CrossNorm.B, l.CrossNorm.Eps)
		x = l.ffn(o, x)
	}
	if o.err != nil {
		return nil, o.err
	}
	c.Len += S
	return o.lin(m.LMHead, x), o.err
}

// Florence2GenOptions steer Generate.
type Florence2GenOptions struct {
	MaxNewTokens  int // default 1024
	NoRepeatNgram int // 0: none (the checkpoints' generation config uses 3)
	// NumBeams > 1 runs beam search (the model cards use 3), with
	// LengthPenalty and EarlyStopping ("false", "true" or "never"; empty:
	// the model's config).
	NumBeams      int
	LengthPenalty *float64
	EarlyStopping string
}

// Generate decodes from the encoder output as transformers' generate
// does: the decoder start token, the forced <s> first
// (forced_bos_token_id), no_repeat_ngram_size bans, </s> forced as the last
// of MaxNewTokens; greedy stopping at </s> for one beam, transformers' beam
// search otherwise. It returns the whole sequence, decoder start included.
func (m *Florence2) Generate(enc *tensor.Tensor, opt Florence2GenOptions) ([]int32, error) {
	maxNew := opt.MaxNewTokens
	if maxNew <= 0 {
		maxNew = 1024
	}
	if opt.NumBeams > 1 {
		lp, es := m.Cfg.LengthPenalty, m.Cfg.EarlyStopping
		if opt.LengthPenalty != nil {
			lp = *opt.LengthPenalty
		}
		if opt.EarlyStopping != "" {
			es = opt.EarlyStopping
		}
		if es != "false" && es != "true" && es != "never" {
			return nil, fmt.Errorf("florence2: early stopping %q, want false, true or never", es)
		}
		maxLen := 1 + maxNew
		d := &seq2seqBeam[*Florence2Cache]{
			Start: int32(m.Cfg.DecoderStart), EOS: m.Cfg.EOS, MaxLen: maxLen, NumBeams: opt.NumBeams,
			LengthPenalty: lp, EarlyStopping: es,
			NewCache: func() *Florence2Cache { return &Florence2Cache{} },
			Clone:    func(c *Florence2Cache) *Florence2Cache { return c.clone() },
			Scores: func(c *Florence2Cache, seq []int32) ([]float64, error) {
				s, err := m.nextLogits(enc, c, seq[len(seq)-1:])
				if err != nil {
					return nil, err
				}
				row := make([]float64, len(s))
				for i, v := range s {
					row[i] = float64(v)
				}
				logSoftmax(row)
				m.process(seq, row, opt.NoRepeatNgram, maxLen)
				return row, nil
			},
		}
		return d.run()
	}
	seq := []int32{int32(m.Cfg.DecoderStart)}
	c := &Florence2Cache{}
	next := seq
	for len(seq) < 1+maxNew {
		s, err := m.nextLogits(enc, c, next)
		if err != nil {
			return nil, err
		}
		for _, t := range florence2BannedNgram(seq, opt.NoRepeatNgram) {
			s[t] = float32(math.Inf(-1))
		}
		var tok int32
		switch {
		case len(seq) == 1 && m.Cfg.ForcedBOS >= 0:
			tok = int32(m.Cfg.ForcedBOS)
		case len(seq) == maxNew && m.Cfg.ForcedEOS >= 0:
			tok = int32(m.Cfg.ForcedEOS)
		default:
			for i, v := range s {
				if v > s[tok] {
					tok = int32(i)
				}
			}
		}
		seq = append(seq, tok)
		if int(tok) == m.Cfg.EOS {
			break
		}
		next = []int32{tok}
	}
	return seq, nil
}

// nextLogits decodes ids after c's tokens and returns the last position's
// logits on the host.
func (m *Florence2) nextLogits(enc *tensor.Tensor, c *Florence2Cache, ids []int32) ([]float32, error) {
	logits, err := m.Decode(enc, c, ids)
	if err != nil {
		return nil, err
	}
	if logits, err = logits.To(device.CPU()); err == nil {
		logits, err = logits.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	all := tensor.MustSlice[float32](logits)
	return all[len(all)-logits.Dim(2):], nil
}

// process is the logits processors of beam search on next-token
// log-probabilities after seq (max_length maxLen): the n-gram bans, then
// <s> forced first and </s> forced last (each leaves its token at 0, the
// rest -inf).
func (m *Florence2) process(seq []int32, s []float64, ngram, maxLen int) {
	inf := math.Inf(-1)
	for _, t := range florence2BannedNgram(seq, ngram) {
		s[t] = inf
	}
	force := -1
	switch {
	case len(seq) == 1 && m.Cfg.ForcedBOS >= 0:
		force = m.Cfg.ForcedBOS
	case len(seq) == maxLen-1 && m.Cfg.ForcedEOS >= 0:
		force = m.Cfg.ForcedEOS
	}
	if force >= 0 {
		for i := range s {
			s[i] = inf
		}
		s[force] = 0
	}
}

// clone is a cache that shares the tensors (Decode replaces rather than
// writes them) but not the slices, to branch a beam.
func (c *Florence2Cache) clone() *Florence2Cache {
	return &Florence2Cache{K: slices.Clone(c.K), V: slices.Clone(c.V), CrossK: c.CrossK, CrossV: c.CrossV, Len: c.Len}
}

// florence2BannedNgram is NoRepeatNGramLogitsProcessor: the tokens that
// would repeat an n-gram already in seq.
func florence2BannedNgram(seq []int32, n int) []int32 {
	L := len(seq)
	if n <= 0 || L+1 < n {
		return nil
	}
	var out []int32
	prefix := seq[L-n+1:]
	for i := 0; i+n <= L; i++ {
		if slices.Equal(seq[i:i+n-1], prefix) {
			out = append(out, seq[i+n-1])
		}
	}
	return out
}

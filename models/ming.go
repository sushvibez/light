package models

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// MingEncoderConfig is the language model of a BailingMM2 checkpoint
// (config.json's llm_config: Bailing MoE V2, Ling-lite 2) as Ming-Image
// conditions on it.
type MingEncoderConfig struct {
	VocabSize        int     `json:"vocab_size"`
	HiddenSize       int     `json:"hidden_size"`
	IntermediateSize int     `json:"intermediate_size"`
	NumLayers        int     `json:"num_hidden_layers"`
	NumHeads         int     `json:"num_attention_heads"`
	NumKVHeads       int     `json:"num_key_value_heads"`
	HeadDim          int     `json:"head_dim"`
	NormEps          float64 `json:"rms_norm_eps"`
	RopeTheta        float64 `json:"rope_theta"`
	PartialRotary    float64 `json:"partial_rotary_factor"`
	RopeScaling      struct {
		Type string `json:"type"`
	} `json:"rope_scaling"`
	QKVBias       bool    `json:"use_qkv_bias"`
	Bias          bool    `json:"use_bias"`
	FirstDense    int     `json:"first_k_dense_replace"`
	MoESize       int     `json:"moe_intermediate_size"`
	NumExperts    int     `json:"num_experts"`
	TopK          int     `json:"num_experts_per_tok"`
	Groups        int     `json:"n_group"`
	TopKGroups    int     `json:"topk_group"`
	SharedExperts int     `json:"num_shared_experts"`
	RoutedScale   float64 `json:"routed_scaling_factor"`
	RouterType    string  `json:"router_type"`
	ImagePatch    int64   `json:"image_patch_token"`
}

// MingEncoderModelType is the model_type of the checkpoints read here.
const MingEncoderModelType = "bailingmm_moe_v2_lite"

// ReadMingEncoderConfig reads the language model's part of dir/config.json.
func ReadMingEncoderConfig(dir string) (MingEncoderConfig, error) {
	var c struct {
		ModelType string            `json:"model_type"`
		LLM       MingEncoderConfig `json:"llm_config"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return c.LLM, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c.LLM, fmt.Errorf("%s: %w", filepath.Join(dir, "config.json"), err)
	}
	l := c.LLM
	switch {
	case c.ModelType != MingEncoderModelType:
		err = fmt.Errorf("model_type %q, want %s", c.ModelType, MingEncoderModelType)
	case l.NumHeads < 1 || l.NumKVHeads < 1 || l.NumHeads%l.NumKVHeads != 0 || l.HeadDim < 1 || l.NumLayers < 1:
		err = fmt.Errorf("%d layers, %d heads over %d key/value heads of %d", l.NumLayers, l.NumHeads, l.NumKVHeads, l.HeadDim)
	case l.RopeScaling.Type != "video_rope" || l.RouterType != "MultiRouter" || l.QKVBias || l.Bias:
		err = fmt.Errorf("rope %q, router %q, biases %v / %v are not supported", l.RopeScaling.Type, l.RouterType, l.QKVBias, l.Bias)
	case int(float64(l.HeadDim)*l.PartialRotary) != 2*(mingRopeSpace+mingRopeTime):
		err = fmt.Errorf("%g of %d head dimensions rotated, want %d", l.PartialRotary, l.HeadDim, 2*(mingRopeSpace+mingRopeTime))
	case l.TopK < 1 || l.TopK > l.NumExperts || l.Groups < 1 || l.NumExperts%l.Groups != 0:
		err = fmt.Errorf("top %d of %d experts in %d groups", l.TopK, l.NumExperts, l.Groups)
	}
	if err != nil {
		return l, fmt.Errorf("%s: %w", dir, err)
	}
	return l, nil
}

// The 32 rotary frequencies: the first 24 turn with the row and the column
// in turn, the last 8 with the frame (modeling_bailing_moe_v2.py's
// mrope_section [8, 12, 12] under "video_rope").
const (
	mingRopeSpace = 24
	mingRopeTime  = 8
)

// MingEncoder is the language model Ming-Image reads its conditions from:
// 20 layers of grouped-query attention (one fused projection, normalised
// queries and keys, half of each head rotated) and 256-expert MoE with one
// always-on expert. Image tokens, the learnable ones here, have a router of
// their own.
//
// Nothing but the final norm is held by default: each layer, and of its
// experts those the router picks, comes from the (memory-mapped) checkpoint
// right before it runs, ExpertSlots experts on the device at a time.
type MingEncoder struct {
	Cfg       MingEncoderConfig
	FinalNorm *nn.RMSNorm

	src     *krea2Source
	dev     device.Device
	slots   int
	keep    []*mingLayer // Resident
	resides bool
	// Loads counts experts read (tests).
	Loads int64
}

// MingEncoderOptions adjust LoadMingEncoder.
type MingEncoderOptions struct {
	// KeepFP8 keeps an FP8 checkpoint's weights at 8 bits, widened inside
	// each matmul.
	KeepFP8 bool
	// Resident keeps the layers and the experts used so far on the device.
	Resident bool
	// ExpertSlots is how many experts are on the device at once, the next
	// ones read while one runs (default 8).
	ExpertSlots int
}

type mingMLP struct{ Gate, Up, Down *nn.Linear }

type mingLayer struct {
	QKV, Dense   *nn.Linear
	QNorm, KNorm *nn.RMSNorm
	N1, N2       *nn.RMSNorm
	MLP          *mingMLP // the dense layers', or the always-on expert
	MoE          bool
	// [0] routes the text, [1] the image tokens.
	Router  [2]*tensor.Tensor // (E, H) F32
	Pick    [2]func(*tensor.Tensor) (*ops.MoERouting, error)
	Experts *nn.ExpertCache[*mingMLP]
}

// LoadMingEncoder opens the mllm folder of a Ming-Image checkpoint, or
// `light convert`'s FP8 copy of it. The vision tower, its projection and the
// LM head are not read.
func LoadMingEncoder(dir string, dev device.Device, o MingEncoderOptions) (*MingEncoder, error) {
	cfg, err := ReadMingEncoderConfig(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	for k := range hf {
		if !strings.HasPrefix(k, "model.model.") {
			delete(hf, k)
		}
	}
	m := &MingEncoder{Cfg: cfg, dev: dev, slots: o.ExpertSlots, resides: o.Resident}
	if m.slots <= 0 {
		m.slots = 8
	}
	if o.Resident {
		m.slots = cfg.NumExperts
		m.keep = make([]*mingLayer, cfg.NumLayers)
	}
	if m.src, err = newKrea2Source("ming encoder", hf, cfg.HiddenSize, cfg.NormEps, dev, o.KeepFP8); err != nil {
		return nil, err
	}
	// Fail here, not after some layers have run.
	for _, n := range []string{"word_embeddings.weight", fmt.Sprintf("layers.%d.attention.query_key_value.weight", cfg.NumLayers-1)} {
		if hf["model.model."+n] == nil {
			return nil, fmt.Errorf("ming encoder: %s has no model.model.%s", dir, n)
		}
	}
	if m.FinalNorm, err = m.norm("model.model.norm", cfg.HiddenSize); err != nil {
		return nil, err
	}
	return m, nil
}

func (m *MingEncoder) norm(name string, n int) (*nn.RMSNorm, error) {
	w, err := m.src.tensor(name+".weight", n)
	if err != nil {
		return nil, err
	}
	r, err := nn.NewRMSNormWithDType(n, m.Cfg.NormEps, dtype.F32, m.dev)
	if err != nil {
		return nil, err
	}
	r.Weight = w
	return r, nil
}

func (m *MingEncoder) mlp(p string, size int) (*mingMLP, error) {
	H := m.Cfg.HiddenSize
	g, err := m.src.linear(p+"gate_proj", H, size, false)
	if err != nil {
		return nil, err
	}
	u, err := m.src.linear(p+"up_proj", H, size, false)
	if err != nil {
		return nil, err
	}
	d, err := m.src.linear(p+"down_proj", size, H, false)
	return &mingMLP{g, u, d}, err
}

func (f *mingMLP) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	g, err := f.Gate.Forward(x)
	if err != nil {
		return nil, err
	}
	if g, err = ops.SiLU(g); err != nil {
		return nil, err
	}
	u, err := f.Up.Forward(x)
	if err != nil {
		return nil, err
	}
	if u, err = ops.Mul(g, u); err != nil {
		return nil, err
	}
	return f.Down.Forward(u)
}

// layer builds layer i without its experts.
func (m *MingEncoder) layer(i int) (*mingLayer, error) {
	if m.keep != nil && m.keep[i] != nil {
		return m.keep[i], nil
	}
	c, p := m.Cfg, fmt.Sprintf("model.model.layers.%d.", i)
	l := &mingLayer{MoE: i >= c.FirstDense}
	var err error
	lin := func(dst **nn.Linear, name string, in, out int) {
		if err == nil {
			*dst, err = m.src.linear(p+name, in, out, false)
		}
	}
	norm := func(dst **nn.RMSNorm, name string, n int) {
		if err == nil {
			*dst, err = m.norm(p+name, n)
		}
	}
	lin(&l.QKV, "attention.query_key_value", c.HiddenSize, (c.NumHeads+2*c.NumKVHeads)*c.HeadDim)
	lin(&l.Dense, "attention.dense", c.NumHeads*c.HeadDim, c.HiddenSize)
	norm(&l.QNorm, "attention.q_norm", c.HeadDim)
	norm(&l.KNorm, "attention.k_norm", c.HeadDim)
	norm(&l.N1, "input_layernorm", c.HiddenSize)
	norm(&l.N2, "post_attention_layernorm", c.HiddenSize)
	if err != nil {
		return nil, err
	}
	if !l.MoE {
		l.MLP, err = m.mlp(p+"mlp.", c.IntermediateSize)
	} else {
		if c.SharedExperts > 0 {
			l.MLP, err = m.mlp(p+"mlp.shared_experts.", c.MoESize*c.SharedExperts)
		}
		for r, g := range []string{"mlp.gate.", "mlp.image_gate."} {
			var b *tensor.Tensor
			if err == nil {
				l.Router[r], err = m.src.tensor(p+g+"weight", c.NumExperts, c.HiddenSize)
			}
			if err == nil {
				b, err = m.src.tensor(p+g+"expert_bias", c.NumExperts)
			}
			if err == nil {
				b, err = b.To(device.CPU())
			}
			if err != nil {
				return nil, err
			}
			l.Pick[r] = deepseekRouter(c.TopK, c.Groups, c.TopKGroups, true, tensor.MustSlice[float32](b), c.TopK > 1)
		}
		if err == nil {
			l.Experts, err = nn.NewExpertCache(m.slots, func(e int) (*mingMLP, error) {
				return m.mlp(fmt.Sprintf("%smlp.experts.%d.", p, e), c.MoESize)
			})
		}
	}
	if err != nil {
		return nil, err
	}
	if m.keep != nil {
		m.keep[i] = l
	}
	return l, nil
}

// HiddenStates runs the prompt's tokens followed by the image start token
// and the learnable tokens query (Q, H). It returns the prompt tokens' (n, H)
// states after each of layers (0: the embeddings, NumLayers: after the final
// norm) and the learnable tokens' (Q, H) final states. Attention is causal,
// so the prompt's states do not depend on the query.
func (m *MingEncoder) HiddenStates(ids []int64, query *tensor.Tensor, layers []int) ([]*tensor.Tensor, *tensor.Tensor, error) {
	c := m.Cfg
	H, n, Q := c.HiddenSize, len(ids), 0
	if n == 0 || query == nil || query.Rank() != 2 || query.Dim(1) != H {
		return nil, nil, errors.New("ming encoder: a prompt and (tokens, hidden size) learnable tokens are needed")
	}
	Q = query.Dim(0)
	rows := make([]int64, 0, n+1)
	rows = append(append(rows, ids...), c.ImagePatch+1)
	for _, id := range rows {
		if id < 0 || id >= int64(c.VocabSize) {
			return nil, nil, fmt.Errorf("ming encoder: token %d outside the vocabulary of %d", id, c.VocabSize)
		}
	}
	it, err := tensor.New(rows, []int{n + 1}, device.CPU())
	if err != nil {
		return nil, nil, err
	}
	h, err := ops.IndexSelect(m.src.hf["model.model.word_embeddings.weight"], it)
	if err != nil {
		return nil, nil, err
	}
	if h, err = ops.Cast(h, dtype.F32); err != nil {
		return nil, nil, err
	}
	if h, err = h.To(m.dev); err != nil {
		return nil, nil, err
	}
	q, err := ops.Cast(query, dtype.F32)
	if err != nil {
		return nil, nil, err
	}
	if q, err = q.To(m.dev); err != nil {
		return nil, nil, err
	}
	if h, err = ops.Concat([]*tensor.Tensor{h, q}, 0); err != nil {
		return nil, nil, err
	}
	S := n + 1 + Q
	cos, sin, err := m.rope(n+1, Q)
	if err != nil {
		return nil, nil, err
	}
	mask, err := nn.CausalMask(S, m.dev)
	if err != nil {
		return nil, nil, err
	}
	out := make([]*tensor.Tensor, len(layers))
	take := func(k int) error {
		for i, l := range layers {
			if l == k {
				if out[i], err = narrowContig(h, 0, 0, n); err != nil {
					return err
				}
			}
		}
		return nil
	}
	for _, l := range layers {
		if l < 0 || l > c.NumLayers {
			return nil, nil, fmt.Errorf("ming encoder: hidden state %d of %d layers", l, c.NumLayers)
		}
	}
	if err := take(0); err != nil {
		return nil, nil, err
	}
	for i := range c.NumLayers {
		l, err := m.layer(i)
		if err != nil {
			return nil, nil, fmt.Errorf("ming encoder layer %d: %w", i, err)
		}
		if h, err = m.forward(l, h, cos, sin, mask, n+1); err != nil {
			return nil, nil, fmt.Errorf("ming encoder layer %d: %w", i, err)
		}
		if i+1 == c.NumLayers {
			if h, err = m.FinalNorm.Forward(h); err != nil {
				return nil, nil, err
			}
		}
		if err := take(i + 1); err != nil {
			return nil, nil, err
		}
		if !device.IsCPU(m.dev) {
			runtime.GC() // returns the layer's buffers
		}
	}
	last, err := narrowContig(h, 0, n+1, Q)
	return out, last, err
}

// rope builds cos / sin (1, S, headDim) for n text tokens at 0..n-1 on every
// axis and Q image tokens, one row of columns centred on n, at frame and row
// n. The dimensions that are not rotated get 1 and 0.
func (m *MingEncoder) rope(n, Q int) (cos, sin *tensor.Tensor, err error) {
	c := m.Cfg
	half := mingRopeSpace + mingRopeTime
	S := n + Q
	cs, sn := make([]float32, S*c.HeadDim), make([]float32, S*c.HeadDim)
	for i := range cs {
		cs[i] = 1
	}
	inv := make([]float32, half)
	for j := range inv {
		inv[j] = float32(1 / math.Pow(c.RopeTheta, float64(j)/float64(half)))
	}
	for s := range S {
		row, col := s, s
		if s >= n {
			row, col = n, n+(s-n)-(Q-1)/2
		}
		for j := range half {
			pos := row // the frame's position is the row's
			if j < mingRopeSpace && j%2 == 1 {
				pos = col
			}
			a := float64(float32(pos) * inv[j])
			for _, d := range [2]int{j, half + j} {
				cs[s*c.HeadDim+d], sn[s*c.HeadDim+d] = float32(math.Cos(a)), float32(math.Sin(a))
			}
		}
	}
	if cos, err = tensor.New(cs, []int{1, S, c.HeadDim}, m.dev); err != nil {
		return nil, nil, err
	}
	sin, err = tensor.New(sn, []int{1, S, c.HeadDim}, m.dev)
	return cos, sin, err
}

// rotate is x·cos + rotate_half(x)·sin over the rotated half of x (heads,
// S, headDim).
func (m *MingEncoder) rotate(x, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	half := mingRopeSpace + mingRopeTime
	a, err := narrowContig(x, 2, 0, half)
	if err != nil {
		return nil, err
	}
	b, err := narrowContig(x, 2, half, half)
	if err != nil {
		return nil, err
	}
	nb, err := ops.Affine(b, -1, 0)
	if err != nil {
		return nil, err
	}
	parts := []*tensor.Tensor{nb, a}
	if rest := m.Cfg.HeadDim - 2*half; rest > 0 {
		r, err := narrowContig(x, 2, 2*half, rest)
		if err != nil {
			return nil, err
		}
		parts = append(parts, r) // times sin 0
	}
	r, err := ops.Concat(parts, 2)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Mul(x, cos); err != nil {
		return nil, err
	}
	if r, err = ops.Mul(r, sin); err != nil {
		return nil, err
	}
	return ops.Add(x, r)
}

// forward runs one layer on h (S, H), whose first text rows are text.
func (m *MingEncoder) forward(l *mingLayer, h, cos, sin, mask *tensor.Tensor, text int) (*tensor.Tensor, error) {
	x, err := l.N1.Forward(h)
	if err != nil {
		return nil, err
	}
	if x, err = m.attention(l, x, cos, sin, mask); err != nil {
		return nil, err
	}
	if h, err = ops.Add(h, x); err != nil {
		return nil, err
	}
	if x, err = l.N2.Forward(h); err != nil {
		return nil, err
	}
	var y *tensor.Tensor
	if l.MLP != nil {
		if y, err = l.MLP.forward(x); err != nil {
			return nil, err
		}
	}
	if l.MoE {
		e, err := m.experts(l, x, text)
		if err != nil {
			return nil, err
		}
		if y == nil {
			y = e
		} else if y, err = ops.Add(e, y); err != nil {
			return nil, err
		}
	}
	return ops.Add(h, y)
}

func (m *MingEncoder) attention(l *mingLayer, x, cos, sin, mask *tensor.Tensor) (*tensor.Tensor, error) {
	c, S := m.Cfg, x.Dim(0)
	f, err := l.QKV.Forward(x)
	if err != nil {
		return nil, err
	}
	if f, err = f.Reshape(S, c.NumHeads+2*c.NumKVHeads, c.HeadDim); err != nil {
		return nil, err
	}
	if f, err = transposeContig(f, 0, 1); err != nil { // (heads, S, headDim)
		return nil, err
	}
	part := func(at, n int, norm *nn.RMSNorm) (*tensor.Tensor, error) {
		t, err := narrowContig(f, 0, at, n)
		if err != nil || norm == nil {
			return t, err
		}
		if t, err = norm.Forward(t); err != nil {
			return nil, err
		}
		return m.rotate(t, cos, sin)
	}
	q, err := part(0, c.NumHeads, l.QNorm)
	if err != nil {
		return nil, err
	}
	k, err := part(c.NumHeads, c.NumKVHeads, l.KNorm)
	if err != nil {
		return nil, err
	}
	v, err := part(c.NumHeads+c.NumKVHeads, c.NumKVHeads, nil)
	if err != nil {
		return nil, err
	}
	g := c.NumHeads / c.NumKVHeads
	heads := func(t *tensor.Tensor, repeat int) (*tensor.Tensor, error) {
		if t, err = t.Reshape(1, t.Dim(0), S, c.HeadDim); err != nil {
			return nil, err
		}
		return repeatKV(t, repeat, 1, t.Dim(1), S, c.HeadDim)
	}
	if q, err = heads(q, 1); err != nil {
		return nil, err
	}
	if k, err = heads(k, g); err != nil {
		return nil, err
	}
	if v, err = heads(v, g); err != nil {
		return nil, err
	}
	o, err := nn.SDPA(q, k, v, mask)
	if err != nil {
		return nil, err
	}
	if o, err = o.Reshape(c.NumHeads, S, c.HeadDim); err != nil {
		return nil, err
	}
	if o, err = transposeContig(o, 0, 1); err != nil {
		return nil, err
	}
	if o, err = o.Reshape(S, c.NumHeads*c.HeadDim); err != nil {
		return nil, err
	}
	return l.Dense.Forward(o)
}

// experts is the routed part of the MoE block over x (S, H): every expert
// that any row picks runs once on its rows.
func (m *MingEncoder) experts(l *mingLayer, x *tensor.Tensor, text int) (*tensor.Tensor, error) {
	c, S := m.Cfg, x.Dim(0)
	var ids []int64
	var weights []float32
	for r, span := range [2][2]int{{0, text}, {text, S - text}} {
		if span[1] == 0 {
			continue
		}
		part, err := narrowContig(x, 0, span[0], span[1])
		if err != nil {
			return nil, err
		}
		w, err := transposeContig(l.Router[r], 0, 1)
		if err != nil {
			return nil, err
		}
		lg, err := ops.MatMul(part, w)
		if err != nil {
			return nil, err
		}
		if lg, err = lg.To(device.CPU()); err != nil {
			return nil, err
		}
		route, err := l.Pick[r](lg)
		if err != nil {
			return nil, err
		}
		ids = append(ids, tensor.MustSlice[int64](route.TopKIDs)...)
		weights = append(weights, tensor.MustSlice[float32](route.Weights)...)
	}
	pairs := make([][]int64, c.NumExperts) // expert -> its pairs row·topk + j
	for i, e := range ids {
		pairs[e] = append(pairs[e], int64(i))
	}
	var order []int
	for e, p := range pairs {
		if len(p) > 0 {
			order = append(order, e)
		}
	}
	where := make([]int64, len(ids)) // pair -> its row in the concatenated outputs
	at := 0
	outs := make([]*tensor.Tensor, 0, len(order))
	before := l.Experts.Loads
	err := l.Experts.Each(order, func(e int, f *mingMLP) error {
		rows, ws := make([]int64, len(pairs[e])), make([]float32, len(pairs[e]))
		for j, p := range pairs[e] {
			rows[j], ws[j] = p/int64(c.TopK), weights[p]*float32(c.RoutedScale)
			where[p] = int64(at + j)
		}
		at += len(rows)
		rt, err := tensor.New(rows, []int{len(rows)}, m.dev)
		if err != nil {
			return err
		}
		y, err := ops.IndexSelect(x, rt)
		if err != nil {
			return err
		}
		if y, err = f.forward(y); err != nil {
			return err
		}
		wt, err := tensor.New(ws, []int{len(ws), 1}, m.dev)
		if err != nil {
			return err
		}
		if y, err = ops.Mul(y, wt); err != nil {
			return err
		}
		outs = append(outs, y)
		return nil
	})
	if err != nil {
		return nil, err
	}
	m.Loads += l.Experts.Loads - before
	y, err := ops.Concat(outs, 0)
	if err != nil {
		return nil, err
	}
	wt, err := tensor.New(where, []int{len(where)}, m.dev)
	if err != nil {
		return nil, err
	}
	if y, err = ops.IndexSelect(y, wt); err != nil {
		return nil, err
	}
	return ops.MoECombine(y, c.TopK)
}

// MingProjectorConfig is the mlp folder's config.json: how the hidden states
// become the transformer's two conditions.
type MingProjectorConfig struct {
	IdentityMLP    bool  `json:"use_identity_mlp"`
	DirectVLM      bool  `json:"use_vlm_directvlm_condition"`
	LearnableToken *bool `json:"use_learnable_token_condition"`
	TextNorm       bool  `json:"text_encoder_norm"`
	ConnectorNorm  *bool `json:"connector_norm"`
	CondDim        int   `json:"diffusion_c_input_dim"`
	InnerDim       int   `json:"diffusion_inner_dim"`
	Scales         []int `json:"img_gen_scales"`
	Layers         []int `json:"selected_hidden_states_layers"`
}

// MingProjector holds the learnable tokens and the projections around the
// connector.
type MingProjector struct {
	Cfg     MingProjectorConfig
	Query   *tensor.Tensor // (scale², H), in host memory
	In, Out *nn.Linear     // language model -> connector -> transformer
	Norm    *nn.RMSNorm    // of the concatenated prompt states
	Direct  *nn.Linear     // prompt states -> transformer width
}

// ReadMingProjectorConfig reads dir/config.json.
func ReadMingProjectorConfig(dir string) (MingProjectorConfig, error) {
	var c MingProjectorConfig
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("%s: %w", filepath.Join(dir, "config.json"), err)
	}
	learn := c.LearnableToken == nil || *c.LearnableToken
	norm := c.ConnectorNorm == nil || *c.ConnectorNorm
	if !c.IdentityMLP || !c.DirectVLM || !learn || norm || c.TextNorm || len(c.Scales) != 1 || len(c.Layers) == 0 {
		return c, fmt.Errorf("%s: conditions other than Ming-Image-0.2-Design's are not supported", dir)
	}
	return c, nil
}

// LoadMingProjector loads the mlp folder; hidden is the language model's
// width, connector the connector's.
func LoadMingProjector(dir string, hidden, connector int, dev device.Device) (*MingProjector, error) {
	c, err := ReadMingProjectorConfig(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	s, err := newKrea2Source("ming projector", hf, hidden, 1e-5, dev, false)
	if err != nil {
		return nil, err
	}
	p := &MingProjector{Cfg: c}
	n := c.Scales[0]
	q, err := tensor.Empty(dtype.F32, []int{n * n, hidden}, device.CPU())
	if err != nil {
		return nil, err
	}
	p.Query = q
	if err := copyExactCastKeep(q, hf, fmt.Sprintf("query_tokens_dict.%dx%d", n, n)); err != nil {
		return nil, err
	}
	wide := hidden * len(c.Layers)
	if p.In, err = s.linear("proj_in", hidden, connector, true); err != nil {
		return nil, err
	}
	if p.Out, err = s.linear("proj_out", connector, c.CondDim, true); err != nil {
		return nil, err
	}
	if p.Direct, err = s.linear("proj_directvlm.1", wide, c.InnerDim, true); err != nil {
		return nil, err
	}
	if p.Norm, err = nn.NewRMSNormWithDType(wide, 1e-5, dtype.F32, dev); err != nil {
		return nil, err
	}
	p.Norm.Weight, err = s.tensor("proj_directvlm.0.weight", wide)
	return p, err
}

// Conditions maps the encoder's states to the transformer's inputs: the
// learnable tokens' through the connector (tokens, CondDim), the prompt's
// selected layers side by side to (tokens, InnerDim).
func (p *MingProjector) Conditions(connector *Llama, states []*tensor.Tensor, query *tensor.Tensor) (cond, direct *tensor.Tensor, err error) {
	x, err := p.In.Forward(query)
	if err != nil {
		return nil, nil, err
	}
	if x, err = x.Reshape(1, x.Dim(0), x.Dim(1)); err != nil {
		return nil, nil, err
	}
	if x, err = connector.EncodeEmbeds(x); err != nil {
		return nil, nil, fmt.Errorf("ming connector: %w", err)
	}
	if x, err = x.Reshape(x.Dim(1), x.Dim(2)); err != nil {
		return nil, nil, err
	}
	if cond, err = p.Out.Forward(x); err != nil {
		return nil, nil, err
	}
	d, err := ops.Concat(states, 1)
	if err != nil {
		return nil, nil, err
	}
	if d, err = p.Norm.Forward(d); err != nil {
		return nil, nil, err
	}
	direct, err = p.Direct.Forward(d)
	return cond, direct, err
}

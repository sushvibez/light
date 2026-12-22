package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// ModernBertConfig describes a ModernBERT encoder (answerdotai/ModernBERT-base
// and -large, and fine-tunes such as nomic-ai/modernbert-embed-base).
//
// Compared with BERT: pre-LayerNorm blocks (the first block has no attention
// norm), LayerNorms and Linears without biases, RoPE instead of learned
// positions, a GeGLU MLP (Wi gives input and gate halves), one fused Wqkv,
// a final norm, and alternating attention: every GlobalEvery-th layer
// (0, 3, 6, ...) attends globally with RoPE base GlobalRopeTheta, the others
// only to keys within LocalWindow/2 positions with RoPE base LocalRopeTheta.
// Attention is bidirectional. The reference "unpads" the batch for flash
// attention; a key-padding mask gives the same values here.
type ModernBertConfig struct {
	VocabSize        int
	HiddenSize       int
	NumLayers        int
	NumHeads         int
	IntermediateSize int
	MaxPosition      int
	GlobalLayers     []bool  // per layer: full attention (true) or sliding window
	LocalWindow      int     // local_attention: the whole window; keys within LocalWindow/2 either side
	GlobalRopeTheta  float64 // 160000
	LocalRopeTheta   float64 // 10000
	NormEps          float64
	NormBias         bool
	AttnBias         bool
	MLPBias          bool
	HiddenAct        string // "gelu" (exact erf) or "gelu_new" / "gelu_pytorch_tanh"
	PadTokenID       int
}

// HeadDim returns HiddenSize / NumHeads.
func (c ModernBertConfig) HeadDim() int { return c.HiddenSize / c.NumHeads }

// ModernBertLayer is one pre-LN block:
//
//	x = x + Wo(attn(AttnNorm(x)))      (AttnNorm is the identity in layer 0)
//	x = x + MLPWo(act(in) * gate)      with in, gate = Wi(MLPNorm(x)).chunk(2)
type ModernBertLayer struct {
	AttnNorm *nn.LayerNorm // nil in layer 0
	Wqkv, Wo *nn.Linear
	MLPNorm  *nn.LayerNorm
	Wi, MLPo *nn.Linear
}

// ModernBertModel is the encoder (ModernBertModel in transformers): token
// embeddings + norm, the layers and the final norm.
type ModernBertModel struct {
	Cfg       ModernBertConfig
	TokEmb    *nn.Embedding
	EmbNorm   *nn.LayerNorm
	Layers    []*ModernBertLayer
	FinalNorm *nn.LayerNorm
	dev       device.Device
}

// NewModernBertModel allocates a ModernBERT encoder (zero weights; the
// loader fills them).
func NewModernBertModel(cfg ModernBertConfig, dev device.Device) (*ModernBertModel, error) {
	if cfg.NumHeads <= 0 || cfg.HiddenSize%cfg.NumHeads != 0 || cfg.HeadDim()%2 != 0 {
		return nil, fmt.Errorf("models.ModernBert: hidden %d, heads %d: head dim must be a whole even number", cfg.HiddenSize, cfg.NumHeads)
	}
	if len(cfg.GlobalLayers) != cfg.NumLayers {
		return nil, fmt.Errorf("models.ModernBert: %d layer types for %d layers", len(cfg.GlobalLayers), cfg.NumLayers)
	}
	switch cfg.HiddenAct {
	case "", "gelu", "gelu_new", "gelu_pytorch_tanh":
	default:
		return nil, fmt.Errorf("models.ModernBert: unsupported hidden_activation %q", cfg.HiddenAct)
	}
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	m := &ModernBertModel{Cfg: cfg, dev: dev}
	var err error
	if m.TokEmb, err = nn.NewEmbeddingUninit(cfg.VocabSize, H, dtype.F32, dev); err != nil {
		return nil, err
	}
	ln := func() (*nn.LayerNorm, error) { return nn.NewLayerNorm(H, cfg.NormEps, dev) }
	lin := func(in, out int, bias bool) (*nn.Linear, error) {
		return nn.NewLinearUninit(in, out, bias, dtype.F32, dev)
	}
	if m.EmbNorm, err = ln(); err != nil {
		return nil, err
	}
	m.Layers = make([]*ModernBertLayer, cfg.NumLayers)
	for i := range m.Layers {
		l := &ModernBertLayer{}
		if i > 0 {
			if l.AttnNorm, err = ln(); err != nil {
				return nil, err
			}
		}
		if l.Wqkv, err = lin(H, 3*H, cfg.AttnBias); err != nil {
			return nil, err
		}
		if l.Wo, err = lin(H, H, cfg.AttnBias); err != nil {
			return nil, err
		}
		if l.MLPNorm, err = ln(); err != nil {
			return nil, err
		}
		if l.Wi, err = lin(H, 2*I, cfg.MLPBias); err != nil {
			return nil, err
		}
		if l.MLPo, err = lin(I, H, cfg.MLPBias); err != nil {
			return nil, err
		}
		m.Layers[i] = l
	}
	if m.FinalNorm, err = ln(); err != nil {
		return nil, err
	}
	return m, nil
}

// Device returns the device the parameters live on.
func (m *ModernBertModel) Device() device.Device { return m.dev }

// MaxTokens is the longest sequence Forward takes.
func (m *ModernBertModel) MaxTokens() int { return m.Cfg.MaxPosition }

// Forward runs the encoder on inputIDs I64 (B, T) and returns the last
// hidden state (B, T, H). attentionMask (B, T) I64 or F32, 1 for real tokens
// and 0 for padding, or nil: padded keys are masked out of every query.
func (m *ModernBertModel) Forward(inputIDs, attentionMask *tensor.Tensor) (*tensor.Tensor, error) {
	if inputIDs.Rank() != 2 || inputIDs.DType() != dtype.I64 {
		return nil, fmt.Errorf("ModernBert: inputIDs must be (B, T) I64, got %v %v", inputIDs.Shape(), inputIDs.DType())
	}
	B, T := inputIDs.Dim(0), inputIDs.Dim(1)
	if T > m.Cfg.MaxPosition {
		return nil, fmt.Errorf("ModernBert: sequence length %d exceeds MaxPosition %d", T, m.Cfg.MaxPosition)
	}
	dev := inputIDs.Device()
	globalMask, localMask, err := m.masks(attentionMask, B, T, dev)
	if err != nil {
		return nil, err
	}
	posData := make([]int64, T)
	for i := range posData {
		posData[i] = int64(i)
	}
	pos, err := tensor.New(posData, []int{T}, dev)
	if err != nil {
		return nil, err
	}
	x, err := m.TokEmb.Forward(inputIDs)
	if err != nil {
		return nil, err
	}
	if x, err = m.EmbNorm.Forward(x); err != nil {
		return nil, err
	}
	for i, l := range m.Layers {
		mask, base := globalMask, m.Cfg.GlobalRopeTheta
		if !m.Cfg.GlobalLayers[i] {
			mask, base = localMask, m.Cfg.LocalRopeTheta
		}
		if x, err = m.layerForward(l, x, mask, pos, base, B, T); err != nil {
			return nil, fmt.Errorf("ModernBert layer %d: %w", i, err)
		}
	}
	return m.FinalNorm.Forward(x)
}

// masks builds the additive (B, 1, T, T) F32 masks of the global and the
// sliding-window layers: 0 where query i may see key j, a large negative
// number elsewhere (finite, so a padded query whose window holds only
// padding stays finite; its row is never pooled). nil when nothing is
// masked.
func (m *ModernBertModel) masks(attentionMask *tensor.Tensor, B, T int, dev device.Device) (global, local *tensor.Tensor, err error) {
	keep := make([]float32, B*T)
	for i := range keep {
		keep[i] = 1
	}
	padded := false
	if attentionMask != nil {
		if attentionMask.Rank() != 2 || attentionMask.Dim(0) != B || attentionMask.Dim(1) != T {
			return nil, nil, fmt.Errorf("ModernBert: attentionMask must be (%d, %d), got %v", B, T, attentionMask.Shape())
		}
		f, err := ops.Cast(attentionMask, dtype.F32)
		if err != nil {
			return nil, nil, err
		}
		if f, err = f.To(device.CPU()); err != nil {
			return nil, nil, err
		}
		if f, err = f.Contiguous(); err != nil {
			return nil, nil, err
		}
		copy(keep, tensor.MustSlice[float32](f))
		for _, v := range keep {
			padded = padded || v == 0
		}
	}
	half := m.Cfg.LocalWindow / 2
	windowed := false
	for _, g := range m.Cfg.GlobalLayers {
		windowed = windowed || !g
	}
	windowed = windowed && T > half+1
	const neg = -1e30
	build := func(window bool) (*tensor.Tensor, error) {
		data := make([]float32, B*T*T)
		for b := range B {
			for i := range T {
				row := data[(b*T+i)*T : (b*T+i+1)*T]
				for j := range T {
					if keep[b*T+j] == 0 || (window && (j-i > half || i-j > half)) {
						row[j] = neg
					}
				}
			}
		}
		return tensor.New(data, []int{B, 1, T, T}, dev)
	}
	if padded {
		if global, err = build(false); err != nil {
			return nil, nil, err
		}
	}
	local = global
	if windowed {
		if local, err = build(true); err != nil {
			return nil, nil, err
		}
	}
	return global, local, nil
}

func (m *ModernBertModel) layerForward(l *ModernBertLayer, x, mask, pos *tensor.Tensor, base float64, B, T int) (*tensor.Tensor, error) {
	NH, HD, H, I := m.Cfg.NumHeads, m.Cfg.HeadDim(), m.Cfg.HiddenSize, m.Cfg.IntermediateSize
	a := x
	var err error
	if l.AttnNorm != nil {
		if a, err = l.AttnNorm.Forward(x); err != nil {
			return nil, err
		}
	}
	qkv, err := l.Wqkv.Forward(a) // (B, T, 3H): q heads, k heads, v heads
	if err != nil {
		return nil, err
	}
	if qkv, err = qkv.Reshape(B, T, 3, NH, HD); err != nil {
		return nil, err
	}
	if qkv, err = qkv.Permute(2, 0, 3, 1, 4); err != nil { // (3, B, NH, T, HD)
		return nil, err
	}
	if qkv, err = qkv.Contiguous(); err != nil {
		return nil, err
	}
	part := func(i int) (*tensor.Tensor, error) {
		p, err := qkv.Narrow(0, i, 1)
		if err != nil {
			return nil, err
		}
		if p, err = p.Contiguous(); err != nil {
			return nil, err
		}
		return p.Reshape(B, NH, T, HD)
	}
	q, err := part(0)
	if err != nil {
		return nil, err
	}
	k, err := part(1)
	if err != nil {
		return nil, err
	}
	v, err := part(2)
	if err != nil {
		return nil, err
	}
	if q, err = ops.RoPE(q, pos, base); err != nil {
		return nil, err
	}
	if k, err = ops.RoPE(k, pos, base); err != nil {
		return nil, err
	}
	if q, err = q.Reshape(B*NH, T, HD); err != nil {
		return nil, err
	}
	if k, err = k.Reshape(B*NH, T, HD); err != nil {
		return nil, err
	}
	if v, err = v.Reshape(B*NH, T, HD); err != nil {
		return nil, err
	}
	kT, err := k.Transpose(1, 2)
	if err != nil {
		return nil, err
	}
	if kT, err = kT.Contiguous(); err != nil {
		return nil, err
	}
	scores, err := ops.MatMul(q, kT) // (B*NH, T, T)
	if err != nil {
		return nil, err
	}
	if scores, err = ops.Affine(scores, 1/math.Sqrt(float64(HD)), 0); err != nil {
		return nil, err
	}
	if mask != nil {
		s4, err := scores.Reshape(B, NH, T, T)
		if err != nil {
			return nil, err
		}
		if s4, err = ops.Add(s4, mask); err != nil {
			return nil, err
		}
		if scores, err = s4.Reshape(B*NH, T, T); err != nil {
			return nil, err
		}
	}
	probs, err := ops.Softmax(scores, -1)
	if err != nil {
		return nil, err
	}
	ctx, err := ops.MatMul(probs, v) // (B*NH, T, HD)
	if err != nil {
		return nil, err
	}
	c4, err := ctx.Reshape(B, NH, T, HD)
	if err != nil {
		return nil, err
	}
	if c4, err = c4.Permute(0, 2, 1, 3); err != nil {
		return nil, err
	}
	if c4, err = c4.Contiguous(); err != nil {
		return nil, err
	}
	merged, err := c4.Reshape(B, T, H)
	if err != nil {
		return nil, err
	}
	attn, err := l.Wo.Forward(merged)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, attn); err != nil {
		return nil, err
	}
	h, err := l.MLPNorm.Forward(x)
	if err != nil {
		return nil, err
	}
	wi, err := l.Wi.Forward(h) // (B, T, 2I)
	if err != nil {
		return nil, err
	}
	in, err := wi.Narrow(2, 0, I)
	if err != nil {
		return nil, err
	}
	if in, err = in.Contiguous(); err != nil {
		return nil, err
	}
	gate, err := wi.Narrow(2, I, I)
	if err != nil {
		return nil, err
	}
	if gate, err = gate.Contiguous(); err != nil {
		return nil, err
	}
	if m.Cfg.HiddenAct == "gelu_new" || m.Cfg.HiddenAct == "gelu_pytorch_tanh" {
		in, err = ops.Gelu(in)
	} else {
		in, err = ops.GeluErf(in)
	}
	if err != nil {
		return nil, err
	}
	if in, err = ops.Mul(in, gate); err != nil {
		return nil, err
	}
	y, err := l.MLPo.Forward(in)
	if err != nil {
		return nil, err
	}
	return ops.Add(x, y)
}

// ---- loading ----

type modernBertHFConfig struct {
	VocabSize         int      `json:"vocab_size"`
	HiddenSize        int      `json:"hidden_size"`
	NumHiddenLayers   int      `json:"num_hidden_layers"`
	NumAttentionHeads int      `json:"num_attention_heads"`
	IntermediateSize  int      `json:"intermediate_size"`
	MaxPositionEmbed  int      `json:"max_position_embeddings"`
	GlobalEvery       int      `json:"global_attn_every_n_layers"`
	LayerTypes        []string `json:"layer_types"`
	LocalAttention    int      `json:"local_attention"`
	GlobalRopeTheta   float64  `json:"global_rope_theta"`
	LocalRopeTheta    float64  `json:"local_rope_theta"`
	RopeParameters    map[string]struct {
		RopeTheta float64 `json:"rope_theta"`
		RopeType  string  `json:"rope_type"`
	} `json:"rope_parameters"`
	NormEps          float64 `json:"norm_eps"`
	NormBias         bool    `json:"norm_bias"`
	AttentionBias    bool    `json:"attention_bias"`
	MLPBias          bool    `json:"mlp_bias"`
	HiddenActivation string  `json:"hidden_activation"`
	PadTokenID       int     `json:"pad_token_id"`
	ModelType        string  `json:"model_type"`
}

// fetchModernBertConfig reads a ModernBERT config.json (both the
// global_rope_theta / local_rope_theta form and transformers 5's
// layer_types + rope_parameters form).
func fetchModernBertConfig(repo string) (ModernBertConfig, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return ModernBertConfig{}, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return ModernBertConfig{}, err
	}
	hf := modernBertHFConfig{GlobalEvery: 3, LocalAttention: 128, GlobalRopeTheta: 160000, LocalRopeTheta: 10000,
		NormEps: 1e-5, HiddenActivation: "gelu", MaxPositionEmbed: 8192}
	if err := json.Unmarshal(raw, &hf); err != nil {
		return ModernBertConfig{}, fmt.Errorf("ModernBert config: %w", err)
	}
	if hf.ModelType != "modernbert" {
		return ModernBertConfig{}, fmt.Errorf("ModernBert config: model_type %q", hf.ModelType)
	}
	cfg := ModernBertConfig{
		VocabSize: hf.VocabSize, HiddenSize: hf.HiddenSize, NumLayers: hf.NumHiddenLayers,
		NumHeads: hf.NumAttentionHeads, IntermediateSize: hf.IntermediateSize, MaxPosition: hf.MaxPositionEmbed,
		LocalWindow: hf.LocalAttention, GlobalRopeTheta: hf.GlobalRopeTheta, LocalRopeTheta: hf.LocalRopeTheta,
		NormEps: hf.NormEps, NormBias: hf.NormBias, AttnBias: hf.AttentionBias, MLPBias: hf.MLPBias,
		HiddenAct: hf.HiddenActivation, PadTokenID: hf.PadTokenID,
	}
	for name, p := range hf.RopeParameters {
		if p.RopeType != "" && p.RopeType != "default" {
			return ModernBertConfig{}, fmt.Errorf("ModernBert config: rope_type %q (only default)", p.RopeType)
		}
		if p.RopeTheta == 0 {
			continue
		}
		switch name {
		case "full_attention":
			cfg.GlobalRopeTheta = p.RopeTheta
		case "sliding_attention":
			cfg.LocalRopeTheta = p.RopeTheta
		}
	}
	cfg.GlobalLayers = make([]bool, cfg.NumLayers)
	if len(hf.LayerTypes) > 0 {
		if len(hf.LayerTypes) != cfg.NumLayers {
			return ModernBertConfig{}, fmt.Errorf("ModernBert config: %d layer_types for %d layers", len(hf.LayerTypes), cfg.NumLayers)
		}
		for i, t := range hf.LayerTypes {
			cfg.GlobalLayers[i] = t == "full_attention"
		}
	} else {
		for i := range cfg.GlobalLayers {
			cfg.GlobalLayers[i] = hf.GlobalEvery <= 1 || i%hf.GlobalEvery == 0
		}
	}
	return cfg, nil
}

// LoadModernBertFromHF loads a ModernBERT encoder (F32) from an HF repo or
// folder: ModernBertModel checkpoints (bare `embeddings.*`, `layers.*`,
// `final_norm.*`) or ModernBertForMaskedLM ones (`model.` in front; the MLM
// head is ignored).
func LoadModernBertFromHF(repo string, dev device.Device) (*ModernBertModel, error) {
	cfg, err := fetchModernBertConfig(repo)
	if err != nil {
		return nil, err
	}
	hf, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadModernBertFromHF: %w", err)
	}
	const anchor = "embeddings.tok_embeddings.weight"
	prefix, found := "", false
	for k := range hf {
		if strings.HasSuffix(k, anchor) {
			prefix, found = strings.TrimSuffix(k, anchor), true
			break
		}
	}
	if !found {
		return nil, fmt.Errorf("LoadModernBertFromHF: no tensor ending in %q", anchor)
	}
	m, err := NewModernBertModel(cfg, dev)
	if err != nil {
		return nil, err
	}
	cp := func(dst *tensor.Tensor, name string) error { return copyExactCast(dst, hf, prefix+name) }
	norm := func(n *nn.LayerNorm, name string) error {
		if err := cp(n.Gamma, name+".weight"); err != nil {
			return err
		}
		if cfg.NormBias {
			return cp(n.Beta, name+".bias")
		}
		return nil
	}
	lin := func(l *nn.Linear, name string, bias bool) error {
		if err := cp(l.W, name+".weight"); err != nil {
			return err
		}
		if bias {
			return cp(l.B, name+".bias")
		}
		return nil
	}
	if err := cp(m.TokEmb.Weight, anchor); err != nil {
		return nil, err
	}
	if err := norm(m.EmbNorm, "embeddings.norm"); err != nil {
		return nil, err
	}
	for i, l := range m.Layers {
		p := "layers." + strconv.Itoa(i) + "."
		if l.AttnNorm != nil {
			if err := norm(l.AttnNorm, p+"attn_norm"); err != nil {
				return nil, err
			}
		}
		if err := lin(l.Wqkv, p+"attn.Wqkv", cfg.AttnBias); err != nil {
			return nil, err
		}
		if err := lin(l.Wo, p+"attn.Wo", cfg.AttnBias); err != nil {
			return nil, err
		}
		if err := norm(l.MLPNorm, p+"mlp_norm"); err != nil {
			return nil, err
		}
		if err := lin(l.Wi, p+"mlp.Wi", cfg.MLPBias); err != nil {
			return nil, err
		}
		if err := lin(l.MLPo, p+"mlp.Wo", cfg.MLPBias); err != nil {
			return nil, err
		}
	}
	if err := norm(m.FinalNorm, "final_norm"); err != nil {
		return nil, err
	}
	return m, nil
}

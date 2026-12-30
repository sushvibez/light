package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// T5Config is the subset of a T5 / T5 v1.1 / Flan-T5 config.json the
// encoder needs.
type T5Config struct {
	VocabSize       int     `json:"vocab_size"`
	DModel          int     `json:"d_model"`
	DKV             int     `json:"d_kv"`
	DFF             int     `json:"d_ff"`
	NumLayers       int     `json:"num_layers"`
	NumHeads        int     `json:"num_heads"`
	NumBuckets      int     `json:"relative_attention_num_buckets"`
	MaxDistance     int     `json:"relative_attention_max_distance"`
	Eps             float64 `json:"layer_norm_epsilon"`
	FeedForwardProj string  `json:"feed_forward_proj"` // "relu" (T5) or "gated-gelu" (v1.1, Flan, the T5-XXL of Flux / SD3)
	ModelType       string  `json:"model_type"`        // "umt5": a relative position bias in every layer
}

func (c T5Config) gated() bool { return c.FeedForwardProj == "gated-gelu" }

// perLayerBias reports UMT5's layout: every block has its own relative
// position bias (T5 computes it in block 0 and shares it).
func (c T5Config) perLayerBias() bool { return c.ModelType == "umt5" }

// T5Encoder is the encoder stack of T5: pre-RMSNorm blocks of unscaled
// self-attention with a learned relative position bias (computed by the
// first block, shared by all) and a ReLU or gated-GELU (tanh) MLP. It is
// the text encoder of Flux and SD3 (T5-v1.1-XXL). With model_type "umt5"
// it is UMT5 (Wan's umt5-xxl): the same blocks, each with its own bias.
type T5Encoder struct {
	Cfg       T5Config
	Embed     *nn.Embedding
	RelBias   *nn.Embedding // (NumBuckets, NumHeads); block 0's for UMT5
	Blocks    []*t5Block
	FinalNorm *nn.RMSNorm
}

type t5Block struct {
	AttnNorm, FFNorm *nn.RMSNorm
	Q, K, V, O       *nn.Linear
	Wi, Wi1, Wo      *nn.Linear    // Wi1 only for gated-gelu (Wi is wi_0 there)
	RelBias          *nn.Embedding // UMT5 only (block 0's is T5Encoder.RelBias)
}

// NewT5Encoder allocates an uninitialised encoder at dt (F32 or BF16).
func NewT5Encoder(cfg T5Config, dt dtype.DType, dev device.Device) (*T5Encoder, error) {
	if cfg.MaxDistance == 0 {
		cfg.MaxDistance = 128
	}
	if cfg.Eps == 0 {
		cfg.Eps = 1e-6
	}
	emb, err := nn.NewEmbeddingUninit(cfg.VocabSize, cfg.DModel, dt, dev)
	if err != nil {
		return nil, err
	}
	rel, err := nn.NewEmbeddingUninit(cfg.NumBuckets, cfg.NumHeads, dt, dev)
	if err != nil {
		return nil, err
	}
	m := &T5Encoder{Cfg: cfg, Embed: emb, RelBias: rel}
	lin := func(in, out int) (*nn.Linear, error) { return nn.NewLinearUninit(in, out, false, dt, dev) }
	norm := func() (*nn.RMSNorm, error) { return nn.NewRMSNormWithDType(cfg.DModel, cfg.Eps, dt, dev) }
	inner := cfg.NumHeads * cfg.DKV
	for i := range cfg.NumLayers {
		b := &t5Block{}
		if cfg.perLayerBias() {
			if i == 0 {
				b.RelBias = rel
			} else if b.RelBias, err = nn.NewEmbeddingUninit(cfg.NumBuckets, cfg.NumHeads, dt, dev); err != nil {
				return nil, err
			}
		}
		for _, p := range []**nn.RMSNorm{&b.AttnNorm, &b.FFNorm} {
			if *p, err = norm(); err != nil {
				return nil, err
			}
		}
		for _, l := range []struct {
			p       **nn.Linear
			in, out int
		}{{&b.Q, cfg.DModel, inner}, {&b.K, cfg.DModel, inner}, {&b.V, cfg.DModel, inner}, {&b.O, inner, cfg.DModel}, {&b.Wi, cfg.DModel, cfg.DFF}, {&b.Wo, cfg.DFF, cfg.DModel}} {
			if *l.p, err = lin(l.in, l.out); err != nil {
				return nil, err
			}
		}
		if cfg.gated() {
			if b.Wi1, err = lin(cfg.DModel, cfg.DFF); err != nil {
				return nil, err
			}
		}
		m.Blocks = append(m.Blocks, b)
	}
	if m.FinalNorm, err = norm(); err != nil {
		return nil, err
	}
	return m, nil
}

// t5Bucket is transformers' _relative_position_bucket (bidirectional) for
// rel = key − query, in F32 as torch computes it.
func t5Bucket(rel, numBuckets, maxDistance int) int {
	nb := numBuckets / 2
	b := 0
	if rel > 0 {
		b = nb
	}
	n := rel
	if n < 0 {
		n = -n
	}
	maxExact := nb / 2
	if n < maxExact {
		return b + n
	}
	l := float32(math.Log(float64(float32(n) / float32(maxExact))))
	v := maxExact + int(l/float32(math.Log(float64(maxDistance)/float64(maxExact)))*float32(nb-maxExact))
	return b + min(v, nb-1)
}

// positionBias is the (1, H, T, T) additive relative position bias of
// table rel (at dt), bucketed by ids (T·T) I64.
func (m *T5Encoder) positionBias(rel *nn.Embedding, ids *tensor.Tensor, T int, dt dtype.DType) (*tensor.Tensor, error) {
	b, err := rel.Forward(ids) // (T·T, H)
	if err != nil {
		return nil, err
	}
	if b.DType() != dt {
		if b, err = ops.Cast(b, dt); err != nil {
			return nil, err
		}
	}
	if b, err = b.Reshape(T, T, m.Cfg.NumHeads); err != nil {
		return nil, err
	}
	if b, err = b.Permute(2, 0, 1); err != nil {
		return nil, err
	}
	if b, err = b.Contiguous(); err != nil {
		return nil, err
	}
	return b.Reshape(1, m.Cfg.NumHeads, T, T)
}

// Forward encodes ids (B, T) I64 into hidden states (B, T, DModel) at the
// model dtype (no padding mask: every position attends to every other).
func (m *T5Encoder) Forward(ids *tensor.Tensor) (*tensor.Tensor, error) {
	if ids.Rank() != 2 || ids.DType() != dtype.I64 {
		return nil, fmt.Errorf("T5Encoder: ids must be (B, T) I64, got %v %v", ids.Shape(), ids.DType())
	}
	B, T := ids.Dim(0), ids.Dim(1)
	H, DK := m.Cfg.NumHeads, m.Cfg.DKV
	dev := ids.Device()
	h, err := m.Embed.Forward(ids)
	if err != nil {
		return nil, err
	}
	buckets := make([]int64, T*T)
	for q := range T {
		for k := range T {
			buckets[q*T+k] = int64(t5Bucket(k-q, m.Cfg.NumBuckets, m.Cfg.MaxDistance))
		}
	}
	bids, err := tensor.New(buckets, []int{T * T}, dev)
	if err != nil {
		return nil, err
	}
	bias, err := m.positionBias(m.RelBias, bids, T, h.DType())
	if err != nil {
		return nil, err
	}
	heads := func(x *tensor.Tensor) (*tensor.Tensor, error) {
		x, err := autograd.Reshape(x, B, T, H, DK)
		if err != nil {
			return nil, err
		}
		return autograd.Permute(x, 0, 2, 1, 3)
	}
	for i, b := range m.Blocks {
		if i > 0 && b.RelBias != nil {
			if bias, err = m.positionBias(b.RelBias, bids, T, h.DType()); err != nil {
				return nil, err
			}
		}
		n, err := b.AttnNorm.Forward(h)
		if err != nil {
			return nil, err
		}
		var qkv [3]*tensor.Tensor
		for j, l := range []*nn.Linear{b.Q, b.K, b.V} {
			x, err := l.Forward(n)
			if err != nil {
				return nil, err
			}
			if qkv[j], err = heads(x); err != nil {
				return nil, err
			}
		}
		ctx, err := nn.SDPAScaled(qkv[0], qkv[1], qkv[2], bias, 1)
		if err != nil {
			return nil, fmt.Errorf("T5Encoder: block %d: %w", i, err)
		}
		if ctx, err = autograd.Permute(ctx, 0, 2, 1, 3); err != nil {
			return nil, err
		}
		if ctx, err = autograd.Contiguous(ctx); err != nil {
			return nil, err
		}
		if ctx, err = autograd.Reshape(ctx, B, T, H*DK); err != nil {
			return nil, err
		}
		o, err := b.O.Forward(ctx)
		if err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, o); err != nil {
			return nil, err
		}
		if n, err = b.FFNorm.Forward(h); err != nil {
			return nil, err
		}
		a, err := b.Wi.Forward(n)
		if err != nil {
			return nil, err
		}
		if m.Cfg.gated() {
			if a, err = ops.Gelu(a); err != nil { // gelu_new (tanh)
				return nil, err
			}
			g, err := b.Wi1.Forward(n)
			if err != nil {
				return nil, err
			}
			if a, err = ops.Mul(a, g); err != nil {
				return nil, err
			}
		} else if a, err = ops.Relu(a); err != nil {
			return nil, err
		}
		f, err := b.Wo.Forward(a)
		if err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, f); err != nil {
			return nil, err
		}
	}
	return m.FinalNorm.Forward(h)
}

// LoadT5EncoderFromHF loads the encoder of a T5 checkpoint (an HF repo or a
// local directory: T5 / T5 v1.1 / Flan-T5, or a T5EncoderModel such as
// Flux's text_encoder_2; or a UMT5 / UMT5EncoderModel such as Wan's
// text_encoder) at dt.
func LoadT5EncoderFromHF(repo string, dev device.Device, dt dtype.DType) (*T5Encoder, error) {
	var cfgPath string
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		cfgPath = filepath.Join(repo, "config.json")
	} else if cfgPath, err = hub.Download(repo, "main", "config.json"); err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return nil, err
	}
	var cfg T5Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("T5 config: %w", err)
	}
	if cfg.FeedForwardProj == "" {
		cfg.FeedForwardProj = "relu"
	}
	if cfg.FeedForwardProj != "relu" && cfg.FeedForwardProj != "gated-gelu" {
		return nil, fmt.Errorf("T5: feed_forward_proj %q not supported (relu, gated-gelu)", cfg.FeedForwardProj)
	}
	hf, err := loadCheckpointTensors(repo)
	if err != nil {
		return nil, err
	}
	return LoadT5EncoderTensors(cfg, hf, "", dev, dt)
}

// LoadT5EncoderTensors builds a T5 encoder from checkpoint tensors whose
// names start with prefix (Parler-TTS keeps its description encoder under
// "text_encoder."); copied entries are removed from hf.
func LoadT5EncoderTensors(cfg T5Config, hf map[string]*tensor.Tensor, prefix string, dev device.Device, dt dtype.DType) (*T5Encoder, error) {
	if cfg.FeedForwardProj == "" {
		cfg.FeedForwardProj = "relu"
	}
	if cfg.FeedForwardProj != "relu" && cfg.FeedForwardProj != "gated-gelu" {
		return nil, fmt.Errorf("T5: feed_forward_proj %q not supported (relu, gated-gelu)", cfg.FeedForwardProj)
	}
	if prefix != "" {
		sub := map[string]*tensor.Tensor{}
		for k, v := range hf {
			if name, ok := strings.CutPrefix(k, prefix); ok {
				sub[name] = v
			}
		}
		defer func() {
			for k := range hf {
				if name, ok := strings.CutPrefix(k, prefix); ok {
					if _, left := sub[name]; !left {
						delete(hf, k)
					}
				}
			}
		}()
		hf = sub
	}
	m, err := NewT5Encoder(cfg, dt, dev)
	if err != nil {
		return nil, err
	}
	emb := "encoder.embed_tokens.weight"
	if _, ok := hf[emb]; !ok {
		emb = "shared.weight"
	}
	if err := copyExactCast(m.Embed.Weight, hf, emb); err != nil {
		return nil, err
	}
	if err := copyExactCast(m.RelBias.Weight, hf, "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"); err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		p := fmt.Sprintf("encoder.block.%d.layer.", i)
		if i > 0 && b.RelBias != nil {
			if err := copyExactCast(b.RelBias.Weight, hf, p+"0.SelfAttention.relative_attention_bias.weight"); err != nil {
				return nil, err
			}
		}
		pairs := []struct {
			dst  *tensor.Tensor
			name string
		}{
			{b.AttnNorm.Weight, p + "0.layer_norm.weight"},
			{b.Q.W, p + "0.SelfAttention.q.weight"},
			{b.K.W, p + "0.SelfAttention.k.weight"},
			{b.V.W, p + "0.SelfAttention.v.weight"},
			{b.O.W, p + "0.SelfAttention.o.weight"},
			{b.FFNorm.Weight, p + "1.layer_norm.weight"},
			{b.Wo.W, p + "1.DenseReluDense.wo.weight"},
		}
		if cfg.gated() {
			pairs = append(pairs, struct {
				dst  *tensor.Tensor
				name string
			}{b.Wi.W, p + "1.DenseReluDense.wi_0.weight"}, struct {
				dst  *tensor.Tensor
				name string
			}{b.Wi1.W, p + "1.DenseReluDense.wi_1.weight"})
		} else {
			pairs = append(pairs, struct {
				dst  *tensor.Tensor
				name string
			}{b.Wi.W, p + "1.DenseReluDense.wi.weight"})
		}
		for _, pr := range pairs {
			if err := copyExactCast(pr.dst, hf, pr.name); err != nil {
				return nil, err
			}
		}
	}
	if err := copyExactCast(m.FinalNorm.Weight, hf, "encoder.final_layer_norm.weight"); err != nil {
		return nil, err
	}
	return m, nil
}

// UMT5XXLConfig is google/umt5-xxl's encoder, Wan's text encoder.
func UMT5XXLConfig() T5Config {
	return T5Config{VocabSize: 256384, DModel: 4096, DKV: 64, DFF: 10240, NumLayers: 24, NumHeads: 64,
		NumBuckets: 32, MaxDistance: 128, Eps: 1e-6, FeedForwardProj: "gated-gelu", ModelType: "umt5"}
}

// LoadT5EncoderWan loads the Wan repo's own UMT5-XXL encoder file
// (models_t5_umt5-xxl-enc-bf16.pth: token_embedding, blocks.i.attn /
// norm1 / norm2 / ffn.gate.0 / ffn.fc1 / ffn.fc2 / pos_embedding, norm) at
// dt, through the HF names.
func LoadT5EncoderWan(path string, dev device.Device, dt dtype.DType) (*T5Encoder, error) {
	src, err := pth.Load(path, "", device.CPU())
	if err != nil {
		return nil, err
	}
	cfg := UMT5XXLConfig()
	hf := make(map[string]*tensor.Tensor, len(src))
	for k, v := range src {
		var i int
		var rest string
		if n, _ := fmt.Sscanf(k, "blocks.%d.%s", &i, &rest); n == 2 {
			p := fmt.Sprintf("encoder.block.%d.layer.", i)
			name, ok := map[string]string{
				"norm1.weight":                   "0.layer_norm.weight",
				"attn.q.weight":                  "0.SelfAttention.q.weight",
				"attn.k.weight":                  "0.SelfAttention.k.weight",
				"attn.v.weight":                  "0.SelfAttention.v.weight",
				"attn.o.weight":                  "0.SelfAttention.o.weight",
				"pos_embedding.embedding.weight": "0.SelfAttention.relative_attention_bias.weight",
				"norm2.weight":                   "1.layer_norm.weight",
				"ffn.gate.0.weight":              "1.DenseReluDense.wi_0.weight",
				"ffn.fc1.weight":                 "1.DenseReluDense.wi_1.weight",
				"ffn.fc2.weight":                 "1.DenseReluDense.wo.weight",
			}[rest]
			if !ok {
				return nil, fmt.Errorf("T5 %s: unexpected tensor %s", path, k)
			}
			hf[p+name] = v
			continue
		}
		switch k {
		case "token_embedding.weight":
			hf["shared.weight"] = v
		case "norm.weight":
			hf["encoder.final_layer_norm.weight"] = v
		default:
			return nil, fmt.Errorf("T5 %s: unexpected tensor %s", path, k)
		}
	}
	return LoadT5EncoderTensors(cfg, hf, "", dev, dt)
}

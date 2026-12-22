package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Wav2Vec2Config is the part of a transformers Wav2Vec2Config the encoder
// needs (facebook/wav2vec2-base-960h: seven conv layers of 512 channels
// with a per-channel GroupNorm on the first, 768 wide, 12 post-norm layers,
// a 128-tap convolutional position embedding in 16 groups).
type Wav2Vec2Config struct {
	ConvDim         []int   `json:"conv_dim"`
	ConvKernel      []int   `json:"conv_kernel"`
	ConvStride      []int   `json:"conv_stride"`
	ConvBias        bool    `json:"conv_bias"`
	FeatExtractNorm string  `json:"feat_extract_norm"`
	HiddenSize      int     `json:"hidden_size"`
	NumLayers       int     `json:"num_hidden_layers"`
	NumHeads        int     `json:"num_attention_heads"`
	Intermediate    int     `json:"intermediate_size"`
	PosConvKernel   int     `json:"num_conv_pos_embeddings"`
	PosConvGroups   int     `json:"num_conv_pos_embedding_groups"`
	StableLayerNorm bool    `json:"do_stable_layer_norm"`
	LayerNormEps    float64 `json:"layer_norm_eps"`
	HiddenAct       string  `json:"hidden_act"`
	FeatExtractAct  string  `json:"feat_extract_activation"`
}

// FeatureLength is the number of frames the conv stack makes from n samples.
func (c Wav2Vec2Config) FeatureLength(n int) int {
	for i, k := range c.ConvKernel {
		n = (n-k)/c.ConvStride[i] + 1
	}
	return max(n, 0)
}

type w2vLayer struct {
	q, k, v, out *nn.Linear
	ln1w, ln1b   *tensor.Tensor // layer_norm (after attention)
	ff1, ff2     *nn.Linear
	ln2w, ln2b   *tensor.Tensor // final_layer_norm
}

// Wav2Vec2 is transformers' Wav2Vec2Model (inference, no masking) for the
// post-norm ("group") variant: last_hidden_state from 16 kHz audio.
type Wav2Vec2 struct {
	Cfg Wav2Vec2Config
	// Normalize is the feature extractor's do_normalize (zero mean, unit
	// variance per clip).
	Normalize bool

	dev        device.Device
	convs      []*kConv
	gnW, gnB   *tensor.Tensor // the first conv's GroupNorm
	fpW, fpB   *tensor.Tensor // feature_projection.layer_norm
	proj       *nn.Linear
	pos        *tensor.Tensor // (H, H/groups, 1, K), weight norm folded
	posB       *tensor.Tensor
	encW, encB *tensor.Tensor // encoder.layer_norm
	layers     []*w2vLayer
}

// LoadWav2Vec2 loads a transformers wav2vec2 folder (config.json, the
// safetensors, preprocessor_config.json); a Wav2Vec2ForCTC checkpoint's
// "wav2vec2." prefix is dropped.
func LoadWav2Vec2(dir string, dev device.Device) (*Wav2Vec2, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg := Wav2Vec2Config{LayerNormEps: 1e-5, HiddenAct: "gelu", FeatExtractAct: "gelu"}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("wav2vec2 config: %w", err)
	}
	if cfg.StableLayerNorm || (cfg.FeatExtractNorm != "" && cfg.FeatExtractNorm != "group") {
		return nil, fmt.Errorf("wav2vec2: only the post-norm, group-norm variant (base) is supported")
	}
	if cfg.HiddenAct != "gelu" || cfg.FeatExtractAct != "gelu" {
		return nil, fmt.Errorf("wav2vec2: activation %q / %q (gelu only)", cfg.HiddenAct, cfg.FeatExtractAct)
	}
	if len(cfg.ConvDim) == 0 || len(cfg.ConvKernel) != len(cfg.ConvDim) || len(cfg.ConvStride) != len(cfg.ConvDim) ||
		cfg.NumHeads <= 0 || cfg.HiddenSize%cfg.NumHeads != 0 || cfg.PosConvGroups <= 0 {
		return nil, fmt.Errorf("wav2vec2: incomplete config")
	}
	m := &Wav2Vec2{Cfg: cfg, Normalize: true, dev: dev}
	if raw, err := os.ReadFile(filepath.Join(dir, "preprocessor_config.json")); err == nil {
		var pc struct {
			DoNormalize *bool `json:"do_normalize"`
		}
		if json.Unmarshal(raw, &pc) == nil && pc.DoNormalize != nil {
			m.Normalize = *pc.DoNormalize
		}
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	for k, v := range hf {
		if s, ok := strings.CutPrefix(k, "wav2vec2."); ok {
			hf[s] = v
		}
	}
	kl := &kokoroLoader{hf: hf, dev: dev}
	for i := range cfg.ConvDim {
		c, err := kl.conv(fmt.Sprintf("feature_extractor.conv_layers.%d.conv.", i), cfg.ConvStride[i], 0, 1)
		if err != nil {
			return nil, fmt.Errorf("wav2vec2: %w", err)
		}
		m.convs = append(m.convs, c)
	}
	l := &idolLoader{hf: hf, dev: dev}
	m.gnW, m.gnB = l.param("feature_extractor.conv_layers.0.layer_norm.weight"), l.param("feature_extractor.conv_layers.0.layer_norm.bias")
	m.fpW, m.fpB = l.param("feature_projection.layer_norm.weight"), l.param("feature_projection.layer_norm.bias")
	m.proj = l.linear("feature_projection.projection")
	m.encW, m.encB = l.param("encoder.layer_norm.weight"), l.param("encoder.layer_norm.bias")
	m.posB = l.param("encoder.pos_conv_embed.conv.bias")
	for i := range cfg.NumLayers {
		p := fmt.Sprintf("encoder.layers.%d.", i)
		m.layers = append(m.layers, &w2vLayer{
			q: l.linear(p + "attention.q_proj"), k: l.linear(p + "attention.k_proj"),
			v: l.linear(p + "attention.v_proj"), out: l.linear(p + "attention.out_proj"),
			ln1w: l.param(p + "layer_norm.weight"), ln1b: l.param(p + "layer_norm.bias"),
			ff1: l.linear(p + "feed_forward.intermediate_dense"), ff2: l.linear(p + "feed_forward.output_dense"),
			ln2w: l.param(p + "final_layer_norm.weight"), ln2b: l.param(p + "final_layer_norm.bias"),
		})
	}
	if l.err != nil {
		return nil, fmt.Errorf("wav2vec2: %w", l.err)
	}
	// The position conv's weight norm is over dim 2: w[:, :, k] = g[k] ·
	// v[:, :, k] / ‖v[:, :, k]‖.
	gName, vName := "encoder.pos_conv_embed.conv.weight_g", "encoder.pos_conv_embed.conv.weight_v"
	if !kl.has(vName) {
		gName = "encoder.pos_conv_embed.conv.parametrizations.weight.original0"
		vName = "encoder.pos_conv_embed.conv.parametrizations.weight.original1"
	}
	g, _, err := kl.host(gName)
	if err != nil {
		return nil, fmt.Errorf("wav2vec2: %w", err)
	}
	v, d, err := kl.host(vName)
	if err != nil {
		return nil, fmt.Errorf("wav2vec2: %w", err)
	}
	if len(d) != 3 || d[2] != len(g) {
		return nil, fmt.Errorf("wav2vec2: position conv %v with weight_g of %d", d, len(g))
	}
	K := d[2]
	rows := d[0] * d[1]
	w := make([]float32, len(v))
	for k := range K {
		var ss float64
		for r := range rows {
			x := float64(v[r*K+k])
			ss += x * x
		}
		s := float64(g[k]) / math.Sqrt(ss)
		for r := range rows {
			w[r*K+k] = float32(float64(v[r*K+k]) * s)
		}
	}
	if m.pos, err = tensor.New(w, []int{d[0], d[1], 1, K}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// Encode runs the model on 16 kHz mono samples and returns
// last_hidden_state (T, hidden), T = Cfg.FeatureLength(len(samples)).
func (m *Wav2Vec2) Encode(samples []float32) (*tensor.Tensor, error) {
	n := len(samples)
	if m.Cfg.FeatureLength(n) < 1 {
		return nil, fmt.Errorf("wav2vec2: %d samples are too few", n)
	}
	x := samples
	if m.Normalize {
		// Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm (F32 numpy).
		var sum float64
		for _, s := range samples {
			sum += float64(s)
		}
		mean := float32(sum / float64(n))
		var ss float64
		for _, s := range samples {
			d := float64(s - mean)
			ss += d * d
		}
		sd := float32(math.Sqrt(float64(float32(ss/float64(n)) + 1e-7)))
		x = make([]float32, n)
		for i, s := range samples {
			x[i] = (s - mean) / sd
		}
	}
	o := &iop{}
	h := o.do(func() (*tensor.Tensor, error) { return tensor.New(x, []int{1, 1, n}, m.dev) })
	for i, c := range m.convs {
		h = o.do(func() (*tensor.Tensor, error) { return c.forward(h) })
		if o.err != nil {
			return nil, o.err
		}
		if i == 0 {
			C, L := h.Dim(1), h.Dim(2)
			h4 := o.reshape(h, 1, C, 1, L)
			h4 = o.do(func() (*tensor.Tensor, error) { return ops.GroupNorm(h4, m.gnW, m.gnB, C, 1e-5) })
			h = o.reshape(h4, 1, C, L)
		}
		h = o.un(ops.GeluErf, h)
		if o.err != nil {
			return nil, o.err
		}
	}
	C, T := h.Dim(1), h.Dim(2)
	eps := m.Cfg.LayerNormEps
	f := o.reshape(o.perm(o.reshape(h, C, T), 1, 0), T, C)
	f = o.ln(f, m.fpW, m.fpB, eps)
	x2 := o.lin(m.proj, f) // (T, D)
	D := m.Cfg.HiddenSize
	// Position embedding: grouped conv over time, the last frame dropped
	// for an even kernel, GELU.
	K := m.Cfg.PosConvKernel
	xc := o.reshape(o.perm(x2, 1, 0), 1, D, 1, T)
	pe := o.do(func() (*tensor.Tensor, error) {
		return ops.Conv2dGrouped(xc, m.pos, m.posB, [2]int{1, 1}, [2]int{0, K / 2}, m.Cfg.PosConvGroups)
	})
	if o.err != nil {
		return nil, o.err
	}
	pe = o.reshape(o.narrow(o.reshape(pe, D, pe.Dim(3)), 1, 0, T), D, T)
	pe = o.un(ops.GeluErf, pe)
	x2 = o.add(x2, o.reshape(o.perm(pe, 1, 0), T, D))
	x2 = o.ln(x2, m.encW, m.encB, eps)
	H := m.Cfg.NumHeads
	Dh := D / H
	for _, l := range m.layers {
		q := o.reshape(o.lin(l.q, x2), T, H, Dh)
		k := o.reshape(o.lin(l.k, x2), T, H, Dh)
		v := o.reshape(o.lin(l.v, x2), T, H, Dh)
		a := o.lin(l.out, viduAttend(o, q, k, v, false))
		x2 = o.ln(o.add(x2, a), l.ln1w, l.ln1b, eps)
		ff := o.lin(l.ff2, o.un(ops.GeluErf, o.lin(l.ff1, x2)))
		x2 = o.ln(o.add(x2, ff), l.ln2w, l.ln2b, eps)
		if o.err != nil {
			return nil, o.err
		}
	}
	return x2, o.err
}

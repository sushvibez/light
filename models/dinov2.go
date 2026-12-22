package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// DINOv2Config is transformers' Dinov2WithRegistersConfig (the fields
// inference uses); plain DINOv2 is the same with no registers.
type DINOv2Config struct {
	HiddenSize        int     `json:"hidden_size"`
	NumLayers         int     `json:"num_hidden_layers"`
	NumHeads          int     `json:"num_attention_heads"`
	MLPRatio          float64 `json:"mlp_ratio"`
	HiddenAct         string  `json:"hidden_act"`
	LayerNormEps      float64 `json:"layer_norm_eps"`
	ImageSize         int     `json:"image_size"`
	PatchSize         int     `json:"patch_size"`
	NumRegisterTokens int     `json:"num_register_tokens"`
	UseSwiGLU         bool    `json:"use_swiglu_ffn"`
}

// DINOv2 is Dinov2WithRegistersModel (facebook/dinov2-with-registers-*),
// which equals the torch.hub dinov2_vit*14_reg backbones: patch embedding,
// CLS + learned absolute positions, then the register tokens, pre-norm
// blocks with LayerScale and a final LayerNorm.
type DINOv2 struct {
	Cfg    DINOv2Config
	Patch  *nn.Linear     // the stride-P conv as a linear over (c, ky, kx) patches
	CLS    *tensor.Tensor // (1, 1, D)
	Pos    *tensor.Tensor // (1, 1 + grid², D)
	Regs   *tensor.Tensor // (1, registers, D); nil without registers
	Layers []*dinov2Layer
	NormW  *tensor.Tensor
	NormB  *tensor.Tensor
	dev    device.Device

	posHost []float32 // the position table on the host, for interpolation
	posDev  map[[2]int]*tensor.Tensor
}

type dinov2Layer struct {
	Norm1W, Norm1B, Norm2W, Norm2B *tensor.Tensor
	Q, K, V, O                     *nn.Linear
	LS1, LS2                       *tensor.Tensor
	FC1, FC2                       *nn.Linear
}

// LoadDINOv2 loads a Dinov2(WithRegisters)Model folder (config.json,
// model.safetensors) onto dev at F32 (16-bit linear weights under
// nn.WithWeightStorage16). Both the released key names
// (attention.attention.query, attention.output.dense) and transformers 5's
// (attention.q_proj, attention.o_proj) load.
func LoadDINOv2(dir string, dev device.Device) (*DINOv2, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg := DINOv2Config{LayerNormEps: 1e-6, MLPRatio: 4, PatchSize: 14, HiddenAct: "gelu"}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("dinov2 config: %w", err)
	}
	if cfg.UseSwiGLU {
		return nil, fmt.Errorf("dinov2: the SwiGLU FFN (ViT-g) is not supported")
	}
	paths, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	// Some exports prefix the keys with the model name.
	for k, v := range hf {
		for _, p := range []string{"dinov2_with_registers.", "dinov2."} {
			if len(k) > len(p) && k[:len(p)] == p {
				hf[k[len(p):]] = v
				delete(hf, k)
			}
		}
	}
	return loadDINOv2Tensors(hf, cfg, dev)
}

// loadDINOv2Tensors builds the model from its tensors (unprefixed names).
func loadDINOv2Tensors(hf map[string]*tensor.Tensor, cfg DINOv2Config, dev device.Device) (*DINOv2, error) {
	var err error
	l := &idolLoader{hf: hf, dev: dev}
	m := &DINOv2{Cfg: cfg, dev: dev, posDev: map[[2]int]*tensor.Tensor{}}
	pw := "embeddings.patch_embeddings.projection.weight"
	if w, ok := hf[pw]; ok {
		if hf[pw], err = w.Reshape(w.Dim(0), w.Dim(1)*w.Dim(2)*w.Dim(3)); err != nil {
			return nil, err
		}
	}
	m.Patch = l.linear("embeddings.patch_embeddings.projection")
	m.posHost = l.host("embeddings.position_embeddings")
	m.CLS, m.Pos = l.param("embeddings.cls_token"), l.param("embeddings.position_embeddings")
	if cfg.NumRegisterTokens > 0 {
		m.Regs = l.param("embeddings.register_tokens")
	}
	alt := func(a, b string) string {
		if _, ok := hf[a+".weight"]; ok {
			return a
		}
		return b
	}
	for i := range cfg.NumLayers {
		p := fmt.Sprintf("encoder.layer.%d.", i)
		m.Layers = append(m.Layers, &dinov2Layer{
			Norm1W: l.param(p + "norm1.weight"), Norm1B: l.param(p + "norm1.bias"),
			Norm2W: l.param(p + "norm2.weight"), Norm2B: l.param(p + "norm2.bias"),
			Q:   l.linear(alt(p+"attention.attention.query", p+"attention.q_proj")),
			K:   l.linear(alt(p+"attention.attention.key", p+"attention.k_proj")),
			V:   l.linear(alt(p+"attention.attention.value", p+"attention.v_proj")),
			O:   l.linear(alt(p+"attention.output.dense", p+"attention.o_proj")),
			LS1: l.param(p + "layer_scale1.lambda1"), LS2: l.param(p + "layer_scale2.lambda1"),
			FC1: l.linear(p + "mlp.fc1"), FC2: l.linear(p + "mlp.fc2"),
		})
	}
	m.NormW, m.NormB = l.param("layernorm.weight"), l.param("layernorm.bias")
	if l.err != nil {
		return nil, fmt.Errorf("dinov2: %w", l.err)
	}
	return m, nil
}

// posFor is the (1, 1 + gh·gw, D) position table for a gh x gw patch
// grid: the stored one for its own square grid, else the patch positions
// bicubically interpolated (Dinov2Embeddings.interpolate_pos_encoding).
func (m *DINOv2) posFor(gh, gw int) (*tensor.Tensor, error) {
	n := m.Pos.Dim(1) - 1
	if gh*gw == n && gh == gw {
		return m.Pos, nil
	}
	if t, ok := m.posDev[[2]int{gh, gw}]; ok {
		return t, nil
	}
	D := m.Cfg.HiddenSize
	g := int(math.Round(math.Sqrt(float64(n))))
	if g*g != n {
		return nil, fmt.Errorf("dinov2: %d positions are not a square grid", n)
	}
	planes := make([]float32, D*n)
	for i := range n {
		for d := range D {
			planes[d*n+i] = m.posHost[(1+i)*D+d]
		}
	}
	r := BicubicResize(planes, D, g, g, gh, gw)
	tab := append(make([]float32, 0, (1+gh*gw)*D), m.posHost[:D]...)
	for i := range gh * gw {
		for d := range D {
			tab = append(tab, r[d*gh*gw+i])
		}
	}
	t, err := tensor.New(tab, []int{1, 1 + gh*gw, D}, m.dev)
	if err != nil {
		return nil, err
	}
	m.posDev[[2]int{gh, gw}] = t
	return t, nil
}

// Hidden returns the last block's output before the final LayerNorm (the
// hub model's x_prenorm, transformers' hidden_states[-1]): (B, 1 +
// registers + patches, D) for pixel values (B, 3, H, W), already
// normalised, H and W multiples of the patch size (positions are
// interpolated for grids other than the table's).
func (m *DINOv2) Hidden(pixels *tensor.Tensor) (*tensor.Tensor, error) {
	hs, err := m.Stages(pixels, []int{len(m.Layers)})
	if err != nil {
		return nil, err
	}
	return hs[0], nil
}

// Stages returns hidden_states[i] for each i in stages: the embeddings for
// 0, else layer i's output (1-based), before the final LayerNorm.
func (m *DINOv2) Stages(pixels *tensor.Tensor, stages []int) ([]*tensor.Tensor, error) {
	o := &iop{}
	cfg := m.Cfg
	B, C, H, W := pixels.Dim(0), pixels.Dim(1), pixels.Dim(2), pixels.Dim(3)
	P := cfg.PatchSize
	h, w := H/P, W/P
	if H%P != 0 || W%P != 0 {
		return nil, fmt.Errorf("dinov2: image %dx%d is not a multiple of the %d-pixel patches", H, W, P)
	}
	pos, err := m.posFor(h, w)
	if err != nil {
		return nil, err
	}
	D, NH := cfg.HiddenSize, cfg.NumHeads
	Dh := D / NH
	x := o.reshape(pixels, B, C, h, P, w, P)
	x = o.reshape(o.perm(x, 0, 2, 4, 1, 3, 5), B, h*w, C*P*P)
	x = o.lin(m.Patch, x)
	rep := func(t *tensor.Tensor) *tensor.Tensor {
		if B == 1 {
			return t
		}
		ts := make([]*tensor.Tensor, B)
		for i := range ts {
			ts[i] = t
		}
		return o.cat(0, ts...)
	}
	x = o.add(o.cat(1, rep(m.CLS), x), pos)
	if m.Regs != nil {
		x = o.cat(1, o.narrow(x, 1, 0, 1), rep(m.Regs), o.narrow(x, 1, 1, h*w))
	}
	if o.err != nil {
		return nil, o.err
	}
	out := make([]*tensor.Tensor, len(stages))
	keep := func(i int) {
		for j, s := range stages {
			if s == i {
				out[j] = x
			}
		}
	}
	keep(0)
	L := x.Dim(1)
	heads := func(t *tensor.Tensor) *tensor.Tensor { return o.perm(o.reshape(t, B, L, NH, Dh), 0, 2, 1, 3) }
	last := 0
	for _, s := range stages {
		last = max(last, s)
	}
	for i, ly := range m.Layers[:min(last, len(m.Layers))] {
		n := o.ln(x, ly.Norm1W, ly.Norm1B, cfg.LayerNormEps)
		a := o.do(func() (*tensor.Tensor, error) {
			return nn.SDPA(heads(o.lin(ly.Q, n)), heads(o.lin(ly.K, n)), heads(o.lin(ly.V, n)), nil)
		})
		a = o.lin(ly.O, o.reshape(o.perm(a, 0, 2, 1, 3), B, L, D))
		x = o.add(x, o.mul(a, ly.LS1))
		n = o.ln(x, ly.Norm2W, ly.Norm2B, cfg.LayerNormEps)
		f := o.lin(ly.FC2, m.act(o, o.lin(ly.FC1, n)))
		x = o.add(x, o.mul(f, ly.LS2))
		keep(i + 1)
	}
	if o.err != nil {
		return nil, o.err
	}
	for j, t := range out {
		if t == nil {
			return nil, fmt.Errorf("dinov2: stage %d outside 0..%d", stages[j], len(m.Layers))
		}
	}
	return out, nil
}

// Forward returns last_hidden_state: Hidden with the final LayerNorm.
func (m *DINOv2) Forward(pixels *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := m.Hidden(pixels)
	if err != nil {
		return nil, err
	}
	return ops.LayerNorm(x, m.NormW, m.NormB, m.Cfg.LayerNormEps)
}

func (m *DINOv2) act(o *iop, x *tensor.Tensor) *tensor.Tensor {
	switch m.Cfg.HiddenAct {
	case "gelu_pytorch_tanh", "gelu_new":
		return o.un(ops.Gelu, x)
	case "silu", "swish":
		return o.un(ops.SiLU, x)
	default: // "gelu": exact
		return o.un(ops.GeluErf, x)
	}
}

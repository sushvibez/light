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

// CLIP and SigLIP towers (transformers CLIPModel / CLIPVisionModel(WithProjection) /
// SiglipModel / SiglipVisionModel) at F32, sharing one pre-norm encoder layer.

// vtLayer is a pre-norm transformer encoder layer in transformers' CLIP /
// SigLIP layout: layer_norm1, self_attn.{q,k,v,out}_proj, layer_norm2,
// mlp.fc1 / fc2.
type vtLayer struct {
	LN1W, LN1B, LN2W, LN2B *tensor.Tensor
	Q, K, V, O, FC1, FC2   *nn.Linear
}

// vtEncoder is a stack of vtLayers.
type vtEncoder struct {
	Layers []*vtLayer
	Heads  int
	Eps    float64
	Act    string // transformers hidden_act
}

func loadVTEncoder(l *idolLoader, prefix string, n, heads int, eps float64, act string) *vtEncoder {
	e := &vtEncoder{Heads: heads, Eps: eps, Act: act}
	for i := range n {
		p := fmt.Sprintf("%s%d.", prefix, i)
		e.Layers = append(e.Layers, &vtLayer{
			LN1W: l.param(p + "layer_norm1.weight"), LN1B: l.param(p + "layer_norm1.bias"),
			LN2W: l.param(p + "layer_norm2.weight"), LN2B: l.param(p + "layer_norm2.bias"),
			Q: l.linear(p + "self_attn.q_proj"), K: l.linear(p + "self_attn.k_proj"),
			V: l.linear(p + "self_attn.v_proj"), O: l.linear(p + "self_attn.out_proj"),
			FC1: l.linear(p + "mlp.fc1"), FC2: l.linear(p + "mlp.fc2"),
		})
	}
	return e
}

// vtAct applies a transformers hidden_act.
func vtAct(o *iop, act string, x *tensor.Tensor) *tensor.Tensor {
	switch act {
	case "quick_gelu":
		return o.mul(x, o.un(ops.Sigmoid, o.affine(x, 1.702, 0)))
	case "gelu_pytorch_tanh", "gelu_new", "gelu_fast":
		return o.un(ops.Gelu, x)
	case "relu":
		return o.un(ops.Relu, x)
	case "silu", "swish":
		return o.un(ops.SiLU, x)
	default: // "gelu": exact
		return o.un(ops.GeluErf, x)
	}
}

// mha is multi-head attention of q (B, Lq, D) over k, v (B, Lk, D),
// already projected, with an optional additive mask broadcastable to (B,
// heads, Lq, Lk).
func mha(o *iop, q, k, v *tensor.Tensor, heads int, mask *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, Lq, D := q.Dim(0), q.Dim(1), q.Dim(2)
	Lk := k.Dim(1)
	Dh := D / heads
	sh := func(t *tensor.Tensor, L int) *tensor.Tensor { return o.perm(o.reshape(t, B, L, heads, Dh), 0, 2, 1, 3) }
	a := o.do(func() (*tensor.Tensor, error) { return nn.SDPA(sh(q, Lq), sh(k, Lk), sh(v, Lk), mask) })
	return o.reshape(o.perm(a, 0, 2, 1, 3), B, Lq, D)
}

// forward runs x (B, L, D) through the layers with an optional additive
// attention mask. With hidden non-nil it collects transformers'
// hidden_states: the input, then every layer's output.
func (e *vtEncoder) forward(o *iop, x, mask *tensor.Tensor, hidden *[]*tensor.Tensor) *tensor.Tensor {
	if hidden != nil {
		*hidden = append(*hidden, x)
	}
	for _, ly := range e.Layers {
		n := o.ln(x, ly.LN1W, ly.LN1B, e.Eps)
		a := mha(o, o.lin(ly.Q, n), o.lin(ly.K, n), o.lin(ly.V, n), e.Heads, mask)
		x = o.add(x, o.lin(ly.O, a))
		n = o.ln(x, ly.LN2W, ly.LN2B, e.Eps)
		x = o.add(x, o.lin(ly.FC2, vtAct(o, e.Act, o.lin(ly.FC1, n))))
		if hidden != nil {
			*hidden = append(*hidden, x)
		}
	}
	return x
}

// vtTowerConfig is a CLIP / SigLIP text or vision config.
type vtTowerConfig struct {
	ModelType        string  `json:"model_type"`
	HiddenSize       int     `json:"hidden_size"`
	IntermediateSize int     `json:"intermediate_size"`
	NumLayers        int     `json:"num_hidden_layers"`
	NumHeads         int     `json:"num_attention_heads"`
	LayerNormEps     float64 `json:"layer_norm_eps"`
	HiddenAct        string  `json:"hidden_act"`
	ImageSize        int     `json:"image_size"`
	PatchSize        int     `json:"patch_size"`
	NumChannels      int     `json:"num_channels"`
	VocabSize        int     `json:"vocab_size"`
	MaxPositions     int     `json:"max_position_embeddings"`
	EOSTokenID       int64   `json:"eos_token_id"`
	ProjectionSize   int     `json:"projection_size"` // SigLIP text head
	VisionUseHead    *bool   `json:"vision_use_head"`
}

// --- vision ------------------------------------------------------------------

// VisionTower is a CLIP or SigLIP vision transformer: a stride-P patch
// embedding, learned absolute positions (bicubically interpolated for
// other image sizes, as interpolate_pos_encoding=True), the encoder and
// the pooling. CLIP prepends a class token, normalises before
// (pre_layrnorm) and pools the class token through post_layernorm and
// visual_projection; SigLIP normalises after (post_layernorm) and pools
// with its attention-pooling head.
type VisionTower struct {
	Cfg    vtTowerConfig
	SigLIP bool
	Patch  *nn.Linear     // over (c, ky, kx) patches
	CLS    *tensor.Tensor // (1, 1, D); CLIP only
	Enc    *vtEncoder
	PreW   *tensor.Tensor // CLIP pre_layrnorm
	PreB   *tensor.Tensor
	PostW  *tensor.Tensor // post_layernorm
	PostB  *tensor.Tensor
	Proj   *nn.Linear // CLIP visual_projection; nil for CLIPVisionModel
	Head   *siglipHead
	pos    []float32 // host position table (N(+1), D)
	posDev map[[2]int]*tensor.Tensor
	dev    device.Device
}

type siglipHead struct {
	Probe      *tensor.Tensor // (1, 1, D)
	Q, K, V, O *nn.Linear     // nn.MultiheadAttention in_proj split, out_proj
	LNW, LNB   *tensor.Tensor
	FC1, FC2   *nn.Linear
	Heads      int
	Eps        float64
	Act        string
}

// VisionOutput is a vision tower's output: last_hidden_state (B, L, D),
// pooler_output (B, D), image_embeds (B, P) through the projection (CLIP;
// equal to Pooled for SigLIP) and, when asked for, hidden_states (the
// encoder input then each layer's output; IP-Adapter Plus uses [-2]).
type VisionOutput struct {
	Last, Pooled, Embeds *tensor.Tensor
	Hidden               []*tensor.Tensor
}

func loadVisionTower(l *idolLoader, cfg vtTowerConfig, siglip bool, prefix string, dev device.Device) (*VisionTower, error) {
	m := &VisionTower{Cfg: cfg, SigLIP: siglip, dev: dev, posDev: map[[2]int]*tensor.Tensor{}}
	pw := prefix + "embeddings.patch_embedding.weight"
	w, ok := l.hf[pw]
	if !ok {
		return nil, fmt.Errorf("vision tower: missing %s", pw)
	}
	var err error
	if l.hf[pw], err = w.Reshape(w.Dim(0), w.Dim(1)*w.Dim(2)*w.Dim(3)); err != nil {
		return nil, err
	}
	m.Patch = l.linear(prefix + "embeddings.patch_embedding")
	m.pos = l.host(prefix + "embeddings.position_embedding.weight")
	if !siglip {
		cls := l.host(prefix + "embeddings.class_embedding")
		if l.err == nil {
			m.CLS, l.err = tensor.New(cls, []int{1, 1, len(cls)}, dev)
		}
		m.PreW, m.PreB = l.param(prefix+"pre_layrnorm.weight"), l.param(prefix+"pre_layrnorm.bias")
	}
	m.Enc = loadVTEncoder(l, prefix+"encoder.layers.", cfg.NumLayers, cfg.NumHeads, cfg.LayerNormEps, cfg.HiddenAct)
	m.PostW, m.PostB = l.param(prefix+"post_layernorm.weight"), l.param(prefix+"post_layernorm.bias")
	if siglip && (cfg.VisionUseHead == nil || *cfg.VisionUseHead) {
		h := &siglipHead{Heads: cfg.NumHeads, Eps: cfg.LayerNormEps, Act: cfg.HiddenAct}
		hp := prefix + "head."
		h.Probe = l.param(hp + "probe")
		if l.err == nil {
			// in_proj (3D, D) → q, k, v
			D := cfg.HiddenSize
			iw, ib := l.hf[hp+"attention.in_proj_weight"], l.hf[hp+"attention.in_proj_bias"]
			if iw == nil || ib == nil {
				return nil, fmt.Errorf("siglip: missing %sattention.in_proj_*", hp)
			}
			for i, name := range []string{"q", "k", "v"} {
				wi, err := iw.Narrow(0, i*D, D)
				if err != nil {
					return nil, err
				}
				if wi, err = wi.Contiguous(); err != nil {
					return nil, err
				}
				bi, err := ib.Narrow(0, i*D, D)
				if err != nil {
					return nil, err
				}
				if bi, err = bi.Contiguous(); err != nil {
					return nil, err
				}
				l.hf[hp+"attn_"+name+".weight"], l.hf[hp+"attn_"+name+".bias"] = wi, bi
			}
			h.Q, h.K, h.V = l.linear(hp+"attn_q"), l.linear(hp+"attn_k"), l.linear(hp+"attn_v")
			h.O = l.linear(hp + "attention.out_proj")
		}
		h.LNW, h.LNB = l.param(hp+"layernorm.weight"), l.param(hp+"layernorm.bias")
		h.FC1, h.FC2 = l.linear(hp+"mlp.fc1"), l.linear(hp+"mlp.fc2")
		m.Head = h
	}
	if l.err != nil {
		return nil, l.err
	}
	return m, nil
}

// posFor returns the (1, N, D) position table for a gh x gw patch grid.
func (m *VisionTower) posFor(gh, gw int) (*tensor.Tensor, error) {
	if t, ok := m.posDev[[2]int{gh, gw}]; ok {
		return t, nil
	}
	D := m.Cfg.HiddenSize
	extra := 1
	if m.SigLIP {
		extra = 0
	}
	n := len(m.pos)/D - extra
	g := int(math.Round(math.Sqrt(float64(n))))
	var tab []float32
	if gh*gw == n && gh == gw {
		tab = m.pos
	} else {
		if g*g != n {
			return nil, fmt.Errorf("vision tower: %d positions are not a square grid", n)
		}
		// (n, D) → (D, g, g), bicubic, back to (gh·gw, D)
		planes := make([]float32, D*n)
		for i := range n {
			for d := range D {
				planes[d*n+i] = m.pos[(extra+i)*D+d]
			}
		}
		r := BicubicResize(planes, D, g, g, gh, gw)
		tab = append(make([]float32, 0, (extra+gh*gw)*D), m.pos[:extra*D]...)
		for i := range gh * gw {
			for d := range D {
				tab = append(tab, r[d*gh*gw+i])
			}
		}
	}
	t, err := tensor.New(tab, []int{1, len(tab) / D, D}, m.dev)
	if err != nil {
		return nil, err
	}
	m.posDev[[2]int{gh, gw}] = t
	return t, nil
}

// patchify turns pixels (B, C, H, W) into (B, gh·gw, C·P·P) patches.
func patchify(o *iop, pixels *tensor.Tensor, P int) (*tensor.Tensor, int, int) {
	B, C, H, W := pixels.Dim(0), pixels.Dim(1), pixels.Dim(2), pixels.Dim(3)
	gh, gw := H/P, W/P
	x := o.reshape(pixels, B, C, gh, P, gw, P)
	return o.reshape(o.perm(x, 0, 2, 4, 1, 3, 5), B, gh*gw, C*P*P), gh, gw
}

// Forward runs the tower on normalised pixels (B, 3, H, W), H and W
// multiples of the patch size.
func (m *VisionTower) Forward(pixels *tensor.Tensor, keepHidden bool) (*VisionOutput, error) {
	P := m.Cfg.PatchSize
	if pixels.Rank() != 4 || pixels.Dim(2)%P != 0 || pixels.Dim(3)%P != 0 {
		return nil, fmt.Errorf("vision tower: pixels %v must be (B, 3, H, W) with H, W multiples of %d", pixels.Shape(), P)
	}
	o := &iop{}
	B := pixels.Dim(0)
	x, gh, gw := patchify(o, pixels, P)
	x = o.lin(m.Patch, x)
	if !m.SigLIP {
		cls := m.CLS
		if B > 1 {
			cls = o.reshape(o.do(func() (*tensor.Tensor, error) { return m.CLS.Expand(B, 1, m.Cfg.HiddenSize) }), B, 1, m.Cfg.HiddenSize)
		}
		x = o.cat(1, cls, x)
	}
	if o.err != nil {
		return nil, o.err
	}
	pos, err := m.posFor(gh, gw)
	if err != nil {
		return nil, err
	}
	x = o.add(x, pos)
	if !m.SigLIP {
		x = o.ln(x, m.PreW, m.PreB, m.Cfg.LayerNormEps)
	}
	out := &VisionOutput{}
	var hid *[]*tensor.Tensor
	if keepHidden {
		hid = &out.Hidden
	}
	x = m.Enc.forward(o, x, nil, hid)
	if m.SigLIP {
		x = o.ln(x, m.PostW, m.PostB, m.Cfg.LayerNormEps)
		out.Last = x
		if m.Head != nil {
			out.Pooled = m.Head.forward(o, x)
			out.Embeds = out.Pooled
		}
	} else {
		out.Last = x
		out.Pooled = o.ln(o.reshape(o.narrow(x, 1, 0, 1), B, m.Cfg.HiddenSize), m.PostW, m.PostB, m.Cfg.LayerNormEps)
		out.Embeds = out.Pooled
		if m.Proj != nil {
			out.Embeds = o.lin(m.Proj, out.Pooled)
		}
	}
	return out, o.err
}

func (h *siglipHead) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	B, D := x.Dim(0), x.Dim(2)
	probe := h.Probe
	if B > 1 {
		probe = o.do(func() (*tensor.Tensor, error) { return h.Probe.Expand(B, 1, D) })
		probe = o.reshape(probe, B, 1, D)
	}
	a := o.lin(h.O, mha(o, o.lin(h.Q, probe), o.lin(h.K, x), o.lin(h.V, x), h.Heads, nil))
	a = o.add(a, o.lin(h.FC2, vtAct(o, h.Act, o.lin(h.FC1, o.ln(a, h.LNW, h.LNB, h.Eps)))))
	return o.reshape(a, B, D)
}

// --- text --------------------------------------------------------------------

// TextTower is a CLIP or SigLIP text transformer. CLIP's is causal and
// pools the EOS token (the highest id for the legacy eos_token_id 2, else
// the first eos_token_id) through final_layer_norm and text_projection;
// SigLIP's is bidirectional and pools the last position through its head.
type TextTower struct {
	Cfg      vtTowerConfig
	SigLIP   bool
	tok, pos []float32 // host embedding tables
	Enc      *vtEncoder
	FinalW   *tensor.Tensor
	FinalB   *tensor.Tensor
	Proj     *nn.Linear // CLIP text_projection / SigLIP head
	dev      device.Device
}

func loadTextTower(l *idolLoader, cfg vtTowerConfig, siglip bool, prefix string, dev device.Device) *TextTower {
	t := &TextTower{Cfg: cfg, SigLIP: siglip, dev: dev}
	t.tok = l.host(prefix + "embeddings.token_embedding.weight")
	t.pos = l.host(prefix + "embeddings.position_embedding.weight")
	t.Enc = loadVTEncoder(l, prefix+"encoder.layers.", cfg.NumLayers, cfg.NumHeads, cfg.LayerNormEps, cfg.HiddenAct)
	t.FinalW, t.FinalB = l.param(prefix+"final_layer_norm.weight"), l.param(prefix+"final_layer_norm.bias")
	if siglip {
		t.Proj = l.linear(prefix + "head")
	}
	return t
}

// Embeds returns the pooled, projected text features (len(ids), P). Each
// row runs alone (no padding is needed). For SigLIP, valid[i] > 0 masks
// keys from that position on (the tokenizer's attention_mask); nil or 0
// attends to every position, as the model was trained.
func (t *TextTower) Embeds(ids [][]int32, valid []int) (*tensor.Tensor, error) {
	D := t.Cfg.HiddenSize
	rows := make([]*tensor.Tensor, len(ids))
	for b, row := range ids {
		L := len(row)
		if L == 0 || L > len(t.pos)/D {
			return nil, fmt.Errorf("text tower: %d tokens (1 to %d)", L, len(t.pos)/D)
		}
		emb := make([]float32, L*D)
		for i, id := range row {
			if int(id) < 0 || int(id)*D >= len(t.tok) {
				return nil, fmt.Errorf("text tower: token id %d outside the vocabulary", id)
			}
			for d := range D {
				emb[i*D+d] = t.tok[int(id)*D+d] + t.pos[i*D+d]
			}
		}
		x, err := tensor.New(emb, []int{1, L, D}, t.dev)
		if err != nil {
			return nil, err
		}
		var mask *tensor.Tensor
		if !t.SigLIP {
			if mask, err = nn.CausalMask(L, t.dev); err != nil {
				return nil, err
			}
		} else if valid != nil && valid[b] > 0 && valid[b] < L {
			m := make([]float32, L*L)
			for q := range L {
				for k := valid[b]; k < L; k++ {
					m[q*L+k] = float32(math.Inf(-1))
				}
			}
			if mask, err = tensor.New(m, []int{L, L}, t.dev); err != nil {
				return nil, err
			}
		}
		o := &iop{}
		x = o.ln(t.Enc.forward(o, x, mask, nil), t.FinalW, t.FinalB, t.Cfg.LayerNormEps)
		at := L - 1
		if !t.SigLIP {
			at = 0
			for i, id := range row {
				if t.Cfg.EOSTokenID == 2 {
					if id > row[at] {
						at = i
					}
				} else if int64(id) == t.Cfg.EOSTokenID {
					at = i
					break
				}
			}
		}
		x = o.reshape(o.narrow(x, 1, at, 1), 1, D)
		if t.Proj != nil {
			x = o.lin(t.Proj, x)
		}
		if o.err != nil {
			return nil, o.err
		}
		rows[b] = x
	}
	if len(rows) == 1 {
		return rows[0], nil
	}
	return ops.Concat(rows, 0)
}

// --- the two-tower model -----------------------------------------------------

// ImageText is a CLIP or SigLIP model: either tower may be nil (a
// CLIPVisionModelWithProjection / SiglipVisionModel folder has no text).
type ImageText struct {
	SigLIP     bool
	Vision     *VisionTower
	Text       *TextTower
	LogitScale float32 // log scale
	LogitBias  float32 // SigLIP
}

// LoadImageText loads a transformers CLIPModel, CLIPVisionModel(WithProjection),
// SiglipModel or SiglipVisionModel folder (config.json + safetensors) onto
// dev at F32.
func LoadImageText(dir string, dev device.Device) (*ImageText, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var c struct {
		vtTowerConfig
		TextConfig   *vtTowerConfig `json:"text_config"`
		VisionConfig *vtTowerConfig `json:"vision_config"`
		ProjDim      int            `json:"projection_dim"`
		LogitInit    *float64       `json:"logit_scale_init_value"`
	}
	var mt struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &mt); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	// transformers' config defaults: released configs often list only what
	// differs (google/siglip-base-patch16-224's vision_config has no sizes).
	siglip := strings.HasPrefix(mt.ModelType, "siglip")
	vdef := vtTowerConfig{HiddenSize: 768, IntermediateSize: 3072, NumLayers: 12, NumHeads: 12, ImageSize: 224, PatchSize: 32, NumChannels: 3}
	tdef := vtTowerConfig{VocabSize: 49408, HiddenSize: 512, IntermediateSize: 2048, NumLayers: 12, NumHeads: 8, MaxPositions: 77, EOSTokenID: 2}
	if siglip {
		vdef.PatchSize = 16
		tdef = vtTowerConfig{VocabSize: 32000, HiddenSize: 768, IntermediateSize: 3072, NumLayers: 12, NumHeads: 12, MaxPositions: 64, EOSTokenID: 2}
	}
	vd, td := vdef, tdef
	c.TextConfig, c.VisionConfig = &td, &vd
	if strings.HasSuffix(mt.ModelType, "_vision_model") {
		c.vtTowerConfig = vdef
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	m := &ImageText{}
	switch c.ModelType {
	case "clip", "clip_vision_model":
	case "siglip", "siglip_vision_model":
		m.SigLIP = true
	default:
		return nil, fmt.Errorf("image-text: model_type %q (want clip, clip_vision_model, siglip, siglip_vision_model)", c.ModelType)
	}
	defaults := func(t *vtTowerConfig, text bool) {
		if t.LayerNormEps == 0 {
			t.LayerNormEps = 1e-5
			if m.SigLIP {
				t.LayerNormEps = 1e-6
			}
		}
		if t.HiddenAct == "" {
			t.HiddenAct = "quick_gelu"
			if m.SigLIP {
				t.HiddenAct = "gelu_pytorch_tanh"
			}
		}
		if t.PatchSize == 0 && !text {
			t.PatchSize = 32
			if m.SigLIP {
				t.PatchSize = 16
			}
		}
	}
	vision, text := c.VisionConfig, c.TextConfig
	if strings.HasSuffix(c.ModelType, "_vision_model") {
		vision = &c.vtTowerConfig
	}
	// safetensors, else pytorch_model.bin (openai/clip-vit-base-patch32
	// has no safetensors on main)
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, fmt.Errorf("image-text: %w", err)
	}
	l := &idolLoader{hf: hf, dev: dev}
	if vision != nil {
		defaults(vision, false)
		if m.Vision, err = loadVisionTower(l, *vision, m.SigLIP, "vision_model.", dev); err != nil {
			return nil, err
		}
		if _, ok := hf["visual_projection.weight"]; ok && !m.SigLIP {
			m.Vision.Proj = l.linear("visual_projection")
		}
	}
	if text != nil {
		if _, ok := hf["text_model.embeddings.token_embedding.weight"]; ok {
			defaults(text, true)
			m.Text = loadTextTower(l, *text, m.SigLIP, "text_model.", dev)
			if !m.SigLIP {
				m.Text.Proj = l.linear("text_projection")
			}
		}
	}
	if _, ok := hf["logit_scale"]; ok {
		if v := l.host("logit_scale"); len(v) > 0 {
			m.LogitScale = v[0]
		}
	} else if c.LogitInit != nil {
		m.LogitScale = float32(*c.LogitInit)
	}
	if _, ok := hf["logit_bias"]; ok {
		if v := l.host("logit_bias"); len(v) > 0 {
			m.LogitBias = v[0]
		}
	}
	if l.err != nil {
		return nil, fmt.Errorf("image-text: %w", l.err)
	}
	return m, nil
}

// ImageEmbeds is get_image_features: the projected pooled image features
// (B, P).
func (m *ImageText) ImageEmbeds(pixels *tensor.Tensor) (*tensor.Tensor, error) {
	if m.Vision == nil {
		return nil, fmt.Errorf("image-text: no vision tower")
	}
	out, err := m.Vision.Forward(pixels, false)
	if err != nil {
		return nil, err
	}
	return out.Embeds, nil
}

// TextEmbeds is get_text_features for token id rows (see TextTower.Embeds).
func (m *ImageText) TextEmbeds(ids [][]int32, valid []int) (*tensor.Tensor, error) {
	if m.Text == nil {
		return nil, fmt.Errorf("image-text: no text tower")
	}
	return m.Text.Embeds(ids, valid)
}

// Logits is logits_per_image (images, texts) from image and text features:
// cosine similarity times exp(logit_scale), plus logit_bias for SigLIP.
func (m *ImageText) Logits(img, txt *tensor.Tensor) ([][]float32, error) {
	rows := func(t *tensor.Tensor) ([][]float64, error) {
		h, err := t.To(device.CPU())
		if err != nil {
			return nil, err
		}
		v := tensor.MustSlice[float32](h)
		n, d := t.Dim(0), t.Dim(1)
		out := make([][]float64, n)
		for i := range n {
			r := make([]float64, d)
			s := 0.0
			for j := range d {
				r[j] = float64(v[i*d+j])
				s += r[j] * r[j]
			}
			s = math.Sqrt(s)
			for j := range r {
				r[j] /= s
			}
			out[i] = r
		}
		return out, nil
	}
	a, err := rows(img)
	if err != nil {
		return nil, err
	}
	b, err := rows(txt)
	if err != nil {
		return nil, err
	}
	scale := math.Exp(float64(m.LogitScale))
	out := make([][]float32, len(a))
	for i := range a {
		out[i] = make([]float32, len(b))
		for j := range b {
			dot := 0.0
			for k := range a[i] {
				dot += a[i][k] * b[j][k]
			}
			out[i][j] = float32(dot*scale + float64(m.LogitBias))
		}
	}
	return out, nil
}

// Probs turns one image's logits into label probabilities: softmax over
// the labels for CLIP, an independent sigmoid per label for SigLIP.
func (m *ImageText) Probs(logits []float32) []float32 {
	out := make([]float32, len(logits))
	if m.SigLIP {
		for i, v := range logits {
			out[i] = float32(1 / (1 + math.Exp(-float64(v))))
		}
		return out
	}
	mx := math.Inf(-1)
	for _, v := range logits {
		mx = math.Max(mx, float64(v))
	}
	s := 0.0
	for _, v := range logits {
		s += math.Exp(float64(v) - mx)
	}
	for i, v := range logits {
		out[i] = float32(math.Exp(float64(v)-mx) / s)
	}
	return out
}

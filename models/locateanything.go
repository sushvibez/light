package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// LocateAnything is NVIDIA's LocateAnything-3B (NVlabs/Eagle, Embodied/;
// weights nvidia/LocateAnything-3B under the NVIDIA License, non-commercial):
// a MoonViT-SO-400M vision tower at native resolution (2D RoPE, a bicubic-
// interpolated 64 x 64 position table, 2 x 2 patch merger), an MLP
// projector, and a Qwen2.5-3B decoder that writes boxes and points as
// coordinate tokens <0> .. <1000>.
//
// Parallel Box Decoding: in fast / hybrid mode each forward appends a
// window of block_size (6) tokens, the last token again at its own position
// and five <mask> tokens after it, attending bidirectionally inside the
// window but not to the original last token. The six rows' logits are read
// as one atomic unit <box><x1><y1><x2><y2></box> (or a point, an empty
// box, a <ref> label, plain text); hybrid mode falls back to next-token
// decoding when the window is malformed and returns at </box>. The window's
// keys are dropped from the cache after each step. Generate follows
// modeling_locateanything.generate and generate_utils exactly.
type LocateAnything struct {
	Cfg LocateAnythingConfig
	dev device.Device

	// MoonViT.
	patch   *nn.Linear // the patch conv as a linear map over (C, p, p)
	posEmb  []float32  // (PosH, PosW, D) on the host
	vblocks []moonBlock
	vfinW   *tensor.Tensor
	vfinB   *tensor.Tensor
	posC    map[[2]int]*tensor.Tensor
	ropeC   map[[2]int][2]*tensor.Tensor

	// mlp1: LayerNorm(4D) -> Linear -> GELU -> Linear.
	pLNW, pLNB *tensor.Tensor
	p1, p2     *nn.Linear

	// Qwen2 decoder.
	embed  *nn.Embedding
	layers []laLayer
	normW  *tensor.Tensor
	lmHead *nn.Linear
}

type moonBlock struct {
	n0w, n0b, n1w, n1b *tensor.Tensor
	qkv, wo, fc0, fc1  *nn.Linear
}

type laLayer struct {
	inW, postW     *tensor.Tensor
	q, k, v, o     *nn.Linear
	gate, up, down *nn.Linear
}

// LocateAnythingConfig is the release's config.json.
type LocateAnythingConfig struct {
	Vision struct {
		PatchSize int   `json:"patch_size"`
		PosH      int   `json:"init_pos_emb_height"`
		PosW      int   `json:"init_pos_emb_width"`
		Heads     int   `json:"num_attention_heads"`
		Layers    int   `json:"num_hidden_layers"`
		Hidden    int   `json:"hidden_size"`
		Inter     int   `json:"intermediate_size"`
		Merge     []int `json:"merge_kernel_size"`
	} `json:"vision_config"`
	Text struct {
		Arch       []string `json:"architectures"`
		Hidden     int      `json:"hidden_size"`
		Inter      int      `json:"intermediate_size"`
		Layers     int      `json:"num_hidden_layers"`
		Heads      int      `json:"num_attention_heads"`
		KVHeads    int      `json:"num_key_value_heads"`
		Vocab      int      `json:"vocab_size"`
		RMSEps     float64  `json:"rms_norm_eps"`
		RopeTheta  float64  `json:"rope_theta"`
		BlockSize  int      `json:"block_size"`
		CausalAttn bool     `json:"causal_attn"`
		MaskToken  int      `json:"text_mask_token_id"`
		NullToken  int      `json:"null_token_id"`
		EOS        int      `json:"eos_token_id"`
	} `json:"text_config"`
	ImageToken int `json:"image_token_index"`
	BoxStart   int `json:"box_start_token_id"`
	BoxEnd     int `json:"box_end_token_id"`
	CoordStart int `json:"coord_start_token_id"`
	CoordEnd   int `json:"coord_end_token_id"`
	RefStart   int `json:"ref_start_token_id"`
	RefEnd     int `json:"ref_end_token_id"`
	None       int `json:"none_token_id"`
}

const (
	laLNEps   = 1e-5 // nn.LayerNorm's default (MoonViT and mlp1)
	laTopKBox = 4    // generate_kwargs keep_k_avg default
	laTopKRef = 5    // decode_ref keep_k
)

// ParseLocateAnythingConfig reads config.json with the defaults of
// configuration_locateanything and generate_utils.get_token_ids_from_config.
func ParseLocateAnythingConfig(raw []byte) (LocateAnythingConfig, error) {
	var c LocateAnythingConfig
	c.Vision.PatchSize, c.Vision.PosH, c.Vision.PosW = 14, 64, 64
	c.Vision.Heads, c.Vision.Layers, c.Vision.Hidden, c.Vision.Inter = 16, 27, 1152, 4304
	c.Text.RMSEps, c.Text.RopeTheta, c.Text.BlockSize = 1e-6, 1e6, 6
	c.Text.MaskToken, c.Text.NullToken, c.Text.EOS = 151676, 152678, 151645
	c.ImageToken, c.BoxStart, c.BoxEnd = 151667, 151668, 151669
	c.CoordStart, c.CoordEnd, c.RefStart, c.RefEnd, c.None = 151677, 152677, 151672, 151673, 4064
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("locateanything config: %w", err)
	}
	if len(c.Vision.Merge) == 0 {
		c.Vision.Merge = []int{2, 2}
	}
	if len(c.Vision.Merge) != 2 || c.Vision.Merge[0] != 2 || c.Vision.Merge[1] != 2 {
		return c, fmt.Errorf("locateanything: merge_kernel_size %v (2 x 2 supported)", c.Vision.Merge)
	}
	if len(c.Text.Arch) > 0 && c.Text.Arch[0] != "Qwen2ForCausalLM" {
		return c, fmt.Errorf("locateanything: language model %s (Qwen2ForCausalLM supported)", c.Text.Arch[0])
	}
	if c.Text.KVHeads == 0 {
		c.Text.KVHeads = c.Text.Heads
	}
	if c.Vision.Hidden%c.Vision.Heads != 0 || (c.Vision.Hidden/c.Vision.Heads)%4 != 0 ||
		c.Text.Hidden%c.Text.Heads != 0 || c.Text.Heads%c.Text.KVHeads != 0 || c.Text.BlockSize < 6 {
		return c, fmt.Errorf("locateanything: unsupported head layout or block size %d", c.Text.BlockSize)
	}
	return c, nil
}

// LoadLocateAnything loads a LocateAnything folder (config.json and the
// safetensors shards). BF16 / F16 linear weights stay 16-bit (widened
// inside the matmuls); everything else is F32.
func LoadLocateAnything(dir string, dev device.Device) (*LocateAnything, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg, err := ParseLocateAnythingConfig(raw)
	if err != nil {
		return nil, err
	}
	paths := []string{filepath.Join(dir, "model.safetensors")}
	if idx, err := os.ReadFile(filepath.Join(dir, "model.safetensors.index.json")); err == nil {
		var ix struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(idx, &ix); err != nil {
			return nil, fmt.Errorf("locateanything: model.safetensors.index.json: %w", err)
		}
		seen := map[string]bool{}
		paths = nil
		for _, f := range ix.WeightMap {
			if !seen[f] {
				seen[f] = true
				paths = append(paths, filepath.Join(dir, f))
			}
		}
		sort.Strings(paths)
	}
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	m := &LocateAnything{Cfg: cfg, dev: dev, posC: map[[2]int]*tensor.Tensor{}, ropeC: map[[2]int][2]*tensor.Tensor{}}
	l := &laLoader{hf: hf, dev: dev}
	v := "vision_model."
	D, p := cfg.Vision.Hidden, cfg.Vision.PatchSize
	if pw := l.hf[v+"patch_embed.proj.weight"]; pw != nil {
		if pw.Rank() != 4 || pw.Dim(0) != D || pw.Dim(1) != 3 || pw.Dim(2) != p || pw.Dim(3) != p {
			return nil, fmt.Errorf("locateanything: patch_embed.proj.weight %v", pw.Shape())
		}
		if l.hf[v+"patch_embed.proj.weight"], err = pw.Reshape(D, 3*p*p); err != nil {
			return nil, err
		}
	}
	m.patch = l.linear(v+"patch_embed.proj", false)
	m.posEmb = l.host(v + "patch_embed.pos_emb.weight")
	for i := range cfg.Vision.Layers {
		b := fmt.Sprintf("%sencoder.blocks.%d.", v, i)
		m.vblocks = append(m.vblocks, moonBlock{
			n0w: l.param(b + "norm0.weight"), n0b: l.param(b + "norm0.bias"),
			n1w: l.param(b + "norm1.weight"), n1b: l.param(b + "norm1.bias"),
			qkv: l.linear(b+"wqkv", true), wo: l.linear(b+"wo", true),
			fc0: l.linear(b+"mlp.fc0", true), fc1: l.linear(b+"mlp.fc1", true)})
	}
	m.vfinW, m.vfinB = l.param(v+"encoder.final_layernorm.weight"), l.param(v+"encoder.final_layernorm.bias")
	m.pLNW, m.pLNB = l.param("mlp1.0.weight"), l.param("mlp1.0.bias")
	m.p1, m.p2 = l.linear("mlp1.1", true), l.linear("mlp1.3", true)

	t := "language_model.model."
	if l.err == nil {
		var w *tensor.Tensor
		if w, l.err = l.f32(t + "embed_tokens.weight"); l.err == nil {
			if w, l.err = w.To(dev); l.err == nil {
				m.embed, l.err = nn.NewEmbeddingFromWeight(w)
			}
		}
	}
	for i := range cfg.Text.Layers {
		b := fmt.Sprintf("%slayers.%d.", t, i)
		m.layers = append(m.layers, laLayer{
			inW: l.param(b + "input_layernorm.weight"), postW: l.param(b + "post_attention_layernorm.weight"),
			q: l.linear(b+"self_attn.q_proj", true), k: l.linear(b+"self_attn.k_proj", true),
			v: l.linear(b+"self_attn.v_proj", true), o: l.linear(b+"self_attn.o_proj", true),
			gate: l.linear(b+"mlp.gate_proj", true), up: l.linear(b+"mlp.up_proj", true), down: l.linear(b+"mlp.down_proj", true)})
	}
	m.normW = l.param(t + "norm.weight")
	if _, ok := l.hf["language_model.lm_head.weight"]; ok {
		m.lmHead = l.linear("language_model.lm_head", true)
	} else if l.err == nil {
		m.lmHead, l.err = nn.NewLinearTied(m.embed.Weight, false, dev)
	}
	if l.err != nil {
		return nil, fmt.Errorf("locateanything: %w", l.err)
	}
	if len(m.posEmb) != cfg.Vision.PosH*cfg.Vision.PosW*D {
		return nil, fmt.Errorf("locateanything: pos_emb has %d values", len(m.posEmb))
	}
	return m, nil
}

// laLoader builds layers from the checkpoint's tensors, dropping each from
// the map once uploaded.
type laLoader struct {
	hf  map[string]*tensor.Tensor
	dev device.Device
	err error
}

func (l *laLoader) f32(name string) (*tensor.Tensor, error) {
	t, ok := l.hf[name]
	if !ok {
		return nil, fmt.Errorf("missing %s", name)
	}
	delete(l.hf, name)
	if t.DType() != dtype.F32 {
		return ops.Cast(t, dtype.F32)
	}
	return t, nil
}

func (l *laLoader) param(name string) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	t, err := l.f32(name)
	if err == nil {
		t, err = t.To(l.dev)
	}
	l.err = err
	return t
}

func (l *laLoader) host(name string) []float32 {
	if l.err != nil {
		return nil
	}
	t, err := l.f32(name)
	if err == nil {
		t, err = t.Contiguous()
	}
	if l.err = err; err != nil {
		return nil
	}
	return append([]float32(nil), tensor.MustSlice[float32](t)...)
}

// linear: keep16 leaves a BF16 / F16 weight in 16 bits.
func (l *laLoader) linear(name string, keep16 bool) *nn.Linear {
	if l.err != nil {
		return nil
	}
	w, ok := l.hf[name+".weight"]
	if !ok || w.Rank() != 2 {
		l.err = fmt.Errorf("missing or not 2-D: %s.weight", name)
		return nil
	}
	_, hasB := l.hf[name+".bias"]
	lin, err := nn.NewLinearPlaceholder(w.Dim(1), w.Dim(0), false, l.dev)
	if err != nil {
		l.err = err
		return nil
	}
	if !(keep16 && (w.DType() == dtype.BF16 || w.DType() == dtype.F16)) {
		if w, l.err = l.f32(name + ".weight"); l.err != nil {
			return nil
		}
	}
	delete(l.hf, name+".weight")
	if w, l.err = w.Contiguous(); l.err != nil {
		return nil
	}
	if w, l.err = w.To(l.dev); l.err != nil {
		return nil
	}
	if l.err = lin.SetWeight(w); l.err != nil {
		return nil
	}
	if hasB {
		lin.B = l.param(name + ".bias")
	}
	return lin
}

// --- image processor -----------------------------------------------------------

// LocateAnythingTokenLimit is the release's in_token_limit (patches).
const LocateAnythingTokenLimit = 25600

// LocateAnythingPixels is LocateAnythingImageProcessor: an RGB image (row-
// major bytes, w x h) over tokenLimit patches is scaled down (PIL bicubic)
// to fit, then resized up to a multiple of 2 x patch on each side, scaled to
// [-1, 1] and cut into patches. It returns the (N, 3, p, p) patches as
// floats in patch order and the patch grid (gh, gw).
func LocateAnythingPixels(rgb []uint8, w, h, patch, tokenLimit int) ([]float32, int, int, error) {
	if (w/patch)*(h/patch) > tokenLimit {
		scale := math.Sqrt(float64(tokenLimit) / float64((w/patch)*(h/patch)))
		nw, nh := int(float64(w)*scale), int(float64(h)*scale)
		rgb, w, h = pilResizeRGB(rgb, w, h, nw, nh), nw, nh
	}
	pad := 2 * patch
	tw, th := (w+pad-1)/pad*pad, (h+pad-1)/pad*pad
	if tw != w || th != h {
		rgb, w, h = pilResizeRGB(rgb, w, h, tw, th), tw, th
	}
	gh, gw := h/patch, w/patch
	if gh >= 512 || gw >= 512 {
		return nil, 0, 0, fmt.Errorf("locateanything: %d x %d patches exceed the position table", gw, gh)
	}
	if gh == 0 || gw == 0 {
		return nil, 0, 0, fmt.Errorf("locateanything: image %d x %d too small", w, h)
	}
	pp := patch * patch
	out := make([]float32, gh*gw*3*pp)
	for py := range gh {
		for px := range gw {
			base := (py*gw + px) * 3 * pp
			for c := range 3 {
				for y := range patch {
					for x := range patch {
						v := float32(rgb[((py*patch+y)*w+px*patch+x)*3+c]) / 255
						out[base+c*pp+y*patch+x] = (v - 0.5) / 0.5
					}
				}
			}
		}
	}
	return out, gh, gw, nil
}

// --- MoonViT ---------------------------------------------------------------------

// posTable is the position table at grid (gh, gw): the weight itself, or
// F.interpolate(bicubic) of it.
func (m *LocateAnything) posTable(gh, gw int) (*tensor.Tensor, error) {
	if t, ok := m.posC[[2]int{gh, gw}]; ok {
		return t, nil
	}
	c := m.Cfg.Vision
	D := c.Hidden
	var v []float32
	if gh == c.PosH && gw == c.PosW {
		v = m.posEmb
	} else {
		planes := make([]float32, D*c.PosH*c.PosW)
		for i := range c.PosH * c.PosW {
			for d := range D {
				planes[d*c.PosH*c.PosW+i] = m.posEmb[i*D+d]
			}
		}
		r := BicubicResize(planes, D, c.PosH, c.PosW, gh, gw)
		v = make([]float32, gh*gw*D)
		for i := range gh * gw {
			for d := range D {
				v[i*D+d] = r[d*gh*gw+i]
			}
		}
	}
	t, err := tensor.New(v, []int{gh * gw, D}, m.dev)
	if err == nil {
		m.posC[[2]int{gh, gw}] = t
	}
	return t, err
}

// rope is Rope2DPosEmb at grid (gh, gw) as interleaved cos and signed sin
// tables (N, 1, hd): complex pair 2i turns by the column times
// 10000^(-4i/hd), pair 2i+1 by the row.
func (m *LocateAnything) rope(gh, gw int) ([2]*tensor.Tensor, error) {
	if r, ok := m.ropeC[[2]int{gh, gw}]; ok {
		return r, nil
	}
	hd := m.Cfg.Vision.Hidden / m.Cfg.Vision.Heads
	nf := hd / 4
	freq := make([]float32, nf)
	for i := range nf {
		e := float32(4*i) / float32(hd)
		freq[i] = 1 / float32(math.Pow(10000, float64(e)))
	}
	N := gh * gw
	cs, sn := make([]float32, N*hd), make([]float32, N*hd)
	for y := range gh {
		for x := range gw {
			n := y*gw + x
			for j := range hd / 2 {
				pos := float32(x)
				if j%2 == 1 {
					pos = float32(y)
				}
				a := float64(pos * freq[j/2])
				c, s := float32(math.Cos(a)), float32(math.Sin(a))
				cs[n*hd+2*j], cs[n*hd+2*j+1] = c, c
				sn[n*hd+2*j], sn[n*hd+2*j+1] = -s, s
			}
		}
	}
	var out [2]*tensor.Tensor
	var err error
	if out[0], err = tensor.New(cs, []int{N, 1, hd}, m.dev); err != nil {
		return out, err
	}
	if out[1], err = tensor.New(sn, []int{N, 1, hd}, m.dev); err != nil {
		return out, err
	}
	m.ropeC[[2]int{gh, gw}] = out
	return out, nil
}

// Vision runs MoonViT on one image's patches (N = gh*gw rows of 3*p*p
// floats, as LocateAnythingPixels returns) and merges 2 x 2 patches: the
// result is (N/4, 4*D).
func (m *LocateAnything) Vision(pixels []float32, gh, gw int) (*tensor.Tensor, error) {
	c := m.Cfg.Vision
	D, H, p := c.Hidden, c.Heads, c.PatchSize
	hd := D / H
	N := gh * gw
	if len(pixels) != N*3*p*p || gh%2 != 0 || gw%2 != 0 {
		return nil, fmt.Errorf("locateanything: %d pixel values for a %d x %d grid", len(pixels), gh, gw)
	}
	pt, err := tensor.New(pixels, []int{N, 3 * p * p}, m.dev)
	if err != nil {
		return nil, err
	}
	pos, err := m.posTable(gh, gw)
	if err != nil {
		return nil, err
	}
	rope, err := m.rope(gh, gw)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	x := o.add(o.lin(m.patch, pt), pos)
	rot := func(y *tensor.Tensor) *tensor.Tensor {
		sw := o.do(func() (*tensor.Tensor, error) { return ops.Flip(o.reshape(y, N, H, hd/2, 2), -1) })
		return o.add(o.mul(y, rope[0]), o.mul(o.reshape(sw, N, H, hd), rope[1]))
	}
	heads := func(y *tensor.Tensor) *tensor.Tensor { return o.reshape(o.perm(y, 1, 0, 2), 1, H, N, hd) }
	for _, b := range m.vblocks {
		h := o.ln(x, b.n0w, b.n0b, laLNEps)
		qkv := o.reshape(o.lin(b.qkv, h), N, 3, H, hd)
		part := func(i int) *tensor.Tensor { return o.reshape(o.narrow(qkv, 1, i, 1), N, H, hd) }
		q, k, v := heads(rot(part(0))), heads(rot(part(1))), heads(part(2))
		a := o.do(func() (*tensor.Tensor, error) { return nn.SDPA(q, k, v, nil) })
		a = o.reshape(o.perm(o.reshape(a, H, N, hd), 1, 0, 2), N, D)
		x = o.add(x, o.lin(b.wo, a))
		h = o.ln(x, b.n1w, b.n1b, laLNEps)
		h = o.lin(b.fc1, o.un(ops.Gelu, o.lin(b.fc0, h)))
		x = o.add(x, h)
	}
	x = o.ln(x, m.vfinW, m.vfinB, laLNEps)
	x = o.reshape(o.perm(o.reshape(x, gh/2, 2, gw/2, 2, D), 0, 2, 1, 3, 4), N/4, 4*D)
	if o.err != nil {
		return nil, fmt.Errorf("locateanything vision: %w", o.err)
	}
	return x, nil
}

// Project is mlp1: merged MoonViT tokens (n, 4*D) to language-model
// embeddings (n, hidden).
func (m *LocateAnything) Project(merged *tensor.Tensor) (*tensor.Tensor, error) {
	o := &iop{}
	x := o.ln(merged, m.pLNW, m.pLNB, laLNEps)
	x = o.lin(m.p2, o.un(ops.GeluErf, o.lin(m.p1, x)))
	if o.err != nil {
		return nil, fmt.Errorf("locateanything projector: %w", o.err)
	}
	return x, nil
}

// ImageFeatures is Vision then Project.
func (m *LocateAnything) ImageFeatures(pixels []float32, gh, gw int) (*tensor.Tensor, error) {
	x, err := m.Vision(pixels, gh, gw)
	if err != nil {
		return nil, err
	}
	return m.Project(x)
}

// --- Qwen2 decoder -----------------------------------------------------------------

// laCache holds each layer's rotated keys and values (1, KH, n, hd).
type laCache struct {
	k, v []*tensor.Tensor
	n    int
}

func (c *laCache) truncate(n int) error {
	if n >= c.n {
		return nil
	}
	for i := range c.k {
		for _, kv := range []*[]*tensor.Tensor{&c.k, &c.v} {
			t, err := (*kv)[i].Narrow(2, 0, n)
			if err == nil {
				t, err = t.Contiguous()
			}
			if err != nil {
				return err
			}
			(*kv)[i] = t
		}
	}
	c.n = n
	return nil
}

// embedTokens looks up ids and puts feats (rows in order) at the image
// token positions when feats is set.
func (m *LocateAnything) embedTokens(ids []int, feats *tensor.Tensor) (*tensor.Tensor, error) {
	idv := make([]int64, len(ids))
	for i, t := range ids {
		idv[i] = int64(t)
	}
	it, err := tensor.New(idv, []int{len(ids)}, m.dev)
	if err != nil {
		return nil, err
	}
	e, err := m.embed.Forward(it)
	if err != nil {
		return nil, err
	}
	if feats == nil {
		return e, nil
	}
	o := &iop{}
	var parts []*tensor.Tensor
	used, start := 0, 0
	for i := 0; i <= len(ids); i++ {
		img := i < len(ids) && ids[i] == m.Cfg.ImageToken
		if i == len(ids) || img {
			if i > start {
				parts = append(parts, o.narrow(e, 0, start, i-start))
			}
		}
		if !img {
			continue
		}
		j := i
		for j < len(ids) && ids[j] == m.Cfg.ImageToken {
			j++
		}
		if used+j-i > feats.Dim(0) {
			return nil, fmt.Errorf("locateanything: %d+ image tokens for %d image features", used+j-i, feats.Dim(0))
		}
		parts = append(parts, o.narrow(feats, 0, used, j-i))
		used += j - i
		i, start = j-1, j
	}
	if used != feats.Dim(0) {
		return nil, fmt.Errorf("locateanything: %d image tokens for %d image features", used, feats.Dim(0))
	}
	x := o.cat(0, parts...)
	if o.err != nil {
		return nil, o.err
	}
	return x, nil
}

// forward runs the decoder on x (T, hidden) at the given positions after
// the cached keys, with an additive (T, cache.n+T) mask (nil: attend to
// all), appends the new keys to the cache and returns the F32 logits of
// the last `keep` rows.
func (m *LocateAnything) forward(x *tensor.Tensor, pos []int64, mask []float32, cache *laCache, keep int) (*tensor.Tensor, error) {
	c := m.Cfg.Text
	T := x.Dim(0)
	H, KH := c.Heads, c.KVHeads
	hd := c.Hidden / H
	pt, err := tensor.New(pos, []int{T}, m.dev)
	if err != nil {
		return nil, err
	}
	var mt *tensor.Tensor
	if mask != nil {
		if mt, err = tensor.New(mask, []int{T, cache.n + T}, m.dev); err != nil {
			return nil, err
		}
	}
	if cache.k == nil {
		cache.k, cache.v = make([]*tensor.Tensor, len(m.layers)), make([]*tensor.Tensor, len(m.layers))
	}
	o := &iop{}
	heads := func(y *tensor.Tensor, n int) *tensor.Tensor {
		return o.reshape(o.perm(o.reshape(y, 1, T, n, hd), 0, 2, 1, 3), 1, n, T, hd)
	}
	rope := func(y *tensor.Tensor) *tensor.Tensor {
		return o.do(func() (*tensor.Tensor, error) { return ops.RoPE(y, pt, c.RopeTheta) })
	}
	for i, ly := range m.layers {
		h := o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, ly.inW, c.RMSEps) })
		q := rope(heads(o.lin(ly.q, h), H))
		k := rope(heads(o.lin(ly.k, h), KH))
		v := heads(o.lin(ly.v, h), KH)
		if cache.k[i] != nil {
			k = o.cat(2, cache.k[i], k)
			v = o.cat(2, cache.v[i], v)
		}
		if o.err != nil {
			return nil, o.err
		}
		cache.k[i], cache.v[i] = k, v
		S := k.Dim(2)
		kr := o.do(func() (*tensor.Tensor, error) { return repeatKV(k, H/KH, 1, KH, S, hd) })
		vr := o.do(func() (*tensor.Tensor, error) { return repeatKV(v, H/KH, 1, KH, S, hd) })
		a := o.do(func() (*tensor.Tensor, error) { return nn.SDPA(q, kr, vr, mt) })
		a = o.reshape(o.perm(o.reshape(a, H, T, hd), 1, 0, 2), T, H*hd)
		x = o.add(x, o.lin(ly.o, a))
		h = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, ly.postW, c.RMSEps) })
		g := o.un(ops.SiLU, o.lin(ly.gate, h))
		x = o.add(x, o.lin(ly.down, o.mul(g, o.lin(ly.up, h))))
	}
	cache.n += T
	if keep < T {
		x = o.narrow(x, 0, T-keep, keep)
	}
	x = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(o.reshape(x, keep, c.Hidden), m.normW, c.RMSEps) })
	lg := o.lin(m.lmHead, x)
	if o.err == nil && lg.DType() != dtype.F32 {
		lg = o.do(func() (*tensor.Tensor, error) { return ops.Cast(lg, dtype.F32) })
	}
	if o.err != nil {
		return nil, fmt.Errorf("locateanything decoder: %w", o.err)
	}
	return lg, nil
}

// laMask is the SDPA-path attention mask of a forward over T new tokens
// after past cached ones: causal, and with a decoding window (window > 0)
// its last `window` rows see each other both ways (unless causal) but not
// the key just before the window (the token the window repeats).
func laMask(past, T, window int, causal bool) []float32 {
	S := past + T
	ninf := float32(math.Inf(-1))
	mk := make([]float32, T*S)
	for i := range T {
		for j := past + i + 1; j < S; j++ {
			mk[i*S+j] = ninf
		}
	}
	if window > 0 {
		for i := T - window; i < T; i++ {
			if !causal {
				for j := S - window; j < S; j++ {
					mk[i*S+j] = 0
				}
			}
			mk[i*S+S-window-1] = ninf
		}
	}
	return mk
}

// --- generation --------------------------------------------------------------------

// LocateAnythingOptions are generate's settings. The release's worker
// samples (temperature 0.7, top-p 0.9, repetition penalty 1.1); Light's
// default is greedy with the same top-p and penalty, which only shape the
// probabilities Parallel Box Decoding thresholds.
type LocateAnythingOptions struct {
	Mode              string  // "hybrid" (default), "fast" (PBD only) or "slow" (next-token only)
	MaxNewTokens      int     // default 2048
	MaxLength         int     // tokenizer model_max_length (0: none)
	RepetitionPenalty float64 // 0 or 1: off
	TopP              float64 // 0 or >= 1: off
	TopK              int     // 0: off
	Temperature       float64 // 0: greedy
	Seed              uint64
	// OnStep, when set, sees every forward: its input ids, positions, the
	// logits rows sampled (window rows or the last one) and the step kind.
	OnStep func(s LocateAnythingStep)
}

// LocateAnythingStep is one forward of Generate.
type LocateAnythingStep struct {
	InputIDs  []int
	Positions []int64
	Logits    [][]float32
	PBD       bool   // a decoding window (else next-token)
	Type      string // the window's pattern, or the next-token kind
	Tokens    []int  // appended
}

type laIDs struct {
	boxStart, boxEnd, coordStart, coordEnd, refStart, refEnd, none, null, imEnd, mask int
}

func (m *LocateAnything) ids() laIDs {
	c := m.Cfg
	return laIDs{boxStart: c.BoxStart, boxEnd: c.BoxEnd, coordStart: c.CoordStart, coordEnd: c.CoordEnd,
		refStart: c.RefStart, refEnd: c.RefEnd, none: c.None, null: c.Text.NullToken, imEnd: c.Text.EOS, mask: c.Text.MaskToken}
}

func (d laIDs) coord(t int) bool { return t >= d.coordStart && t <= d.coordEnd }

// Generate decodes after prompt (token ids with feats.Dim(0) image tokens,
// feats from ImageFeatures) and returns the new tokens.
func (m *LocateAnything) Generate(prompt []int, feats *tensor.Tensor, opt LocateAnythingOptions) ([]int, error) {
	mode := opt.Mode
	if mode == "" {
		mode = "hybrid"
	}
	if mode != "hybrid" && mode != "fast" && mode != "slow" {
		return nil, fmt.Errorf("locateanything: mode %q (fast, slow or hybrid)", mode)
	}
	maxNew := opt.MaxNewTokens
	if maxNew <= 0 {
		maxNew = 2048
	}
	total := len(prompt) + maxNew
	if opt.MaxLength > 0 {
		total = min(total, opt.MaxLength)
	}
	n := m.Cfg.Text.BlockSize
	id := m.ids()
	sp := laSampler{ids: id, mode: mode, rep: opt.RepetitionPenalty, topP: opt.TopP, topK: opt.TopK, temp: opt.Temperature,
		rng: newLaRand(opt.Seed)}
	gen := append([]int(nil), prompt...)
	cache := &laCache{}
	useMTP := mode != "slow"
	first := true
	for len(gen) < total {
		L := len(gen)
		ids := append([]int(nil), gen[cache.n:]...)
		var pos []int64
		for p := cache.n; p < L; p++ {
			pos = append(pos, int64(p))
		}
		keep, window := 1, 0
		if useMTP {
			ids = append(ids, gen[L-1])
			for range n - 1 {
				ids = append(ids, id.mask)
			}
			for p := L - 1; p < L+n-1; p++ {
				pos = append(pos, int64(p))
			}
			keep, window = n, n
		}
		var f *tensor.Tensor
		if first {
			f = feats
		}
		x, err := m.embedTokens(ids, f)
		if err != nil {
			return nil, err
		}
		var mask []float32
		if len(ids) > 1 {
			mask = laMask(cache.n, len(ids), window, m.Cfg.Text.CausalAttn)
		}
		lg, err := m.forward(x, pos, mask, cache, keep)
		if err != nil {
			return nil, err
		}
		if err := cache.truncate(L); err != nil {
			return nil, err
		}
		rows, err := laRows(lg)
		if err != nil {
			return nil, err
		}
		var typ string
		var toks []int
		if useMTP {
			typ, toks = sp.window(rows, gen)
		} else {
			t := sp.next(rows[0], gen)
			toks = []int{t}
			typ = "continue_ar"
			if mode == "hybrid" {
				switch {
				case t == id.boxEnd:
					typ = "box_end_ar"
				case id.coord(t) || t == id.none:
					typ = "coord_ar"
				default:
					typ = "im_end"
				}
			} else if t == id.imEnd {
				typ = "im_end"
			}
		}
		if opt.OnStep != nil {
			opt.OnStep(LocateAnythingStep{InputIDs: ids, Positions: pos, Logits: rows, PBD: useMTP, Type: typ, Tokens: toks})
		}
		gen = append(gen, toks...)
		first = false
		if typ == "im_end" {
			break
		}
		if mode == "hybrid" {
			switch typ {
			case "error_box":
				useMTP = false
			case "box_end_ar":
				useMTP = true
			}
		}
	}
	return gen[len(prompt):], nil
}

func laRows(lg *tensor.Tensor) ([][]float32, error) {
	h, err := lg.To(device.CPU())
	if err == nil {
		h, err = h.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	v := tensor.MustSlice[float32](h)
	R, V := lg.Dim(0), lg.Dim(1)
	rows := make([][]float32, R)
	for r := range R {
		rows[r] = append([]float32(nil), v[r*V:(r+1)*V]...)
	}
	return rows, nil
}

// laSampler is generate_utils.sample_tokens / handle_pattern.
type laSampler struct {
	ids             laIDs
	mode            string
	rep, topP, temp float64
	topK            int
	rng             *laRand
}

// probs applies the repetition penalty (over every token so far), the
// temperature, top-p and top-k to a copy of row and returns the softmax.
func (s *laSampler) probs(row []float32, gen []int) []float32 {
	lg := append([]float32(nil), row...)
	V := len(lg)
	if s.rep != 0 && s.rep != 1 {
		seen := map[int]bool{}
		for _, t := range gen {
			if t >= 0 && t < V && !seen[t] {
				seen[t] = true
				if lg[t] > 0 {
					lg[t] /= float32(s.rep)
				} else {
					lg[t] *= float32(s.rep)
				}
			}
		}
	}
	if s.temp > 0 {
		for i := range lg {
			lg[i] /= float32(s.temp)
		}
	}
	const fmin = -math.MaxFloat32
	if s.topP > 0 && s.topP < 1 {
		idx := laOrder(lg)
		p := laSoftmax(lg)
		cum := 0.0
		for k, i := range idx {
			if k > 0 && cum > s.topP {
				lg[i] = fmin
			}
			cum += float64(p[i])
		}
	}
	if s.topK > 0 && s.topK < V {
		idx := laOrder(lg)
		kth := lg[idx[s.topK-1]]
		for i := range lg {
			if lg[i] < kth {
				lg[i] = fmin
			}
		}
	}
	return laSoftmax(lg)
}

// pick is the greedy argmax (first maximum) or, with a temperature, a draw.
func (s *laSampler) pick(p []float32) int {
	if s.temp > 0 {
		u := s.rng.float()
		acc := 0.0
		for i, v := range p {
			acc += float64(v)
			if u < acc {
				return i
			}
		}
	}
	best := 0
	for i, v := range p {
		if v > p[best] {
			best = i
		}
	}
	return best
}

func (s *laSampler) next(row []float32, gen []int) int { return s.pick(s.probs(row, gen)) }

// window decodes one Parallel Box Decoding window (block_size rows) to
// handle_pattern's type and tokens.
func (s *laSampler) window(rows [][]float32, gen []int) (string, []int) {
	ps := make([][]float32, len(rows))
	x0 := make([]int, len(rows))
	for i, r := range rows {
		ps[i] = s.probs(r, gen)
		x0[i] = s.pick(ps[i])
	}
	box := laDecodeBox(ps, s.ids, s.mode)
	if box == nil {
		box = laDecodeRef(ps, s.ids)
	}
	tokens := x0
	if box != nil {
		zero := true
		for _, t := range box {
			zero = zero && t == 0
		}
		if !zero {
			tokens = box
		}
	}
	return laPattern(tokens, s.ids, s.mode)
}

// laOrder returns indices by descending value, ties by ascending index.
func laOrder(v []float32) []int {
	idx := make([]int, len(v))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return v[idx[a]] > v[idx[b]] })
	return idx
}

// laTop is torch.topk over one probability row: the k largest, ties
// (top-p's zeros) by ascending index.
func laTop(p []float32, k int) []int {
	type iv struct {
		i int
		v float32
	}
	top := make([]iv, 0, k+1)
	for i, v := range p {
		if len(top) == k && v <= top[k-1].v {
			continue
		}
		j := len(top)
		for j > 0 && top[j-1].v < v {
			j--
		}
		top = append(top, iv{})
		copy(top[j+1:], top[j:])
		top[j] = iv{i, v}
		if len(top) > k {
			top = top[:k]
		}
	}
	out := make([]int, len(top))
	for j, t := range top {
		out[j] = t.i
	}
	return out
}

func laSoftmax(lg []float32) []float32 {
	mx := float32(math.Inf(-1))
	for _, v := range lg {
		mx = max(mx, v)
	}
	p := make([]float32, len(lg))
	sum := 0.0
	ex := make([]float64, len(lg))
	for i, v := range lg {
		ex[i] = math.Exp(float64(v - mx))
		sum += ex[i]
	}
	for i := range p {
		p[i] = float32(ex[i] / sum)
	}
	return p
}

// laDecodeBox is decode_bbox_avg (keep_k 4): nil when the window is not a
// box frame.
func laDecodeBox(ps [][]float32, d laIDs, mode string) []int {
	if len(ps) < 6 {
		return nil
	}
	if ps[0][d.boxStart] >= 0.7 && ps[1][d.none] > 0.2 && ps[2][d.boxEnd] > 0.2 && ps[3][d.null] > 0.1 && ps[4][d.null] > 0.1 {
		return []int{d.boxStart, d.none, d.boxEnd, d.null, d.null, d.null}
	}
	if ps[5][d.boxEnd]+ps[5][d.null]+ps[5][d.imEnd] < 0.2 {
		return nil
	}
	out := []int{d.boxStart}
	for r := 1; r <= 4; r++ {
		top := laTop(ps[r], laTopKBox)
		first, count, lo, hi := -1, 0, math.MaxInt, math.MinInt
		for _, t := range top {
			if d.coord(t) {
				if first < 0 {
					first = t
				}
				count++
				lo, hi = min(lo, t), max(hi, t)
			}
		}
		if first < 0 {
			return nil
		}
		if mode == "hybrid" && ps[r][first] < 0.9 && count > 1 && hi-lo > 60 {
			first = 0
		}
		out = append(out, first)
	}
	return append(out, d.boxEnd)
}

// laDecodeRef is decode_ref: <ref> then the most likely non-coordinate
// token of every later row, or nil.
func laDecodeRef(ps [][]float32, d laIDs) []int {
	if ps[0][d.refStart] < 0.6 {
		return nil
	}
	out := []int{d.refStart}
	for _, p := range ps[1:] {
		got := -1
		for _, t := range laTop(p, laTopKRef) {
			if !d.coord(t) {
				got = t
				break
			}
		}
		if got < 0 {
			return nil
		}
		out = append(out, got)
	}
	return out
}

// laPattern is handle_pattern.
func laPattern(x0 []int, d laIDs, mode string) (string, []int) {
	switch {
	case x0[0] == d.null || x0[0] == d.imEnd:
		return "im_end", []int{d.imEnd}
	case len(x0) > 1 && x0[0] == d.boxStart && x0[1] == d.none:
		return "empty_box", []int{d.boxStart, d.none, d.boxEnd}
	case x0[0] == d.boxStart:
		ix := 1
		for _, t := range x0[1:min(5, len(x0))] {
			if !d.coord(t) {
				break
			}
			ix++
		}
		switch {
		case ix == 5 && len(x0) > 5 && x0[5] == d.boxEnd:
			return "coord_box", x0
		case ix == 3 && x0[3] == d.boxEnd:
			return "point_box", x0[:4]
		case mode == "fast":
			return "coord_box", x0
		}
		return "error_box", x0[:ix]
	}
	for i, t := range x0 {
		if t == d.null {
			x0 = x0[:i]
			break
		}
	}
	if k := len(x0); k >= 2 && x0[k-1] == d.refEnd && x0[k-2] == d.refEnd {
		x0 = x0[:k-1]
	}
	return "ref_object", x0
}

// laRand is a small deterministic generator (splitmix64) for sampling.
type laRand struct{ s uint64 }

func newLaRand(seed uint64) *laRand { return &laRand{s: seed} }

func (r *laRand) float() float64 {
	r.s += 0x9E3779B97F4A7C15
	z := r.s
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	z ^= z >> 31
	return float64(z>>11) / (1 << 53)
}

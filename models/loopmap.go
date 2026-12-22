package models

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// LoopMap (facebookresearch/loopmap, "Structure-from-Motion by Looping a
// Feedforward Transformer"): camera poses and depth for a set of views of
// one scene from a VGGT-style aggregator run again and again over its own
// output.
//
//   - A DINOv3 ViT-L (Meta's layout: fused QKV with a masked bias, four
//     storage tokens, 2-D RoPE with coordinates normalised by the longer
//     side) encodes every view once into patch tokens. A camera token and
//     register tokens (one variant for the first view, one for the rest)
//     go in front: x_0, (F, T, C).
//   - Each pass runs the whole aggregator: pairs of a frame block
//     (attention within each view, RoPE on the patches, Q/K LayerNorm)
//     and an inter-frame block, global attention over every token of
//     every view, or at some pairs over the camera and register tokens
//     only. Pass 1 reads x_0; pass k reads Linear([x_0 || z_{k-1}]), where
//     the latent z is the inter-frame half of the previous pass's last
//     layer.
//   - The loop stops at the first pass whose latent change (mean RMS
//     change of the camera tokens plus that of the patch tokens) stays
//     under a cutoff for `patience` passes, else at max_steps.
//   - A camera head (four attention blocks over every view's camera and
//     register tokens) gives translation, quaternion and field of view per
//     view; a DPT-style dense head gives depth at the input size. World
//     points follow from the two (LoopMapCameras, LoopMapPoints).
//
// The port runs one scene (B = 1) at F32.

// LoopMapConfig is LoopMap's constructor arguments (config.json), plus
// the head counts upstream fixes in code (16 in the encoder and the
// camera head).
type LoopMapConfig struct {
	PatchSize                     int     `json:"patch_size"`
	EmbedDim                      int     `json:"embed_dim"`
	Depth                         int     `json:"depth"`
	NumHeads                      int     `json:"num_heads"`
	MLPRatio                      float64 `json:"mlp_ratio"`
	NumRegisterTokens             int     `json:"num_register_tokens"`
	RegisterAttentionBlockIndices []int   `json:"register_attention_block_indices"`
	CachedLayerIndices            []int   `json:"cached_layer_indices"`
	EncoderHeads                  int     `json:"encoder_heads"`
	CameraHeads                   int     `json:"camera_heads"`
}

// DefaultLoopMapConfig is the released model's architecture.
func DefaultLoopMapConfig() LoopMapConfig {
	return LoopMapConfig{
		PatchSize: 16, EmbedDim: 1024, Depth: 24, NumHeads: 16, MLPRatio: 4, NumRegisterTokens: 16,
		RegisterAttentionBlockIndices: []int{2, 6, 9, 14, 20}, CachedLayerIndices: []int{4, 11, 17, 23},
		EncoderHeads: 16, CameraHeads: 16,
	}
}

// LoopMap is the loaded model.
type LoopMap struct {
	Cfg LoopMapConfig
	// Encoder: the DINOv3 patch embedding (a linear over (c, ky, kx)
	// patches), CLS and storage tokens, blocks and final LayerNorm.
	EncPatch      *nn.Linear
	EncPrefix     *tensor.Tensor // (1, 1 + storage, C)
	EncBlocks     []*loopmapBlock
	EncNormW      *tensor.Tensor
	EncNormB      *tensor.Tensor
	encPeriods    []float32
	SpecialFirst  *tensor.Tensor // (1, 1 + R, C): camera then register tokens of view 0
	SpecialOther  *tensor.Tensor // (1, 1 + R, C) of the other views
	Fusion        *nn.Linear     // [x_0 || z] -> C
	Frame, Inter  []*loopmapBlock
	register      []bool // inter-frame pair i attends over the special tokens only
	cached        []int  // sorted
	aggPeriods    []float32
	Camera        loopmapCameraHead
	Dense         loopmapDenseHead
	mean, invStd  *tensor.Tensor // (1, 3, 1, 1) ImageNet normalisation
	dev           device.Device
	ropeCache     map[[4]int][2]*tensor.Tensor
	posEmbedCache map[[4]float64]*tensor.Tensor
}

// loopmapBlock is SelfAttentionBlock: pre-norm attention (fused QKV, the
// bias already multiplied by its bias_mask, optional per-head Q/K
// LayerNorm, optional RoPE) and a GELU MLP, both through LayerScale.
type loopmapBlock struct {
	Norm1W, Norm1B, Norm2W, Norm2B *tensor.Tensor
	QKV, Proj, FC1, FC2            *nn.Linear
	QNormW, QNormB, KNormW, KNormB *tensor.Tensor // nil without Q/K norm
	LS1, LS2                       *tensor.Tensor
	Heads                          int
	Eps                            float64
}

type loopmapCameraHead struct {
	TokenNormW, TokenNormB *tensor.Tensor
	Trunk                  []*loopmapBlock
	TrunkNormW, TrunkNormB *tensor.Tensor
	L1, L2                 *nn.Linear
}

type loopmapFusion struct {
	Out        conv2dLayer
	Res1, Res2 daResidual // Res1 unused on the deepest block
	HasRes1    bool
}

type loopmapDenseHead struct {
	NormW, NormB *tensor.Tensor
	Projects     []*nn.Linear  // 1x1 convolutions on channels-last tokens
	Up           []*patchConvT // resize 4x, 2x (nil otherwise)
	Down         []*conv2dLayer
	LayerRN      []conv2dLayer
	Refine       []loopmapFusion // refinenet1 .. 4
	Proj         conv2dLayer
}

// LoadLoopMap loads a LoopMap checkpoint: a folder with model.safetensors
// (or loopmap.safetensors) and an optional config.json of LoopMap
// arguments, or a .safetensors file (default architecture).
func LoadLoopMap(path string, dev device.Device) (*LoopMap, error) {
	cfg := DefaultLoopMapConfig()
	weights := path
	if st, err := os.Stat(path); err != nil {
		return nil, err
	} else if st.IsDir() {
		weights = ""
		for _, n := range []string{"model.safetensors", "loopmap.safetensors"} {
			if _, err := os.Stat(filepath.Join(path, n)); err == nil {
				weights = filepath.Join(path, n)
				break
			}
		}
		if weights == "" {
			return nil, fmt.Errorf("loopmap: no model.safetensors in %s", path)
		}
		if raw, err := os.ReadFile(filepath.Join(path, "config.json")); err == nil {
			if err := json.Unmarshal(raw, &cfg); err != nil {
				return nil, fmt.Errorf("loopmap config: %w", err)
			}
		} else if !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
	}
	hf, _, err := safetensors.LoadFiles([]string{weights}, device.CPU())
	if err != nil {
		return nil, err
	}
	return loadLoopMapTensors(hf, cfg, dev)
}

func loadLoopMapTensors(hf map[string]*tensor.Tensor, cfg LoopMapConfig, dev device.Device) (*LoopMap, error) {
	C := cfg.EmbedDim
	if cfg.Depth < 1 || C%cfg.NumHeads != 0 || cfg.PatchSize%4 != 0 {
		return nil, fmt.Errorf("loopmap: bad config %+v", cfg)
	}
	cached := slices.Clone(cfg.CachedLayerIndices)
	slices.Sort(cached)
	cached = slices.Compact(cached)
	if len(cached) != 4 || cached[0] < 0 || cached[3] != cfg.Depth-1 {
		return nil, fmt.Errorf("loopmap: cached layers %v: want four, the last one %d", cfg.CachedLayerIndices, cfg.Depth-1)
	}
	m := &LoopMap{Cfg: cfg, dev: dev, cached: cached, register: make([]bool, cfg.Depth),
		ropeCache: map[[4]int][2]*tensor.Tensor{}, posEmbedCache: map[[4]float64]*tensor.Tensor{}}
	for _, i := range cfg.RegisterAttentionBlockIndices {
		if i < 0 || i >= cfg.Depth {
			return nil, fmt.Errorf("loopmap: register attention block %d", i)
		}
		m.register[i] = true
	}
	l := &idolLoader{hf: hf, dev: dev}
	var err error

	// Encoder.
	e := "image_encoder.patch_embed."
	if w, ok := hf[e+"patch_embed.proj.weight"]; ok {
		if hf[e+"patch_embed.proj.weight"], err = w.Reshape(w.Dim(0), w.Dim(1)*w.Dim(2)*w.Dim(3)); err != nil {
			return nil, err
		}
	}
	m.EncPatch = l.linear(e + "patch_embed.proj")
	cls, storage := l.param(e+"cls_token"), l.param(e+"storage_tokens")
	if l.err == nil {
		if m.EncPrefix, err = ops.Concat([]*tensor.Tensor{cls, storage}, 1); err != nil {
			return nil, err
		}
	}
	for i := 0; ; i++ {
		p := fmt.Sprintf("%sblocks.%d.", e, i)
		if _, ok := hf[p+"attn.qkv.weight"]; !ok {
			break
		}
		m.EncBlocks = append(m.EncBlocks, l.loopmapBlock(p, cfg.EncoderHeads, false))
	}
	if len(m.EncBlocks) == 0 {
		return nil, fmt.Errorf("loopmap: no encoder blocks")
	}
	m.EncNormW, m.EncNormB = l.param(e+"norm.weight"), l.param(e+"norm.bias")
	m.encPeriods = l.host(e + "rope_embed.periods")

	// Special tokens: [first view, other views].
	cam, reg := l.host("camera_token"), l.host("register_token")
	R := cfg.NumRegisterTokens
	if l.err == nil && (len(cam) != 2*C || len(reg) != 2*R*C) {
		return nil, fmt.Errorf("loopmap: special tokens %d / %d values for C %d, R %d", len(cam), len(reg), C, R)
	}
	special := func(v int) *tensor.Tensor {
		if l.err != nil {
			return nil
		}
		s := append(slices.Clone(cam[v*C:(v+1)*C]), reg[v*R*C:(v+1)*R*C]...)
		t, err := tensor.New(s, []int{1, 1 + R, C}, dev)
		l.err = err
		return t
	}
	m.SpecialFirst, m.SpecialOther = special(0), special(1)
	m.Fusion = l.linear("token_fusion")

	// Aggregator.
	for i := range cfg.Depth {
		m.Frame = append(m.Frame, l.loopmapBlock(fmt.Sprintf("aggregator.frame_blocks.%d.", i), cfg.NumHeads, true))
		m.Inter = append(m.Inter, l.loopmapBlock(fmt.Sprintf("aggregator.inter_frame_blocks.%d.", i), cfg.NumHeads, true))
	}
	m.aggPeriods = l.host("aggregator.rope_embed.periods")

	// Camera head.
	ch := &m.Camera
	ch.TokenNormW, ch.TokenNormB = l.param("camera_head.token_norm.weight"), l.param("camera_head.token_norm.bias")
	for i := 0; ; i++ {
		p := fmt.Sprintf("camera_head.trunk.%d.", i)
		if _, ok := hf[p+"attn.qkv.weight"]; !ok {
			break
		}
		ch.Trunk = append(ch.Trunk, l.loopmapBlock(p, cfg.CameraHeads, false))
	}
	ch.TrunkNormW, ch.TrunkNormB = l.param("camera_head.trunk_norm.weight"), l.param("camera_head.trunk_norm.bias")
	ch.L1, ch.L2 = l.linear("camera_head.camera_branch.0"), l.linear("camera_head.camera_branch.2")

	// Dense head.
	d := &m.Dense
	d.NormW, d.NormB = l.param("dense_head.norm.weight"), l.param("dense_head.norm.bias")
	for i := range 4 {
		d.Projects = append(d.Projects, l.convAsLinear(fmt.Sprintf("dense_head.projects.%d", i)))
		r := fmt.Sprintf("dense_head.resize_layers.%d", i)
		var up *patchConvT
		var down *conv2dLayer
		switch i {
		case 0, 1:
			up = l.patchConvT(r)
		case 3:
			c := l.conv2d(r, 2, 1)
			down = &c
		}
		d.Up, d.Down = append(d.Up, up), append(d.Down, down)
		d.LayerRN = append(d.LayerRN, l.conv2d(fmt.Sprintf("dense_head.scratch.layer%d_rn", i+1), 1, 1))
		p := fmt.Sprintf("dense_head.scratch.refinenet%d.", i+1)
		res := func(n string) daResidual {
			return daResidual{C1: l.conv2d(p+n+".conv1", 1, 1), C2: l.conv2d(p+n+".conv2", 1, 1)}
		}
		f := loopmapFusion{Out: l.conv2d(p+"out_conv", 1, 0), Res2: res("resConfUnit2"), HasRes1: i != 3}
		if f.HasRes1 {
			f.Res1 = res("resConfUnit1")
		}
		d.Refine = append(d.Refine, f)
	}
	d.Proj = l.conv2d("dense_head.proj", 1, 0)
	if l.err != nil {
		return nil, fmt.Errorf("loopmap: %w", l.err)
	}

	mean, std := []float32{0.485, 0.456, 0.406}, []float32{0.229, 0.224, 0.225}
	inv := make([]float32, 3)
	for i, s := range std {
		inv[i] = 1 / s
	}
	if m.mean, err = tensor.New(mean, []int{1, 3, 1, 1}, dev); err != nil {
		return nil, err
	}
	if m.invStd, err = tensor.New(inv, []int{1, 3, 1, 1}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// loopmapBlock loads a SelfAttentionBlock, folding qkv.bias_mask into the
// QKV bias.
func (l *idolLoader) loopmapBlock(p string, heads int, qkNorm bool) *loopmapBlock {
	if l.err != nil {
		return nil
	}
	if _, ok := l.hf[p+"attn.qkv.bias_mask"]; ok {
		b, mask := l.host(p+"attn.qkv.bias"), l.host(p+"attn.qkv.bias_mask")
		if l.err != nil {
			return nil
		}
		for i := range b {
			b[i] *= mask[i]
		}
		if l.hf[p+"attn.qkv.bias"], l.err = tensor.New(b, []int{len(b)}, device.CPU()); l.err != nil {
			return nil
		}
	}
	b := &loopmapBlock{
		Norm1W: l.param(p + "norm1.weight"), Norm1B: l.param(p + "norm1.bias"),
		Norm2W: l.param(p + "norm2.weight"), Norm2B: l.param(p + "norm2.bias"),
		QKV: l.linear(p + "attn.qkv"), Proj: l.linear(p + "attn.proj"),
		FC1: l.linear(p + "mlp.fc1"), FC2: l.linear(p + "mlp.fc2"),
		LS1: l.param(p + "ls1.gamma"), LS2: l.param(p + "ls2.gamma"),
		Heads: heads, Eps: 1e-5,
	}
	if qkNorm {
		b.QNormW, b.QNormB = l.param(p+"attn.q_norm.weight"), l.param(p+"attn.q_norm.bias")
		b.KNormW, b.KNormB = l.param(p+"attn.k_norm.weight"), l.param(p+"attn.k_norm.bias")
	}
	return b
}

// forward runs the block on x (B, L, C); cos and sin (1, 1, L, Dh) rotate
// the queries and keys (nil: no RoPE).
func (b *loopmapBlock) forward(o *iop, x, cos, sin *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, L, C := x.Dim(0), x.Dim(1), x.Dim(2)
	NH := b.Heads
	Dh := C / NH
	n := o.ln(x, b.Norm1W, b.Norm1B, b.Eps)
	qkv := o.reshape(o.perm(o.reshape(o.lin(b.QKV, n), B, L, 3, NH, Dh), 2, 0, 3, 1, 4), 3, B, NH, L, Dh)
	part := func(i int) *tensor.Tensor { return o.reshape(o.narrow(qkv, 0, i, 1), B, NH, L, Dh) }
	q, k, v := part(0), part(1), part(2)
	if b.QNormW != nil {
		q = o.ln(q, b.QNormW, b.QNormB, 1e-5)
		k = o.ln(k, b.KNormW, b.KNormB, 1e-5)
	}
	if cos != nil {
		q, k = dinov3Rotate(o, q, cos, sin), dinov3Rotate(o, k, cos, sin)
	}
	a := o.reshape(o.perm(loopmapAttend(o, q, k, v), 0, 2, 1, 3), B, L, C)
	x = o.add(x, o.mul(o.lin(b.Proj, a), b.LS1))
	f := o.lin(b.FC2, o.un(ops.GeluErf, o.lin(b.FC1, o.ln(x, b.Norm2W, b.Norm2B, b.Eps))))
	return o.add(x, o.mul(f, b.LS2))
}

// loopmapAttend is SDPA over (B, NH, L, Dh), in query chunks when the
// scores would pass 256 MB (global attention over many views).
func loopmapAttend(o *iop, q, k, v *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, NH, L, S := q.Dim(0), q.Dim(1), q.Dim(2), k.Dim(2)
	const budget = 1 << 28
	rows := max(1, budget/(4*B*NH*S))
	if rows >= L {
		return o.do(func() (*tensor.Tensor, error) { return nn.SDPA(q, k, v, nil) })
	}
	var parts []*tensor.Tensor
	for s := 0; s < L && o.err == nil; s += rows {
		qc := o.reshape(o.narrow(q, 2, s, min(rows, L-s)), B, NH, min(rows, L-s), q.Dim(3))
		parts = append(parts, o.do(func() (*tensor.Tensor, error) { return nn.SDPA(qc, k, v, nil) }))
	}
	return o.cat(2, parts...)
}

// rope returns cos and sin (1, 1, prefix + h·w, Dh) for RoPE periods p:
// identity on the prefix tokens; on the patches, angles 2π·c / p_i of the
// patch centres c = 2·(i + 0.5) / max(h, w) − 1, rows then columns, tiled
// twice (RopePositionEmbedding with normalize_coords="max").
func (m *LoopMap) rope(periods []float32, h, w, prefix int) (*tensor.Tensor, *tensor.Tensor, error) {
	key := [4]int{h, w, prefix, len(periods)}
	if r, ok := m.ropeCache[key]; ok {
		return r[0], r[1], nil
	}
	nf := len(periods)
	Dh := 4 * nf
	L := prefix + h*w
	cos, sin := make([]float32, L*Dh), make([]float32, L*Dh)
	for t := range prefix {
		for d := range Dh {
			cos[t*Dh+d] = 1
		}
	}
	mx := float32(max(h, w))
	for y := range h {
		for x := range w {
			t := prefix + y*w + x
			cy := 2*((float32(y)+0.5)/mx) - 1
			cx := 2*((float32(x)+0.5)/mx) - 1
			for i, p := range periods {
				for k, c := range []float32{cy, cx} {
					a := float64(float32(2*math.Pi) * c / p)
					for _, off := range []int{0, Dh / 2} {
						cos[t*Dh+off+k*nf+i] = float32(math.Cos(a))
						sin[t*Dh+off+k*nf+i] = float32(math.Sin(a))
					}
				}
			}
		}
	}
	ct, err := tensor.New(cos, []int{1, 1, L, Dh}, m.dev)
	if err != nil {
		return nil, nil, err
	}
	st, err := tensor.New(sin, []int{1, 1, L, Dh}, m.dev)
	if err != nil {
		return nil, nil, err
	}
	m.ropeCache[key] = [2]*tensor.Tensor{ct, st}
	return ct, st, nil
}

// Encode returns x_0 (F, 1 + R + h·w, C), the camera, register and patch
// tokens of every view, for images (F, 3, H, W) in [0, 1] on the model's
// device (H and W multiples of the patch size).
func (m *LoopMap) Encode(images *tensor.Tensor) (*tensor.Tensor, error) {
	o := &iop{}
	F, Ch, H, W := images.Dim(0), images.Dim(1), images.Dim(2), images.Dim(3)
	P, C := m.Cfg.PatchSize, m.Cfg.EmbedDim
	if Ch != 3 || H%P != 0 || W%P != 0 || F < 1 {
		return nil, fmt.Errorf("loopmap: images %v: want (F, 3, H, W) with H and W multiples of %d", images.Shape(), P)
	}
	h, w := H/P, W/P
	x := o.mul(o.sub(images, m.mean), m.invStd)
	x = o.reshape(o.perm(o.reshape(x, F, 3, h, P, w, P), 0, 2, 4, 1, 3, 5), F, h*w, 3*P*P)
	x = o.lin(m.EncPatch, x)
	np := m.EncPrefix.Dim(1)
	x = o.cat(1, loopmapRepeat(o, m.EncPrefix, F), x)
	if o.err != nil {
		return nil, o.err
	}
	cos, sin, err := m.rope(m.encPeriods, h, w, np)
	if err != nil {
		return nil, err
	}
	for _, b := range m.EncBlocks {
		x = b.forward(o, x, cos, sin)
	}
	x = o.ln(x, m.EncNormW, m.EncNormB, 1e-5)
	patches := loopmapNarrow(o, x, 1, np, h*w)
	special := m.SpecialFirst
	if F > 1 {
		special = o.cat(0, m.SpecialFirst, loopmapRepeat(o, m.SpecialOther, F-1))
	}
	x0 := o.cat(1, special, patches)
	if o.err == nil && x0.Dim(2) != C {
		return nil, fmt.Errorf("loopmap: encoder width %d, embed_dim %d", x0.Dim(2), C)
	}
	return x0, o.err
}

// loopmapNarrow is a contiguous copy of t.Narrow(dim, start, n).
func loopmapNarrow(o *iop, t *tensor.Tensor, dim, start, n int) *tensor.Tensor {
	v := o.narrow(t, dim, start, n)
	if o.err != nil {
		return nil
	}
	return o.reshape(v, v.Shape().Dims()...)
}

func loopmapRepeat(o *iop, t *tensor.Tensor, n int) *tensor.Tensor {
	if n == 1 {
		return t
	}
	ts := make([]*tensor.Tensor, n)
	for i := range ts {
		ts[i] = t
	}
	return o.cat(0, ts...)
}

// Refine runs one pass of the aggregator on x_0 (F, T, C) and the latent
// state of the previous pass (nil on pass 1) for an h x w patch grid. It
// returns the cached layers (F, T, 2C) — frame half then inter-frame half —
// in the order of the sorted cached_layer_indices, and the new latent
// state (F, T, C), the last layer's inter-frame half.
func (m *LoopMap) Refine(x0, latent *tensor.Tensor, h, w int) ([]*tensor.Tensor, *tensor.Tensor, error) {
	o := &iop{}
	F, T, C := x0.Dim(0), x0.Dim(1), x0.Dim(2)
	S := 1 + m.Cfg.NumRegisterTokens
	if T != S+h*w {
		return nil, nil, fmt.Errorf("loopmap: %d tokens per view for a %dx%d grid", T, h, w)
	}
	x := x0
	if latent != nil {
		x = o.lin(m.Fusion, o.cat(2, x0, latent))
	}
	if o.err != nil {
		return nil, nil, o.err
	}
	cos, sin, err := m.rope(m.aggPeriods, h, w, S)
	if err != nil {
		return nil, nil, err
	}
	var outs []*tensor.Tensor
	for i := range m.Cfg.Depth {
		x = m.Frame[i].forward(o, x, cos, sin)
		ft := x
		if m.register[i] {
			sp := o.reshape(loopmapNarrow(o, x, 1, 0, S), 1, F*S, C)
			sp = o.reshape(m.Inter[i].forward(o, sp, nil, nil), F, S, C)
			x = o.cat(1, sp, loopmapNarrow(o, x, 1, S, T-S))
		} else {
			x = o.reshape(m.Inter[i].forward(o, o.reshape(x, 1, F*T, C), nil, nil), F, T, C)
		}
		if slices.Contains(m.cached, i) {
			outs = append(outs, o.cat(2, ft, x))
		}
	}
	next := o.reshape(o.narrow(outs[len(outs)-1], 2, C, C), F, T, C)
	return outs, next, o.err
}

// Decode returns the pose encodings (F·9: translation, quaternion x y z
// w, vertical and horizontal field of view, camera from world) and the
// depth (F, H, W) of one pass's cached layers for H x W images.
func (m *LoopMap) Decode(cached []*tensor.Tensor, H, W int) ([]float32, *tensor.Tensor, error) {
	pose, err := m.decodePose(cached[len(cached)-1])
	if err != nil {
		return nil, nil, err
	}
	depth, err := m.decodeDepth(cached, H, W)
	return pose, depth, err
}

func (m *LoopMap) decodePose(final *tensor.Tensor) ([]float32, error) {
	o := &iop{}
	ch := &m.Camera
	F, D := final.Dim(0), final.Dim(2)
	S := 1 + m.Cfg.NumRegisterTokens
	x := o.ln(loopmapNarrow(o, final, 1, 0, S), ch.TokenNormW, ch.TokenNormB, 1e-5)
	x = o.reshape(x, 1, F*S, D)
	for _, b := range ch.Trunk {
		x = b.forward(o, x, nil, nil)
	}
	x = o.reshape(o.narrow(o.reshape(x, F, S, D), 1, 0, 1), F, D)
	x = o.ln(x, ch.TrunkNormW, ch.TrunkNormB, 1e-5)
	x = o.lin(ch.L2, o.un(ops.GeluErf, o.lin(ch.L1, x)))
	if o.err != nil {
		return nil, o.err
	}
	hx, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	pose := slices.Clone(tensor.MustSlice[float32](hx))
	for f := range F {
		for j := 7; j < 9; j++ {
			pose[f*9+j] = max(pose[f*9+j], 0) + 0.01
		}
	}
	return pose, nil
}

// posEmbed is the dense head's 0.1 · 2-D sinusoidal embedding (1, C, h, w)
// of a UV grid spanning the image's aspect ratio (create_uv_grid,
// position_grid_to_embed).
func (m *LoopMap) posEmbed(C, h, w int, aspect float64) (*tensor.Tensor, error) {
	key := [4]float64{float64(C), float64(h), float64(w), aspect}
	if t, ok := m.posEmbedCache[key]; ok {
		return t, nil
	}
	diag := math.Sqrt(aspect*aspect + 1)
	lin := func(span float64, n int) []float32 {
		out := make([]float32, n)
		lo := float32(-span * float64(n-1) / float64(n))
		hi := -lo
		if n == 1 {
			return []float32{lo}
		}
		step := (hi - lo) / float32(n-1)
		for i := range out {
			// torch.linspace fills the second half from the end.
			if i < n/2 {
				out[i] = lo + step*float32(i)
			} else {
				out[i] = hi - step*float32(n-1-i)
			}
		}
		return out
	}
	xs, ys := lin(aspect/diag, w), lin(1/diag, h)
	q := C / 4
	omega := make([]float64, q)
	for d := range omega {
		omega[d] = 1 / math.Pow(100, float64(d)/float64(q))
	}
	v := make([]float32, C*h*w)
	for i := range h {
		for j := range w {
			for k, p := range []float32{xs[j], ys[i]} {
				for d, om := range omega {
					a := float64(p) * om
					v[((k*2*q)+d)*h*w+i*w+j] = float32(math.Sin(a)) * 0.1
					v[((k*2*q)+q+d)*h*w+i*w+j] = float32(math.Cos(a)) * 0.1
				}
			}
		}
	}
	t, err := tensor.New(v, []int{1, C, h, w}, m.dev)
	if err != nil {
		return nil, err
	}
	m.posEmbedCache[key] = t
	return t, nil
}

// decodeDepth is DenseHead: z-depth (F, H, W), eight views at a time.
func (m *LoopMap) decodeDepth(cached []*tensor.Tensor, H, W int) (*tensor.Tensor, error) {
	F := cached[0].Dim(0)
	const chunk = 8
	var parts []*tensor.Tensor
	for s := 0; s < F; s += chunk {
		n := min(chunk, F-s)
		layers := make([]*tensor.Tensor, len(cached))
		for i, c := range cached {
			var err error
			if layers[i], err = c.Narrow(0, s, n); err != nil {
				return nil, err
			}
		}
		d, err := m.decodeDepthChunk(layers, H, W)
		if err != nil {
			return nil, err
		}
		parts = append(parts, d)
	}
	if len(parts) == 1 {
		return parts[0], nil
	}
	return ops.Concat(parts, 0)
}

func (m *LoopMap) decodeDepthChunk(cached []*tensor.Tensor, H, W int) (*tensor.Tensor, error) {
	o := &iop{}
	d := &m.Dense
	P := m.Cfg.PatchSize
	h, w := H/P, W/P
	N := cached[0].Dim(0)
	S := 1 + m.Cfg.NumRegisterTokens
	aspect := float64(W) / float64(H)
	addPos := func(x *tensor.Tensor) *tensor.Tensor {
		if o.err != nil {
			return nil
		}
		pe, err := m.posEmbed(x.Dim(1), x.Dim(2), x.Dim(3), aspect)
		if err != nil {
			o.err = err
			return nil
		}
		return o.add(x, pe)
	}
	feats := make([]*tensor.Tensor, 4)
	for i := range 4 {
		x := o.ln(loopmapNarrow(o, cached[i], 1, S, h*w), d.NormW, d.NormB, 1e-5)
		x = o.lin(d.Projects[i], x)
		if o.err != nil {
			return nil, o.err
		}
		oc := x.Dim(2)
		x = o.reshape(o.perm(o.reshape(x, N, h, w, oc), 0, 3, 1, 2), N, oc, h, w)
		x = addPos(x)
		switch {
		case d.Up[i] != nil:
			x = d.Up[i].forward(o, x)
		case d.Down[i] != nil:
			x = d.Down[i].forward(o, x)
		}
		feats[i] = d.LayerRN[i].forward(o, x)
	}
	if o.err != nil {
		return nil, o.err
	}
	fuse := func(f loopmapFusion, x, res *tensor.Tensor, size *tensor.Tensor) *tensor.Tensor {
		if res != nil {
			x = o.add(x, f.Res1.forward(o, res))
		}
		x = f.Res2.forward(o, x)
		if o.err != nil {
			return nil
		}
		if x.Dim(2) != size.Dim(2) || x.Dim(3) != size.Dim(3) {
			x = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(x, size.Dim(2), size.Dim(3), true) })
		}
		return f.Out.forward(o, x)
	}
	out := fuse(d.Refine[3], feats[3], nil, feats[2])
	out = fuse(d.Refine[2], out, feats[2], feats[1])
	out = fuse(d.Refine[1], out, feats[1], feats[0])
	out = fuse(d.Refine[0], out, feats[0], feats[0])
	out = addPos(out)
	logits := d.Proj.forward(o, out)
	if o.err != nil {
		return nil, o.err
	}
	r := P / 4
	a, b := logits.Dim(2), logits.Dim(3)
	x := o.reshape(o.perm(o.reshape(logits, N, r, r, a, b), 0, 3, 1, 4, 2), N, a*r, b*r)
	return o.un(ops.Exp, x), o.err
}

// loopmapSignal is the stopping rule's signal between two latent states
// (F, T, C): the mean over views of the camera token's RMS change plus
// the mean over every patch token of its RMS change (registers left out).
func loopmapSignal(prev, cur *tensor.Tensor, S int) (float64, error) {
	o := &iop{}
	d := o.sub(cur, prev)
	ms := o.do(func() (*tensor.Tensor, error) { return ops.Mean(o.mul(d, d), ops.ReduceOptions{Axes: []int{2}}) })
	if o.err != nil {
		return 0, o.err
	}
	h, err := ms.To(device.CPU())
	if err != nil {
		return 0, err
	}
	v := tensor.MustSlice[float32](h)
	F, T := prev.Dim(0), prev.Dim(1)
	var cam, patch float64
	for f := range F {
		cam += math.Sqrt(float64(v[f*T]))
		for t := S; t < T; t++ {
			patch += math.Sqrt(float64(v[f*T+t]))
		}
	}
	return cam/float64(F) + patch/float64(F*(T-S)), nil
}

// LoopMapOptions are the refinement loop's settings (AdaptiveStoppingConfig).
type LoopMapOptions struct {
	MaxSteps int     // at most this many passes (default 32)
	Cutoff   float64 // stop once the signal stays below this; 0 never stops
	Patience int     // for this many passes in a row (default 1)
	Decode   []int   // also decode these passes (LoopMapResult.Decoded)
	// OnStep, when set, sees every pass and its signal (NaN on pass 1).
	OnStep func(step int, signal float64)
}

// DefaultLoopMapOptions is upstream's default rule: cutoff 0.2, patience
// 1, at most 32 passes.
func DefaultLoopMapOptions() LoopMapOptions {
	return LoopMapOptions{MaxSteps: 32, Cutoff: 0.2, Patience: 1}
}

// LoopMapPass is one decoded pass: pose encodings (F·9) and depth (F·H·W).
type LoopMapPass struct {
	Pose, Depth []float32
}

// LoopMapResult is one refinement loop over a scene.
type LoopMapResult struct {
	LoopMapPass            // the endpoint: the stop pass, or the last one
	StopStep     int       // the endpoint's pass
	Stopped      bool      // whether the rule fired
	Signals      []float64 // from pass 2 on, while the rule was undecided
	Decoded      map[int]LoopMapPass
	Steps        int // passes run
	Frames, H, W int
}

// Run runs the refinement loop on images (F, 3, H, W) in [0, 1] on the
// model's device.
func (m *LoopMap) Run(images *tensor.Tensor, opt LoopMapOptions) (*LoopMapResult, error) {
	if opt.MaxSteps < 1 {
		opt.MaxSteps = 32
	}
	if opt.Patience < 1 {
		opt.Patience = 1
	}
	decode := slices.Clone(opt.Decode)
	slices.Sort(decode)
	decode = slices.Compact(decode)
	if len(decode) > 0 && (decode[0] < 1 || decode[len(decode)-1] > opt.MaxSteps) {
		return nil, fmt.Errorf("loopmap: decode passes %v outside 1..%d", opt.Decode, opt.MaxSteps)
	}
	x0, err := m.Encode(images)
	if err != nil {
		return nil, err
	}
	F, H, W := images.Dim(0), images.Dim(2), images.Dim(3)
	P := m.Cfg.PatchSize
	S := 1 + m.Cfg.NumRegisterTokens
	res := &LoopMapResult{StopStep: opt.MaxSteps, Decoded: map[int]LoopMapPass{}, Frames: F, H: H, W: W}
	var latent *tensor.Tensor
	hits := 0
	for step := 1; step <= opt.MaxSteps; step++ {
		cached, next, err := m.Refine(x0, latent, H/P, W/P)
		if err != nil {
			return nil, err
		}
		res.Steps = step
		takes := false
		signal := math.NaN()
		if latent != nil && !res.Stopped {
			if signal, err = loopmapSignal(latent, next, S); err != nil {
				return nil, err
			}
			res.Signals = append(res.Signals, signal)
			if signal < opt.Cutoff {
				hits++
			} else {
				hits = 0
			}
			if hits >= opt.Patience {
				res.Stopped, res.StopStep, takes = true, step, true
			}
		}
		if opt.OnStep != nil {
			opt.OnStep(step, signal)
		}
		latent = next
		if step == opt.MaxSteps && !res.Stopped {
			takes = true
		}
		want := slices.Contains(decode, step)
		if takes || want {
			pose, depth, err := m.Decode(cached, H, W)
			if err != nil {
				return nil, err
			}
			if depth, err = depth.To(device.CPU()); err != nil {
				return nil, err
			}
			p := LoopMapPass{Pose: pose, Depth: slices.Clone(tensor.MustSlice[float32](depth))}
			if want {
				res.Decoded[step] = p
			}
			if takes {
				res.LoopMapPass = p
			}
		}
		if res.Stopped && (len(decode) == 0 || step >= decode[len(decode)-1]) {
			break
		}
	}
	return res, nil
}

// LoopMapCameras decodes pose encodings (F·9) for H x W images into
// camera-to-world matrices (4 x 4, row-major, OpenCV axes) and pinhole
// intrinsics (3 x 3, principal point at the centre), relative to the first
// view when relative is set (its pose is then the identity).
func LoopMapCameras(pose []float32, H, W int, relative bool) ([][16]float64, [][9]float64) {
	F := len(pose) / 9
	c2w := make([][16]float64, F)
	K := make([][9]float64, F)
	var first [16]float64 // world from camera 0's inverse: its extrinsics
	for f := range F {
		p := pose[f*9 : f*9+9]
		t := [3]float64{float64(p[0]), float64(p[1]), float64(p[2])}
		qi, qj, qk, qr := float64(p[3]), float64(p[4]), float64(p[5]), float64(p[6])
		s := 2 / (qi*qi + qj*qj + qk*qk + qr*qr)
		R := [9]float64{
			1 - s*(qj*qj+qk*qk), s * (qi*qj - qk*qr), s * (qi*qk + qj*qr),
			s * (qi*qj + qk*qr), 1 - s*(qi*qi+qk*qk), s * (qj*qk - qi*qr),
			s * (qi*qk - qj*qr), s * (qj*qk + qi*qr), 1 - s*(qi*qi+qj*qj),
		}
		var m [16]float64
		for i := range 3 {
			for j := range 3 {
				m[i*4+j] = R[j*3+i] // R^T
			}
			m[i*4+3] = -(R[0*3+i]*t[0] + R[1*3+i]*t[1] + R[2*3+i]*t[2])
		}
		m[15] = 1
		if f == 0 {
			for i := range 3 {
				for j := range 3 {
					first[i*4+j] = R[i*3+j]
				}
				first[i*4+3] = t[i]
			}
			first[15] = 1
		}
		c2w[f] = m
		fovH, fovW := float64(p[7]), float64(p[8])
		K[f] = [9]float64{float64(W) / 2 / math.Tan(fovW/2), 0, float64(W) / 2, 0, float64(H) / 2 / math.Tan(fovH/2), float64(H) / 2, 0, 0, 1}
	}
	if relative {
		for f := range c2w {
			var r [16]float64
			for i := range 4 {
				for j := range 4 {
					for k := range 4 {
						r[i*4+j] += first[i*4+k] * c2w[f][k*4+j]
					}
				}
			}
			c2w[f] = r
		}
	}
	return c2w, K
}

// LoopMapPoints unprojects depth (F·H·W) through the cameras into world
// points (F·H·W·3), pixel centres at integer coordinates.
func LoopMapPoints(c2w [][16]float64, K [][9]float64, depth []float32, H, W int) []float32 {
	out := make([]float32, len(depth)*3)
	for f := range c2w {
		m, k := c2w[f], K[f]
		for v := range H {
			y := (float64(v) - k[5]) / k[4]
			for u := range W {
				x := (float64(u) - k[2] - k[1]*y) / k[0]
				i := (f*H+v)*W + u
				z := float64(depth[i])
				c := [3]float64{x * z, y * z, z}
				for r := range 3 {
					out[i*3+r] = float32(m[r*4]*c[0] + m[r*4+1]*c[1] + m[r*4+2]*c[2] + m[r*4+3])
				}
			}
		}
	}
	return out
}

// LoopMapInferenceSize is the patch-aligned size (height, width) whose
// longer side is longSide, keeping the aspect ratio up to rounding
// (inference_size_hw).
func LoopMapInferenceSize(h, w, longSide, patch int) (int, int) {
	scale := float64(longSide) / float64(max(h, w))
	f := func(s int) int { return max(patch, int(math.Floor(float64(s)*scale/float64(patch)+0.5))*patch) }
	return f(h), f(w)
}

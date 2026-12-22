package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Krea2Config is diffusers' Krea2Transformer2DModel config.
type Krea2Config struct {
	InChannels       int     `json:"in_channels"`
	NumLayers        int     `json:"num_layers"`
	HeadDim          int     `json:"attention_head_dim"`
	NumHeads         int     `json:"num_attention_heads"`
	NumKVHeads       int     `json:"num_key_value_heads"`
	IntermediateSize int     `json:"intermediate_size"`
	TimestepDim      int     `json:"timestep_embed_dim"`
	TextDim          int     `json:"text_hidden_dim"`
	NumTextLayers    int     `json:"num_text_layers"`
	TextHeads        int     `json:"text_num_attention_heads"`
	TextKVHeads      int     `json:"text_num_key_value_heads"`
	TextIntermediate int     `json:"text_intermediate_size"`
	NumLayerwise     int     `json:"num_layerwise_text_blocks"`
	NumRefiner       int     `json:"num_refiner_text_blocks"`
	AxesDims         []int   `json:"axes_dims_rope"`
	RopeTheta        float64 `json:"rope_theta"`
	NormEps          float64 `json:"norm_eps"`
}

func (c Krea2Config) inner() int { return c.NumHeads * c.HeadDim }

func (c Krea2Config) check() error {
	sum := 0
	for _, d := range c.AxesDims {
		sum += d
	}
	switch {
	case len(c.AxesDims) != 3 || sum != c.HeadDim:
		return fmt.Errorf("krea2: axes_dims_rope %v for head dim %d", c.AxesDims, c.HeadDim)
	case c.TimestepDim != 256:
		return fmt.Errorf("krea2: timestep_embed_dim %d not supported (256)", c.TimestepDim)
	case c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0:
		return fmt.Errorf("krea2: %d heads over %d key/value heads", c.NumHeads, c.NumKVHeads)
	case c.TextHeads <= 0 || c.TextDim%c.TextHeads != 0 || c.TextKVHeads <= 0 || c.TextHeads%c.TextKVHeads != 0:
		return fmt.Errorf("krea2: text width %d, %d heads, %d key/value heads", c.TextDim, c.TextHeads, c.TextKVHeads)
	}
	return nil
}

// Krea2Transformer is the Krea 2 single-stream DiT. The text-encoder states
// of several layers are fused per token (blocks attending over the layers, a
// linear over the layer axis, blocks attending over the tokens), projected
// and put in front of the image tokens; every block then runs joint
// attention with grouped key / value heads, q/k RMSNorm, 3-axis RoPE and a
// sigmoid output gate, and a SwiGLU, modulated by one projection of the
// timestep shared by all blocks plus a table per block. RMSNorm weights are
// stored minus one; the loader adds it.
//
// The reference pads the prompt and masks the pads as keys; text positions
// are all zero, so running the real tokens alone gives the same image
// tokens, without a mask.
type Krea2Transformer struct {
	Cfg                 Krea2Config
	ImgIn               *nn.Linear
	TimeL1, TimeL2      *nn.Linear
	TimeMod             *nn.Linear // time_mod_proj
	Layerwise, Refiner  []*krea2Block
	Projector           *nn.Linear // (text layers → 1)
	TxtNorm             *nn.RMSNorm
	TxtL1, TxtL2        *nn.Linear
	Blocks              []*krea2Block
	FinalTable          *tensor.Tensor // (2, D): scale, shift
	FinalNorm           *nn.RMSNorm
	FinalLinear         *nn.Linear
	ones                *tensor.Tensor // (1)
	stream              *krea2Stream   // nil: Blocks are resident
	ropeL, ropeH, ropeW int            // the layout of ropeCos / ropeSin
	ropeCos, ropeSin    *tensor.Tensor
}

// krea2Block is a transformer block; Table is nil for the text fusion
// blocks, which have no modulation.
type krea2Block struct {
	Q, K, V, AttnGate, Out *nn.Linear
	NormQ, NormK           *nn.RMSNorm
	Gate, Up, Down         *nn.Linear
	Norm1, Norm2           *nn.RMSNorm
	Table                  *tensor.Tensor // (6, D)
}

type krea2Stream struct {
	src   *krea2Source
	cache *nn.ExpertCache[*krea2Block]
	loras []fluxLoRAUse // applied to each block as it is built
}

// Krea2TransformerLoadOptions adjust LoadKrea2TransformerOpts.
type Krea2TransformerLoadOptions struct {
	// KeepFP8 keeps F8E4M3 weights at 8 bits, widened inside each matmul.
	KeepFP8 bool
	// Stream keeps the transformer blocks in the (memory-mapped) checkpoint
	// and uploads them per forward pass, Slots (default 2) at a time.
	Stream bool
	Slots  int
}

// Streamed reports whether the blocks are streamed per forward pass.
func (m *Krea2Transformer) Streamed() bool { return m.stream != nil }

// krea2Source builds layers from a checkpoint. It leaves hf as it is, so a
// block can be built again and in the background.
type krea2Source struct {
	model  string // in errors
	hf     map[string]*tensor.Tensor
	scales map[string]fp8Scale // FP8 scales by weight name (per tensor or per row)
	keep   bool
	wdt    dtype.DType // storage of a non-FP8 weight
	mixed  bool
	dev    device.Device
	eps    float64
}

// newKrea2Source reads the FP8 scales out of hf (they are removed from it).
func newKrea2Source(model string, hf map[string]*tensor.Tensor, width int, eps float64, dev device.Device, keep bool) (*krea2Source, error) {
	s := &krea2Source{model: model, hf: hf, scales: map[string]fp8Scale{}, keep: keep, dev: dev, eps: eps}
	s.wdt, s.mixed = nn.WeightStorage(width)
	for name, t := range hf {
		if t.DType() == dtype.F8E4M3 && strings.HasSuffix(name, ".weight") && t.Rank() == 2 {
			var err error
			if s.scales[name], err = readFP8Scale(hf, name, t.Dim(0), false); err != nil {
				return nil, err
			}
		}
	}
	return s, nil
}

func (s *krea2Source) tensor(name string, dims ...int) (*tensor.Tensor, error) {
	if s.hf[name] == nil {
		return nil, fmt.Errorf("%s: missing tensor %q", s.model, name)
	}
	t, err := tensor.Empty(dtype.F32, dims, s.dev) // overwritten below
	if err != nil {
		return nil, err
	}
	return t, copyExactCastKeep(t, s.hf, name)
}

func (s *krea2Source) linear(name string, in, out int, bias bool) (*nn.Linear, error) {
	key := name + ".weight"
	src := s.hf[key]
	if src == nil {
		return nil, fmt.Errorf("%s: missing tensor %q", s.model, key)
	}
	l, err := nn.NewLinearPlaceholder(in, out, bias, s.dev)
	if err != nil {
		return nil, err
	}
	dt := dtype.F32
	if in%2 == 0 && out > 1 { // the 12-weight text projector stays exact
		dt = s.wdt
	}
	fp8 := src.DType() == dtype.F8E4M3
	scale := s.scales[key]
	if fp8 && s.keep {
		dt = dtype.F8E4M3
	}
	w, err := tensor.Empty(dt, []int{out, in}, s.dev)
	if err != nil {
		return nil, err
	}
	if err := l.SetWeight(w); err != nil {
		return nil, err
	}
	if fp8 && s.keep {
		if err := scale.set(l, s.dev); err != nil {
			return nil, fmt.Errorf("%s: %w", key, err)
		}
	}
	l.Mixed16 = s.mixed && dt != dtype.F32
	if fp8 && !s.keep {
		// Dequantize on the host, then round to the storage dtype.
		if !src.Shape().Equal(w.Shape()) {
			return nil, fmt.Errorf("%s: shape mismatch (model %v, checkpoint %v)", key, w.Shape(), src.Shape())
		}
		c, err := src.Contiguous() // half of a fused weight is a view
		if err != nil {
			return nil, err
		}
		f, err := ops.Cast(c, dtype.F32)
		if err != nil {
			return nil, err
		}
		if f, err = dequantFP8(f, scale.s, scale.row); err != nil {
			return nil, err
		}
		if err := copyExactCastKeep(w, map[string]*tensor.Tensor{key: f}, key); err != nil {
			return nil, err
		}
	} else if err := copyExactCastKeep(w, s.hf, key); err != nil {
		return nil, err
	}
	if bias {
		return l, copyExactCastKeep(l.B, s.hf, name+".bias")
	}
	return l, nil
}

// norm loads a zero-centred RMSNorm: its multiplier is weight + 1.
func (s *krea2Source) norm(name string, n int) (*nn.RMSNorm, error) {
	w, err := s.tensor(name+".weight", n)
	if err != nil {
		return nil, err
	}
	r, err := nn.NewRMSNormWithDType(n, s.eps, dtype.F32, s.dev)
	if err != nil {
		return nil, err
	}
	r.Weight, err = ops.Affine(w, 1, 1)
	return r, err
}

// block builds the block whose tensors start with p.
func (s *krea2Source) block(p string, D, heads, kv, mlp int, modulated bool) (*krea2Block, error) {
	Dh := D / heads
	b := &krea2Block{}
	for _, l := range []struct {
		dst     **nn.Linear
		name    string
		in, out int
	}{
		{&b.Q, "attn.to_q", D, D}, {&b.K, "attn.to_k", D, kv * Dh}, {&b.V, "attn.to_v", D, kv * Dh},
		{&b.AttnGate, "attn.to_gate", D, D}, {&b.Out, "attn.to_out.0", D, D},
		{&b.Gate, "ff.gate", D, mlp}, {&b.Up, "ff.up", D, mlp}, {&b.Down, "ff.down", mlp, D},
	} {
		var err error
		if *l.dst, err = s.linear(p+l.name, l.in, l.out, false); err != nil {
			return nil, err
		}
	}
	for _, n := range []struct {
		dst  **nn.RMSNorm
		name string
		n    int
	}{{&b.NormQ, "attn.norm_q", Dh}, {&b.NormK, "attn.norm_k", Dh}, {&b.Norm1, "norm1", D}, {&b.Norm2, "norm2", D}} {
		var err error
		if *n.dst, err = s.norm(p+n.name, n.n); err != nil {
			return nil, err
		}
	}
	if modulated {
		var err error
		if b.Table, err = s.tensor(p+"scale_shift_table", 6, D); err != nil {
			return nil, err
		}
	}
	return b, nil
}

// krea2Rotated is applyFluxRoPE when tables are given.
func krea2Rotated(x, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	if cos == nil {
		return x, nil
	}
	return applyFluxRoPE(x, cos, sin)
}

// repeatHeads repeats each head of x (B, S, KV, Dh) g times in place
// (repeat_interleave over the head axis).
func repeatHeads(x *tensor.Tensor, g int) (*tensor.Tensor, error) {
	if g == 1 {
		return x, nil
	}
	B, S, KV, Dh := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	x5, err := x.Reshape(B, S, KV, 1, Dh)
	if err != nil {
		return nil, err
	}
	parts := make([]*tensor.Tensor, g)
	for i := range parts {
		parts[i] = x5
	}
	c, err := ops.Concat(parts, 3)
	if err != nil {
		return nil, err
	}
	return c.Reshape(B, S, KV*g, Dh)
}

// attend is Krea2Attention on x (B, S, D), already normed and modulated.
func (b *krea2Block) attend(x, cos, sin *tensor.Tensor, Dh int) (*tensor.Tensor, error) {
	B, S := x.Dim(0), x.Dim(1)
	xr, err := b.Q.Mixed16Input(x) // 16-bit compute: round x once for all four
	if err != nil {
		return nil, err
	}
	proj := func(l *nn.Linear) (*tensor.Tensor, error) { return forwardShared(l, x, xr) }
	heads := func(l *nn.Linear, n *nn.RMSNorm) (*tensor.Tensor, error) {
		y, err := proj(l)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(B, S, l.OutFeatures()/Dh, Dh); err != nil || n == nil {
			return y, err
		}
		if y, err = n.Forward(y); err != nil {
			return nil, err
		}
		return krea2Rotated(y, cos, sin)
	}
	q, err := heads(b.Q, b.NormQ)
	if err != nil {
		return nil, err
	}
	k, err := heads(b.K, b.NormK)
	if err != nil {
		return nil, err
	}
	v, err := heads(b.V, nil)
	if err != nil {
		return nil, err
	}
	g := q.Dim(2) / k.Dim(2)
	if k, err = repeatHeads(k, g); err != nil {
		return nil, err
	}
	if v, err = repeatHeads(v, g); err != nil {
		return nil, err
	}
	a, err := attendRotated(q, k, v, b.Out.Mixed16)
	if err != nil {
		return nil, err
	}
	gate, err := proj(b.AttnGate)
	if err != nil {
		return nil, err
	}
	if gate, err = ops.Sigmoid(gate); err != nil {
		return nil, err
	}
	if a, err = ops.Mul(a, gate); err != nil {
		return nil, err
	}
	return b.Out.Forward(a)
}

// forwardShared is l on x, or on xr, the rounded x of Mixed16Input (nil:
// none), when l computes at that dtype.
func forwardShared(l *nn.Linear, x, xr *tensor.Tensor) (*tensor.Tensor, error) {
	if xr != nil && l.Mixed16 && l.W.DType() == xr.DType() {
		return l.ForwardMixed16(xr)
	}
	return l.Forward(x)
}

// krea2FFTokens is how many tokens of a longer sequence the SwiGLU, 16384
// wide, takes at once (a 1024 x 1024 image is one piece).
var krea2FFTokens = 4608

// ff is ffAll, in pieces along the tokens when there are many.
func (b *krea2Block) ff(x *tensor.Tensor) (*tensor.Tensor, error) {
	S := x.Dim(1)
	if S <= krea2FFTokens || x.Dim(0) != 1 {
		return b.ffAll(x)
	}
	var parts []*tensor.Tensor
	for s := 0; s < S; s += krea2FFTokens {
		p, err := narrowContig(x, 1, s, min(krea2FFTokens, S-s))
		if err != nil {
			return nil, err
		}
		if p, err = b.ffAll(p); err != nil {
			return nil, err
		}
		parts = append(parts, p)
	}
	return ops.Concat(parts, 1)
}

// ffAll is Krea2SwiGLU: down(silu(gate(x)) · up(x)).
func (b *krea2Block) ffAll(x *tensor.Tensor) (*tensor.Tensor, error) {
	xr, err := b.Gate.Mixed16Input(x)
	if err != nil {
		return nil, err
	}
	g, err := forwardShared(b.Gate, x, xr)
	if err != nil {
		return nil, err
	}
	u, err := forwardShared(b.Up, x, xr)
	if err != nil {
		return nil, err
	}
	if xr != nil && b.Down.Mixed16 && b.Down.W.DType() == dtype.BF16 {
		h, err := ops.SiLUMulBF16(g, u) // BF16 out, in one kernel
		if err != nil {
			return nil, err
		}
		return b.Down.ForwardMixed16(h)
	}
	if g, err = ops.SiLU(g); err != nil {
		return nil, err
	}
	if g, err = ops.Mul(g, u); err != nil {
		return nil, err
	}
	return b.Down.Forward(g)
}

// forward runs the block on x (B, S, D). mod is the shared modulation
// (6, D), nil for the text fusion blocks.
func (b *krea2Block) forward(x, mod, ones, cos, sin *tensor.Tensor, Dh int) (*tensor.Tensor, error) {
	var md [6]*tensor.Tensor // scale, shift, gate of the attention, then of the MLP
	if mod != nil {
		t, err := ops.Add(mod, b.Table)
		if err != nil {
			return nil, err
		}
		for i := range md {
			if md[i], err = narrowContig(t, 0, i, 1); err != nil {
				return nil, err
			}
			if md[i], err = md[i].Reshape(1, 1, t.Dim(1)); err != nil {
				return nil, err
			}
		}
	}
	part := func(x *tensor.Tensor, norm *nn.RMSNorm, md []*tensor.Tensor, f func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
		if md[0] == nil {
			n, err := norm.Forward(x)
			if err != nil {
				return nil, err
			}
			if n, err = f(n); err != nil {
				return nil, err
			}
			return ops.Add(x, n)
		}
		n, err := krea2Modulate(norm, x, md[0], md[1], ones)
		if err != nil {
			return nil, err
		}
		if n, err = f(n); err != nil {
			return nil, err
		}
		return gateAdd(x, md[2], n)
	}
	x, err := part(x, b.Norm1, md[:3], func(n *tensor.Tensor) (*tensor.Tensor, error) { return b.attend(n, cos, sin, Dh) })
	if err != nil {
		return nil, err
	}
	return part(x, b.Norm2, md[3:], b.ff)
}

// krea2Modulate is (1 + scale) · norm(x) + shift.
func krea2Modulate(norm *nn.RMSNorm, x, scale, shift, ones *tensor.Tensor) (*tensor.Tensor, error) {
	s, err := ops.Add(scale, ones)
	if err != nil {
		return nil, err
	}
	n, err := normScaled(norm, x, s)
	if err != nil {
		return nil, err
	}
	return ops.Add(n, shift)
}

// TextContext fuses the text-encoder states (L, text layers, text width) of
// the real prompt tokens into the context tokens (1, L, D). It does not
// depend on the timestep: compute it once per prompt.
func (m *Krea2Transformer) TextContext(states *tensor.Tensor) (*tensor.Tensor, error) {
	c := m.Cfg
	if states.Rank() != 3 || states.Dim(1) != c.NumTextLayers || states.Dim(2) != c.TextDim {
		return nil, fmt.Errorf("krea2: text states %v, want (tokens, %d, %d)", states.Shape(), c.NumTextLayers, c.TextDim)
	}
	L, Dh := states.Dim(0), c.TextDim/c.TextHeads
	h := states
	var err error
	for i, b := range m.Layerwise {
		if h, err = b.forward(h, nil, nil, nil, nil, Dh); err != nil {
			return nil, fmt.Errorf("krea2: layerwise text block %d: %w", i, err)
		}
	}
	if h, err = transposeContig(h, 1, 2); err != nil { // (L, width, layers)
		return nil, err
	}
	if h, err = m.Projector.Forward(h); err != nil {
		return nil, err
	}
	if h, err = h.Reshape(1, L, c.TextDim); err != nil {
		return nil, err
	}
	for i, b := range m.Refiner {
		if h, err = b.forward(h, nil, nil, nil, nil, Dh); err != nil {
			return nil, fmt.Errorf("krea2: text refiner block %d: %w", i, err)
		}
	}
	if h, err = m.TxtNorm.Forward(h); err != nil {
		return nil, err
	}
	return mlp(m.TxtL1, m.TxtL2, h)
}

// Forward predicts the velocity for packed latents x (1, h·w, in_channels),
// an h × w grid of patches in row order, at flow time t (the sigma, 1 =
// noise) with the context tokens of TextContext.
func (m *Krea2Transformer) Forward(x, ctx *tensor.Tensor, t float32, h, w int) (*tensor.Tensor, error) {
	c := m.Cfg
	if x.Rank() != 3 || x.Dim(0) != 1 || x.Dim(1) != h*w || x.Dim(2) != c.InChannels {
		return nil, fmt.Errorf("krea2: latents %v, want (1, %d, %d)", x.Shape(), h*w, c.InChannels)
	}
	dev, D, L := x.Device(), c.inner(), ctx.Dim(1)
	pe, err := timestepEmbedding([]float32{t * 1000}, dev)
	if err != nil {
		return nil, err
	}
	temb, err := mlp(m.TimeL1, m.TimeL2, pe) // (1, D)
	if err != nil {
		return nil, err
	}
	mod, err := ops.Gelu(temb)
	if err != nil {
		return nil, err
	}
	if mod, err = m.TimeMod.Forward(mod); err != nil {
		return nil, err
	}
	if mod, err = mod.Reshape(6, D); err != nil {
		return nil, err
	}
	img, err := m.ImgIn.Forward(x)
	if err != nil {
		return nil, err
	}
	u, err := ops.Concat([]*tensor.Tensor{ctx, img}, 1)
	if err != nil {
		return nil, err
	}
	if err := m.rope(L, h, w, dev); err != nil {
		return nil, err
	}
	run := func(i int, b *krea2Block) error {
		if u, err = b.forward(u, mod, m.ones, m.ropeCos, m.ropeSin, c.HeadDim); err != nil {
			return fmt.Errorf("krea2: block %d: %w", i, err)
		}
		return nil
	}
	if m.stream != nil {
		if err := m.stream.cache.Each(seq(c.NumLayers), run); err != nil {
			return nil, err
		}
	}
	for i, b := range m.Blocks {
		if err := run(i, b); err != nil {
			return nil, err
		}
	}
	if u, err = narrowContig(u, 1, L, h*w); err != nil {
		return nil, err
	}
	fm, err := ops.Add(temb, m.FinalTable) // (2, D)
	if err != nil {
		return nil, err
	}
	var ss [2]*tensor.Tensor
	for i := range ss {
		if ss[i], err = narrowContig(fm, 0, i, 1); err != nil {
			return nil, err
		}
		if ss[i], err = ss[i].Reshape(1, 1, D); err != nil {
			return nil, err
		}
	}
	if u, err = krea2Modulate(m.FinalNorm, u, ss[0], ss[1], m.ones); err != nil {
		return nil, err
	}
	return m.FinalLinear.Forward(u)
}

// rope builds the RoPE tables of L text tokens at (0, 0, 0) and the image
// tokens at (0, row, col); the last layout's are kept.
func (m *Krea2Transformer) rope(L, h, w int, dev device.Device) error {
	if m.ropeCos != nil && m.ropeL == L && m.ropeH == h && m.ropeW == w && m.ropeCos.Device().SameAs(dev) {
		return nil
	}
	S := L + h*w
	ids := make([]float32, S*3)
	for i := range h * w {
		ids[(L+i)*3+1], ids[(L+i)*3+2] = float32(i/w), float32(i%w)
	}
	cos, sin, err := fluxRoPETables(m.Cfg.AxesDims, m.Cfg.RopeTheta, m.Cfg.HeadDim, ids, S, dev)
	if err != nil {
		return err
	}
	m.ropeL, m.ropeH, m.ropeW, m.ropeCos, m.ropeSin = L, h, w, cos, sin
	return nil
}

// krea2Names maps the original checkpoint's names (krea/Krea-2-Turbo's
// turbo.safetensors, also under "model.diffusion_model.") to diffusers'.
var (
	krea2TopNames = [][2]string{
		{"first.", "img_in."}, {"tmlp.0.", "time_embed.linear_1."}, {"tmlp.2.", "time_embed.linear_2."},
		{"tproj.1.", "time_mod_proj."}, {"txtmlp.0.scale", "txt_in.norm.weight"},
		{"txtmlp.1.", "txt_in.linear_1."}, {"txtmlp.3.", "txt_in.linear_2."},
		{"txtfusion.", "text_fusion."}, {"blocks.", "transformer_blocks."},
		{"last.linear.", "final_layer.linear."}, {"last.norm.scale", "final_layer.norm.weight"},
		{"last.modulation.lin", "final_layer.scale_shift_table"}}
	krea2BlockNames = strings.NewReplacer(".attn.wq.", ".attn.to_q.", ".attn.wk.", ".attn.to_k.", ".attn.wv.", ".attn.to_v.",
		".attn.wo.", ".attn.to_out.0.", ".attn.gate.", ".attn.to_gate.",
		".attn.qknorm.qnorm.scale", ".attn.norm_q.weight", ".attn.qknorm.knorm.scale", ".attn.norm_k.weight",
		".mlp.", ".ff.", ".prenorm.scale", ".norm1.weight", ".postnorm.scale", ".norm2.weight", ".mod.lin", ".scale_shift_table")
)

// krea2DiffusersName is the diffusers name of an original checkpoint's
// tensor (or of a LoRA module, with a trailing "."); diffusers names are
// returned as they are.
func krea2DiffusersName(k string) string {
	for _, r := range krea2TopNames {
		if strings.HasPrefix(k, r[0]) {
			k = r[1] + k[len(r[0]):]
			break
		}
	}
	return krea2BlockNames.Replace(k)
}

// krea2FromOriginal renames an original-layout checkpoint to diffusers'
// names, as convert_krea2_transformer_checkpoint_to_diffusers does.
func krea2FromOriginal(hf map[string]*tensor.Tensor) (map[string]*tensor.Tensor, error) {
	if hf["img_in.weight"] != nil {
		return hf, nil
	}
	out := make(map[string]*tensor.Tensor, len(hf))
	for k, t := range hf {
		n := krea2DiffusersName(strings.TrimPrefix(strings.TrimPrefix(k, "model."), "diffusion_model."))
		if strings.HasSuffix(n, ".scale_shift_table") && t.Rank() == 1 {
			var err error
			if t, err = t.Reshape(6, t.NumElements()/6); err != nil {
				return nil, fmt.Errorf("%s: %w", k, err)
			}
		}
		if out[n] != nil {
			return nil, fmt.Errorf("krea2: two tensors for %s", n)
		}
		out[n] = t
	}
	return out, nil
}

// LoadKrea2Transformer loads a diffusers Krea2Transformer2DModel folder at
// F32 on dev.
func LoadKrea2Transformer(dir string, dev device.Device) (*Krea2Transformer, error) {
	return LoadKrea2TransformerOpts(dir, dev, Krea2TransformerLoadOptions{})
}

// LoadKrea2TransformerOpts is LoadKrea2Transformer with options. The
// weights may carry diffusers' names or the original checkpoint's; dir may
// also be one .safetensors file, which has the released configuration.
func LoadKrea2TransformerOpts(dir string, dev device.Device, o Krea2TransformerLoadOptions) (*Krea2Transformer, error) {
	st, err := os.Stat(dir)
	if err != nil {
		return nil, err
	}
	cfg := Krea2Config{InChannels: 64, NumLayers: 28, HeadDim: 128, NumHeads: 48, NumKVHeads: 12, IntermediateSize: 16384,
		TimestepDim: 256, TextDim: 2560, NumTextLayers: 12, TextHeads: 20, TextKVHeads: 20, TextIntermediate: 6912,
		NumLayerwise: 2, NumRefiner: 2, AxesDims: []int{32, 48, 48}, RopeTheta: 1000, NormEps: 1e-5}
	if !st.IsDir() {
		hf, _, err := safetensors.LoadFiles([]string{dir}, device.CPU())
		if err != nil {
			return nil, err
		}
		return newKrea2Transformer(cfg, hf, dev, o)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("krea2 config: %w", err)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	return newKrea2Transformer(cfg, hf, dev, o)
}

func newKrea2Transformer(cfg Krea2Config, hf map[string]*tensor.Tensor, dev device.Device, o Krea2TransformerLoadOptions) (*Krea2Transformer, error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	hf, err := krea2FromOriginal(hf)
	if err != nil {
		return nil, err
	}
	if checkpointIsQuantized(hf) {
		return nil, fmt.Errorf("krea2: ggml-quantized transformers are not supported")
	}
	s, err := newKrea2Source("krea2", hf, cfg.inner(), cfg.NormEps, dev, o.KeepFP8)
	if err != nil {
		return nil, err
	}
	D, T := cfg.inner(), cfg.TextDim
	m := &Krea2Transformer{Cfg: cfg}
	lin := func(dst **nn.Linear, name string, in, out int, bias bool) {
		if err == nil {
			*dst, err = s.linear(name, in, out, bias)
		}
	}
	norm := func(dst **nn.RMSNorm, name string, n int) {
		if err == nil {
			*dst, err = s.norm(name, n)
		}
	}
	lin(&m.ImgIn, "img_in", cfg.InChannels, D, true)
	lin(&m.TimeL1, "time_embed.linear_1", cfg.TimestepDim, D, true)
	lin(&m.TimeL2, "time_embed.linear_2", D, D, true)
	lin(&m.TimeMod, "time_mod_proj", D, 6*D, true)
	lin(&m.Projector, "text_fusion.projector", cfg.NumTextLayers, 1, false)
	norm(&m.TxtNorm, "txt_in.norm", T)
	lin(&m.TxtL1, "txt_in.linear_1", T, D, true)
	lin(&m.TxtL2, "txt_in.linear_2", D, D, true)
	norm(&m.FinalNorm, "final_layer.norm", D)
	lin(&m.FinalLinear, "final_layer.linear", D, cfg.InChannels, true)
	if err != nil {
		return nil, err
	}
	if m.FinalTable, err = s.tensor("final_layer.scale_shift_table", 2, D); err != nil {
		return nil, err
	}
	if m.ones, err = tensor.Ones(dtype.F32, []int{1}, dev); err != nil {
		return nil, err
	}
	text := func(name string, n int) (bs []*krea2Block, err error) {
		for i := range n {
			b, err := s.block(fmt.Sprintf("text_fusion.%s.%d.", name, i), T, cfg.TextHeads, cfg.TextKVHeads, cfg.TextIntermediate, false)
			if err != nil {
				return nil, err
			}
			bs = append(bs, b)
		}
		return bs, nil
	}
	if m.Layerwise, err = text("layerwise_blocks", cfg.NumLayerwise); err != nil {
		return nil, err
	}
	if m.Refiner, err = text("refiner_blocks", cfg.NumRefiner); err != nil {
		return nil, err
	}
	block := func(i int) (*krea2Block, error) {
		return s.block(fmt.Sprintf("transformer_blocks.%d.", i), D, cfg.NumHeads, cfg.NumKVHeads, cfg.IntermediateSize, true)
	}
	if o.Stream {
		slots := o.Slots
		if slots <= 0 {
			slots = 2
		}
		st := &krea2Stream{src: s}
		st.cache, err = nn.NewExpertCache(slots, func(i int) (*krea2Block, error) {
			b, err := block(i)
			if err != nil {
				return nil, err
			}
			ls := map[string]*nn.Linear{}
			b.loraLinears(fmt.Sprintf("transformer_blocks.%d.", i), ls)
			for _, u := range st.loras {
				if err := applyFluxLoRA(u.ad, u.strength, ls, dev); err != nil {
					return nil, err
				}
			}
			return b, nil
		})
		if err != nil {
			return nil, err
		}
		m.stream = st
		return m, nil
	}
	for i := range cfg.NumLayers {
		b, err := block(i)
		if err != nil {
			return nil, err
		}
		m.Blocks = append(m.Blocks, b)
	}
	return m, nil
}

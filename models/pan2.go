package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// PAN2Config is diffusers' PAN2Transformer3DModel config (IFM/PAN2).
type PAN2Config struct {
	PatchSize         []int   `json:"patch_size"`
	InChannels        int     `json:"in_channels"`
	OutChannels       int     `json:"out_channels"`
	NumHeads          int     `json:"num_attention_heads"`
	HeadDim           int     `json:"attention_head_dim"`
	NumLayers         int     `json:"num_layers"`
	NumRefinerLayers  int     `json:"num_refiner_layers"`
	MLPRatio          float64 `json:"mlp_ratio"`
	ContextMLPRatio   float64 `json:"context_mlp_ratio"`
	RefinerMLPRatio   float64 `json:"refiner_mlp_ratio"`
	TextDim           int     `json:"text_embed_dim"`
	RopeAxes          []int   `json:"rope_axes_dim"`
	RopeTheta         float64 `json:"rope_theta"`
	RopeTemporalScale float64 `json:"rope_temporal_scale"`
}

func (c PAN2Config) inner() int { return c.NumHeads * c.HeadDim }

// pan2Attn is PAN2Attention: per-head RMSNorm on q and k; the add_* half is
// the text stream of a joint block (nil in the token refiner).
type pan2Attn struct {
	Q, K, V, Out     *nn.Linear
	NormQ, NormK     *nn.RMSNorm
	AQ, AK, AV, AOut *nn.Linear
	NormAQ, NormAK   *nn.RMSNorm
}

// pan2Refiner is PAN2TokenRefinerBlock: pre-RMSNorm self-attention and a
// SwiGLU MLP over the text tokens, no biases.
type pan2Refiner struct {
	Norm1, Norm2 *nn.RMSNorm
	Attn         pan2Attn
	FFIn, FFOut  *nn.Linear
}

// pan2Block is PAN2TransformerBlock: joint attention over [video; text],
// each stream with its own projections and tanh-GELU MLP; the video stream
// modulated by the timestep (AdaLayerNormZero), the text stream by a fixed
// table.
type pan2Block struct {
	Mod        *nn.Linear     // norm1.linear: D -> 6D
	CtxTable   *tensor.Tensor // scale_shift_table_context as (1, 6, D)
	Attn       pan2Attn
	FF1, FF2   *nn.Linear
	CFF1, CFF2 *nn.Linear
}

// PAN2Transformer is PAN 2's diffusion transformer (PAN2Transformer3DModel):
// a (1, 2, 2) patch embedding of the noisy latents stacked with the
// conditioning latents and mask, a sinusoidal timestep embedding, the text
// states through an RMSNorm, a projection, the token refiner and a type
// embedding, the joint blocks with a 3-axis interleaved RoPE on the video
// tokens only (the frame axis scaled by rope_temporal_scale), then a
// timestep-modulated output norm and unpatchify.
type PAN2Transformer struct {
	Cfg            PAN2Config
	PatchEmbed     *nn.Linear // Conv3d with kernel = stride as (D, C·pt·ph·pw)
	TimeL1, TimeL2 *nn.Linear
	CtxNorm        *nn.RMSNorm
	CtxProj        *nn.Linear
	Refiner        []*pan2Refiner
	CtxType        *tensor.Tensor // (1, 1, D)
	Blocks         []*pan2Block
	OutMod         *nn.Linear // norm_out.linear: D -> 2D (scale, shift)
	ProjOut        *nn.Linear
	ones, zeros    *tensor.Tensor
	rope           *wanRoPE
}

// ReadPAN2Config reads dir/config.json and checks what is supported.
func ReadPAN2Config(dir string) (PAN2Config, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return PAN2Config{}, err
	}
	var c PAN2Config
	if err := json.Unmarshal(raw, &c); err != nil {
		return PAN2Config{}, fmt.Errorf("pan2 config.json: %w", err)
	}
	if len(c.PatchSize) == 0 {
		c.PatchSize = []int{1, 2, 2}
	}
	if c.RopeTheta == 0 {
		c.RopeTheta = 256
	}
	if c.RopeTemporalScale == 0 {
		c.RopeTemporalScale = 16.0 / 24
	}
	sum := 0
	for _, a := range c.RopeAxes {
		sum += a
	}
	switch {
	case len(c.PatchSize) != 3 || c.PatchSize[0] != 1:
		return c, fmt.Errorf("pan2: patch_size %v not supported (1, p, p)", c.PatchSize)
	case len(c.RopeAxes) != 3 || sum != c.HeadDim:
		return c, fmt.Errorf("pan2: rope_axes_dim %v does not split the head dim %d", c.RopeAxes, c.HeadDim)
	case c.NumHeads < 1 || c.InChannels < 1 || c.OutChannels < 1 || c.TextDim < 1:
		return c, fmt.Errorf("pan2: unsupported config %+v", c)
	}
	return c, nil
}

// LoadPAN2Transformer loads a PAN2Transformer3DModel folder (config.json
// and safetensors shards). Weights are stored as nn.WeightStorage says
// (F32, or 16-bit under nn.WithWeightStorage16*; FP8 and NVFP4 checkpoints
// load as in LoadWanTransformer); the timestep embedder and the modulation
// linears stay F32, as diffusers keeps them.
func LoadPAN2Transformer(dir string, dev device.Device) (*PAN2Transformer, error) {
	cfg, err := ReadPAN2Config(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	D := cfg.inner()
	wdt, mixed := nn.WeightStorage(D)
	P := cfg.PatchSize[0] * cfg.PatchSize[1] * cfg.PatchSize[2]
	var lerr error
	lin := func(name string, in, out int, bias, keep32 bool) *nn.Linear {
		if lerr != nil {
			return nil
		}
		l, e := nn.NewLinearPlaceholder(in, out, bias, dev)
		if e != nil {
			lerr = e
			return nil
		}
		w, mx := wdt, mixed
		if keep32 {
			w, mx = dtype.F32, false
		}
		if e := wanLinear(l, hf, name, dev, w, mx, false, true); e != nil {
			lerr = fmt.Errorf("%s: %w", name, e)
			return nil
		}
		return l
	}
	rms := func(name string, n int, eps float64) *nn.RMSNorm {
		if lerr != nil {
			return nil
		}
		r, e := nn.NewRMSNormWithDType(n, eps, dtype.F32, dev)
		if e == nil {
			e = copyExactCast(r.Weight, hf, name+".weight")
		}
		if e != nil {
			lerr = fmt.Errorf("%s: %w", name, e)
		}
		return r
	}
	vec := func(name string, shape ...int) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, e := tensor.Zeros(dtype.F32, shape, dev)
		if e == nil {
			if src, ok := hf[name]; ok && src.NumElements() == t.NumElements() {
				if hf[name], e = src.Reshape(shape...); e == nil {
					e = copyExactCast(t, hf, name)
				}
			} else {
				e = fmt.Errorf("missing or mis-sized tensor %q", name)
			}
		}
		if e != nil {
			lerr = e
		}
		return t
	}
	if w, ok := hf["x_embedder.weight"]; ok && w.Rank() > 2 {
		if hf["x_embedder.weight"], err = w.Reshape(w.Dim(0), w.NumElements()/w.Dim(0)); err != nil {
			return nil, err
		}
	}
	m := &PAN2Transformer{Cfg: cfg}
	m.PatchEmbed = lin("x_embedder", cfg.InChannels*P, D, true, false)
	m.TimeL1 = lin("time_embedder.linear_1", 256, D, true, true)
	m.TimeL2 = lin("time_embedder.linear_2", D, D, true, true)
	m.CtxNorm = rms("context_embedder.0", cfg.TextDim, 1e-5)
	m.CtxProj = lin("context_embedder.1", cfg.TextDim, D, true, false)
	attn := func(p string, bias, joint bool, eps float64) pan2Attn {
		a := pan2Attn{
			Q: lin(p+"to_q", D, D, bias, false), K: lin(p+"to_k", D, D, bias, false), V: lin(p+"to_v", D, D, bias, false),
			Out:   lin(p+"to_out.0", D, D, bias, false),
			NormQ: rms(p+"norm_q", cfg.HeadDim, eps), NormK: rms(p+"norm_k", cfg.HeadDim, eps),
		}
		if joint {
			a.AQ, a.AK, a.AV = lin(p+"add_q_proj", D, D, bias, false), lin(p+"add_k_proj", D, D, bias, false), lin(p+"add_v_proj", D, D, bias, false)
			a.AOut = lin(p+"to_add_out", D, D, bias, false)
			a.NormAQ, a.NormAK = rms(p+"norm_added_q", cfg.HeadDim, eps), rms(p+"norm_added_k", cfg.HeadDim, eps)
		}
		return a
	}
	rIn := int(float64(D) * cfg.RefinerMLPRatio)
	for i := range cfg.NumRefinerLayers {
		p := fmt.Sprintf("context_refiner.%d.", i)
		m.Refiner = append(m.Refiner, &pan2Refiner{
			Norm1: rms(p+"norm1", D, 1e-5), Norm2: rms(p+"norm2", D, 1e-5),
			Attn: attn(p+"attn.", false, false, 1e-5),
			FFIn: lin(p+"ff.net.0.proj", D, 2*rIn, false, false), FFOut: lin(p+"ff.net.2", rIn, D, false, false),
		})
	}
	m.CtxType = vec("context_type_embedding", 1, 1, D)
	fIn, cIn := int(float64(D)*cfg.MLPRatio), int(float64(D)*cfg.ContextMLPRatio)
	for i := range cfg.NumLayers {
		p := fmt.Sprintf("transformer_blocks.%d.", i)
		m.Blocks = append(m.Blocks, &pan2Block{
			Mod:      lin(p+"norm1.linear", D, 6*D, true, true),
			CtxTable: vec(p+"scale_shift_table_context", 1, 6, D),
			Attn:     attn(p+"attn.", true, true, 1e-6),
			FF1:      lin(p+"ff.net.0.proj", D, fIn, true, false), FF2: lin(p+"ff.net.2", fIn, D, true, false),
			CFF1: lin(p+"ff_context.net.0.proj", D, cIn, true, false), CFF2: lin(p+"ff_context.net.2", cIn, D, true, false),
		})
	}
	m.OutMod = lin("norm_out.linear", D, 2*D, true, true)
	m.ProjOut = lin("proj_out", D, cfg.OutChannels*P, true, false)
	if lerr != nil {
		return nil, fmt.Errorf("LoadPAN2Transformer: %w", lerr)
	}
	if m.ones, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	if m.zeros, err = tensor.Zeros(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// ropeTables are PAN2RotaryPosEmbed's cos / sin (1, f·h·w, 1, Dh): frame
// positions times rope_temporal_scale, rows, columns.
func (m *PAN2Transformer) ropeTables(f, h, w int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	if r := m.rope; r != nil && r.f == f && r.h == h && r.w == w && r.dev.SameAs(dev) {
		return r.cos, r.sin, nil
	}
	S := f * h * w
	ts := float32(m.Cfg.RopeTemporalScale)
	ids := make([]float32, 0, 3*S)
	for i := range f {
		for j := range h {
			for k := range w {
				ids = append(ids, float32(i)*ts, float32(j), float32(k))
			}
		}
	}
	cos, sin, err := fluxRoPETables(m.Cfg.RopeAxes, m.Cfg.RopeTheta, m.Cfg.HeadDim, ids, S, dev)
	if err != nil {
		return nil, nil, err
	}
	m.rope = &wanRoPE{f: f, h: h, w: w, dev: dev, cos: cos, sin: sin}
	return cos, sin, nil
}

// heads runs l and the per-head RMSNorm n on x (1, S, D): (1, S, H, Dh).
func (m *PAN2Transformer) heads(l *nn.Linear, n *nn.RMSNorm, x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := l.Forward(x)
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(x.Dim(0), x.Dim(1), m.Cfg.NumHeads, m.Cfg.HeadDim); err != nil {
		return nil, err
	}
	if n == nil {
		return y, nil
	}
	return n.Forward(y)
}

// selfAttn is the token refiner's attention (no RoPE).
func (m *PAN2Transformer) selfAttn(a *pan2Attn, x *tensor.Tensor) (*tensor.Tensor, error) {
	q, err := m.heads(a.Q, a.NormQ, x)
	if err != nil {
		return nil, err
	}
	k, err := m.heads(a.K, a.NormK, x)
	if err != nil {
		return nil, err
	}
	v, err := m.heads(a.V, nil, x)
	if err != nil {
		return nil, err
	}
	o, err := attendRotated(q, k, v, a.Q.Mixed16)
	if err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}

// joint is the joint attention over [video; text]: RoPE on the video
// queries and keys only.
func (m *PAN2Transformer) joint(a *pan2Attn, x, c, cos, sin *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	S := x.Dim(1)
	part := func(l *nn.Linear, n *nn.RMSNorm, in *tensor.Tensor, rope bool) (*tensor.Tensor, error) {
		y, err := m.heads(l, n, in)
		if err != nil || !rope {
			return y, err
		}
		return applyFluxRoPE(y, cos, sin)
	}
	var qkv [3]*tensor.Tensor
	for i, p := range [3][4]any{{a.Q, a.NormQ, a.AQ, a.NormAQ}, {a.K, a.NormK, a.AK, a.NormAK}, {a.V, (*nn.RMSNorm)(nil), a.AV, (*nn.RMSNorm)(nil)}} {
		xv, err := part(p[0].(*nn.Linear), p[1].(*nn.RMSNorm), x, i < 2)
		if err != nil {
			return nil, nil, err
		}
		cv, err := part(p[2].(*nn.Linear), p[3].(*nn.RMSNorm), c, false)
		if err != nil {
			return nil, nil, err
		}
		if qkv[i], err = ops.Concat([]*tensor.Tensor{xv, cv}, 1); err != nil {
			return nil, nil, err
		}
	}
	o, err := attendRotated(qkv[0], qkv[1], qkv[2], a.Q.Mixed16)
	if err != nil {
		return nil, nil, err
	}
	ox, err := narrowContig(o, 1, 0, S)
	if err != nil {
		return nil, nil, err
	}
	oc, err := narrowContig(o, 1, S, o.Dim(1)-S)
	if err != nil {
		return nil, nil, err
	}
	if ox, err = a.Out.Forward(ox); err != nil {
		return nil, nil, err
	}
	if oc, err = a.AOut.Forward(oc); err != nil {
		return nil, nil, err
	}
	return ox, oc, nil
}

// modNorm is LayerNorm(x) (no affine, eps 1e-6) · (1 + scale) + shift.
func (m *PAN2Transformer) modNorm(x, shift, scale *tensor.Tensor) (*tensor.Tensor, error) {
	n, err := ops.LayerNorm(x, m.ones, m.zeros, 1e-6)
	if err != nil {
		return nil, err
	}
	s1, err := ops.Add(scale, m.ones)
	if err != nil {
		return nil, err
	}
	if n, err = ops.Mul(n, s1); err != nil {
		return nil, err
	}
	return ops.Add(n, shift)
}

// gated is x + gate · y.
func gated(x, gate, y *tensor.Tensor) (*tensor.Tensor, error) {
	g, err := ops.Mul(y, gate)
	if err != nil {
		return nil, err
	}
	return ops.Add(x, g)
}

// chunks6 splits t (1, 6, D) into six (1, 1, D) tensors.
func chunks(t *tensor.Tensor, n int) ([]*tensor.Tensor, error) {
	out := make([]*tensor.Tensor, n)
	for i := range n {
		var err error
		if out[i], err = narrowContig(t, 1, i, 1); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func pan2MLP(l1, l2 *nn.Linear, x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := l1.Forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Gelu(h); err != nil {
		return nil, err
	}
	return l2.Forward(h)
}

func (m *PAN2Transformer) refine(r *pan2Refiner, c *tensor.Tensor) (*tensor.Tensor, error) {
	n, err := r.Norm1.Forward(c)
	if err != nil {
		return nil, err
	}
	a, err := m.selfAttn(&r.Attn, n)
	if err != nil {
		return nil, err
	}
	if c, err = ops.Add(c, a); err != nil {
		return nil, err
	}
	if n, err = r.Norm2.Forward(c); err != nil {
		return nil, err
	}
	h, err := r.FFIn.Forward(n)
	if err != nil {
		return nil, err
	}
	half := h.Dim(2) / 2
	val, err := narrowContig(h, 2, 0, half)
	if err != nil {
		return nil, err
	}
	gate, err := narrowContig(h, 2, half, half)
	if err != nil {
		return nil, err
	}
	if gate, err = ops.SiLU(gate); err != nil {
		return nil, err
	}
	if h, err = ops.Mul(val, gate); err != nil {
		return nil, err
	}
	if h, err = r.FFOut.Forward(h); err != nil {
		return nil, err
	}
	return ops.Add(c, h)
}

func (m *PAN2Transformer) block(b *pan2Block, x, c, st, cos, sin *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	mod, err := b.Mod.Forward(st)
	if err != nil {
		return nil, nil, err
	}
	if mod, err = mod.Reshape(1, 6, m.Cfg.inner()); err != nil {
		return nil, nil, err
	}
	v, err := chunks(mod, 6) // shift, scale, gate (attention); shift, scale, gate (MLP)
	if err != nil {
		return nil, nil, err
	}
	t, err := chunks(b.CtxTable, 6)
	if err != nil {
		return nil, nil, err
	}
	nx, err := m.modNorm(x, v[0], v[1])
	if err != nil {
		return nil, nil, err
	}
	nc, err := m.modNorm(c, t[0], t[1])
	if err != nil {
		return nil, nil, err
	}
	ax, ac, err := m.joint(&b.Attn, nx, nc, cos, sin)
	if err != nil {
		return nil, nil, err
	}
	if x, err = gated(x, v[2], ax); err != nil {
		return nil, nil, err
	}
	if c, err = gated(c, t[2], ac); err != nil {
		return nil, nil, err
	}
	if nx, err = m.modNorm(x, v[3], v[4]); err != nil {
		return nil, nil, err
	}
	if nc, err = m.modNorm(c, t[3], t[4]); err != nil {
		return nil, nil, err
	}
	fx, err := pan2MLP(b.FF1, b.FF2, nx)
	if err != nil {
		return nil, nil, err
	}
	fc, err := pan2MLP(b.CFF1, b.CFF2, nc)
	if err != nil {
		return nil, nil, err
	}
	if x, err = gated(x, v[5], fx); err != nil {
		return nil, nil, err
	}
	if c, err = gated(c, t[5], fc); err != nil {
		return nil, nil, err
	}
	return x, c, nil
}

// pan2Patchify turns latents (1, C, F, H, W) into tokens (1, F·h·w, C·ph·pw)
// in (frame, row, column) order with features in Conv3d weight order.
func pan2Patchify(x *tensor.Tensor, ph, pw int) (*tensor.Tensor, int, int, error) {
	C, F, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	if H%ph != 0 || W%pw != 0 {
		return nil, 0, 0, fmt.Errorf("pan2: latent %d x %d not divisible by the patch %d x %d", H, W, ph, pw)
	}
	h, w := H/ph, W/pw
	e, err := x.Contiguous()
	if err != nil {
		return nil, 0, 0, err
	}
	if e, err = e.Reshape(C, F, h, ph, w, pw); err != nil {
		return nil, 0, 0, err
	}
	if e, err = permuteContig(e, 1, 2, 4, 0, 3, 5); err != nil {
		return nil, 0, 0, err
	}
	e, err = e.Reshape(1, F*h*w, C*ph*pw)
	return e, h, w, err
}

// Forward predicts the velocity (1, out_channels, F, H, W) in F32 for x (1,
// in_channels, F, H, W): the noisy latents, the conditioning latents and the
// conditioning mask stacked on channels; t is the timestep in [0, 1000] and
// ctx (1, L, text_embed_dim) the text encoder's states.
func (m *PAN2Transformer) Forward(x *tensor.Tensor, t float32, ctx *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 5 || x.Dim(0) != 1 || x.Dim(1) != m.Cfg.InChannels {
		return nil, fmt.Errorf("pan2: input %v, want (1, %d, F, H, W)", x.Shape(), m.Cfg.InChannels)
	}
	if ctx.Rank() != 3 || ctx.Dim(0) != 1 || ctx.Dim(2) != m.Cfg.TextDim {
		return nil, fmt.Errorf("pan2: text states %v, want (1, L, %d)", ctx.Shape(), m.Cfg.TextDim)
	}
	dev := m.ones.Device()
	F := x.Dim(2)
	ph, pw := m.Cfg.PatchSize[1], m.Cfg.PatchSize[2]
	var err error
	if x, err = toF32Dev(x, dev); err != nil {
		return nil, err
	}
	if ctx, err = toF32Dev(ctx, dev); err != nil {
		return nil, err
	}
	tok, h, w, err := pan2Patchify(x, ph, pw)
	if err != nil {
		return nil, err
	}
	cos, sin, err := m.ropeTables(F, h, w, dev)
	if err != nil {
		return nil, err
	}
	hx, err := m.PatchEmbed.Forward(tok)
	if err != nil {
		return nil, err
	}
	te, err := wanTimestepEmbedding([]float32{t}, 256, dev)
	if err != nil {
		return nil, err
	}
	if te, err = m.TimeL1.Forward(te); err != nil {
		return nil, err
	}
	if te, err = ops.SiLU(te); err != nil {
		return nil, err
	}
	if te, err = m.TimeL2.Forward(te); err != nil {
		return nil, err
	}
	st, err := ops.SiLU(te) // the modulations' input
	if err != nil {
		return nil, err
	}
	c, err := m.CtxNorm.Forward(ctx)
	if err != nil {
		return nil, err
	}
	if c, err = m.CtxProj.Forward(c); err != nil {
		return nil, err
	}
	for i, r := range m.Refiner {
		if c, err = m.refine(r, c); err != nil {
			return nil, fmt.Errorf("pan2 refiner %d: %w", i, err)
		}
	}
	if c, err = ops.Add(c, m.CtxType); err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		if hx, c, err = m.block(b, hx, c, st, cos, sin); err != nil {
			return nil, fmt.Errorf("pan2 block %d: %w", i, err)
		}
	}
	om, err := m.OutMod.Forward(st)
	if err != nil {
		return nil, err
	}
	if om, err = om.Reshape(1, 2, m.Cfg.inner()); err != nil {
		return nil, err
	}
	o, err := chunks(om, 2) // scale, shift
	if err != nil {
		return nil, err
	}
	if hx, err = m.modNorm(hx, o[1], o[0]); err != nil {
		return nil, err
	}
	if hx, err = m.ProjOut.Forward(hx); err != nil {
		return nil, err
	}
	// (F, h, w, C, ph, pw) -> (C, F, h, ph, w, pw)
	C := m.Cfg.OutChannels
	if hx, err = hx.Reshape(F, h, w, C, ph, pw); err != nil {
		return nil, err
	}
	if hx, err = permuteContig(hx, 3, 0, 1, 4, 2, 5); err != nil {
		return nil, err
	}
	return hx.Reshape(1, C, F, h*ph, w*pw)
}

// toF32Dev returns x in F32 on dev.
func toF32Dev(x *tensor.Tensor, dev device.Device) (*tensor.Tensor, error) {
	var err error
	if !x.Device().SameAs(dev) {
		if x, err = x.To(dev); err != nil {
			return nil, err
		}
	}
	if x.DType() != dtype.F32 {
		return ops.Cast(x, dtype.F32)
	}
	return x, nil
}

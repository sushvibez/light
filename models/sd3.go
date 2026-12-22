package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// SD3Config is diffusers' SD3Transformer2DModel config (SD3 / SD3.5
// MMDiT; SD3.5 Medium's MMDiT-X adds dual_attention_layers).
type SD3Config struct {
	SampleSize      int    `json:"sample_size"`
	PatchSize       int    `json:"patch_size"`
	InChannels      int    `json:"in_channels"`
	NumLayers       int    `json:"num_layers"`
	HeadDim         int    `json:"attention_head_dim"`
	NumHeads        int    `json:"num_attention_heads"`
	JointDim        int    `json:"joint_attention_dim"`
	CaptionDim      int    `json:"caption_projection_dim"`
	PooledDim       int    `json:"pooled_projection_dim"`
	OutChannels     int    `json:"out_channels"`
	PosEmbedMaxSize int    `json:"pos_embed_max_size"`
	QKNorm          string `json:"qk_norm"` // "", "rms_norm"
	DualLayers      []int  `json:"dual_attention_layers"`
}

func (c SD3Config) inner() int { return c.NumHeads * c.HeadDim }

// SD3ConfigAt reads a transformer folder's config.json.
func SD3ConfigAt(dir string) (SD3Config, error) {
	c := SD3Config{SampleSize: 128, PatchSize: 2, InChannels: 16, NumLayers: 18, HeadDim: 64, NumHeads: 18,
		JointDim: 4096, CaptionDim: 1152, PooledDim: 2048, OutChannels: 16, PosEmbedMaxSize: 96}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("sd3 transformer config: %w", err)
	}
	if c.QKNorm != "" && c.QKNorm != "rms_norm" {
		return c, fmt.Errorf("sd3: qk_norm %q not supported (rms_norm or none)", c.QKNorm)
	}
	if c.CaptionDim != c.inner() {
		return c, fmt.Errorf("sd3: caption_projection_dim %d differs from the inner dim %d", c.CaptionDim, c.inner())
	}
	if c.PosEmbedMaxSize == 0 {
		return c, fmt.Errorf("sd3: a transformer without pos_embed_max_size is not supported")
	}
	return c, nil
}

// SD3Transformer is SD3Transformer2DModel: a patch embedding with a
// cropped 2-D sin-cos position table, timestep + pooled-text conditioning,
// joint (MMDiT) blocks over [image, text] tokens, the last of which only
// updates the image stream, and an AdaLN output head.
type SD3Transformer struct {
	Cfg              SD3Config
	Patch            *nn.Linear     // pos_embed.proj (a stride-p conv as a linear over C·p·p)
	PosTable         *tensor.Tensor // pos_embed.pos_embed as (max, max, D) on the host, in the checkpoint's dtype
	TimeL1, TimeL2   *nn.Linear     // time_text_embed.timestep_embedder
	TextL1, TextL2   *nn.Linear     // time_text_embed.text_embedder
	ContextEmbed     *nn.Linear     // context_embedder
	Blocks           []*sd3Block    // transformer_blocks
	NormOut, ProjOut *nn.Linear     // norm_out.linear (scale, shift), proj_out
	ones, zeros      *tensor.Tensor // LayerNorm without affine
	posCache         map[[2]int]*tensor.Tensor
	posCacheDev      device.Device
}

type sd3Block struct {
	Norm1, Norm1Ctx *nn.Linear // AdaLayerNormZero(X) / context: AdaLayerNormZero or Continuous
	Img, Ctx        fluxAttn
	Out, CtxOut     *nn.Linear // attn.to_out.0, attn.to_add_out (nil: context pre-only)
	Attn2           *fluxAttn  // MMDiT-X second (image-only) attention
	Out2            *nn.Linear
	FF1, FF2        *nn.Linear
	CtxFF1, CtxFF2  *nn.Linear // nil: context pre-only
	dual, preOnly   bool
}

// SD3Inputs are one transformer call's inputs (B images).
type SD3Inputs struct {
	Latents  *tensor.Tensor // (B, C, h, w)
	Text     *tensor.Tensor // (B, S, joint_attention_dim)
	Pooled   *tensor.Tensor // (B, pooled_projection_dim)
	Timestep []float32      // B values in [0, 1000]
	// SkipLayers are blocks to skip (skip-layer guidance).
	SkipLayers []int
}

// LoadSD3Transformer loads an SD3Transformer2DModel folder. Matmul weights
// follow nn's weight storage (WithWeightStorage16).
func LoadSD3Transformer(dir string, dev device.Device) (*SD3Transformer, error) {
	cfg, err := SD3ConfigAt(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	D, p := cfg.inner(), cfg.PatchSize
	var berr error
	lin := func(in, out int) *nn.Linear {
		if berr != nil {
			return nil
		}
		var l *nn.Linear
		l, berr = nn.NewLinearEmpty(in, out, true, dtype.F32, dev)
		return l
	}
	rms := func() *nn.RMSNorm {
		if berr != nil || cfg.QKNorm == "" {
			return nil
		}
		var n *nn.RMSNorm
		n, berr = nn.NewRMSNormWithDType(cfg.HeadDim, 1e-6, dtype.F32, dev)
		return n
	}
	attn := func() fluxAttn { return fluxAttn{Q: lin(D, D), K: lin(D, D), V: lin(D, D), NormQ: rms(), NormK: rms()} }
	m := &SD3Transformer{Cfg: cfg,
		Patch: lin(cfg.InChannels*p*p, D), TimeL1: lin(256, D), TimeL2: lin(D, D),
		TextL1: lin(cfg.PooledDim, D), TextL2: lin(D, D), ContextEmbed: lin(cfg.JointDim, D),
		NormOut: lin(D, 2*D), ProjOut: lin(D, p*p*cfg.OutChannels)}
	for i := range cfg.NumLayers {
		b := &sd3Block{dual: slices.Contains(cfg.DualLayers, i), preOnly: i == cfg.NumLayers-1}
		n1 := 6
		if b.dual {
			n1 = 9
		}
		b.Norm1, b.Img, b.Ctx, b.Out = lin(D, n1*D), attn(), attn(), lin(D, D)
		b.FF1, b.FF2 = lin(D, 4*D), lin(4*D, D)
		if b.preOnly {
			b.Norm1Ctx = lin(D, 2*D)
		} else {
			b.Norm1Ctx, b.CtxOut, b.CtxFF1, b.CtxFF2 = lin(D, 6*D), lin(D, D), lin(D, 4*D), lin(4*D, D)
		}
		if b.dual {
			a := attn()
			b.Attn2, b.Out2 = &a, lin(D, D)
		}
		m.Blocks = append(m.Blocks, b)
	}
	if berr != nil {
		return nil, berr
	}
	// The patch conv (D, C, p, p) is a linear over the (C, p, p) patch.
	if w, ok := hf["pos_embed.proj.weight"]; ok {
		if hf["pos_embed.proj.weight"], err = w.Reshape(D, cfg.InChannels*p*p); err != nil {
			return nil, err
		}
	}
	var lerr error
	ld := func(l *nn.Linear, name string) {
		if lerr == nil && l != nil {
			lerr = loadFluxLinear(l, hf, name, dev, false)
		}
	}
	nm := func(n *nn.RMSNorm, name string) {
		if lerr == nil && n != nil {
			lerr = copyExactCast(n.Weight, hf, name+".weight")
		}
	}
	ld(m.Patch, "pos_embed.proj")
	ld(m.TimeL1, "time_text_embed.timestep_embedder.linear_1")
	ld(m.TimeL2, "time_text_embed.timestep_embedder.linear_2")
	ld(m.TextL1, "time_text_embed.text_embedder.linear_1")
	ld(m.TextL2, "time_text_embed.text_embedder.linear_2")
	ld(m.ContextEmbed, "context_embedder")
	ld(m.NormOut, "norm_out.linear")
	ld(m.ProjOut, "proj_out")
	for i, b := range m.Blocks {
		pf := fmt.Sprintf("transformer_blocks.%d.", i)
		ld(b.Norm1, pf+"norm1.linear")
		ld(b.Norm1Ctx, pf+"norm1_context.linear")
		ld(b.Img.Q, pf+"attn.to_q")
		ld(b.Img.K, pf+"attn.to_k")
		ld(b.Img.V, pf+"attn.to_v")
		nm(b.Img.NormQ, pf+"attn.norm_q")
		nm(b.Img.NormK, pf+"attn.norm_k")
		ld(b.Ctx.Q, pf+"attn.add_q_proj")
		ld(b.Ctx.K, pf+"attn.add_k_proj")
		ld(b.Ctx.V, pf+"attn.add_v_proj")
		nm(b.Ctx.NormQ, pf+"attn.norm_added_q")
		nm(b.Ctx.NormK, pf+"attn.norm_added_k")
		ld(b.Out, pf+"attn.to_out.0")
		ld(b.CtxOut, pf+"attn.to_add_out")
		ld(b.FF1, pf+"ff.net.0.proj")
		ld(b.FF2, pf+"ff.net.2")
		ld(b.CtxFF1, pf+"ff_context.net.0.proj")
		ld(b.CtxFF2, pf+"ff_context.net.2")
		if b.Attn2 != nil {
			ld(b.Attn2.Q, pf+"attn2.to_q")
			ld(b.Attn2.K, pf+"attn2.to_k")
			ld(b.Attn2.V, pf+"attn2.to_v")
			nm(b.Attn2.NormQ, pf+"attn2.norm_q")
			nm(b.Attn2.NormK, pf+"attn2.norm_k")
			ld(b.Out2, pf+"attn2.to_out.0")
		}
	}
	if lerr != nil {
		return nil, fmt.Errorf("LoadSD3Transformer: %w", lerr)
	}
	pt, ok := hf["pos_embed.pos_embed"]
	if !ok {
		return nil, fmt.Errorf("LoadSD3Transformer: missing pos_embed.pos_embed")
	}
	if pt.NumElements() != cfg.PosEmbedMaxSize*cfg.PosEmbedMaxSize*D {
		return nil, fmt.Errorf("LoadSD3Transformer: pos_embed %v, want (1, %d, %d)", pt.Shape(), cfg.PosEmbedMaxSize*cfg.PosEmbedMaxSize, D)
	}
	// Kept as loaded (SD3.5 Medium's 384² table is 450 MB at 16 bits):
	// pos crops and widens the part an image size needs.
	if m.PosTable, err = pt.Reshape(cfg.PosEmbedMaxSize, cfg.PosEmbedMaxSize, D); err != nil {
		return nil, err
	}
	if m.ones, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	if m.zeros, err = tensor.Zeros(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// pos is the centre crop of the position table for an hp × wp patch grid
// (PatchEmbed.cropped_pos_embed), (1, hp·wp, D) on dev.
func (m *SD3Transformer) pos(hp, wp int, dev device.Device) (*tensor.Tensor, error) {
	mx, D := m.Cfg.PosEmbedMaxSize, m.Cfg.inner()
	if hp > mx || wp > mx {
		return nil, fmt.Errorf("sd3: %d × %d patches exceed pos_embed_max_size %d (image too large)", hp, wp, mx)
	}
	if m.posCacheDev != dev {
		m.posCache, m.posCacheDev = map[[2]int]*tensor.Tensor{}, dev
	}
	if t := m.posCache[[2]int{hp, wp}]; t != nil {
		return t, nil
	}
	top, left := (mx-hp)/2, (mx-wp)/2
	t, err := m.PosTable.Narrow(0, top, hp)
	if err != nil {
		return nil, err
	}
	if t, err = t.Narrow(1, left, wp); err != nil {
		return nil, err
	}
	if t, err = t.Contiguous(); err != nil {
		return nil, err
	}
	if t, err = ops.Cast(t, dtype.F32); err != nil {
		return nil, err
	}
	if t, err = t.Reshape(1, hp*wp, D); err != nil {
		return nil, err
	}
	if t, err = t.To(dev); err != nil {
		return nil, err
	}
	m.posCache[[2]int{hp, wp}] = t
	return t, nil
}

// modulate is LayerNorm(x) (no affine, eps 1e-6) · (1 + scale) + shift.
func (m *SD3Transformer) modulate(x, shift, scale *tensor.Tensor) (*tensor.Tensor, error) {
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

// sdpa is softmax(q·kᵀ/√Dh)·v over (B, S, H, Dh) inputs → (B, S, H·Dh).
func sdpa(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	B, S, H, Dh := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	var err error
	t := [3]*tensor.Tensor{q, k, v}
	for i := range t {
		if t[i], err = t[i].Permute(0, 2, 1, 3); err != nil {
			return nil, err
		}
		if t[i], err = t[i].Contiguous(); err != nil {
			return nil, err
		}
	}
	o, err := nn.SDPA(t[0], t[1], t[2], nil)
	if err != nil {
		return nil, err
	}
	if o, err = o.Permute(0, 2, 1, 3); err != nil {
		return nil, err
	}
	if o, err = o.Contiguous(); err != nil {
		return nil, err
	}
	return o.Reshape(B, S, H*Dh)
}

// Forward predicts the flow velocity (B, C, h, w) for the latents.
func (m *SD3Transformer) Forward(in SD3Inputs) (*tensor.Tensor, error) {
	cfg := m.Cfg
	x0 := in.Latents
	dev := x0.Device()
	B, C, h, w := x0.Dim(0), x0.Dim(1), x0.Dim(2), x0.Dim(3)
	p := cfg.PatchSize
	if C != cfg.InChannels || h%p != 0 || w%p != 0 {
		return nil, fmt.Errorf("sd3: latents %v, want (B, %d, h, w) with h, w multiples of %d", x0.Shape(), cfg.InChannels, p)
	}
	hp, wp := h/p, w/p
	N := hp * wp
	x, err := x0.Reshape(B, C, hp, p, wp, p)
	if err != nil {
		return nil, err
	}
	if x, err = x.Permute(0, 2, 4, 1, 3, 5); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	if x, err = x.Reshape(B, N, C*p*p); err != nil {
		return nil, err
	}
	if x, err = m.Patch.Forward(x); err != nil {
		return nil, err
	}
	pos, err := m.pos(hp, wp, dev)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, pos); err != nil {
		return nil, err
	}
	// temb = timestep MLP(sinusoid(t)) + text MLP(pooled)
	te, err := timestepEmbedding(in.Timestep, dev)
	if err != nil {
		return nil, err
	}
	temb, err := mlpSiLU(m.TimeL1, m.TimeL2, te)
	if err != nil {
		return nil, err
	}
	pe, err := mlpSiLU(m.TextL1, m.TextL2, in.Pooled)
	if err != nil {
		return nil, err
	}
	if temb, err = ops.Add(temb, pe); err != nil {
		return nil, err
	}
	stemb, err := ops.SiLU(temb)
	if err != nil {
		return nil, err
	}
	ctx, err := m.ContextEmbed.Forward(in.Text)
	if err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		if slices.Contains(in.SkipLayers, i) {
			continue
		}
		if x, ctx, err = m.block(b, x, ctx, stemb); err != nil {
			return nil, fmt.Errorf("sd3: block %d: %w", i, err)
		}
	}
	mod, err := modulation(m.NormOut, stemb, 2) // scale, shift
	if err != nil {
		return nil, err
	}
	if x, err = m.modulate(x, mod[1], mod[0]); err != nil {
		return nil, err
	}
	if x, err = m.ProjOut.Forward(x); err != nil {
		return nil, err
	}
	oc := cfg.OutChannels
	if x, err = x.Reshape(B, hp, wp, p, p, oc); err != nil {
		return nil, err
	}
	if x, err = x.Permute(0, 5, 1, 3, 2, 4); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return x.Reshape(B, oc, h, w)
}

// block is JointTransformerBlock (with MMDiT-X's second attention when
// dual; a context-pre-only block returns ctx unchanged).
func (m *SD3Transformer) block(b *sd3Block, x, ctx, stemb *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.HeadDim
	n1 := 6
	if b.dual {
		n1 = 9
	}
	mi, err := modulation(b.Norm1, stemb, n1) // shift, scale, gate (attn); shift, scale, gate (mlp); [attn2]
	if err != nil {
		return nil, nil, err
	}
	nx, err := m.modulate(x, mi[0], mi[1])
	if err != nil {
		return nil, nil, err
	}
	var nx2 *tensor.Tensor // MMDiT-X: the second attention's input, from the block input
	if b.dual {
		if nx2, err = m.modulate(x, mi[6], mi[7]); err != nil {
			return nil, nil, err
		}
	}
	var mc []*tensor.Tensor
	var nc *tensor.Tensor
	if b.preOnly {
		if mc, err = modulation(b.Norm1Ctx, stemb, 2); err != nil { // scale, shift
			return nil, nil, err
		}
		nc, err = m.modulate(ctx, mc[1], mc[0])
	} else {
		if mc, err = modulation(b.Norm1Ctx, stemb, 6); err != nil {
			return nil, nil, err
		}
		nc, err = m.modulate(ctx, mc[0], mc[1])
	}
	if err != nil {
		return nil, nil, err
	}
	qi, ki, vi, err := b.Img.qkv(nx, H, Dh)
	if err != nil {
		return nil, nil, err
	}
	qc, kc, vc, err := b.Ctx.qkv(nc, H, Dh)
	if err != nil {
		return nil, nil, err
	}
	cat := func(i, c *tensor.Tensor) (*tensor.Tensor, error) { return ops.Concat([]*tensor.Tensor{i, c}, 1) }
	q, err := cat(qi, qc)
	if err != nil {
		return nil, nil, err
	}
	k, err := cat(ki, kc)
	if err != nil {
		return nil, nil, err
	}
	v, err := cat(vi, vc)
	if err != nil {
		return nil, nil, err
	}
	o, err := sdpa(q, k, v)
	if err != nil {
		return nil, nil, err
	}
	N := x.Dim(1)
	oi, err := o.Narrow(1, 0, N)
	if err != nil {
		return nil, nil, err
	}
	if oi, err = b.Out.Forward(oi); err != nil {
		return nil, nil, err
	}
	if x, err = gateAdd(x, mi[2], oi); err != nil {
		return nil, nil, err
	}
	if b.dual {
		q2, k2, v2, err := b.Attn2.qkv(nx2, H, Dh)
		if err != nil {
			return nil, nil, err
		}
		o2, err := sdpa(q2, k2, v2)
		if err != nil {
			return nil, nil, err
		}
		if o2, err = b.Out2.Forward(o2); err != nil {
			return nil, nil, err
		}
		if x, err = gateAdd(x, mi[8], o2); err != nil {
			return nil, nil, err
		}
	}
	ff := func(h *tensor.Tensor, md []*tensor.Tensor, f1, f2 *nn.Linear) (*tensor.Tensor, error) {
		n, err := m.modulate(h, md[3], md[4])
		if err != nil {
			return nil, err
		}
		f, err := mlp(f1, f2, n)
		if err != nil {
			return nil, err
		}
		return gateAdd(h, md[5], f)
	}
	if x, err = ff(x, mi, b.FF1, b.FF2); err != nil {
		return nil, nil, err
	}
	if b.preOnly {
		return x, ctx, nil
	}
	oc, err := o.Narrow(1, N, o.Dim(1)-N)
	if err != nil {
		return nil, nil, err
	}
	if oc, err = b.CtxOut.Forward(oc); err != nil {
		return nil, nil, err
	}
	if ctx, err = gateAdd(ctx, mc[2], oc); err != nil {
		return nil, nil, err
	}
	if ctx, err = ff(ctx, mc, b.CtxFF1, b.CtxFF2); err != nil {
		return nil, nil, err
	}
	return x, ctx, nil
}

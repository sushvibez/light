package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// WanConfig is diffusers' WanTransformer3DModel config (Wan2.1 / Wan2.2
// text-to-video; the image branch of the I2V checkpoints is not supported).
type WanConfig struct {
	PatchSize     []int   `json:"patch_size"`
	NumHeads      int     `json:"num_attention_heads"`
	HeadDim       int     `json:"attention_head_dim"`
	InChannels    int     `json:"in_channels"`
	OutChannels   int     `json:"out_channels"`
	TextDim       int     `json:"text_dim"`
	FreqDim       int     `json:"freq_dim"`
	FFNDim        int     `json:"ffn_dim"`
	NumLayers     int     `json:"num_layers"`
	CrossAttnNorm bool    `json:"cross_attn_norm"`
	QKNorm        *string `json:"qk_norm"`
	Eps           float64 `json:"eps"`
	ImageDim      *int    `json:"image_dim"`
	AddedKVDim    *int    `json:"added_kv_proj_dim"`
	RopeMaxSeqLen int     `json:"rope_max_seq_len"`

	// HeliosTransformer3DModel, the same DiT with a memory of earlier
	// latent frames in front of the tokens (helios.go).
	RopeDim           []int `json:"rope_dim"`                    // the RoPE axes (default: ropeAxes' split)
	HistoryPatches    bool  `json:"has_multi_term_memory_patch"` // patch_short / patch_mid / patch_long
	GuidanceCrossAttn bool  `json:"guidance_cross_attn"`         // no cross-attention for the history tokens
	ZeroHistoryTime   bool  `json:"zero_history_timestep"`       // the history tokens are modulated for timestep 0
	AmplifyHistory    bool  `json:"is_amplify_history"`

	// SkyReelsV2Transformer3DModel (diffusion/skyreels.go): F64 sinusoids,
	// an fps embedding added to the modulations, and block-causal
	// self-attention over groups of latent frames.
	Class            string `json:"_class_name"`
	InjectSampleInfo bool   `json:"inject_sample_info"`
	NumFramePerBlock int    `json:"num_frame_per_block"`
}

func (c WanConfig) inner() int { return c.NumHeads * c.HeadDim }

// ropeAxes is WanRotaryPosEmbed's split of the head dim: height and width
// take 2·(Dh/6) each, the frame axis the rest.
func (c WanConfig) ropeAxes() []int {
	if len(c.RopeDim) > 0 {
		return c.RopeDim
	}
	hw := 2 * (c.HeadDim / 6)
	return []int{c.HeadDim - 2*hw, hw, hw}
}

type wanAttention struct {
	Q, K, V, Out *nn.Linear
	NormQ, NormK *nn.RMSNorm // across heads (over the inner dim)
}

type wanDiTBlock struct {
	Attn1, Attn2 wanAttention
	Norm2W       *tensor.Tensor // cross-attention LayerNorm (nil without cross_attn_norm)
	Norm2B       *tensor.Tensor
	FF1, FF2     *nn.Linear     // GELU (tanh) MLP
	Table        *tensor.Tensor // scale_shift_table (1, 6, D)
}

// WanTransformer is the Wan2.1 video DiT (diffusers' WanTransformer3DModel):
// a (1, 2, 2) patch embedding (a matmul over flattened patches), a
// sinusoidal timestep embedding projected to six per-block modulations
// added to each block's learned table, blocks of AdaLN-modulated
// self-attention (RMSNorm on q / k across heads, 3-axis interleaved RoPE
// over frame / height / width), cross-attention to the projected UMT5 states
// and a gated tanh-GELU MLP, then a shift / scale output norm and
// unpatchify.
type WanTransformer struct {
	Cfg            WanConfig
	PatchEmbed     *nn.Linear // Conv3d with kernel = stride as (D, C·pt·ph·pw)
	TimeL1, TimeL2 *nn.Linear
	TimeProj       *nn.Linear // D → 6D
	TextL1, TextL2 *nn.Linear
	Blocks         []*wanDiTBlock
	OutTable       *tensor.Tensor // (1, 2, D): shift, scale
	ProjOut        *nn.Linear
	ones, zeros    *tensor.Tensor

	// Helios' history patch embeddings (nil for Wan): matmuls over patches
	// of 1x, 2x and 4x the patch size.
	PatchShort, PatchMid, PatchLong *nn.Linear
	histRope                        map[string][2]*tensor.Tensor // RoPE tables per grid and frame indices

	// SkyReels-V2's sample conditioning (inject_sample_info; nil otherwise):
	// fps_embedding (2, D), row 0 for 16 fps and 1 for any other rate, through
	// fps_projection (Linear, SiLU, Linear to 6D) onto every modulation.
	FPSEmbed     *tensor.Tensor
	FPSL1, FPSL2 *nn.Linear
	// SampleFPS is the frame rate the clip is conditioned on (0: 24, the
	// pipelines' default).
	SampleFPS int

	causalTok int // this forward's block-causal query block in tokens (0: full attention)

	stream   *wanBlockStream                   // nil: every block is in Blocks
	rope     *wanRoPE                          // the last grid's tables (the same every step)
	f32Cache map[*tensor.Tensor]*tensor.Tensor // F32 copies of 16-bit biases for the fused path
}

type wanRoPE struct {
	f, h, w  int
	dev      device.Device
	cos, sin *tensor.Tensor
}

// NewWanTransformer allocates an uninitialised F32 model (16-bit weight
// storage under nn.WithWeightStorage16).
func NewWanTransformer(cfg WanConfig, dev device.Device) (*WanTransformer, error) {
	return newWanTransformer(cfg, dev, true, -1)
}

// wanDefaults fills the config's defaults and checks what is supported.
func wanDefaults(cfg *WanConfig) error {
	if len(cfg.PatchSize) == 0 {
		cfg.PatchSize = []int{1, 2, 2}
	}
	if cfg.OutChannels == 0 {
		cfg.OutChannels = cfg.InChannels
	}
	if cfg.FreqDim == 0 {
		cfg.FreqDim = 256
	}
	if cfg.Eps == 0 {
		cfg.Eps = 1e-6
	}
	if len(cfg.PatchSize) != 3 || cfg.PatchSize[0] != 1 {
		return fmt.Errorf("wan: patch_size %v not supported (1, p, p)", cfg.PatchSize)
	}
	if cfg.ImageDim != nil || cfg.AddedKVDim != nil {
		return fmt.Errorf("wan: the Wan2.1 image-to-video branch (image_dim / added_kv_proj_dim, a CLIP image encoder) is not supported")
	}
	if cfg.QKNorm == nil || *cfg.QKNorm != "rms_norm_across_heads" {
		return fmt.Errorf("wan: qk_norm %v not supported (rms_norm_across_heads)", cfg.QKNorm)
	}
	if err := heliosDefaults(cfg); err != nil {
		return err
	}
	if cfg.FreqDim%2 != 0 || cfg.HeadDim%2 != 0 || cfg.ropeAxes()[0] <= 0 {
		return fmt.Errorf("wan: freq_dim %d / head dim %d not supported", cfg.FreqDim, cfg.HeadDim)
	}
	return nil
}

// wanBuilders are the constructors of a model's layers: alloc gives
// linears an uninitialised F32 weight (16-bit under the storage scope),
// else a placeholder for the loader to fill; the first error sticks in *err.
func wanBuilders(D int, eps float64, dev device.Device, alloc bool, err *error) (lin func(in, out int) *nn.Linear, rms func() *nn.RMSNorm, zeros func(shape ...int) *tensor.Tensor) {
	lin = func(in, out int) *nn.Linear {
		if *err != nil {
			return nil
		}
		var l *nn.Linear
		var e error
		if alloc {
			l, e = nn.NewLinearUninit(in, out, true, dtype.F32, dev)
		} else {
			l, e = nn.NewLinearPlaceholder(in, out, true, dev)
		}
		*err = e
		return l
	}
	rms = func() *nn.RMSNorm {
		if *err != nil {
			return nil
		}
		n, e := nn.NewRMSNormWithDType(D, eps, dtype.F32, dev)
		*err = e
		return n
	}
	zeros = func(shape ...int) *tensor.Tensor {
		if *err != nil {
			return nil
		}
		t, e := tensor.Zeros(dtype.F32, shape, dev)
		*err = e
		return t
	}
	return
}

// newWanBlock builds one DiT block from the constructors (table: its
// scale_shift_table, or nil to allocate one).
func newWanBlock(cfg WanConfig, lin func(in, out int) *nn.Linear, rms func() *nn.RMSNorm, zeros func(shape ...int) *tensor.Tensor, table *tensor.Tensor) *wanDiTBlock {
	D := cfg.inner()
	attn := func() wanAttention {
		return wanAttention{Q: lin(D, D), K: lin(D, D), V: lin(D, D), Out: lin(D, D), NormQ: rms(), NormK: rms()}
	}
	if table == nil {
		table = zeros(1, 6, D)
	}
	b := &wanDiTBlock{Attn1: attn(), Attn2: attn(), FF1: lin(D, cfg.FFNDim), FF2: lin(cfg.FFNDim, D), Table: table}
	if cfg.CrossAttnNorm {
		b.Norm2W, b.Norm2B = zeros(D), zeros(D)
	}
	return b
}

// newWanTransformer builds the model with its first `layers` blocks (all
// when negative); see wanBuilders for alloc.
func newWanTransformer(cfg WanConfig, dev device.Device, alloc bool, layers int) (*WanTransformer, error) {
	if err := wanDefaults(&cfg); err != nil {
		return nil, err
	}
	D := cfg.inner()
	P := cfg.PatchSize[0] * cfg.PatchSize[1] * cfg.PatchSize[2]
	var err error
	lin, rms, zeros := wanBuilders(D, cfg.Eps, dev, alloc, &err)
	m := &WanTransformer{Cfg: cfg, PatchEmbed: lin(cfg.InChannels*P, D),
		TimeL1: lin(cfg.FreqDim, D), TimeL2: lin(D, D), TimeProj: lin(D, 6*D),
		TextL1: lin(cfg.TextDim, D), TextL2: lin(D, D),
		OutTable: zeros(1, 2, D), ProjOut: lin(D, cfg.OutChannels*P)}
	if cfg.HistoryPatches {
		m.PatchShort, m.PatchMid, m.PatchLong = lin(cfg.InChannels*P, D), lin(cfg.InChannels*P*8, D), lin(cfg.InChannels*P*64, D)
	}
	if cfg.InjectSampleInfo {
		m.FPSEmbed, m.FPSL1, m.FPSL2 = zeros(2, D), lin(D, D), lin(D, 6*D)
	}
	if layers < 0 || layers > cfg.NumLayers {
		layers = cfg.NumLayers
	}
	for range layers {
		m.Blocks = append(m.Blocks, newWanBlock(cfg, lin, rms, zeros, nil))
	}
	m.zeros = zeros(D)
	if err != nil {
		return nil, err
	}
	if m.ones, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// wanTimestepEmbedding is diffusers' Timesteps(dim, flip_sin_to_cos=True,
// downscale_freq_shift=0) in F32: [cos | sin].
func wanTimestepEmbedding(ts []float32, dim int, dev device.Device) (*tensor.Tensor, error) {
	half := dim / 2
	out := make([]float32, len(ts)*dim)
	for b, t := range ts {
		for i := range half {
			e := float32(-math.Log(10000)) * float32(i) / float32(half)
			a := t * float32(math.Exp(float64(e)))
			out[b*dim+i] = float32(math.Cos(float64(a)))
			out[b*dim+half+i] = float32(math.Sin(float64(a)))
		}
	}
	return tensor.New(out, []int{len(ts), dim}, dev)
}

// ropeTables returns WanRotaryPosEmbed's cos / sin (1, f·h·w, 1, Dh) for a
// token grid, cached for the last grid and device.
func (m *WanTransformer) ropeTables(f, h, w int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	if r := m.rope; r != nil && r.f == f && r.h == h && r.w == w && r.dev.SameAs(dev) {
		return r.cos, r.sin, nil
	}
	S := f * h * w
	ids := make([]float32, 0, 3*S)
	for i := range f {
		for j := range h {
			for k := range w {
				ids = append(ids, float32(i), float32(j), float32(k))
			}
		}
	}
	cos, sin, err := fluxRoPETables(m.Cfg.ropeAxes(), 10000, m.Cfg.HeadDim, ids, S, dev)
	if err != nil {
		return nil, nil, err
	}
	m.rope = &wanRoPE{f: f, h: h, w: w, dev: dev, cos: cos, sin: sin}
	return cos, sin, nil
}

// patchify turns latents (B, C, F, H, W) into tokens (B, F·h·w, C·ph·pw)
// in (frame, row, column) order with features in Conv3d weight order.
func (m *WanTransformer) patchify(x *tensor.Tensor) (*tensor.Tensor, int, int, error) {
	B, C, F, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	ph, pw := m.Cfg.PatchSize[1], m.Cfg.PatchSize[2]
	if H%ph != 0 || W%pw != 0 {
		return nil, 0, 0, fmt.Errorf("wan: latent %d x %d not divisible by the patch %d x %d", H, W, ph, pw)
	}
	h, w := H/ph, W/pw
	xc, err := x.Contiguous()
	if err != nil {
		return nil, 0, 0, err
	}
	parts := make([]*tensor.Tensor, B)
	for b := range B {
		e, err := narrowContig(xc, 0, b, 1)
		if err != nil {
			return nil, 0, 0, err
		}
		if e, err = e.Reshape(C, F, h, ph, w, pw); err != nil {
			return nil, 0, 0, err
		}
		if e, err = permuteContig(e, 1, 2, 4, 0, 3, 5); err != nil {
			return nil, 0, 0, err
		}
		if parts[b], err = e.Reshape(1, F*h*w, C*ph*pw); err != nil {
			return nil, 0, 0, err
		}
	}
	if B == 1 {
		return parts[0], h, w, nil
	}
	t, err := ops.Concat(parts, 0)
	return t, h, w, err
}

// unpatchify inverts patchify for proj_out's (B, F·h·w, ph·pw·C) tokens.
func (m *WanTransformer) unpatchify(x *tensor.Tensor, F, h, w int) (*tensor.Tensor, error) {
	B, C := x.Dim(0), m.Cfg.OutChannels
	ph, pw := m.Cfg.PatchSize[1], m.Cfg.PatchSize[2]
	parts := make([]*tensor.Tensor, B)
	for b := range B {
		e, err := x.Narrow(0, b, 1)
		if err != nil {
			return nil, err
		}
		if e, err = e.Contiguous(); err != nil {
			return nil, err
		}
		if e, err = e.Reshape(F, h, w, ph, pw, C); err != nil {
			return nil, err
		}
		if e, err = permuteContig(e, 5, 0, 1, 3, 2, 4); err != nil {
			return nil, err
		}
		if parts[b], err = e.Reshape(1, C, F, h*ph, w*pw); err != nil {
			return nil, err
		}
	}
	if B == 1 {
		return parts[0], nil
	}
	return ops.Concat(parts, 0)
}

// wanChunks splits table (1, n, D) + mod (B, n, D) into n (B, 1, D) tensors.
func wanChunks(table, mod *tensor.Tensor, n int) ([]*tensor.Tensor, error) {
	s, err := ops.Add(mod, table)
	if err != nil {
		return nil, err
	}
	out := make([]*tensor.Tensor, n)
	for i := range n {
		if out[i], err = narrowContig(s, 1, i, 1); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// perGroup applies f to x (B, S, D) viewed as (B·g, S/g, D) — g token
// groups (latent frames) per batch element, each with its own modulation
// row — and returns f's result as (B, S, D).
func perGroup(x *tensor.Tensor, g int, f func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	if g == 1 {
		return f(x)
	}
	B, S, D := x.Dim(0), x.Dim(1), x.Dim(2)
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	if xc, err = xc.Reshape(B*g, S/g, D); err != nil {
		return nil, err
	}
	y, err := f(xc)
	if err != nil {
		return nil, err
	}
	return y.Reshape(B, S, D)
}

// groupedGateAdd is gateAdd with gate (B·g, 1, D) over g token groups.
func groupedGateAdd(x, gate, y *tensor.Tensor, g int) (*tensor.Tensor, error) {
	if g == 1 {
		return gateAdd(x, gate, y)
	}
	B, S, D := y.Dim(0), y.Dim(1), y.Dim(2)
	yc, err := y.Contiguous()
	if err != nil {
		return nil, err
	}
	if yc, err = yc.Reshape(B*g, S/g, D); err != nil {
		return nil, err
	}
	if yc, err = ops.Mul(gate, yc); err != nil {
		return nil, err
	}
	if yc, err = yc.Reshape(B, S, D); err != nil {
		return nil, err
	}
	return ops.Add(x, yc)
}

// modNorm is LayerNorm(x) (no affine) · (1 + scale) + shift.
func (m *WanTransformer) modNorm(x, shift, scale *tensor.Tensor) (*tensor.Tensor, error) {
	n, err := ops.LayerNorm(x, m.ones, m.zeros, m.Cfg.Eps)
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

// project runs l and the across-heads RMSNorm n (if any) on x (B, S, in)
// and returns (B, S, H, Dh).
func wanProject(l *nn.Linear, n *nn.RMSNorm, x *tensor.Tensor, H, Dh int) (*tensor.Tensor, error) {
	y, err := l.Forward(x)
	if err != nil {
		return nil, err
	}
	if n != nil {
		if y, err = n.Forward(y); err != nil {
			return nil, err
		}
	}
	return y.Reshape(x.Dim(0), x.Dim(1), H, Dh)
}

func (m *WanTransformer) selfAttn(a *wanAttention, x, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.HeadDim
	q, err := wanProject(a.Q, a.NormQ, x, H, Dh)
	if err != nil {
		return nil, err
	}
	k, err := wanProject(a.K, a.NormK, x, H, Dh)
	if err != nil {
		return nil, err
	}
	v, err := wanProject(a.V, nil, x, H, Dh)
	if err != nil {
		return nil, err
	}
	if q, err = applyFluxRoPE(q, cos, sin); err != nil {
		return nil, err
	}
	if k, err = applyFluxRoPE(k, cos, sin); err != nil {
		return nil, err
	}
	o, err := blockCausal(q, k, v, m.causalTok, func(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
		return attendRotated(q, k, v, a.Q.Mixed16)
	})
	if err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}

// blockCausal runs attn on q, k, v (B, S, H, Dh) as SkyReels-V2's causal
// mask does: query block i (tok tokens: whole latent frames) attends to the
// keys of blocks 0..i. tok 0 (or S and more) is plain attention. The block
// outputs are joined along the tokens.
func blockCausal(q, k, v *tensor.Tensor, tok int, attn func(q, k, v *tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	S := q.Dim(1)
	if tok <= 0 || tok >= S {
		return attn(q, k, v)
	}
	var outs []*tensor.Tensor
	for s := 0; s < S; s += tok {
		e := min(s+tok, S)
		qs, err := narrowContig(q, 1, s, e-s)
		if err != nil {
			return nil, err
		}
		ks, err := narrowContig(k, 1, 0, e)
		if err != nil {
			return nil, err
		}
		vs, err := narrowContig(v, 1, 0, e)
		if err != nil {
			return nil, err
		}
		o, err := attn(qs, ks, vs)
		if err != nil {
			return nil, err
		}
		outs = append(outs, o)
	}
	return ops.Concat(outs, 1)
}

func (m *WanTransformer) crossAttn(a *wanAttention, x, ctx *tensor.Tensor) (*tensor.Tensor, error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.HeadDim
	B, S := x.Dim(0), x.Dim(1)
	heads := func(l *nn.Linear, n *nn.RMSNorm, in *tensor.Tensor) (*tensor.Tensor, error) {
		y, err := wanProject(l, n, in, H, Dh)
		if err != nil {
			return nil, err
		}
		return permuteContig(y, 0, 2, 1, 3)
	}
	q, err := heads(a.Q, a.NormQ, x)
	if err != nil {
		return nil, err
	}
	k, err := heads(a.K, a.NormK, ctx)
	if err != nil {
		return nil, err
	}
	v, err := heads(a.V, nil, ctx)
	if err != nil {
		return nil, err
	}
	o, err := nn.SDPA(q, k, v, nil)
	if err != nil {
		return nil, err
	}
	if o, err = permuteContig(o, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if o, err = o.Reshape(B, S, H*Dh); err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}

func (m *WanTransformer) block(b *wanDiTBlock, x, ctx, tproj, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	return m.blockWith(b, x, tproj,
		func(n *tensor.Tensor) (*tensor.Tensor, error) { return m.selfAttn(&b.Attn1, n, cos, sin) },
		func(n *tensor.Tensor) (*tensor.Tensor, error) { return m.crossAttn(&b.Attn2, n, ctx) })
}

// blockWith is one DiT block with its self- and cross-attention given as
// functions of their normalised inputs (the causal streaming model swaps in
// KV-cached ones: wan_causal.go).
func (m *WanTransformer) blockWith(b *wanDiTBlock, x, tproj *tensor.Tensor, self, cross func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	c, err := wanChunks(b.Table, tproj, 6) // shift, scale, gate (attn); shift, scale, gate (MLP)
	if err != nil {
		return nil, err
	}
	g := tproj.Dim(0) / x.Dim(0) // modulation groups (latent frames) per batch element
	n, err := perGroup(x, g, func(x *tensor.Tensor) (*tensor.Tensor, error) { return m.modNorm(x, c[0], c[1]) })
	if err != nil {
		return nil, err
	}
	a, err := self(n)
	if err != nil {
		return nil, err
	}
	if x, err = groupedGateAdd(x, c[2], a, g); err != nil {
		return nil, err
	}
	n = x
	if b.Norm2W != nil {
		if n, err = ops.LayerNorm(x, b.Norm2W, b.Norm2B, m.Cfg.Eps); err != nil {
			return nil, err
		}
	}
	if a, err = cross(n); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, a); err != nil {
		return nil, err
	}
	if n, err = perGroup(x, g, func(x *tensor.Tensor) (*tensor.Tensor, error) { return m.modNorm(x, c[3], c[4]) }); err != nil {
		return nil, err
	}
	f, err := b.FF1.Forward(n)
	if err != nil {
		return nil, err
	}
	if f, err = ops.Gelu(f); err != nil {
		return nil, err
	}
	if f, err = b.FF2.Forward(f); err != nil {
		return nil, err
	}
	return groupedGateAdd(x, c[5], f, g)
}

// Forward predicts the flow velocity (B, out_channels, F, H, W) for latents
// (B, in_channels, F, H, W) at timesteps on the 0..1000 scale — one for
// all, one per batch element, or B·F, one per latent frame of each batch
// element (Wan2.2 TI2V's expand_timesteps: diffusers' per-token timesteps,
// which its pipelines set per frame, the conditioning first frame at 0) —
// given text states (B, L, text_dim): Wan's UMT5 states, zero-padded to the
// pipeline's max_sequence_length.
// WanBlockHook, when set, sees the residual stream after each transformer
// block (reference checks only: per-block comparisons against diffusers).
var WanBlockHook func(i int, x *tensor.Tensor)

func (m *WanTransformer) Forward(latents *tensor.Tensor, timesteps []float32, text *tensor.Tensor) (*tensor.Tensor, error) {
	cfg := m.Cfg
	if latents.Rank() != 5 || latents.Dim(1) != cfg.InChannels {
		return nil, fmt.Errorf("wan: latents %v, want (B, %d, F, H, W)", latents.Shape(), cfg.InChannels)
	}
	B, F := latents.Dim(0), latents.Dim(2)
	if text.Rank() != 3 || text.Dim(0) != B || text.Dim(2) != cfg.TextDim {
		return nil, fmt.Errorf("wan: text %v, want (%d, L, %d)", text.Shape(), B, cfg.TextDim)
	}
	if len(timesteps) == 1 && B > 1 {
		ts := make([]float32, B)
		for i := range ts {
			ts[i] = timesteps[0]
		}
		timesteps = ts
	}
	G := 1 // timestep groups (latent frames) per batch element
	if len(timesteps) == B*F && F > 1 {
		G = F
	} else if len(timesteps) != B {
		return nil, fmt.Errorf("wan: %d timesteps for a batch of %d (%d frames)", len(timesteps), B, F)
	}
	dev := latents.Device()
	D := cfg.inner()
	x, h, w, err := m.patchify(latents)
	if err != nil {
		return nil, err
	}
	m.causalTok = 0
	if n := cfg.NumFramePerBlock; n > 1 {
		if F%n != 0 {
			return nil, fmt.Errorf("wan: %d latent frames in causal blocks of %d", F, n)
		}
		m.causalTok = n * h * w
	}
	if x, err = m.PatchEmbed.Forward(x); err != nil {
		return nil, err
	}
	cos, sin, err := m.ropeTables(F, h, w, dev)
	if err != nil {
		return nil, err
	}
	temb, tproj, err := m.timeStates(timesteps, dev)
	if err != nil {
		return nil, err
	}
	ctx, err := m.textStates(text)
	if err != nil {
		return nil, err
	}
	if dt, ok := m.fusedDType(x); ok {
		// CUDA: fused block kernels (models/wan_fused.go), the output norm included.
		if x, err = m.forwardFused(dt, x, tproj, temb, ctx, cos, sin); err != nil {
			return nil, err
		}
		if x, err = m.ProjOut.Forward(x); err != nil {
			return nil, err
		}
		return m.unpatchify(x, F, h, w)
	}
	err = m.eachBlock(func(i int, b *wanDiTBlock) error {
		var err error
		if x, err = m.block(b, x, ctx, tproj, cos, sin); err != nil {
			return fmt.Errorf("wan block %d: %w", i, err)
		}
		if WanBlockHook != nil {
			WanBlockHook(i, x)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	te, err := temb.Reshape(B*G, 1, D)
	if err != nil {
		return nil, err
	}
	so, err := wanChunks(m.OutTable, te, 2) // the output norm takes temb itself
	if err != nil {
		return nil, err
	}
	if x, err = perGroup(x, G, func(x *tensor.Tensor) (*tensor.Tensor, error) { return m.modNorm(x, so[0], so[1]) }); err != nil {
		return nil, err
	}
	if x, err = m.ProjOut.Forward(x); err != nil {
		return nil, err
	}
	return m.unpatchify(x, F, h, w)
}

// timeStates embeds timesteps (n): (n, D) for the output norm and (n, 6, D),
// the blocks' modulations.
func (m *WanTransformer) timeStates(timesteps []float32, dev device.Device) (temb, tproj *tensor.Tensor, err error) {
	embed := wanTimestepEmbedding
	if m.Cfg.Class == SkyReelsTransformerClass {
		embed = wanTimestepEmbedding64 // get_1d_sincos_pos_embed_from_grid at F64
	}
	p, err := embed(timesteps, m.Cfg.FreqDim, dev)
	if err != nil {
		return nil, nil, err
	}
	if temb, err = mlpSiLU(m.TimeL1, m.TimeL2, p); err != nil {
		return nil, nil, err
	}
	act, err := ops.SiLU(temb)
	if err != nil {
		return nil, nil, err
	}
	if tproj, err = m.TimeProj.Forward(act); err != nil {
		return nil, nil, err
	}
	if tproj, err = tproj.Reshape(len(timesteps), 6, m.Cfg.inner()); err != nil {
		return nil, nil, err
	}
	if m.FPSEmbed != nil {
		f, err := m.fpsModulation()
		if err != nil {
			return nil, nil, err
		}
		if tproj, err = ops.Add(tproj, f); err != nil {
			return nil, nil, err
		}
	}
	return temb, tproj, nil
}

// SkyReelsTransformerClass is SkyReels-V2's DiT: Wan2.1's with the changes
// noted on WanConfig.
const SkyReelsTransformerClass = "SkyReelsV2Transformer3DModel"

// fpsModulation is SkyReels-V2's fps_projection(fps_embedding(i)) as
// (1, 6, D), added to every timestep's block modulations (not to the
// output norm's).
func (m *WanTransformer) fpsModulation() (*tensor.Tensor, error) {
	row := 1
	if m.SampleFPS == 16 {
		row = 0
	}
	e, err := narrowContig(m.FPSEmbed, 0, row, 1)
	if err != nil {
		return nil, err
	}
	if e, err = m.FPSL1.Forward(e); err != nil {
		return nil, err
	}
	if e, err = ops.SiLU(e); err != nil {
		return nil, err
	}
	if e, err = m.FPSL2.Forward(e); err != nil {
		return nil, err
	}
	return e.Reshape(1, 6, m.Cfg.inner())
}

// textStates projects the text encoder's states to the DiT's width.
func (m *WanTransformer) textStates(text *tensor.Tensor) (*tensor.Tensor, error) {
	ctx, err := m.TextL1.Forward(text)
	if err != nil {
		return nil, err
	}
	if ctx, err = ops.Gelu(ctx); err != nil {
		return nil, err
	}
	return m.TextL2.Forward(ctx)
}

// LoadWanTransformer loads a diffusers WanTransformer3DModel folder
// (config.json + safetensors, sharded or not) at F32 on dev; under
// nn.WithWeightStorage16 the linears keep 16-bit storage. An FP8 folder
// (scripts/verify/make_wan_fp8_real.py) is widened at load; see
// LoadWanTransformerOpts to keep it at 8 bits or stream the blocks.
func LoadWanTransformer(dir string, dev device.Device) (*WanTransformer, error) {
	return LoadWanTransformerOpts(dir, dev, WanTransformerLoadOptions{})
}

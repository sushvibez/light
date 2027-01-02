package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// ZImageConfig is diffusers' ZImageTransformer2DModel config (basic mode:
// one patch size).
type ZImageConfig struct {
	PatchSizes    []int   `json:"all_patch_size"`
	FPatchSizes   []int   `json:"all_f_patch_size"`
	InChannels    int     `json:"in_channels"`
	Dim           int     `json:"dim"`
	NumLayers     int     `json:"n_layers"`
	NumRefiner    int     `json:"n_refiner_layers"`
	NumHeads      int     `json:"n_heads"`
	NumKVHeads    int     `json:"n_kv_heads"`
	NormEps       float64 `json:"norm_eps"`
	QKNorm        bool    `json:"qk_norm"`
	CapFeatDim    int     `json:"cap_feat_dim"`
	SiglipFeatDim *int    `json:"siglip_feat_dim"`
	RopeTheta     float64 `json:"rope_theta"`
	TScale        float64 `json:"t_scale"`
	AxesDims      []int   `json:"axes_dims"`
	AxesLens      []int   `json:"axes_lens"`
	// Padding is Ming-Image's alignment_padding_mode: "" or "learned" (pad
	// tokens, as Z-Image) or "zero_masked" (pads masked out of attention).
	Padding    string `json:"alignment_padding_mode"`
	MultiFrame bool   `json:"multi_frame_output"`
}

// zeroMasked reports whether the padding to a multiple of 32 only shifts the
// image's frame position: masked pads change no other token, so they are
// left out.
func (c ZImageConfig) zeroMasked() bool { return c.Padding == "zero_masked" }

const zImageAdaLNDim = 256 // ADALN_EMBED_DIM
const zImageSeqMultiple = 32

// ZImageTransformer is the Z-Image single-stream DiT (S3-DiT): image
// patches refined by modulated blocks, the caption (Qwen3 states, RMSNorm +
// linear) by unmodulated ones, then joint blocks over [image, caption] with
// 3-axis complex RoPE, tanh-gated scale-only AdaLN and RMSNorm before and
// after attention and the SwiGLU MLP; a scale-only AdaLN output layer.
// Both sequences are padded to a multiple of 32 with learned pad tokens
// (not Ming-Image's, see ZImageConfig.Padding).
type ZImageTransformer struct {
	Cfg          ZImageConfig
	XEmbed       *nn.Linear
	FinalMod     *nn.Linear // adaLN_modulation.1 (after SiLU)
	FinalLinear  *nn.Linear
	TimeL1       *nn.Linear
	TimeL2       *nn.Linear
	CapNorm      *nn.RMSNorm
	CapLinear    *nn.Linear
	XPad, CapPad *tensor.Tensor // (1, dim)
	NoiseRefiner []*zImageBlock
	CtxRefiner   []*zImageBlock
	Layers       []*zImageBlock
	ones, zeros  *tensor.Tensor
	onesDim      *tensor.Tensor // (Dim,) ones for the final LayerNorm, built on first use
	rope         *zImageRoPE    // the last shape's RoPE tables (the same every step)
	noFused      bool           // run the unfused block (tests)
}

// zImageRoPE caches the RoPE tables for one token layout: building them is
// host work plus uploads, and an upload waits for the GPU queue to drain.
type zImageRoPE struct {
	lp, sp, xReal, wt  int
	dev                device.Device
	xc, xs, cc, cs, uc *tensor.Tensor
	us                 *tensor.Tensor
}

type zImageBlock struct {
	Attn                 fluxAttn
	Out                  *nn.Linear
	W1, W2, W3           *nn.Linear
	AttnNorm1, AttnNorm2 *nn.RMSNorm
	FFNNorm1, FFNNorm2   *nn.RMSNorm
	Mod                  *nn.Linear // nil for the context refiner
}

func (c ZImageConfig) headDim() int { return c.Dim / c.NumHeads }
func (c ZImageConfig) patch() int   { return c.PatchSizes[0] }

// NewZImageTransformer allocates an uninitialised F32 model.
func NewZImageTransformer(cfg ZImageConfig, dev device.Device) (*ZImageTransformer, error) {
	return newZImageTransformer(cfg, dev, false)
}

// newZImageTransformer builds the model; placeholder leaves every linear's
// weight unallocated for the loader (FP8 weights kept at 8 bits).
func newZImageTransformer(cfg ZImageConfig, dev device.Device, placeholder bool) (*ZImageTransformer, error) {
	if len(cfg.PatchSizes) != 1 || len(cfg.FPatchSizes) != 1 || cfg.FPatchSizes[0] != 1 {
		return nil, fmt.Errorf("z-image: patch sizes %v / %v not supported (one spatial size, frame patch 1)", cfg.PatchSizes, cfg.FPatchSizes)
	}
	if cfg.MultiFrame || (cfg.Padding != "" && cfg.Padding != "learned" && !cfg.zeroMasked()) {
		return nil, fmt.Errorf("z-image: alignment padding %q with multi-frame output %v (layer decomposition) is not supported", cfg.Padding, cfg.MultiFrame)
	}
	if cfg.SiglipFeatDim != nil {
		return nil, fmt.Errorf("z-image: the Omni (SigLIP) variant is not supported")
	}
	if cfg.NumKVHeads != cfg.NumHeads || !cfg.QKNorm {
		return nil, fmt.Errorf("z-image: kv heads %d / qk_norm %v not supported", cfg.NumKVHeads, cfg.QKNorm)
	}
	D, Dh, P := cfg.Dim, cfg.headDim(), cfg.patch()
	ad := min(D, zImageAdaLNDim)
	hidden := int(float64(D) / 3 * 8)
	var err error
	lin := func(in, out int, bias bool) *nn.Linear {
		if err != nil {
			return nil
		}
		var l *nn.Linear
		if placeholder {
			l, err = nn.NewLinearPlaceholder(in, out, bias, dev)
		} else {
			l, err = nn.NewLinearEmpty(in, out, bias, dtype.F32, dev) // the loader overwrites every weight
		}
		return l
	}
	rms := func(n int, eps float64) *nn.RMSNorm {
		if err != nil {
			return nil
		}
		var r *nn.RMSNorm
		r, err = nn.NewRMSNormWithDType(n, eps, dtype.F32, dev)
		return r
	}
	block := func(mod bool) *zImageBlock {
		b := &zImageBlock{
			Attn: fluxAttn{Q: lin(D, D, false), K: lin(D, D, false), V: lin(D, D, false), NormQ: rms(Dh, 1e-5), NormK: rms(Dh, 1e-5)},
			Out:  lin(D, D, false), W1: lin(D, hidden, false), W2: lin(hidden, D, false), W3: lin(D, hidden, false),
			AttnNorm1: rms(D, cfg.NormEps), AttnNorm2: rms(D, cfg.NormEps), FFNNorm1: rms(D, cfg.NormEps), FFNNorm2: rms(D, cfg.NormEps),
		}
		if mod {
			b.Mod = lin(ad, 4*D, true)
		}
		return b
	}
	m := &ZImageTransformer{Cfg: cfg, XEmbed: lin(P*P*cfg.InChannels, D, true),
		FinalMod: lin(ad, D, true), FinalLinear: lin(D, P*P*cfg.InChannels, true),
		TimeL1: lin(256, 1024, true), TimeL2: lin(1024, ad, true),
		CapNorm: rms(cfg.CapFeatDim, cfg.NormEps), CapLinear: lin(cfg.CapFeatDim, D, true)}
	for range cfg.NumRefiner {
		m.NoiseRefiner = append(m.NoiseRefiner, block(true))
		m.CtxRefiner = append(m.CtxRefiner, block(false))
	}
	for range cfg.NumLayers {
		m.Layers = append(m.Layers, block(true))
	}
	if err != nil {
		return nil, err
	}
	for _, p := range []**tensor.Tensor{&m.XPad, &m.CapPad} {
		if cfg.zeroMasked() {
			break
		}
		if *p, err = tensor.Zeros(dtype.F32, []int{1, D}, dev); err != nil {
			return nil, err
		}
	}
	if m.ones, err = tensor.Ones(dtype.F32, []int{1}, dev); err != nil {
		return nil, err
	}
	if m.zeros, err = tensor.Zeros(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// block runs one ZImageTransformerBlock on x (1, S, D); adaln is the
// timestep embedding (1, 256) or nil for the unmodulated context refiner.
func (m *ZImageTransformer) block(b *zImageBlock, x, adaln, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.headDim()
	var scaleA, gateA, scaleM, gateM *tensor.Tensor
	var err error
	if b.Mod != nil {
		mod, err := modulation(b.Mod, adaln, 4) // scale_msa, gate_msa, scale_mlp, gate_mlp
		if err != nil {
			return nil, err
		}
		if scaleA, err = ops.Add(mod[0], m.ones); err != nil {
			return nil, err
		}
		if gateA, err = ops.Tanh(mod[1]); err != nil {
			return nil, err
		}
		if scaleM, err = ops.Add(mod[2], m.ones); err != nil {
			return nil, err
		}
		if gateM, err = ops.Tanh(mod[3]); err != nil {
			return nil, err
		}
	}
	if m.fusedOK(b, x) {
		if y, ok, err := m.blockFused(b, x, scaleA, gateA, scaleM, gateM, cos, sin); err != nil || ok {
			return y, err
		}
	}
	n, err := normScaled(b.AttnNorm1, x, scaleA)
	if err != nil {
		return nil, err
	}
	q, k, v, err := b.Attn.qkv(n, H, Dh)
	if err != nil {
		return nil, err
	}
	a, err := attendOpt(q, k, v, cos, sin, b.Out.Mixed16)
	if err != nil {
		return nil, err
	}
	if a, err = b.Out.Forward(a); err != nil {
		return nil, err
	}
	if a, err = normScaled(b.AttnNorm2, a, gateA); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, a); err != nil {
		return nil, err
	}
	if n, err = normScaled(b.FFNNorm1, x, scaleM); err != nil {
		return nil, err
	}
	// W1 and W3 read the same input: on 16-bit-compute layers round it once.
	nr, err := b.W1.Mixed16Input(n)
	if err != nil {
		return nil, err
	}
	fwd := func(l *nn.Linear) (*tensor.Tensor, error) {
		if nr != nil && l.Mixed16 && l.W.DType() == nr.DType() {
			return l.ForwardMixed16(nr)
		}
		return l.Forward(n)
	}
	g, err := fwd(b.W1)
	if err != nil {
		return nil, err
	}
	u, err := fwd(b.W3)
	if err != nil {
		return nil, err
	}
	var f *tensor.Tensor
	if nr != nil && b.W2.Mixed16 && b.W2.W.DType() == dtype.BF16 {
		// 16-bit compute: silu(g)·u lands in BF16 for w2 in one kernel.
		h, err := ops.SiLUMulBF16(g, u)
		if err != nil {
			return nil, err
		}
		if f, err = b.W2.ForwardMixed16(h); err != nil {
			return nil, err
		}
	} else {
		if g, err = ops.SiLU(g); err != nil {
			return nil, err
		}
		if g, err = ops.Mul(g, u); err != nil {
			return nil, err
		}
		if f, err = b.W2.Forward(g); err != nil {
			return nil, err
		}
	}
	if f, err = normScaled(b.FFNNorm2, f, gateM); err != nil {
		return nil, err
	}
	return ops.Add(x, f)
}

// normScaled is norm(x) · s for a (B, 1, D) modulation s (nil: none).
// With one s for every token (B = 1, inference) it folds s into the norm
// weight, RMSNorm(x)·(w ⊙ s): a D-element multiply instead of a broadcast
// one over the whole activation.
func normScaled(norm *nn.RMSNorm, x, s *tensor.Tensor) (*tensor.Tensor, error) {
	if s == nil {
		return norm.Forward(x)
	}
	D := norm.Weight.NumElements()
	if s.NumElements() == D && !x.RequiresGrad() && !s.RequiresGrad() && !norm.Weight.RequiresGrad() {
		sv, err := s.Reshape(D)
		if err != nil {
			return nil, err
		}
		w, err := ops.Mul(norm.Weight, sv)
		if err != nil {
			return nil, err
		}
		return ops.RMSNorm(x, w, norm.Eps)
	}
	y, err := norm.Forward(x)
	if err != nil {
		return nil, err
	}
	return ops.Mul(y, s)
}

// padRows pads (n, D) rows to a multiple of 32 by repeating the last row;
// returns the padded tensor and the real row count.
func padRows(x *tensor.Tensor) (*tensor.Tensor, int, error) {
	n := x.Dim(0)
	pad := (zImageSeqMultiple - n%zImageSeqMultiple) % zImageSeqMultiple
	if pad == 0 {
		return x, n, nil
	}
	last, err := x.Narrow(0, n-1, 1)
	if err != nil {
		return nil, 0, err
	}
	rows := []*tensor.Tensor{x}
	for range pad {
		rows = append(rows, last)
	}
	out, err := ops.Concat(rows, 0)
	return out, n, err
}

// withPadToken replaces rows >= real of e (1, S, D) by tok (1, D).
func withPadToken(e *tensor.Tensor, real int, tok *tensor.Tensor) (*tensor.Tensor, error) {
	S, D := e.Dim(1), e.Dim(2)
	if real == S {
		return e, nil
	}
	head, err := e.Narrow(1, 0, real)
	if err != nil {
		return nil, err
	}
	t, err := tok.Reshape(1, 1, D)
	if err != nil {
		return nil, err
	}
	parts := []*tensor.Tensor{head}
	for range S - real {
		parts = append(parts, t)
	}
	return ops.Concat(parts, 1)
}

// Forward predicts the model output for latents (C, H, W) at timestep
// tModel (the pipeline's (1000 − t)/1000) and caption features (L, cap_dim)
// (only the real tokens), returning (C, H, W). The pipeline negates it
// before the Euler step.
func (m *ZImageTransformer) Forward(latents, caption *tensor.Tensor, tModel float32) (*tensor.Tensor, error) {
	return m.ForwardWith(latents, caption, nil, tModel)
}

// ForwardWith is Forward with caption tokens that already have the
// transformer's width, (L2, dim), behind the embedded ones (Ming-Image's
// projected prompt states; a zero_masked model only; nil: none).
func (m *ZImageTransformer) ForwardWith(latents, caption, direct *tensor.Tensor, tModel float32) (*tensor.Tensor, error) {
	cfg := m.Cfg
	if direct != nil && (!cfg.zeroMasked() || direct.Rank() != 2 || direct.Dim(1) != cfg.Dim) {
		return nil, fmt.Errorf("z-image: projected caption %v for a transformer of width %d (padding %q)", direct.Shape(), cfg.Dim, cfg.Padding)
	}
	dev := latents.Device()
	C, Hh, Ww, P := latents.Dim(0), latents.Dim(1), latents.Dim(2), cfg.patch()
	ht, wt := Hh/P, Ww/P
	// Timestep embedding: [cos | sin] of t·t_scale, MLP → (1, 256).
	pe, err := zImageTimestep(tModel*float32(cfg.TScale), dev)
	if err != nil {
		return nil, err
	}
	temb, err := mlpSiLU(m.TimeL1, m.TimeL2, pe)
	if err != nil {
		return nil, err
	}
	// Caption: pad to 32, RMSNorm + linear, pad rows → cap pad token.
	pad := padRows
	if cfg.zeroMasked() {
		pad = func(x *tensor.Tensor) (*tensor.Tensor, int, error) { return x, x.Dim(0), nil }
	}
	capP, capReal, err := pad(caption)
	if err != nil {
		return nil, err
	}
	Lp := capP.Dim(0)
	ce, err := m.CapNorm.Forward(capP)
	if err != nil {
		return nil, err
	}
	if ce, err = m.CapLinear.Forward(ce); err != nil {
		return nil, err
	}
	if direct != nil {
		if ce, err = ops.Concat([]*tensor.Tensor{ce, direct}, 0); err != nil {
			return nil, err
		}
		Lp += direct.Dim(0)
		capReal = Lp
	}
	if ce, err = ce.Reshape(1, Lp, cfg.Dim); err != nil {
		return nil, err
	}
	if ce, err = withPadToken(ce, capReal, m.CapPad); err != nil {
		return nil, err
	}
	// Image: (C, H, W) → patches (ht·wt, P·P·C) ordered (py, px, c).
	x, err := latents.Reshape(C, ht, P, wt, P)
	if err != nil {
		return nil, err
	}
	if x, err = x.Permute(1, 3, 2, 4, 0); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	if x, err = x.Reshape(ht*wt, P*P*C); err != nil {
		return nil, err
	}
	xP, xReal, err := pad(x)
	if err != nil {
		return nil, err
	}
	Sp := xP.Dim(0)
	xe, err := m.XEmbed.Forward(xP)
	if err != nil {
		return nil, err
	}
	if xe, err = xe.Reshape(1, Sp, cfg.Dim); err != nil {
		return nil, err
	}
	if xe, err = withPadToken(xe, xReal, m.XPad); err != nil {
		return nil, err
	}
	rp, err := m.ropeTables(Lp, Sp, xReal, wt, dev)
	if err != nil {
		return nil, err
	}
	xc, xs, cc, cs := rp.xc, rp.xs, rp.cc, rp.cs
	for i, b := range m.NoiseRefiner {
		if xe, err = m.block(b, xe, temb, xc, xs); err != nil {
			return nil, fmt.Errorf("z-image: noise refiner %d: %w", i, err)
		}
	}
	for i, b := range m.CtxRefiner {
		if ce, err = m.block(b, ce, nil, cc, cs); err != nil {
			return nil, fmt.Errorf("z-image: context refiner %d: %w", i, err)
		}
	}
	u, err := ops.Concat([]*tensor.Tensor{xe, ce}, 1)
	if err != nil {
		return nil, err
	}
	uc, us := rp.uc, rp.us
	for i, b := range m.Layers {
		if u, err = m.block(b, u, temb, uc, us); err != nil {
			return nil, fmt.Errorf("z-image: layer %d: %w", i, err)
		}
	}
	// Final layer: LayerNorm (no affine) · (1 + linear(silu(t))), linear.
	st, err := ops.SiLU(temb)
	if err != nil {
		return nil, err
	}
	sc, err := m.FinalMod.Forward(st)
	if err != nil {
		return nil, err
	}
	if sc, err = ops.Add(sc, m.ones); err != nil {
		return nil, err
	}
	if sc, err = sc.Reshape(1, 1, cfg.Dim); err != nil {
		return nil, err
	}
	if m.onesDim == nil || !m.onesDim.Device().SameAs(dev) {
		if m.onesDim, err = tensor.Ones(dtype.F32, []int{cfg.Dim}, dev); err != nil {
			return nil, err
		}
	}
	o, err := ops.LayerNorm(u, m.onesDim, m.zeros, 1e-6)
	if err != nil {
		return nil, err
	}
	if o, err = ops.Mul(o, sc); err != nil {
		return nil, err
	}
	if o, err = m.FinalLinear.Forward(o); err != nil {
		return nil, err
	}
	// Image tokens back to (C, H, W).
	if o, err = o.Narrow(1, 0, xReal); err != nil {
		return nil, err
	}
	if o, err = o.Contiguous(); err != nil {
		return nil, err
	}
	if o, err = o.Reshape(ht, wt, P, P, C); err != nil {
		return nil, err
	}
	if o, err = o.Permute(4, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if o, err = o.Contiguous(); err != nil {
		return nil, err
	}
	return o.Reshape(C, Hh, Ww)
}

// ropeTables returns the RoPE tables for a token layout: image tokens
// (padded caption + 1, row, col) with pads at (0, 0, 0), caption tokens (1+i, 0, 0), and
// their concatenation for the joint layers. The last layout's are kept.
func (m *ZImageTransformer) ropeTables(Lp, Sp, xReal, wt int, dev device.Device) (*zImageRoPE, error) {
	if r := m.rope; r != nil && r.lp == Lp && r.sp == Sp && r.xReal == xReal && r.wt == wt && r.dev.SameAs(dev) {
		return r, nil
	}
	cfg := m.Cfg
	capIDs := make([]float32, Lp*3)
	for i := range Lp {
		capIDs[i*3] = float32(1 + i)
	}
	xIDs := make([]float32, Sp*3)
	frame := (Lp+zImageSeqMultiple-1)/zImageSeqMultiple*zImageSeqMultiple + 1 // behind the padded caption
	for i := range xReal {
		xIDs[i*3], xIDs[i*3+1], xIDs[i*3+2] = float32(frame), float32(i/wt), float32(i%wt)
	}
	r := &zImageRoPE{lp: Lp, sp: Sp, xReal: xReal, wt: wt, dev: dev}
	var err error
	if r.xc, r.xs, err = fluxRoPETables(cfg.AxesDims, cfg.RopeTheta, cfg.headDim(), xIDs, Sp, dev); err != nil {
		return nil, err
	}
	if r.cc, r.cs, err = fluxRoPETables(cfg.AxesDims, cfg.RopeTheta, cfg.headDim(), capIDs, Lp, dev); err != nil {
		return nil, err
	}
	if r.uc, err = ops.Concat([]*tensor.Tensor{r.xc, r.cc}, 1); err != nil {
		return nil, err
	}
	if r.us, err = ops.Concat([]*tensor.Tensor{r.xs, r.cs}, 1); err != nil {
		return nil, err
	}
	m.rope = r
	return r, nil
}

// zImageTimestep is TimestepEmbedder.timestep_embedding(t, 256): [cos | sin]
// of t · exp(−ln(10000)·i/128), in F32.
func zImageTimestep(t float32, dev device.Device) (*tensor.Tensor, error) {
	return timestepEmbedding([]float32{t}, dev)
}

// LoadZImageTransformer loads a diffusers ZImageTransformer2DModel from a
// directory with config.json and its safetensors, at F32 on dev.
func LoadZImageTransformer(dir string, dev device.Device) (*ZImageTransformer, error) {
	return LoadZImageTransformerOpts(dir, dev, ZImageTransformerLoadOptions{})
}

// ZImageTransformerLoadOptions adjust LoadZImageTransformerOpts.
type ZImageTransformerLoadOptions struct {
	// KeepFP8 keeps an FP8 checkpoint's F8E4M3 weights (with their
	// per-tensor weight_scale) at 8 bits, widened inside each matmul, as
	// FluxTransformerLoadOptions.KeepFP8. Otherwise they are dequantized at
	// load to the storage dtype.
	KeepFP8 bool
}

// ReadZImageConfig reads a transformer folder's config.json.
func ReadZImageConfig(dir string) (ZImageConfig, error) {
	cfg := ZImageConfig{PatchSizes: []int{2}, FPatchSizes: []int{1}, InChannels: 16, NormEps: 1e-5, QKNorm: true,
		RopeTheta: 256, TScale: 1000}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return cfg, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("z-image config: %w", err)
	}
	return cfg, nil
}

// LoadZImageTransformerOpts is LoadZImageTransformer with options.
func LoadZImageTransformerOpts(dir string, dev device.Device, o ZImageTransformerLoadOptions) (*ZImageTransformer, error) {
	cfg, err := ReadZImageConfig(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	keep := o.KeepFP8 && checkpointIsFP8(hf)
	if !keep {
		if err := dequantFP8Scales(hf); err != nil {
			return nil, fmt.Errorf("LoadZImageTransformer: %w", err)
		}
	}
	m, err := newZImageTransformer(cfg, dev, keep)
	if err != nil {
		return nil, err
	}
	var lerr error
	// src is the map the tensors are read from: hf, or one group's tensors
	// from the range reader.
	src := hf
	cp := func(dst *tensor.Tensor, name string) {
		if lerr == nil {
			lerr = copyExactCast(dst, src, name)
		}
	}
	lin := func(l *nn.Linear, name string) {
		if lerr == nil && l.W == nil {
			lerr = loadLinearKeepFP8(l, src, name, dev)
			return
		}
		cp(l.W, name+".weight")
		if l.B != nil {
			cp(l.B, name+".bias")
		}
	}
	// Group 0 is the tensors outside the blocks, group 1 + i block i in
	// load order (noise refiner, context refiner, layers).
	var prefixes []string
	for _, g := range []struct {
		name string
		n    int
	}{{"noise_refiner", len(m.NoiseRefiner)}, {"context_refiner", len(m.CtxRefiner)}, {"layers", len(m.Layers)}} {
		for i := range g.n {
			prefixes = append(prefixes, fmt.Sprintf("%s.%d.", g.name, i))
		}
	}
	sr, err := zImageLoadReader(dir, dev, hf, keep, prefixes)
	if err != nil {
		return nil, err
	}
	if sr != nil {
		defer sr.close()
	}
	// group runs f with src the tensors of group i (hf when mapped).
	group := func(i int, f func()) {
		if lerr != nil {
			return
		}
		if sr == nil {
			f()
			return
		}
		ts, done, err := sr.take(i)
		if err != nil {
			lerr = err
			return
		}
		src = ts
		f()
		src = hf
		done()
	}
	key := fmt.Sprintf("%d-%d", cfg.patch(), cfg.FPatchSizes[0])
	group(0, func() {
		zImageLoadGlobals(m, cfg, key, lin, cp)
	})
	blocks := func(bs []*zImageBlock, prefix string, first int) {
		for i, b := range bs {
			group(first+i, func() { zImageLoadBlock(b, fmt.Sprintf("%s.%d.", prefix, i), lin, cp) })
		}
	}
	blocks(m.NoiseRefiner, "noise_refiner", 1)
	blocks(m.CtxRefiner, "context_refiner", 1+len(m.NoiseRefiner))
	blocks(m.Layers, "layers", 1+len(m.NoiseRefiner)+len(m.CtxRefiner))
	if lerr != nil {
		return nil, fmt.Errorf("LoadZImageTransformer: %w", lerr)
	}
	return m, nil
}

// zImageLoadGlobals loads the tensors outside the blocks.
func zImageLoadGlobals(m *ZImageTransformer, cfg ZImageConfig, key string, lin func(*nn.Linear, string), cp func(*tensor.Tensor, string)) {
	lin(m.XEmbed, "all_x_embedder."+key)
	lin(m.FinalLinear, "all_final_layer."+key+".linear")
	lin(m.FinalMod, "all_final_layer."+key+".adaLN_modulation.1")
	lin(m.TimeL1, "t_embedder.mlp.0")
	lin(m.TimeL2, "t_embedder.mlp.2")
	cp(m.CapNorm.Weight, "cap_embedder.0.weight")
	lin(m.CapLinear, "cap_embedder.1")
	if !cfg.zeroMasked() {
		cp(m.XPad, "x_pad_token")
		cp(m.CapPad, "cap_pad_token")
	}
}

// zImageLoadBlock loads block b's tensors (names under p).
func zImageLoadBlock(b *zImageBlock, p string, lin func(*nn.Linear, string), cp func(*tensor.Tensor, string)) {
	lin(b.Attn.Q, p+"attention.to_q")
	lin(b.Attn.K, p+"attention.to_k")
	lin(b.Attn.V, p+"attention.to_v")
	cp(b.Attn.NormQ.Weight, p+"attention.norm_q.weight")
	cp(b.Attn.NormK.Weight, p+"attention.norm_k.weight")
	lin(b.Out, p+"attention.to_out.0")
	lin(b.W1, p+"feed_forward.w1")
	lin(b.W2, p+"feed_forward.w2")
	lin(b.W3, p+"feed_forward.w3")
	cp(b.AttnNorm1.Weight, p+"attention_norm1.weight")
	cp(b.AttnNorm2.Weight, p+"attention_norm2.weight")
	cp(b.FFNNorm1.Weight, p+"ffn_norm1.weight")
	cp(b.FFNNorm2.Weight, p+"ffn_norm2.weight")
	if b.Mod != nil {
		lin(b.Mod, p+"adaLN_modulation.0")
	}
}

// zImageLoadReader returns the range reader (models/stream_read.go) that
// feeds the loader group by group: large parallel reads into pinned
// buffers, the next groups read while the current one is cast and
// uploaded, instead of faulting in the mapped pages tensor by tensor (the
// released F32 transformer is 23 GB). Group 0 is the tensors under none of
// prefixes, group 1 + i those under prefixes[i]. nil (the mapped tensors
// are used) when hf is not the files as stored (an FP8 checkpoint
// dequantized at load, or kept), on the CPU, and where newStreamReader
// keeps the mapped pages (LIGHT_STREAM_READ=off, host copies).
func zImageLoadReader(dir string, dev device.Device, hf map[string]*tensor.Tensor, keep bool, prefixes []string) (*streamReader, error) {
	if keep || checkpointIsFP8(hf) {
		return nil, nil
	}
	stored := true // every tensor of the files is in hf as stored
	sr, err := newStreamReader(dir, dev, seqFrom(0, len(prefixes)+1), func(i int, all map[string]safetensors.Extent) []string {
		if i == 0 {
			stored = len(all) == len(hf)
			for n, e := range all {
				t, ok := hf[n]
				stored = stored && ok && t.DType() == e.DType && slices.Equal(t.Shape().Dims(), e.Shape) && e.DType != dtype.F8E4M3
			}
		}
		var out []string
		for n := range all {
			in := -1
			for k, p := range prefixes {
				if strings.HasPrefix(n, p) {
					in = k
					break
				}
			}
			if in+1 == i {
				out = append(out, n)
			}
		}
		sort.Strings(out)
		return out
	}, 1)
	if err != nil || sr == nil {
		return nil, err
	}
	if !stored {
		sr.close()
		return nil, nil
	}
	sr.once = true
	return sr, nil
}

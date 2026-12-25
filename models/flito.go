package models

import (
	"fmt"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// FLiTo (apple/FLiTo, ml-flito) generates LiTo latent tokens from one
// RGBA image in a few mean-flow steps (one for flito_1step). This file has
// the two parts before the tokenizer: the image encoder (Meta's
// dinov2_vitl14_reg, blocks 4, 11, 17 and 23 concatenated and normalised,
// beside a learned 14x14 patch projection of the normalised RGB and the
// alpha: SpatialDinov2 as built for "dinov2_vitl14_reg_rgba_4_11_17_23")
// and the generator (dit_imf.MultiHeadFullSelfDiffusionTransformer:
// latents, image tokens and the time tokens through full self-attention
// blocks without adaLN).

// FLiToGenConfig is the generator's shape (velocity_estimator_config with
// the latent shape filled in).
type FLiToGenConfig struct {
	NumLatent, DimLatent int
	DimHidden, NumHeads  int
	DimCond              int
	TimeTokens           [3]int // time_start, time_end, time_delta
	LatentMean           float32
	LatentStd            float32
}

// FLiTo1StepConfig is flito_1step's generator (the LiTo MeanFlow teacher's
// shape): 8192 latents of 32, 30 blocks of 1536 with 24 heads, 5120-wide
// image tokens, 32 tokens for each time.
var FLiTo1StepConfig = FLiToGenConfig{NumLatent: 8192, DimLatent: 32, DimHidden: 1536, NumHeads: 24, DimCond: 5120,
	TimeTokens: [3]int{32, 32, 32}, LatentMean: 0.0661, LatentStd: 1.6464}

type flitoTime struct {
	L1, L2 *nn.Linear
}

type flitoBlock struct {
	QKV, Out           *nn.Linear
	NormQ, NormK       *nn.RMSNorm // over all heads together, eps 1e-8
	Norm1, Norm2       *nn.RMSNorm // eps 1e-6
	AttnScale, MLPGain *tensor.Tensor
	W1, W2, W3         *nn.Linear // SwiGLU: W2(silu(W1 x) * W3 x)
}

// FLiToGenerator is the mean-flow DiT.
type FLiToGenerator struct {
	Cfg          FLiToGenConfig
	Times        [3]flitoTime
	CondPos, Pos *tensor.Tensor // (time tokens, D), (NumLatent, D)
	ZProj        *nn.Linear
	YFC1, YFC2   *nn.Linear // the image-token MLP (tanh GELU)
	Blocks       []flitoBlock
	FinalNorm    *nn.RMSNorm
	FinalLin     *nn.Linear
	dev          device.Device
}

// FLiToEncoder makes the generator's image tokens (1, 1 + 4 + patches,
// 5120) from a premultiplied RGBA image.
type FLiToEncoder struct {
	DINO    *DINOv2
	Patch   *nn.Linear     // the 14x14 projection of [normalised RGB, alpha], as a linear over patches
	Padding *tensor.Tensor // (5, 1024): the projection's part of the class and register tokens
	ones    *tensor.Tensor // the concatenated blocks' LayerNorm has no weights
	zeros   *tensor.Tensor
}

// flitoLoader reads named tensors (a map, or a lazily opened checkpoint).
type flitoLoader struct {
	get func(name string) (*tensor.Tensor, error)
	dev device.Device
	err error
}

func (l *flitoLoader) raw(name string) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	t, err := l.get(name)
	if err != nil {
		l.err = fmt.Errorf("flito: %s: %w", name, err)
		return nil
	}
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			l.err = err
			return nil
		}
	}
	if t, err = t.To(l.dev); err != nil {
		l.err = err
	}
	return t
}

func (l *flitoLoader) lin(name string, bias bool) *nn.Linear {
	w := l.raw(name + ".weight")
	if l.err != nil {
		return nil
	}
	if w.Rank() > 2 {
		var err error
		if w, err = w.Reshape(w.Dim(0), w.NumElements()/w.Dim(0)); err != nil {
			l.err = err
			return nil
		}
	}
	var b *tensor.Tensor
	if bias {
		b = l.raw(name + ".bias")
	}
	if l.err != nil {
		return nil
	}
	lin, err := nn.NewLinearTied(w, false, l.dev)
	if err != nil {
		l.err = fmt.Errorf("flito: %s: %w", name, err)
		return nil
	}
	lin.B = b
	return lin
}

func (l *flitoLoader) rms(name string, eps float64) *nn.RMSNorm {
	w := l.raw(name + ".scale")
	if l.err != nil {
		return nil
	}
	r, err := nn.NewRMSNormWithDType(w.NumElements(), eps, dtype.F32, l.dev)
	if err == nil {
		err = r.Weight.CopyFrom(w)
	}
	if err != nil {
		l.err = fmt.Errorf("flito: %s: %w", name, err)
	}
	return r
}

// loadFLiToGenerator reads the generator under prefix (for flito_1step:
// "velocity_estimator_ema.module.", the EMA weights the demo samples with).
func loadFLiToGenerator(cfg FLiToGenConfig, get func(string) (*tensor.Tensor, error), prefix string, nBlocks int, dev device.Device) (*FLiToGenerator, error) {
	l := &flitoLoader{get: func(n string) (*tensor.Tensor, error) { return get(prefix + n) }, dev: dev}
	m := &FLiToGenerator{Cfg: cfg, dev: dev}
	for i, n := range []string{"time_start", "time_end", "time_delta"} {
		if cfg.TimeTokens[i] > 0 {
			m.Times[i] = flitoTime{l.lin("time_embedder_dict."+n+".mlp.0", true), l.lin("time_embedder_dict."+n+".mlp.2", true)}
		}
	}
	m.CondPos, m.Pos = l.raw("cond_pos_mtx"), l.raw("pos_mtx")
	m.ZProj = l.lin("z_proj", true)
	m.YFC1, m.YFC2 = l.lin("cond_embedder.y_proj.fc1", true), l.lin("cond_embedder.y_proj.fc2", true)
	for i := range nBlocks {
		p := fmt.Sprintf("shared_blocks.%d.", i)
		m.Blocks = append(m.Blocks, flitoBlock{
			QKV: l.lin(p+"attn.linear_qkv", true), Out: l.lin(p+"attn.linear_out", true),
			NormQ: l.rms(p+"attn.rmsnorm_q", 1e-8), NormK: l.rms(p+"attn.rmsnorm_k", 1e-8),
			Norm1: l.rms(p+"norm1", 1e-6), Norm2: l.rms(p+"norm2", 1e-6),
			AttnScale: l.raw(p + "attn_scale"), MLPGain: l.raw(p + "mlp_scale"),
			W1: l.lin(p+"mlp.w1", false), W2: l.lin(p+"mlp.w2", true), W3: l.lin(p+"mlp.w3", false),
		})
	}
	m.FinalNorm = l.rms("modality_final_layers.0.norm", 1e-6)
	m.FinalLin = l.lin("modality_final_layers.0.linear", true)
	if l.err != nil {
		return nil, l.err
	}
	return m, nil
}

func loadFLiToEncoder(dino *DINOv2, get func(string) (*tensor.Tensor, error), dev device.Device) (*FLiToEncoder, error) {
	l := &flitoLoader{get: get, dev: dev}
	e := &FLiToEncoder{DINO: dino, Patch: l.lin("patch_encoder.learnable_model", true), Padding: l.raw("patch_encoder.learnable_paddings")}
	if l.err != nil {
		return nil, l.err
	}
	n := 4 * dino.Cfg.HiddenSize
	one := make([]float32, n)
	for i := range one {
		one[i] = 1
	}
	var err error
	if e.ones, err = tensor.New(one, []int{n}, dev); err != nil {
		return nil, err
	}
	if e.zeros, err = tensor.Zeros(dtype.F32, []int{n}, dev); err != nil {
		return nil, err
	}
	return e, nil
}

// FLiTo is the whole model: the image encoder, the generator and the LiTo
// tokenizer's voxel and Gaussian decoders (TRELLIS's structure decoder,
// between the two, is loaded separately).
type FLiTo struct {
	Encoder   *FLiToEncoder
	Generator *FLiToGenerator   // the mean-flow generators (flito_1step, flito_4step_mfinit)
	FM        *FLiToFMGenerator // or the flow-matching ones (flito_teacher_fm, flito_4step_dmdinit)
	Voxel     *FLiToVoxelDecoder
	GS        *FLiToGSDecoder
}

// countBlocks counts the names prefix<i>suffix.
func countBlocks(names []string, prefix, suffix string) int {
	n := 0
	for _, name := range names {
		if strings.HasPrefix(name, prefix) && strings.HasSuffix(name, suffix) && !strings.Contains(strings.TrimSuffix(strings.TrimPrefix(name, prefix), suffix), ".") {
			n++
		}
	}
	return n
}

// LoadFLiTo opens a FLiTo checkpoint (flito_1step.ckpt: the EMA generator,
// the patch encoder's projection and the LiTo tokenizer it was trained
// against) and pairs it with DINOv2 ViT-L/14 with registers (dinoDir: a
// facebook/dinov2-with-registers-large folder, the weights torch.hub's
// dinov2_vitl14_reg has). A checkpoint whose generator is the
// flow-matching DiT (flito_teacher_fm, flito_4step_dmdinit) loads into FM
// with FLiToTeacherFMConfig's shape; cfg is the mean-flow one's.
func LoadFLiTo(ckpt, dinoDir string, cfg FLiToGenConfig, gs FLiToGSConfig, dev device.Device) (*FLiTo, error) {
	f, err := pth.Open(ckpt, "state_dict")
	if err != nil {
		return nil, err
	}
	defer f.Close()
	get := func(n string) (*tensor.Tensor, error) { return f.Get(n, device.CPU()) }
	names := f.Names()
	const gen, vox, gsd = "velocity_estimator_ema.module.", "pretrained_tokenizer.voxel_decoder.", "pretrained_tokenizer.gs_decoder."
	nGen := countBlocks(names, gen+"shared_blocks.", ".attn_scale")
	nFM := countBlocks(names, gen+"blocks.", ".scale_shift_table")
	nVox := countBlocks(names, vox+"net.encoder.blocks.", ".ca_ln.weight")
	nVoxSelf := countBlocks(names, vox+"net.encoder.blocks.0.ln1_layers.", ".weight")
	nGS := countBlocks(names, gsd+"perceiver.blocks.", ".ca_ln.weight")
	if nGen+nFM == 0 || nVox == 0 || nGS == 0 {
		return nil, fmt.Errorf("flito: %s: %d generator, %d voxel-decoder and %d Gaussian-decoder blocks; is it a FLiTo checkpoint?", ckpt, nGen+nFM, nVox, nGS)
	}
	m := &FLiTo{}
	if nGen > 0 {
		m.Generator, err = loadFLiToGenerator(cfg, get, gen, nGen, dev)
	} else {
		m.FM, err = loadFLiToFMGenerator(FLiToTeacherFMConfig, get, gen, nFM, dev)
	}
	if err != nil {
		return nil, err
	}
	if m.Voxel, err = loadFLiToVoxelDecoder(get, vox, nVox, nVoxSelf, 8, dev); err != nil {
		return nil, err
	}
	if m.GS, err = loadFLiToGSDecoder(gs, get, gsd, nGS, dev); err != nil {
		return nil, err
	}
	dino, err := LoadDINOv2(dinoDir, dev)
	if err != nil {
		return nil, err
	}
	if m.Encoder, err = loadFLiToEncoder(dino, get, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// LoadFLiToFromTensors builds both parts from a flat tensor map (the tiny
// test fixture): the generator under prefix, the encoder's projection under
// patch_encoder.
func LoadFLiToFromTensors(hf map[string]*tensor.Tensor, dino *DINOv2, cfg FLiToGenConfig, prefix string, nBlocks int, dev device.Device) (*FLiToEncoder, *FLiToGenerator, error) {
	get := func(n string) (*tensor.Tensor, error) {
		t, ok := hf[n]
		if !ok {
			return nil, fmt.Errorf("missing")
		}
		return t, nil
	}
	g, err := loadFLiToGenerator(cfg, get, prefix, nBlocks, dev)
	if err != nil {
		return nil, nil, err
	}
	e, err := loadFLiToEncoder(dino, get, dev)
	if err != nil {
		return nil, nil, err
	}
	return e, g, nil
}

var flitoMean, flitoStd = [3]float32{0.485, 0.456, 0.406}, [3]float32{0.229, 0.224, 0.225}

// Encode makes the image tokens from straight RGB (1, 3, H, W) and alpha
// (1, 1, H, W) in [0, 1], H and W multiples of 14 (FLiTo: 518).
func (e *FLiToEncoder) Encode(rgb, alpha *tensor.Tensor) (*tensor.Tensor, error) {
	H, W := rgb.Dim(2), rgb.Dim(3)
	P := e.DINO.Cfg.PatchSize
	if H%P != 0 || W%P != 0 {
		return nil, fmt.Errorf("flito: image %dx%d is not a multiple of %d", W, H, P)
	}
	r, err := rgb.To(device.CPU())
	if err != nil {
		return nil, err
	}
	a, err := alpha.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if r, err = r.Contiguous(); err != nil {
		return nil, err
	}
	if a, err = a.Contiguous(); err != nil {
		return nil, err
	}
	rv, av := tensor.MustSlice[float32](r), tensor.MustSlice[float32](a)
	n := H * W
	in := make([]float32, 4*n) // normalised premultiplied RGB, then alpha
	for c := range 3 {
		for i := range n {
			in[c*n+i] = (rv[c*n+i]*av[i] - flitoMean[c]) / flitoStd[c]
		}
	}
	copy(in[3*n:], av)
	dev := e.Padding.Device()
	px, err := tensor.New(in, []int{1, 4, H, W}, dev)
	if err != nil {
		return nil, err
	}
	rgbN, err := narrowContig(px, 1, 0, 3)
	if err != nil {
		return nil, err
	}
	hs, err := e.DINO.Stages(rgbN, []int{5, 12, 18, 24})
	if err != nil {
		return nil, err
	}
	dino, err := ops.Concat(hs, 2)
	if err != nil {
		return nil, err
	}
	if dino, err = ops.LayerNorm(dino, e.ones, e.zeros, 1e-5); err != nil {
		return nil, err
	}
	h, w := H/P, W/P
	x, err := px.Reshape(1, 4, h, P, w, P)
	if err == nil {
		x, err = permuteContig(x, 0, 2, 4, 1, 3, 5)
	}
	if err == nil {
		x, err = x.Reshape(1, h*w, 4*P*P)
	}
	if err == nil {
		x, err = e.Patch.Forward(x)
	}
	if err != nil {
		return nil, err
	}
	pad, err := e.Padding.Reshape(1, e.Padding.Dim(0), e.Padding.Dim(1))
	if err != nil {
		return nil, err
	}
	if x, err = ops.Concat([]*tensor.Tensor{pad, x}, 1); err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{dino, x}, 2)
}

// Forward is one call of the generator: the mean velocity (1, NumLatent,
// DimLatent) from tStart to tEnd for latents x and image tokens cond.
func (m *FLiToGenerator) Forward(x *tensor.Tensor, tStart, tEnd float32, cond *tensor.Tensor) (*tensor.Tensor, error) {
	cfg := m.Cfg
	var toks []*tensor.Tensor
	for i, t := range []float32{tStart, tEnd, tEnd - tStart} {
		if cfg.TimeTokens[i] == 0 {
			continue
		}
		e, err := wanTimestepEmbedding([]float32{t}, 256, m.dev)
		if err == nil {
			e, err = m.Times[i].L1.Forward(e)
		}
		if err == nil {
			e, err = ops.SiLU(e)
		}
		if err == nil {
			e, err = m.Times[i].L2.Forward(e)
		}
		if err != nil {
			return nil, err
		}
		for range cfg.TimeTokens[i] {
			toks = append(toks, e)
		}
	}
	tt, err := ops.Concat(toks, 0)
	if err == nil {
		tt, err = ops.Add(tt, m.CondPos)
	}
	if err == nil {
		tt, err = tt.Reshape(1, tt.Dim(0), tt.Dim(1))
	}
	if err != nil {
		return nil, err
	}
	c, err := m.YFC1.Forward(cond)
	if err == nil {
		c, err = ops.Gelu(c)
	}
	if err == nil {
		c, err = m.YFC2.Forward(c)
	}
	if err != nil {
		return nil, err
	}
	z, err := m.ZProj.Forward(x)
	if err == nil {
		z, err = ops.Add(z, m.Pos)
	}
	if err != nil {
		return nil, err
	}
	h, err := ops.Concat([]*tensor.Tensor{z, c, tt}, 1)
	if err != nil {
		return nil, err
	}
	for i := range m.Blocks {
		if h, err = m.block(&m.Blocks[i], h); err != nil {
			return nil, fmt.Errorf("flito block %d: %w", i, err)
		}
	}
	if h, err = narrowContig(h, 1, 0, cfg.NumLatent); err != nil {
		return nil, err
	}
	if h, err = m.FinalNorm.Forward(h); err != nil {
		return nil, err
	}
	return m.FinalLin.Forward(h)
}

func (m *FLiToGenerator) block(b *flitoBlock, x *tensor.Tensor) (*tensor.Tensor, error) {
	B, S := x.Dim(0), x.Dim(1)
	D, H := m.Cfg.DimHidden, m.Cfg.NumHeads
	n, err := b.Norm1.Forward(x)
	if err != nil {
		return nil, err
	}
	qkv, err := b.QKV.Forward(n)
	if err != nil {
		return nil, err
	}
	var p [3]*tensor.Tensor
	for i := range p {
		if p[i], err = narrowContig(qkv, 2, i*D, D); err != nil {
			return nil, err
		}
	}
	if p[0], err = b.NormQ.Forward(p[0]); err != nil {
		return nil, err
	}
	if p[1], err = b.NormK.Forward(p[1]); err != nil {
		return nil, err
	}
	for i := range p {
		if p[i], err = p[i].Reshape(B, S, H, D/H); err != nil {
			return nil, err
		}
	}
	a, err := attendRotated(p[0], p[1], p[2], b.QKV.Mixed16)
	if err == nil {
		a, err = b.Out.Forward(a)
	}
	if err == nil {
		a, err = ops.Mul(a, b.AttnScale)
	}
	if err == nil {
		x, err = ops.Add(x, a)
	}
	if err != nil {
		return nil, err
	}
	if n, err = b.Norm2.Forward(x); err != nil {
		return nil, err
	}
	g, err := b.W1.Forward(n)
	if err == nil {
		g, err = ops.SiLU(g)
	}
	var u *tensor.Tensor
	if err == nil {
		u, err = b.W3.Forward(n)
	}
	if err == nil {
		g, err = ops.Mul(g, u)
	}
	if err == nil {
		g, err = b.W2.Forward(g)
	}
	if err == nil {
		g, err = ops.Mul(g, b.MLPGain)
	}
	if err != nil {
		return nil, err
	}
	return ops.Add(x, g)
}

// Sample runs the generator's Euler steps over linspace(0, 1, steps + 1)
// (t_eps 0) from the noise x (1, NumLatent, DimLatent) and returns the
// unnormalised latents (x · LatentStd + LatentMean).
func (m *FLiToGenerator) Sample(x, cond *tensor.Tensor, steps int) (*tensor.Tensor, error) {
	if steps < 1 {
		steps = 1
	}
	x, err := m.SampleSteps(x, cond, steps, 0, steps)
	if err != nil {
		return nil, err
	}
	return ops.Affine(x, float64(m.Cfg.LatentStd), float64(m.Cfg.LatentMean))
}

// SampleSteps runs Euler steps [from, to) of a steps-step Sample from the
// normalised state x at time from/steps and returns the normalised state at
// to/steps.
func (m *FLiToGenerator) SampleSteps(x, cond *tensor.Tensor, steps, from, to int) (*tensor.Tensor, error) {
	if steps < 1 || from < 0 || to > steps || from > to {
		return nil, fmt.Errorf("flito: steps [%d, %d) of %d", from, to, steps)
	}
	for i := from; i < to; i++ {
		t0, t1 := float32(i)/float32(steps), float32(i+1)/float32(steps)
		u, err := m.Forward(x, t0, t1, cond)
		if err == nil {
			u, err = ops.Affine(u, float64(t1-t0), 0)
		}
		if err == nil {
			x, err = ops.Add(x, u)
		}
		if err != nil {
			return nil, err
		}
	}
	return x, nil
}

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

// FLiTo's flow-matching generators (flito_teacher_fm, the LiTo teacher the
// FLiTo models are distilled from, and flito_4step_dmdinit, initialised
// from it) are lito.models.dit.DiffusionTransformer: the latents (a linear,
// a LayerNorm, plus pos_proj of a learned positional matrix) through adaLN
// DiT blocks (self attention with q/k RMSNorm, cross attention to the
// embedded image tokens, a SwiGLU MLP, each modulated by six vectors from
// a Fourier time embedding) and an adaLN final layer, giving the velocity
// at time t. They are sampled by an ODE solver from t_eps to 1, optionally
// with classifier-free guidance against the image tokens replaced by a
// learned null token.

// FLiToFMConfig is the flow-matching generator's shape and sampler time
// grid.
type FLiToFMConfig struct {
	NumLatent, DimLatent int
	DimHidden, NumHeads  int
	TEps                 float32 // the time grid's start (1e-4)
	LatentMean           float32
	LatentStd            float32
}

// FLiToTeacherFMConfig is flito_teacher_fm's and flito_4step_dmdinit's
// generator: 28 blocks of 1152 with 16 heads.
var FLiToTeacherFMConfig = FLiToFMConfig{NumLatent: 8192, DimLatent: 32, DimHidden: 1152, NumHeads: 16, TEps: 1e-4,
	LatentMean: 0.0661, LatentStd: 1.6464}

type flitoDiTBlock struct {
	Table      [6]*tensor.Tensor // scale_shift_table rows: shift, scale, gate (attention), shift, scale, gate (MLP)
	SA         flitoSA
	CA         flitoCA
	W1, W2, W3 *nn.Linear
}

// FLiToFMGenerator is dit.DiffusionTransformer.
type FLiToFMGenerator struct {
	Cfg            FLiToFMConfig
	Freqs          []float32 // the time embedding's bands
	TProj1, TProj2 *nn.Linear
	T0             *nn.Linear
	YFC1, YFC2     *nn.Linear
	YNull          *tensor.Tensor // y_embedding (DimCond,): a dropped image token
	ZProj          *nn.Linear
	ZLN            flitoLN
	Pos            *tensor.Tensor // pos_proj(pos_mtx), (NumLatent, D)
	Blocks         []flitoDiTBlock
	FinalAda1      *nn.Linear
	FinalAda2      *nn.Linear
	FinalLin       *nn.Linear
	ones, zeros    *tensor.Tensor
	dev            device.Device
}

func loadFLiToFMGenerator(cfg FLiToFMConfig, get func(string) (*tensor.Tensor, error), prefix string, nBlocks int, dev device.Device) (*FLiToFMGenerator, error) {
	l := &flitoLoader{get: func(n string) (*tensor.Tensor, error) { return get(prefix + n) }, dev: dev}
	m := &FLiToFMGenerator{Cfg: cfg, dev: dev,
		TProj1: l.lin("t_proj.0", true), TProj2: l.lin("t_proj.2", true), T0: l.lin("t0_proj.1", true),
		YFC1: l.lin("cond_embedder.y_proj.fc1", true), YFC2: l.lin("cond_embedder.y_proj.fc2", true),
		YNull: l.raw("cond_embedder.y_embedding"), ZProj: l.lin("z_proj", true), ZLN: l.ln("z_proj_ln"),
		FinalAda1: l.lin("final_layer.adaLN_modulation.0", true), FinalAda2: l.lin("final_layer.adaLN_modulation.2", true),
		FinalLin: l.lin("final_layer.linear", true)}
	_, fb := l.host("t_embedder.freq_bands")
	posMtx := l.raw("pos_mtx")
	posProj := l.lin("pos_proj", true)
	for i := range nBlocks {
		p := fmt.Sprintf("blocks.%d.", i)
		b := flitoDiTBlock{SA: l.sa(p+"attn", cfg.NumHeads, true), CA: l.ca(p+"cross_attn", cfg.NumHeads, true),
			W1: l.lin(p+"mlp.w1", false), W2: l.lin(p+"mlp.w2", true), W3: l.lin(p+"mlp.w3", false)}
		tab := l.raw(p + "scale_shift_table")
		for k := range 6 {
			if l.err == nil {
				b.Table[k], l.err = narrowContig(tab, 0, k, 1)
			}
			if l.err == nil {
				b.Table[k], l.err = b.Table[k].Reshape(cfg.DimHidden)
			}
		}
		m.Blocks = append(m.Blocks, b)
	}
	if l.err != nil {
		return nil, l.err
	}
	m.Freqs = append([]float32(nil), fb...)
	var err error
	if m.Pos, err = posProj.Forward(posMtx); err != nil {
		return nil, err
	}
	one := make([]float32, cfg.DimHidden)
	for i := range one {
		one[i] = 1
	}
	if m.ones, err = tensor.New(one, []int{cfg.DimHidden}, dev); err != nil {
		return nil, err
	}
	if m.zeros, err = tensor.Zeros(dtype.F32, []int{cfg.DimHidden}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// EmbedCond is ConditionEmbedder (eval): the image tokens (1, M, DimCond)
// through y_proj; uncond replaces every token by y_embedding first (the
// dropped condition of classifier-free guidance).
func (m *FLiToFMGenerator) EmbedCond(cond *tensor.Tensor, uncond bool) (*tensor.Tensor, error) {
	c := cond
	if uncond {
		z, err := ops.Affine(cond, 0, 0)
		if err == nil {
			c, err = ops.Add(z, m.YNull)
		}
		if err != nil {
			return nil, err
		}
	}
	h, err := m.YFC1.Forward(c)
	if err == nil {
		h, err = ops.Gelu(h)
	}
	if err != nil {
		return nil, err
	}
	return m.YFC2.Forward(h)
}

// modulateFM is pixart_modulate: x (1 + scale) + shift.
func modulateFM(x, shift, scale *tensor.Tensor) (*tensor.Tensor, error) {
	s, err := ops.Affine(scale, 1, 1)
	if err == nil {
		x, err = ops.Mul(x, s)
	}
	if err != nil {
		return nil, err
	}
	return ops.Add(x, shift)
}

// Velocity is one forward: the velocity (1, NumLatent, DimLatent) at time t
// for latents x and embedded image tokens y (EmbedCond).
func (m *FLiToFMGenerator) Velocity(x *tensor.Tensor, t float32, y *tensor.Tensor) (*tensor.Tensor, error) {
	D := m.Cfg.DimHidden
	nf := len(m.Freqs)
	te := make([]float32, 2*nf)
	for i, f := range m.Freqs {
		a := float64(t * f)
		te[i], te[nf+i] = float32(math.Sin(a)), float32(math.Cos(a))
	}
	tt, err := tensor.New(te, []int{1, 2 * nf}, m.dev)
	if err == nil {
		tt, err = m.TProj1.Forward(tt)
	}
	if err == nil {
		tt, err = ops.SiLU(tt)
	}
	if err == nil {
		tt, err = m.TProj2.Forward(tt) // t_proj (1, D)
	}
	var t0 *tensor.Tensor
	if err == nil {
		t0, err = ops.SiLU(tt)
	}
	if err == nil {
		t0, err = m.T0.Forward(t0) // (1, 6 D)
	}
	if err != nil {
		return nil, err
	}
	var mods [6]*tensor.Tensor
	for k := range mods {
		if mods[k], err = narrowContig(t0, 1, k*D, D); err == nil {
			mods[k], err = mods[k].Reshape(D)
		}
		if err != nil {
			return nil, err
		}
	}
	h, err := m.ZProj.Forward(x)
	if err == nil {
		h, err = m.ZLN.forward(h, 1e-6)
	}
	if err == nil {
		h, err = ops.Add(h, m.Pos)
	}
	if err != nil {
		return nil, err
	}
	for i := range m.Blocks {
		if h, err = m.block(&m.Blocks[i], h, y, mods); err != nil {
			return nil, fmt.Errorf("flito fm block %d: %w", i, err)
		}
	}
	ada, err := m.FinalAda1.Forward(tt)
	if err == nil {
		ada, err = ops.SiLU(ada)
	}
	if err == nil {
		ada, err = m.FinalAda2.Forward(ada)
	}
	var shift, scale *tensor.Tensor
	if err == nil {
		shift, err = narrowContig(ada, 1, 0, D)
	}
	if err == nil {
		scale, err = narrowContig(ada, 1, D, D)
	}
	if err == nil {
		h, err = ops.LayerNorm(h, m.ones, m.zeros, 1e-6)
	}
	if err == nil {
		h, err = modulateFM(h, shift, scale)
	}
	if err != nil {
		return nil, err
	}
	return m.FinalLin.Forward(h)
}

func (m *FLiToFMGenerator) block(b *flitoDiTBlock, x, y *tensor.Tensor, t0 [6]*tensor.Tensor) (*tensor.Tensor, error) {
	var mod [6]*tensor.Tensor
	var err error
	for k := range mod {
		if mod[k], err = ops.Add(b.Table[k], t0[k]); err != nil {
			return nil, err
		}
	}
	n, err := ops.LayerNorm(x, m.ones, m.zeros, 1e-6)
	if err == nil {
		n, err = modulateFM(n, mod[0], mod[1])
	}
	if err == nil {
		n, err = b.SA.forward(n)
	}
	if err == nil {
		n, err = ops.Mul(n, mod[2])
	}
	if err == nil {
		x, err = ops.Add(x, n)
	}
	if err != nil {
		return nil, err
	}
	if y != nil {
		k, v, err := b.CA.kv(y)
		if err != nil {
			return nil, err
		}
		a, err := b.CA.forward(x, k, v)
		if err == nil {
			x, err = ops.Add(x, a)
		}
		if err != nil {
			return nil, err
		}
	}
	// norm2 replaces x: the MLP's residual starts from the normalised x
	if x, err = ops.LayerNorm(x, m.ones, m.zeros, 1e-6); err != nil {
		return nil, err
	}
	h, err := modulateFM(x, mod[3], mod[4])
	if err != nil {
		return nil, err
	}
	g, err := b.W1.Forward(h)
	if err == nil {
		g, err = ops.SiLU(g)
	}
	var u *tensor.Tensor
	if err == nil {
		u, err = b.W3.Forward(h)
	}
	if err == nil {
		g, err = ops.Mul(g, u)
	}
	if err == nil {
		g, err = b.W2.Forward(g)
	}
	if err == nil {
		g, err = ops.Mul(g, mod[5])
	}
	if err != nil {
		return nil, err
	}
	return ops.Add(x, g)
}

// FLiToSampler is a flow-matching sampler (the release's sampler recipes).
type FLiToSampler struct {
	Method   string  // "euler" or "heun"
	Steps    int     // integrator steps
	CFGScale float32 // ≤ 1: no guidance
}

// Sample integrates dx/dt = v(t, x) over linspace(TEps, 1, Steps + 1) from
// the noise x (1, NumLatent, DimLatent) for the image tokens cond, as
// LiToDiTTrainer.flow_matching_sampling and odelibs.ode_solvers do, and
// returns the unnormalised latents (x · LatentStd + LatentMean). With
// guidance the velocity is uncond + s (cond - uncond).
func (m *FLiToFMGenerator) Sample(x, cond *tensor.Tensor, s FLiToSampler) (*tensor.Tensor, error) {
	x, err := m.SampleSteps(x, cond, s, 0, s.Steps)
	if err != nil {
		return nil, err
	}
	return ops.Affine(x, float64(m.Cfg.LatentStd), float64(m.Cfg.LatentMean))
}

// SampleSteps runs integrator steps [from, to) of Sample from the
// normalised state x at ts[from] and returns the normalised state at ts[to].
func (m *FLiToFMGenerator) SampleSteps(x, cond *tensor.Tensor, s FLiToSampler, from, to int) (*tensor.Tensor, error) {
	if s.Steps < 1 {
		return nil, fmt.Errorf("flito: %d sampler steps", s.Steps)
	}
	if from < 0 || to > s.Steps || from > to {
		return nil, fmt.Errorf("flito: steps [%d, %d) of %d", from, to, s.Steps)
	}
	if s.Method != "euler" && s.Method != "heun" {
		return nil, fmt.Errorf("flito: sampler %q (want euler or heun)", s.Method)
	}
	yc, err := m.EmbedCond(cond, false)
	if err != nil {
		return nil, err
	}
	var yu *tensor.Tensor
	if s.CFGScale > 1 {
		if yu, err = m.EmbedCond(cond, true); err != nil {
			return nil, err
		}
	}
	vel := func(t float32, x *tensor.Tensor) (*tensor.Tensor, error) {
		vc, err := m.Velocity(x, t, yc)
		if err != nil || yu == nil {
			return vc, err
		}
		vu, err := m.Velocity(x, t, yu)
		if err != nil {
			return nil, err
		}
		d, err := ops.Sub(vc, vu)
		if err == nil {
			d, err = ops.Affine(d, float64(s.CFGScale), 0)
		}
		if err != nil {
			return nil, err
		}
		return ops.Add(vu, d)
	}
	ts := flitoLinspace(m.Cfg.TEps, 1, s.Steps+1)
	for i := from; i < to; i++ {
		h := ts[i+1] - ts[i]
		d, err := vel(ts[i], x)
		if err != nil {
			return nil, err
		}
		step, err := ops.Affine(d, float64(h), 0)
		if err != nil {
			return nil, err
		}
		xn, err := ops.Add(x, step)
		if err != nil {
			return nil, err
		}
		if s.Method == "heun" {
			d2, err := vel(ts[i+1], xn)
			if err == nil {
				d2, err = ops.Add(d, d2)
			}
			if err == nil {
				d2, err = ops.Affine(d2, float64(h*0.5), 0)
			}
			if err == nil {
				xn, err = ops.Add(x, d2)
			}
			if err != nil {
				return nil, err
			}
		}
		x = xn
	}
	return x, nil
}

// flitoLinspace is torch.linspace(a, b, n) in F32: the first half from a
// upwards, the rest from b downwards, as ATen computes it.
func flitoLinspace(a, b float32, n int) []float32 {
	out := make([]float32, n)
	if n == 1 {
		out[0] = a
		return out
	}
	step := (b - a) / float32(n-1)
	half := n / 2
	for i := range n {
		if i < half {
			out[i] = a + step*float32(i)
		} else {
			out[i] = b - step*float32(n-1-i)
		}
	}
	return out
}

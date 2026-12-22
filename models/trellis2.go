package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TRELLIS.2 (microsoft/TRELLIS.2-4B) flow models and sampler. Both flows
// are the same DiT on tokens:
//
//	SparseStructureFlowModel  dense: the 16³ × 8 occupancy latent, one
//	                          token per voxel
//	SLatFlowModel             sparse: one token per occupied voxel (no
//	                          conv stages around the transformer, unlike
//	                          TRELLIS v1's), optional concat_cond channels
//
// Each block is ModulatedTransformerCrossBlock: shared adaLN modulation
// (share_mod: one adaLN for the model plus a learned per-block offset
// "modulation"), self attention with per-head RMS-normalised q / k and 3-D
// rotary position embedding of the voxel coordinates (pe_mode "rope":
// per axis head_dim / 2 / 3 frequency pairs, the rest unrotated),
// cross attention to the DINOv3 image tokens (q / k RMS-normalised too) and
// a tanh-GELU FFN. The sampler is FlowEulerGuidanceIntervalSampler with
// TRELLIS.2's guidance: v = w·v(cond) + (1 − w)·v(neg) inside the
// guidance interval, then CFG rescale of the predicted x_0 to the
// conditional prediction's standard deviation.

// Trellis2FlowArgs are SparseStructureFlowModel's / SLatFlowModel's
// constructor arguments (TRELLIS.2).
type Trellis2FlowArgs struct {
	Resolution      int        `json:"resolution"`
	InChannels      int        `json:"in_channels"`
	OutChannels     int        `json:"out_channels"`
	ModelChannels   int        `json:"model_channels"`
	CondChannels    int        `json:"cond_channels"`
	NumBlocks       int        `json:"num_blocks"`
	NumHeads        int        `json:"num_heads"`
	NumHeadChannels int        `json:"num_head_channels"`
	MLPRatio        float64    `json:"mlp_ratio"`
	PEMode          string     `json:"pe_mode"`
	RopeFreq        [2]float64 `json:"rope_freq"`
	ShareMod        bool       `json:"share_mod"`
	QKRMSNorm       bool       `json:"qk_rms_norm"`
	QKRMSNormCross  bool       `json:"qk_rms_norm_cross"`
	DType           string     `json:"dtype"`
	// ImageAttnMode is Pixal3D's addition: "proj" adds, in each block,
	// proj_linear of per-token projected image features to the cross
	// attention's output ((Sparse)ProjectAttention); "" or "cross" is
	// TRELLIS.2's plain cross attention.
	ImageAttnMode  string `json:"image_attn_mode"`
	ProjInChannels int    `json:"proj_in_channels"` // proj mode: the features' width (default cond_channels)
}

// trellis2ReadConfig reads a TRELLIS.2 checkpoint config ({"name",
// "args"}) into args, returning the class name.
func trellis2ReadConfig(path string, args any) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	var c struct {
		Name string          `json:"name"`
		Args json.RawMessage `json:"args"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return "", fmt.Errorf("%s: %w", path, err)
	}
	if err := json.Unmarshal(c.Args, args); err != nil {
		return "", fmt.Errorf("%s: %w", path, err)
	}
	return c.Name, nil
}

// trellis2Block is TRELLIS.2's ModulatedTransformerCrossBlock (dense and
// sparse alike for one object).
type trellis2Block struct {
	AdaLN       *nn.Linear     // after SiLU, 6C; nil with share_mod
	Mod         *tensor.Tensor // share_mod: the block's modulation (6C)
	Self, Cross *idolMHA
	Proj        *nn.Linear // Pixal3D's proj_linear (proj mode only)
	Norm2       idolNorm
	FFN         idolFFN
}

// trellis2Rope is the rotary table of one token set: cos / sin (1, L, 1,
// D/2, 1) per interleaved pair.
type trellis2Rope struct{ cos, sin *tensor.Tensor }

// trellis2RopeTables is (Sparse)RotaryPositionEmbedder: pair a·F + i of a
// token at (x, y, z) turns by coord[a] · f_i, f_i = r0 / r1^(i / F), F =
// D / 2 / 3 (F32 as torch computes it); pairs past 3F do not turn.
func trellis2RopeTables(coords [][3]int32, D int, freq [2]float64, dev device.Device) (trellis2Rope, error) {
	half := D / 2
	F := half / 3
	fs := make([]float32, F)
	for i := range fs {
		fs[i] = float32(freq[0]) / float32(math.Pow(freq[1], float64(float32(i)/float32(F))))
	}
	L := len(coords)
	cs, sn := make([]float32, L*half), make([]float32, L*half)
	for t, c := range coords {
		for p := range half {
			a := 0.0
			if p < 3*F {
				a = float64(float32(c[p/F]) * fs[p%F])
			}
			cs[t*half+p] = float32(math.Cos(a))
			sn[t*half+p] = float32(math.Sin(a))
		}
	}
	ct, err := tensor.New(cs, []int{1, L, 1, half, 1}, dev)
	if err != nil {
		return trellis2Rope{}, err
	}
	st, err := tensor.New(sn, []int{1, L, 1, half, 1}, dev)
	return trellis2Rope{ct, st}, err
}

// rotate turns the interleaved pairs of x (B, L, H, D): (x0 + i x1) ·
// (cos + i sin).
func (r trellis2Rope) rotate(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, L, H, D := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	p := o.reshape(x, B, L, H, D/2, 2)
	x0, x1 := o.narrow(p, 4, 0, 1), o.narrow(p, 4, 1, 1)
	y0 := o.sub(o.mul(x0, r.cos), o.mul(x1, r.sin))
	y1 := o.add(o.mul(x0, r.sin), o.mul(x1, r.cos))
	return o.reshape(o.cat(4, y0, y1), B, L, H, D)
}

// selfAttn is SparseMultiHeadAttention / MultiHeadAttention (self, full):
// qkv, per-head RMS norm of q and k, RoPE (when rope.cos is set), SDPA.
func (b *trellis2Block) selfAttn(o *iop, c *idolCommon, x *tensor.Tensor, rope trellis2Rope) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	a := b.Self
	B, L := x.Dim(0), x.Dim(1)
	D := c.C / c.H
	qkv := o.reshape(o.lin(a.QKV, x), B, L, 3, c.H, D)
	q := o.reshape(o.narrow(qkv, 2, 0, 1), B, L, c.H, D)
	k := o.reshape(o.narrow(qkv, 2, 1, 1), B, L, c.H, D)
	v := o.reshape(o.narrow(qkv, 2, 2, 1), B, L, c.H, D)
	if a.QNorm != nil {
		q, k = c.mhRMS(o, q, a.QNorm), c.mhRMS(o, k, a.KNorm)
	}
	if rope.cos != nil {
		q, k = rope.rotate(o, q), rope.rotate(o, k)
	}
	return o.lin(a.Out, idolSelfAttend(o, a.QKV, q, k, v))
}

func (b *trellis2Block) forward(o *iop, c *idolCommon, x, temb, ctx, proj *tensor.Tensor, rope trellis2Rope) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	var mod *tensor.Tensor
	if b.AdaLN != nil {
		mod = o.lin(b.AdaLN, o.un(ops.SiLU, temb))
	} else {
		mod = o.add(temb, b.Mod)
	}
	m := idolChunks(o, mod, 6) // shift, scale, gate (msa), shift, scale, gate (mlp)
	h := idolModulate(o, c.norm(o, idolNorm{}, x), m[0], m[1])
	x = o.add(x, o.mul(b.selfAttn(o, c, h, rope), m[2]))
	cross := b.Cross.forward(o, c, c.norm(o, b.Norm2, x), ctx)
	if b.Proj != nil { // ProjectAttention: proj_linear(proj) + cross attention
		cross = o.add(o.lin(b.Proj, proj), cross)
	}
	x = o.add(x, cross)
	h = idolModulate(o, c.norm(o, idolNorm{}, x), m[3], m[4])
	return o.add(x, o.mul(b.FFN.forward(o, h), m[5]))
}

// Trellis2Flow is TRELLIS.2's SparseStructureFlowModel (Sparse false) or
// SLatFlowModel (Sparse true).
type Trellis2Flow struct {
	Args   Trellis2FlowArgs
	Sparse bool
	TEmbed idolTimeEmbed
	AdaLN  *nn.Linear // share_mod only
	Input  *nn.Linear
	Blocks []*trellis2Block
	Out    *nn.Linear
	c      *idolCommon
	dense  *trellis2Rope  // the dense grid's table
	last   *TrellisGrid   // the sparse grid of the cached table
	lastT  trellis2Rope   // its table
	pe     *tensor.Tensor // dense APE (1, R³, C), pe_mode ape only
}

// LoadTrellis2Flow loads ckpts/<name> (base path without extension: .json
// and .safetensors) onto dev. Under nn.WithWeightStorage16 the linears keep
// 16-bit weights.
func LoadTrellis2Flow(base string, dev device.Device) (*Trellis2Flow, error) {
	a := Trellis2FlowArgs{NumHeadChannels: 64, MLPRatio: 4, PEMode: "ape", RopeFreq: [2]float64{1, 10000}}
	name, err := trellis2ReadConfig(base+".json", &a)
	if err != nil {
		return nil, err
	}
	m := &Trellis2Flow{Args: a}
	switch name {
	case "SparseStructureFlowModel":
	case "SLatFlowModel", "ElasticSLatFlowModel":
		m.Sparse = true
	default:
		return nil, fmt.Errorf("trellis2 flow %s: model %q, want SparseStructureFlowModel or SLatFlowModel", base, name)
	}
	if a.NumHeads == 0 {
		a.NumHeads = a.ModelChannels / a.NumHeadChannels
		m.Args.NumHeads = a.NumHeads
	}
	if a.PEMode != "ape" && a.PEMode != "rope" {
		return nil, fmt.Errorf("trellis2 flow: pe_mode %q", a.PEMode)
	}
	proj := false
	switch a.ImageAttnMode {
	case "", "cross":
	case "proj":
		proj = true
		if a.ProjInChannels == 0 {
			m.Args.ProjInChannels = a.CondChannels
		}
	default:
		return nil, fmt.Errorf("trellis2 flow %s: image_attn_mode %q (want cross or proj)", base, a.ImageAttnMode)
	}
	l, err := newIdolLoader(base + ".safetensors")
	if err != nil {
		return nil, err
	}
	l.dev = dev
	if m.c, err = newIdolCommon(a.ModelChannels, a.NumHeads, dev); err != nil {
		return nil, err
	}
	m.TEmbed = idolTimeEmbed{L1: l.linear("t_embedder.mlp.0"), L2: l.linear("t_embedder.mlp.2")}
	m.Input, m.Out = l.linear("input_layer"), l.linear("out_layer")
	if a.ShareMod {
		m.AdaLN = l.linear("adaLN_modulation.1")
	}
	mha := func(name string, cross, norm bool) *idolMHA {
		h := &idolMHA{Out: l.linear(name + ".to_out")}
		if cross {
			h.Q, h.KV = l.linear(name+".to_q"), l.linear(name+".to_kv")
		} else {
			h.QKV = l.linear(name + ".to_qkv")
		}
		if norm {
			h.QNorm, h.KNorm = l.param(name+".q_rms_norm.gamma"), l.param(name+".k_rms_norm.gamma")
		}
		return h
	}
	for i := range a.NumBlocks {
		p := fmt.Sprintf("blocks.%d", i)
		b := &trellis2Block{Self: mha(p+".self_attn", false, a.QKRMSNorm), Norm2: l.norm(p + ".norm2"), FFN: l.ffn(p + ".mlp")}
		if proj {
			b.Cross, b.Proj = mha(p+".cross_attn.cross_attn_block", true, a.QKRMSNormCross), l.linear(p+".cross_attn.proj_linear")
		} else {
			b.Cross = mha(p+".cross_attn", true, a.QKRMSNormCross)
		}
		if a.ShareMod {
			b.Mod = l.param(p + ".modulation")
		} else {
			b.AdaLN = l.linear(p + ".adaLN_modulation.1")
		}
		m.Blocks = append(m.Blocks, b)
	}
	if l.err != nil {
		return nil, fmt.Errorf("trellis2 flow %s: %w", base, l.err)
	}
	return m, nil
}

// denseCoords is the R³ grid in meshgrid "ij" order.
func trellis2DenseCoords(R int) [][3]int32 {
	c := make([][3]int32, 0, R*R*R)
	for x := range R {
		for y := range R {
			for z := range R {
				c = append(c, [3]int32{int32(x), int32(y), int32(z)})
			}
		}
	}
	return c
}

func (m *Trellis2Flow) rope(g *TrellisGrid) (trellis2Rope, error) {
	if m.Args.PEMode != "rope" {
		return trellis2Rope{}, nil
	}
	D := m.Args.ModelChannels / m.Args.NumHeads
	if g == nil {
		if m.dense == nil {
			r, err := trellis2RopeTables(trellis2DenseCoords(m.Args.Resolution), D, m.Args.RopeFreq, m.c.dev)
			if err != nil {
				return r, err
			}
			m.dense = &r
		}
		return *m.dense, nil
	}
	if m.last != g {
		r, err := trellis2RopeTables(g.Coords, D, m.Args.RopeFreq, m.c.dev)
		if err != nil {
			return r, err
		}
		m.last, m.lastT = g, r
	}
	return m.lastT, nil
}

// Proj reports whether the model takes projected image features
// (image_attn_mode "proj", Pixal3D).
func (m *Trellis2Flow) Proj() bool { return m.Args.ImageAttnMode == "proj" }

// checkProj checks proj (B, L, P) against the model's mode and tokens.
func (m *Trellis2Flow) checkProj(proj *tensor.Tensor, B, L int) error {
	if !m.Proj() {
		if proj != nil {
			return fmt.Errorf("trellis2 flow: projected features given to a cross-attention model")
		}
		return nil
	}
	if proj == nil {
		return fmt.Errorf("trellis2 flow: the model (image_attn_mode proj) needs projected features")
	}
	if proj.Rank() != 3 || proj.Dim(0) != B || proj.Dim(1) != L || proj.Dim(2) != m.Args.ProjInChannels {
		return fmt.Errorf("trellis2 flow: projected features %v, want (%d, %d, %d)", proj.Shape(), B, L, m.Args.ProjInChannels)
	}
	return nil
}

// run is the shared torso on tokens h (B, L, in) at times t.
func (m *Trellis2Flow) run(o *iop, h *tensor.Tensor, t []float32, cond, proj, pe *tensor.Tensor, rope trellis2Rope) *tensor.Tensor {
	c := m.c
	h = o.lin(m.Input, h)
	if pe != nil {
		h = o.add(h, pe)
	}
	freq := o.do(func() (*tensor.Tensor, error) { return idolSinusoidal(t, 10000, false, c.dev) })
	temb := m.TEmbed.forward(o, freq)
	if m.AdaLN != nil {
		temb = o.lin(m.AdaLN, o.un(ops.SiLU, temb))
	}
	for _, b := range m.Blocks {
		h = b.forward(o, c, h, temb, cond, proj, rope)
	}
	return o.lin(m.Out, c.norm(o, idolFinalNorm, h))
}

// Forward is SparseStructureFlowModel.forward: the velocity (B, out, R, R,
// R) of the latent x (B, in, R, R, R) at times t (per batch element, in [0,
// 1000]) given the image tokens cond (B, L, cond_channels).
func (m *Trellis2Flow) Forward(x *tensor.Tensor, t []float32, cond *tensor.Tensor) (*tensor.Tensor, error) {
	return m.ForwardProj(x, t, cond, nil)
}

// ForwardProj is Forward for a proj-mode model (Pixal3D): proj (B, R³,
// proj_in_channels) are the image features projected to each voxel token
// (meshgrid "ij" order), cond the global tokens.
func (m *Trellis2Flow) ForwardProj(x *tensor.Tensor, t []float32, cond, proj *tensor.Tensor) (*tensor.Tensor, error) {
	a := m.Args
	R := a.Resolution
	if m.Sparse {
		return nil, fmt.Errorf("trellis2 flow: Forward is the dense model's; use ForwardSparse")
	}
	if x.Rank() != 5 || x.Dim(1) != a.InChannels || x.Dim(2) != R || x.Dim(3) != R || x.Dim(4) != R {
		return nil, fmt.Errorf("trellis2 flow: input %v, want (B, %d, %d, %d, %d)", x.Shape(), a.InChannels, R, R, R)
	}
	rope, err := m.rope(nil)
	if err != nil {
		return nil, err
	}
	B, N := x.Dim(0), R*R*R
	if err := m.checkProj(proj, B, N); err != nil {
		return nil, err
	}
	o := &iop{}
	if a.PEMode == "ape" && m.pe == nil {
		m.pe = o.do(func() (*tensor.Tensor, error) {
			return tensor.New(TrellisPosEmbed(R, a.ModelChannels), []int{1, N, a.ModelChannels}, m.c.dev)
		})
	}
	h := o.perm(o.reshape(x, B, a.InChannels, N), 0, 2, 1)
	h = m.run(o, h, t, cond, proj, m.pe, rope)
	return o.reshape(o.perm(h, 0, 2, 1), B, a.OutChannels, R, R, R), o.err
}

// ForwardSparse is SLatFlowModel.forward for one object: the velocity (N,
// out) of x (N, in − concat channels) on the voxels of g at time t (one
// value, in [0, 1000]) given the image tokens cond (1, L, cond_channels)
// and, for the texture model, concat (N, C') (concat_cond: the normalised
// shape latent) appended to x's channels.
func (m *Trellis2Flow) ForwardSparse(g *TrellisGrid, x *tensor.Tensor, t []float32, cond, concat *tensor.Tensor) (*tensor.Tensor, error) {
	return m.ForwardSparseProj(g, x, t, cond, nil, concat)
}

// ForwardSparseProj is ForwardSparse for a proj-mode model (Pixal3D): proj
// (N, proj_in_channels) are the image features projected to each voxel.
func (m *Trellis2Flow) ForwardSparseProj(g *TrellisGrid, x *tensor.Tensor, t []float32, cond, proj, concat *tensor.Tensor) (*tensor.Tensor, error) {
	a := m.Args
	if !m.Sparse {
		return nil, fmt.Errorf("trellis2 flow: ForwardSparse is the SLat model's; use Forward")
	}
	if len(t) != 1 || cond.Dim(0) != 1 {
		return nil, fmt.Errorf("trellis2 slat flow: one object at a time (t %v, cond %v)", t, cond.Shape())
	}
	o := &iop{}
	if concat != nil {
		x = o.cat(1, x, concat)
	}
	if o.err != nil {
		return nil, o.err
	}
	if x.Rank() != 2 || x.Dim(0) != g.N() || x.Dim(1) != a.InChannels {
		return nil, fmt.Errorf("trellis2 slat flow: input %v, want (%d, %d)", x.Shape(), g.N(), a.InChannels)
	}
	if proj != nil {
		if proj.Rank() != 2 {
			return nil, fmt.Errorf("trellis2 slat flow: projected features %v, want (%d, %d)", proj.Shape(), g.N(), a.ProjInChannels)
		}
		proj = o.reshape(proj, 1, proj.Dim(0), proj.Dim(1))
	}
	if err := m.checkProj(proj, 1, g.N()); err != nil {
		return nil, err
	}
	rope, err := m.rope(g)
	if err != nil {
		return nil, err
	}
	var pe *tensor.Tensor
	if a.PEMode == "ape" {
		pe = o.reshape(g.posEmbed(o, a.ModelChannels), 1, g.N(), a.ModelChannels)
	}
	h := m.run(o, o.reshape(x, 1, g.N(), a.InChannels), t, cond, proj, pe, rope)
	return o.reshape(h, g.N(), a.OutChannels), o.err
}

// --- sampler ----------------------------------------------------------------------

// Trellis2SampleOptions are FlowEulerGuidanceIntervalSampler's parameters
// as TRELLIS.2's pipeline.json gives them.
type Trellis2SampleOptions struct {
	Steps    int        // steps
	Guidance float64    // guidance_strength (1: no guidance)
	Rescale  float64    // guidance_rescale (0: none)
	Interval [2]float64 // guidance_interval
	RescaleT float64    // rescale_t
	SigmaMin float64    // the sampler's sigma_min (1e-5)
	// Step, when set, is called after each step (progress).
	Step func(i, n int)
}

func (o *Trellis2SampleOptions) defaults() {
	if o.Steps == 0 {
		o.Steps = 12
	}
	if o.RescaleT == 0 {
		o.RescaleT = 1
	}
	if o.Interval == [2]float64{} {
		o.Interval = [2]float64{0, 1}
	}
}

// Trellis2Sample is FlowEulerGuidanceIntervalSampler.sample (TRELLIS.2)
// over a velocity function v(x, t, cond) on noise (t = 1) to t = 0: Euler
// steps x ← x − (t − t')·v over linspace(1, 0) rescaled by t ↦ s·t / (1 +
// (s − 1)·t). Inside the guidance interval (and for strength w ≠ 1) v = w·
// v(cond) + (1 − w)·v(negCond); with guidance_rescale r the x_0 it predicts,
// x_0 = (1 − σ)·x − (σ + (1 − σ)·t)·v, is rescaled to the conditional
// x_0's standard deviation (over all values of each batch element) and
// blended: x_0 ← r·x_0·std_pos/std_cfg + (1 − r)·x_0. Outside it, v(cond).
// The CFG arithmetic runs on the host in F64. batch is the number of
// samples in noise (its first dimension for the dense model, 1 for one
// sparse object's (N, C) rows). negCond nil means zeros.
func Trellis2Sample(v func(x *tensor.Tensor, t []float32, cond *tensor.Tensor) (*tensor.Tensor, error),
	batch int, noise, cond, negCond *tensor.Tensor, o Trellis2SampleOptions) (*tensor.Tensor, error) {
	if negCond == nil && o.Guidance != 1 {
		var err error
		if negCond, err = tensor.Zeros(cond.DType(), cond.Shape().Dims(), cond.Device()); err != nil {
			return nil, err
		}
	}
	return Trellis2SampleCond(v, batch, noise, cond, negCond, o)
}

// Trellis2SampleCond is Trellis2Sample over any conditioning type (e.g.
// Pixal3D's global tokens plus projected features); negCond is used as
// given (the caller builds the zeros).
func Trellis2SampleCond[C any](v func(x *tensor.Tensor, t []float32, cond C) (*tensor.Tensor, error),
	batch int, noise *tensor.Tensor, cond, negCond C, o Trellis2SampleOptions) (*tensor.Tensor, error) {
	o.defaults()
	if batch < 1 || noise.NumElements()%batch != 0 {
		return nil, fmt.Errorf("trellis2 sampler: batch %d for noise %v", batch, noise.Shape())
	}
	var err error
	grid := make([]float64, o.Steps+1)
	for i := range grid {
		t := float64(i)*(-1/float64(o.Steps)) + 1 // np.linspace(1, 0, steps + 1)
		if i == o.Steps {
			t = 0
		}
		grid[i] = o.RescaleT * t / (1 + (o.RescaleT-1)*t)
	}
	x := noise
	sig := o.SigmaMin
	for i := range o.Steps {
		t, tPrev := grid[i], grid[i+1]
		ts := make([]float32, batch)
		for b := range ts {
			ts[b] = float32(1000 * t)
		}
		w := o.Guidance
		if !(o.Interval[0] <= t && t <= o.Interval[1]) {
			w = 1
		}
		var pos, neg *tensor.Tensor
		if w != 0 {
			if pos, err = v(x, ts, cond); err != nil {
				return nil, err
			}
		}
		if w != 1 {
			if neg, err = v(x, ts, negCond); err != nil {
				return nil, err
			}
		}
		xs, err := trellis2Host(x)
		if err != nil {
			return nil, err
		}
		var pred []float64
		switch {
		case w == 1:
			p, err := trellis2Host(pos)
			if err != nil {
				return nil, err
			}
			pred = p
		case w == 0:
			p, err := trellis2Host(neg)
			if err != nil {
				return nil, err
			}
			pred = p
		default:
			p, err := trellis2Host(pos)
			if err != nil {
				return nil, err
			}
			n, err := trellis2Host(neg)
			if err != nil {
				return nil, err
			}
			pred = make([]float64, len(p))
			for j := range p {
				pred[j] = w*p[j] + (1-w)*n[j]
			}
			if o.Rescale > 0 {
				a, b := 1-sig, sig+(1-sig)*t
				per := len(p) / batch
				for bi := range batch {
					s := bi * per
					x0p, x0c := make([]float64, per), make([]float64, per)
					for j := range per {
						x0p[j] = a*xs[s+j] - b*p[s+j]
						x0c[j] = a*xs[s+j] - b*pred[s+j]
					}
					ratio := trellis2Std(x0p) / trellis2Std(x0c)
					for j := range per {
						x0 := o.Rescale*x0c[j]*ratio + (1-o.Rescale)*x0c[j]
						pred[s+j] = (a*xs[s+j] - x0) / b
					}
				}
			}
		}
		out := make([]float32, len(xs))
		for j := range xs {
			out[j] = float32(xs[j] - (t-tPrev)*pred[j])
		}
		if x, err = tensor.New(out, noise.Shape().Dims(), noise.Device()); err != nil {
			return nil, err
		}
		if o.Step != nil {
			o.Step(i, o.Steps)
		}
	}
	return x, nil
}

// trellis2Host copies a tensor's values to the host as F64.
func trellis2Host(t *tensor.Tensor) ([]float64, error) {
	h, err := t.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	v := tensor.MustSlice[float32](h)
	out := make([]float64, len(v))
	for i, f := range v {
		out[i] = float64(f)
	}
	return out, nil
}

// trellis2Std is the population standard deviation (the scale cancels in
// the rescale ratio, so torch's unbiased dense std gives the same result).
func trellis2Std(v []float64) float64 {
	var s, s2 float64
	for _, x := range v {
		s += x
	}
	mean := s / float64(len(v))
	for _, x := range v {
		s2 += (x - mean) * (x - mean)
	}
	return math.Sqrt(s2 / float64(len(v)))
}

// Trellis2Normalize is (x − mean) / std per channel and Trellis2Unnormalize
// x · std + mean (pipeline.json's *_slat_normalization) for x (N, C).
func Trellis2Normalize(x *tensor.Tensor, mean, std []float64) (*tensor.Tensor, error) {
	return trellis2Affine(x, mean, std, true)
}

// Trellis2Unnormalize is x · std + mean per channel for x (N, C).
func Trellis2Unnormalize(x *tensor.Tensor, mean, std []float64) (*tensor.Tensor, error) {
	return trellis2Affine(x, mean, std, false)
}

func trellis2Affine(x *tensor.Tensor, mean, std []float64, inv bool) (*tensor.Tensor, error) {
	C := x.Dim(1)
	if len(mean) != C || len(std) != C {
		return nil, fmt.Errorf("trellis2: normalization has %d / %d values for %d channels", len(mean), len(std), C)
	}
	v, err := trellis2Host(x)
	if err != nil {
		return nil, err
	}
	out := make([]float32, len(v))
	for i, f := range v {
		m, s := float32(mean[i%C]), float32(std[i%C])
		if inv {
			out[i] = (float32(f) - m) / s
		} else {
			out[i] = float32(f)*s + m
		}
	}
	return tensor.New(out, []int{x.Dim(0), C}, x.Device())
}

package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// AniGen stage 2: the elastic structured-latent flow
// (AniGenElasticSLatFlowModel = AniGenSLatFlowModel; the elastic mixin is
// training-only memory control). Three TRELLIS SLat flows side by side:
//
//	shape      8 latent channels on the stage-1 shape voxels (64³), the
//	           frozen TRELLIS-image-large branch; its blocks cross-attend to
//	           the image tokens
//	vert skin  8 skinning-feature channels on the same voxels; its blocks
//	           cross-attend to the skeleton branch's hidden states and add
//	           a per-block linear adapter of the shape stream
//	skeleton   4 channels on the stage-1 skeleton voxels; its blocks
//	           cross-attend to the skin branch's hidden states
//
// Each branch: input linear, SparseResBlock3d stack down to 32³, APE, the
// ModulatedSparseTransformerCrossBlocks (context LayerNorm on every cross
// attention), ResBlocks back up with skips, LayerNorm, output linear. With
// use_joint_num_cond (slat_flow_control) a joint-count embedding
// (sin / cos of 2^k·π·clamp(J / 60, 0, 1), k < 6, through Linear, SiLU,
// Linear; a learned unconditional vector for J ≤ 0) is added to the skin
// and skeleton time embeddings. The sampler is AniGenFlowEulerCfgSampler
// (CFG on both latents; the negative pass also drops the joint count).

// AniGenSLatFlowArgs are AniGenSLatFlowModel's arguments.
type AniGenSLatFlowArgs struct {
	Resolution            int     `json:"resolution"`
	InChannels            int     `json:"in_channels"`
	InChannelsVertSkin    int     `json:"in_channels_vert_skin"`
	InChannelsSkl         int     `json:"in_channels_skl"`
	ModelChannels         int     `json:"model_channels"`
	ModelChannelsVertSkin int     `json:"model_channels_vert_skin"`
	ModelChannelsSkl      int     `json:"model_channels_skl"`
	CondChannels          int     `json:"cond_channels"`
	OutChannels           int     `json:"out_channels"`
	OutChannelsVertSkin   int     `json:"out_channels_vert_skin"`
	OutChannelsSkl        int     `json:"out_channels_skl"`
	NumBlocks             int     `json:"num_blocks"`
	NumHeads              int     `json:"num_heads"`
	NumHeadsVertSkin      int     `json:"num_heads_vert_skin"`
	NumHeadsSkl           int     `json:"num_heads_skl"`
	NumHeadChannels       int     `json:"num_head_channels"`
	MLPRatio              float64 `json:"mlp_ratio"`
	PatchSize             int     `json:"patch_size"`
	NumIORes              int     `json:"num_io_res_blocks"`
	NumIOResVertSkin      int     `json:"num_io_res_blocks_vert_skin"`
	NumIOResSkl           int     `json:"num_io_res_blocks_skl"`
	IOChannels            []int   `json:"io_block_channels"`
	IOChannelsVertSkin    []int   `json:"io_block_channels_vert_skin"`
	IOChannelsSkl         []int   `json:"io_block_channels_skl"`
	PEMode                string  `json:"pe_mode"`
	UseSkip               *bool   `json:"use_skip_connection"`
	ShareMod              bool    `json:"share_mod"`
	QKRMSNorm             bool    `json:"qk_rms_norm"`
	QKRMSNormCross        bool    `json:"qk_rms_norm_cross"`
	PredictX0             bool    `json:"predict_x0"`
	UseJointNumCond       bool    `json:"use_joint_num_cond"`
	JointNumMax           int     `json:"joint_num_max"`
	JointNumFourierBands  int     `json:"joint_num_fourier_bands"`
}

// AniGenSLatNormalization is dataset.args.normalization: the latents are
// sampled normalised; slat · std + mean (and the skeleton's) recovers them.
type AniGenSLatNormalization struct {
	Mean, Std       []float64
	MeanSkl, StdSkl []float64
}

type anigenSLatBranch struct {
	C, H        int
	In, Out     int
	TEmbed      idolTimeEmbed
	Input       *nn.Linear
	InBlocks    []*trellisSRes
	Blocks      []*trellisBlock
	OutBlocks   []*trellisSRes
	OutLayer    *nn.Linear
	JointEmb    *idolTimeEmbed // Linear, SiLU, Linear; nil without joint conditioning
	JointUncond *tensor.Tensor // (1, C)
	c           *idolCommon
}

// AniGenSLatFlow is AniGenSLatFlowModel.
type AniGenSLatFlow struct {
	Args                 AniGenSLatFlowArgs
	Norm                 *AniGenSLatNormalization // nil: the config has none
	Shape, Skin, Skl     anigenSLatBranch
	Adapters             []*nn.Linear // adapter_geo_to_skin, per block
	skip                 bool
	shapeCond, crossSkin int
}

// LoadAniGenSLatFlow loads an AniGen SLat flow folder (ckpts/anigen/
// slat_flow_control or slat_flow_auto) onto dev. Under
// nn.WithWeightStorage16 the linears keep 16-bit weights.
func LoadAniGenSLatFlow(dir string, dev device.Device) (*AniGenSLatFlow, error) {
	a := AniGenSLatFlowArgs{NumHeadChannels: 64, MLPRatio: 4, PatchSize: 2, NumIORes: 2, NumIOResVertSkin: 2,
		NumIOResSkl: 2, PEMode: "ape", JointNumMax: 60, JointNumFourierBands: 6}
	var hf map[string]*tensor.Tensor
	var err error
	for _, name := range []string{"AniGenElasticSLatFlowModel", "AniGenSLatFlowModel"} {
		if hf, err = anigenCheckpoint(dir, "denoiser", name, "denoiser", &a); err == nil {
			break
		}
	}
	if err != nil {
		return nil, err
	}
	heads := func(h, c int) int {
		if h == 0 {
			return c / a.NumHeadChannels
		}
		return h
	}
	a.NumHeads = heads(a.NumHeads, a.ModelChannels)
	a.NumHeadsVertSkin = heads(a.NumHeadsVertSkin, a.ModelChannelsVertSkin)
	a.NumHeadsSkl = heads(a.NumHeadsSkl, a.ModelChannelsSkl)
	switch {
	case a.PEMode != "ape":
		return nil, fmt.Errorf("anigen slat flow: pe_mode %q (only ape is supported)", a.PEMode)
	case a.ShareMod || a.PredictX0:
		return nil, fmt.Errorf("anigen slat flow: share_mod / predict_x0 variants are not supported")
	}
	for _, io := range [][]int{a.IOChannels, a.IOChannelsVertSkin, a.IOChannelsSkl} {
		if 1<<len(io) != a.PatchSize {
			return nil, fmt.Errorf("anigen slat flow: patch size %d with io stages %v", a.PatchSize, io)
		}
	}
	m := &AniGenSLatFlow{Args: a, skip: a.UseSkip == nil || *a.UseSkip}
	if m.Norm, err = anigenNormalization(dir); err != nil {
		return nil, err
	}
	l := &idolLoader{hf: hf, dev: dev}
	branch := func(sfx string, in, out, C, H, nio int, io []int) anigenSLatBranch {
		b := anigenSLatBranch{C: C, H: H, In: in, Out: out,
			TEmbed: idolTimeEmbed{L1: l.linear("t_embedder" + sfx + ".mlp.0"), L2: l.linear("t_embedder" + sfx + ".mlp.2")},
			Input:  l.linear("input_layer" + sfx), OutLayer: l.linear("out_layer" + sfx)}
		b.InBlocks, b.OutBlocks = l.slatIO(sfx, io, nio, C, m.skip)
		b.Blocks = l.trellisBlocks("blocks"+sfx, a.NumBlocks, false, a.QKRMSNorm, a.QKRMSNormCross)
		for i, blk := range b.Blocks {
			n := l.norm(fmt.Sprintf("blocks%s.%d.context_norm", sfx, i))
			blk.CtxNorm = &n
		}
		if a.UseJointNumCond && sfx != "" {
			b.JointEmb = &idolTimeEmbed{L1: l.linear("joint_num_embedder" + sfx + ".0"), L2: l.linear("joint_num_embedder" + sfx + ".2")}
			if p := l.param("joint_num_uncond" + sfx); p != nil {
				b.JointUncond = l.do(func() (*tensor.Tensor, error) { return p.Reshape(1, C) })
			}
		}
		if l.err == nil {
			b.c, l.err = newIdolCommon(C, H, dev)
		}
		return b
	}
	m.Shape = branch("", a.InChannels, a.OutChannels, a.ModelChannels, a.NumHeads, a.NumIORes, a.IOChannels)
	m.Skin = branch("_vert_skin", a.InChannelsVertSkin, a.OutChannelsVertSkin, a.ModelChannelsVertSkin, a.NumHeadsVertSkin,
		a.NumIOResVertSkin, a.IOChannelsVertSkin)
	m.Skl = branch("_skl", a.InChannelsSkl, a.OutChannelsSkl, a.ModelChannelsSkl, a.NumHeadsSkl, a.NumIOResSkl, a.IOChannelsSkl)
	for i := range a.NumBlocks {
		m.Adapters = append(m.Adapters, l.linear(fmt.Sprintf("adapter_geo_to_skin.%d", i)))
	}
	if l.err != nil {
		return nil, fmt.Errorf("anigen slat flow: %w", l.err)
	}
	return m, nil
}

// do runs f, keeping the loader's first error.
func (l *idolLoader) do(f func() (*tensor.Tensor, error)) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	t, err := f()
	l.err = err
	return t
}

// anigenNormalization reads dir/config.json's dataset.args.normalization
// (mean / std and mean_skl / std_skl, or the slat / slat_skl (slat_skel)
// dicts); nil without one.
func anigenNormalization(dir string) (*AniGenSLatNormalization, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	type ms struct {
		Mean []float64 `json:"mean"`
		Std  []float64 `json:"std"`
	}
	var cfg struct {
		Dataset struct {
			Args struct {
				Normalization *struct {
					Mean     []float64 `json:"mean"`
					Std      []float64 `json:"std"`
					MeanSkl  []float64 `json:"mean_skl"`
					StdSkl   []float64 `json:"std_skl"`
					Slat     *ms       `json:"slat"`
					SlatSkl  *ms       `json:"slat_skl"`
					SlatSkel *ms       `json:"slat_skel"`
				} `json:"normalization"`
			} `json:"args"`
		} `json:"dataset"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("%s/config.json: %w", dir, err)
	}
	n := cfg.Dataset.Args.Normalization
	if n == nil {
		return nil, nil
	}
	out := &AniGenSLatNormalization{Mean: n.Mean, Std: n.Std, MeanSkl: n.MeanSkl, StdSkl: n.StdSkl}
	if n.Slat != nil {
		out.Mean, out.Std = n.Slat.Mean, n.Slat.Std
	}
	for _, s := range []*ms{n.SlatSkel, n.SlatSkl} {
		if s != nil {
			out.MeanSkl, out.StdSkl = s.Mean, s.Std
		}
	}
	return out, nil
}

// jointEmbed is _get_joint_num_emb for one object: the conditional
// embedding of joints > 0, else the unconditional vector.
func (b *anigenSLatBranch) jointEmbed(o *iop, joints, jmax, bands int) *tensor.Tensor {
	if joints <= 0 {
		return b.JointUncond
	}
	x := float32(min(joints, jmax)) / float32(jmax)
	x = min(max32(x, 0), 1)
	f := make([]float32, 2*bands)
	for k := range bands {
		a := float64(x * (float32(math.Pow(2, float64(k))) * math.Pi))
		f[k], f[bands+k] = float32(math.Sin(a)), float32(math.Cos(a))
	}
	t := o.do(func() (*tensor.Tensor, error) { return tensor.New(f, []int{1, 2 * bands}, b.c.dev) })
	return b.JointEmb.forward(o, t)
}

func max32(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}

// in is forward_stage('in'): input layer, time (+ joint) embedding, the
// input ResBlocks, APE; the hidden state as (1, n, C).
func (b *anigenSLatBranch) in(o *iop, g *TrellisGrid, x *tensor.Tensor, t []float32, extra *tensor.Tensor) (h, temb *tensor.Tensor, lv *TrellisGrid, skips []*tensor.Tensor) {
	h = o.lin(b.Input, x)
	freq := o.do(func() (*tensor.Tensor, error) { return idolSinusoidal(t, 10000, false, b.c.dev) })
	temb = b.TEmbed.forward(o, freq)
	if extra != nil {
		temb = o.add(temb, extra)
	}
	h, lv, skips = slatIn(o, b.c, g, h, temb, b.InBlocks)
	if o.err != nil {
		return nil, nil, nil, nil
	}
	n := lv.N()
	h = o.reshape(o.add(h, lv.posEmbed(o, b.C)), 1, n, b.C)
	return h, temb, lv, skips
}

// out is forward_stage('out').
func (b *anigenSLatBranch) out(o *iop, lv *TrellisGrid, h, temb *tensor.Tensor, skips []*tensor.Tensor, skip bool) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	h = slatOut(o, b.c, lv, o.reshape(h, lv.N(), b.C), temb, b.OutBlocks, skips, skip)
	return o.lin(b.OutLayer, b.c.normN(o, h, 1e-5))
}

// Forward returns the velocities (N, out + out_vert_skin) and (Nskl,
// out_skl) of the latents x (N, in + in_vert_skin) on the shape voxels g
// and xSkl (Nskl, in_skl) on the skeleton voxels gSkl at time t (one value,
// in [0, 1000]) given the image tokens cond (1, L, cond_channels) and the
// joint count (≤ 0: unconditional; ignored without joint conditioning).
func (m *AniGenSLatFlow) Forward(g, gSkl *TrellisGrid, x, xSkl *tensor.Tensor, t []float32, cond *tensor.Tensor, joints int) (*tensor.Tensor, *tensor.Tensor, error) {
	a := m.Args
	if x.Rank() != 2 || x.Dim(0) != g.N() || x.Dim(1) != a.InChannels+a.InChannelsVertSkin {
		return nil, nil, fmt.Errorf("anigen slat flow: input %v, want (%d, %d)", x.Shape(), g.N(), a.InChannels+a.InChannelsVertSkin)
	}
	if xSkl.Rank() != 2 || xSkl.Dim(0) != gSkl.N() || xSkl.Dim(1) != a.InChannelsSkl {
		return nil, nil, fmt.Errorf("anigen slat flow: skeleton input %v, want (%d, %d)", xSkl.Shape(), gSkl.N(), a.InChannelsSkl)
	}
	if len(t) != 1 || cond.Dim(0) != 1 {
		return nil, nil, fmt.Errorf("anigen slat flow: one object at a time (t %v, cond %v)", t, cond.Shape())
	}
	o := &iop{}
	var jSkin, jSkl *tensor.Tensor
	if a.UseJointNumCond {
		jSkin = m.Skin.jointEmbed(o, joints, a.JointNumMax, a.JointNumFourierBands)
		jSkl = m.Skl.jointEmbed(o, joints, a.JointNumMax, a.JointNumFourierBands)
	}
	h, temb, lv, skips := m.Shape.in(o, g, o.narrow(x, 1, 0, a.InChannels), t, nil)
	hs, tembS, lvS, skipsS := m.Skin.in(o, g, o.narrow(x, 1, a.InChannels, a.InChannelsVertSkin), t, jSkin)
	hk, tembK, lvK, skipsK := m.Skl.in(o, gSkl, xSkl, t, jSkl)
	if o.err != nil {
		return nil, nil, o.err
	}
	for i := range a.NumBlocks {
		f := m.Shape.Blocks[i].forward(o, m.Shape.c, h, temb, cond)
		fs := o.add(m.Skin.Blocks[i].forward(o, m.Skin.c, hs, tembS, hk), o.lin(m.Adapters[i], h))
		fk := m.Skl.Blocks[i].forward(o, m.Skl.c, hk, tembK, hs)
		h, hs, hk = f, fs, fk
	}
	v := m.Shape.out(o, lv, h, temb, skips, m.skip)
	vs := m.Skin.out(o, lvS, hs, tembS, skipsS, m.skip)
	vk := m.Skl.out(o, lvK, hk, tembK, skipsK, m.skip)
	v = o.cat(1, v, vs)
	return v, vk, o.err
}

// AniGenSLatSampleOptions are the stage-2 sampler's parameters (AniGen's
// run(): 25 steps, cfg_scale_slat 3, rescale_t 1).
type AniGenSLatSampleOptions struct {
	Steps    int     // default 25
	CFG      float64 // default 3 (negative disables)
	RescaleT float64 // default 1
	Joints   int     // the joint count (slat_flow_control; ≤ 0 unconditional)
	Step     func(i, n int)
}

// AniGenJointsForDensity is sample_slat's joints_density mapping (0 → 0
// (unconditional), 1 → 10, 2 → 15, 3 → 25, 4 → 35; others 10).
func AniGenJointsForDensity(d int) int {
	switch d {
	case 0:
		return 0
	case 2:
		return 15
	case 3:
		return 25
	case 4:
		return 35
	}
	return 10
}

// AniGenSLatSample is AniGenFlowEulerCfgSampler.sample over both sparse
// latents: x ← x − (t − t')·((1 + w)·v(cond, J) − w·v(negCond, 0)) for
// the shape + skin and the skeleton latents. negCond nil means zeros.
func AniGenSLatSample(m *AniGenSLatFlow, g, gSkl *TrellisGrid, noise, noiseSkl, cond, negCond *tensor.Tensor, o AniGenSLatSampleOptions) (*tensor.Tensor, *tensor.Tensor, error) {
	if o.Steps == 0 {
		o.Steps = 25
	}
	if o.CFG == 0 {
		o.CFG = 3
	} else if o.CFG < 0 {
		o.CFG = 0
	}
	if o.RescaleT == 0 {
		o.RescaleT = 1
	}
	var err error
	if negCond == nil && o.CFG > 0 {
		if negCond, err = tensor.Zeros(cond.DType(), cond.Shape().Dims(), cond.Device()); err != nil {
			return nil, nil, err
		}
	}
	ts := make([]float64, o.Steps+1)
	for i := range ts {
		t := 1 - float64(i)/float64(o.Steps)
		ts[i] = o.RescaleT * t / (1 + (o.RescaleT-1)*t)
	}
	x, xs := noise, noiseSkl
	for i := range o.Steps {
		tt := []float32{float32(1000 * ts[i])}
		v, vs, err := m.Forward(g, gSkl, x, xs, tt, cond, o.Joints)
		if err != nil {
			return nil, nil, err
		}
		if o.CFG > 0 {
			nv, nvs, err := m.Forward(g, gSkl, x, xs, tt, negCond, 0)
			if err != nil {
				return nil, nil, err
			}
			if v, err = guide(v, nv, o.CFG); err != nil {
				return nil, nil, err
			}
			if vs, err = guide(vs, nvs, o.CFG); err != nil {
				return nil, nil, err
			}
		}
		dt := ts[i] - ts[i+1]
		if x, err = eulerStep(x, v, dt); err != nil {
			return nil, nil, err
		}
		if xs, err = eulerStep(xs, vs, dt); err != nil {
			return nil, nil, err
		}
		if o.Step != nil {
			o.Step(i, o.Steps)
		}
	}
	return x, xs, nil
}

// Unnormalize is sample_slat's de-normalisation of both latents (identity
// without a normalization entry).
func (m *AniGenSLatFlow) Unnormalize(x, xSkl *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	n := m.Norm
	if n == nil {
		return x, xSkl, nil
	}
	var err error
	if n.Mean != nil {
		if x, err = TrellisSLatUnnormalize(x, n.Mean, n.Std); err != nil {
			return nil, nil, err
		}
	}
	if n.MeanSkl != nil {
		if xSkl, err = TrellisSLatUnnormalize(xSkl, n.MeanSkl, n.StdSkl); err != nil {
			return nil, nil, err
		}
	}
	return x, xSkl, nil
}

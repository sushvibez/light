package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// AniGen (VAST-AI/AniGen, "Unified S3 Fields for Animatable 3D Asset
// Generation"; MIT, a TRELLIS-image-large finetune) stage 1: the sparse
// structure of the shape and of the skeleton, sampled together.
//
//	AniGenSSFlow     AniGenSparseStructureFlowModel: TRELLIS's sparse
//	                 structure DiT (the frozen "pretrain branch" over the
//	                 16³ x 8 shape latent) beside a second DiT over the 16³
//	                 x 4 skeleton latent; after every block they exchange
//	                 information through zero-initialised linear adapters
//	                 (ss_flow_duet / ss_flow_epic) or the skeleton blocks
//	                 cross-attend to the shape stream (ss_flow_solo:
//	                 skl_cross_from_ss, with a context LayerNorm) instead of
//	                 the image tokens.
//	AniGenSSSample   AniGenFlowEulerCfgSampler: Euler over both latents with
//	                 classifier-free guidance on both (no interval).
//	AniGenSSDecoder  AniGenSparseStructureDecoder: two TRELLIS sparse
//	                 structure decoders (shape occupancy, skeleton
//	                 occupancy), 64³ logits each.
//
// A model folder is laid out as AniGen's release (ckpts/anigen/<name>):
// config.json ({"denoiser" | "decoder": {"name", "args"}}) and
// ckpts/<denoiser | decoder_final>.pt (a state dict; a .safetensors of the
// same name is read instead when present). The conditioning is DINOv2's
// tokens of the DSINE normal map (stage 1) or of the image (stage 2); the
// stage-2 elastic SLat flow, the skin / skeleton decoders and the
// post-processing are not ported yet.

// AniGenSSFlowArgs are AniGenSparseStructureFlowModel's arguments.
type AniGenSSFlowArgs struct {
	TrellisFlowArgs
	InChannelsSkl    int  `json:"in_channels_skl"`
	OutChannelsSkl   int  `json:"out_channels_skl"`
	ModelChannelsSkl int  `json:"model_channels_skl"`
	AdapterSSToSkl   bool `json:"adapter_ss_to_skl"`
	AdapterSklToSS   bool `json:"adapter_skl_to_ss"`
	SklCrossFromSS   bool `json:"skl_cross_from_ss"`
	ZIsGlobal        bool `json:"z_is_global"`
	ZSklIsGlobal     bool `json:"z_skl_is_global"`
	PredictX0        bool `json:"predict_x0"`
	PredictX0Skl     bool `json:"predict_x0_skl"`
	UseLoRASS        bool `json:"use_lora_ss"`
}

// AniGenSSFlow is AniGenSparseStructureFlowModel.
type AniGenSSFlow struct {
	Args              AniGenSSFlowArgs
	TEmbed, TEmbedSkl idolTimeEmbed
	Input, InputSkl   *nn.Linear
	Blocks, BlocksSkl []*trellisBlock
	SSToSkl, SklToSS  []*nn.Linear // per block; nil without the adapters
	Out, OutSkl       *nn.Linear
	PosEmb, PosEmbSkl *tensor.Tensor // (1, N, C)
	c, cSkl           *idolCommon
}

// anigenCheckpoint reads dir/config.json's entry kind ({"name", "args"},
// checked against name, into args) and the state dict ckpts/<ckpt>.pt (or
// .safetensors).
func anigenCheckpoint(dir, kind, name, ckpt string, args any) (map[string]*tensor.Tensor, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	type entry struct {
		Name string          `json:"name"`
		Args json.RawMessage `json:"args"`
	}
	// The release nests the entries under "models" (next to "dataset" and
	// "trainer"); the tiny fixtures keep them at the top level.
	var wrapped struct {
		Models map[string]entry `json:"models"`
	}
	if err := json.Unmarshal(raw, &wrapped); err != nil {
		return nil, fmt.Errorf("%s/config.json: %w", dir, err)
	}
	cfg := wrapped.Models
	if cfg == nil {
		var top map[string]json.RawMessage
		if err := json.Unmarshal(raw, &top); err != nil {
			return nil, fmt.Errorf("%s/config.json: %w", dir, err)
		}
		cfg = map[string]entry{}
		if r, ok := top[kind]; ok {
			var e entry
			if err := json.Unmarshal(r, &e); err != nil {
				return nil, fmt.Errorf("%s/config.json: %w", dir, err)
			}
			cfg[kind] = e
		}
	}
	e, ok := cfg[kind]
	if !ok || e.Name != name {
		return nil, fmt.Errorf("%s/config.json: %s is %q, want %s", dir, kind, e.Name, name)
	}
	if err := json.Unmarshal(e.Args, args); err != nil {
		return nil, fmt.Errorf("%s/config.json: %w", dir, err)
	}
	base := filepath.Join(dir, "ckpts", ckpt)
	if _, err := os.Stat(base + ".safetensors"); err == nil {
		hf, _, err := safetensors.LoadFiles([]string{base + ".safetensors"}, device.CPU())
		return hf, err
	}
	return pth.Load(base+".pt", "", device.CPU())
}

// LoadAniGenSSFlow loads an AniGenSparseStructureFlowModel folder
// (ckpts/anigen/ss_flow_duet, _epic or _solo) onto dev. Under
// nn.WithWeightStorage16 the linears keep 16-bit weights.
func LoadAniGenSSFlow(dir string, dev device.Device) (*AniGenSSFlow, error) {
	a := AniGenSSFlowArgs{TrellisFlowArgs: TrellisFlowArgs{NumHeadChannels: 64, MLPRatio: 4, PatchSize: 2, PEMode: "ape"},
		AdapterSSToSkl: true, AdapterSklToSS: true}
	hf, err := anigenCheckpoint(dir, "denoiser", "AniGenSparseStructureFlowModel", "denoiser", &a)
	if err != nil {
		return nil, err
	}
	if a.NumHeads == 0 {
		a.NumHeads = a.ModelChannels / a.NumHeadChannels
	}
	switch {
	case a.PatchSize != 1 || a.PEMode != "ape":
		return nil, fmt.Errorf("anigen ss flow: patch size %d, pe_mode %q (the released models: 1, ape)", a.PatchSize, a.PEMode)
	case a.ZIsGlobal || a.ZSklIsGlobal || a.PredictX0 || a.PredictX0Skl || a.ShareMod || a.UseLoRASS:
		return nil, fmt.Errorf("anigen ss flow: global latents / x0 prediction / share_mod / LoRA variants are not supported")
	}
	l := &idolLoader{hf: hf, dev: dev}
	m := &AniGenSSFlow{Args: a,
		TEmbed:    idolTimeEmbed{L1: l.linear("t_embedder.mlp.0"), L2: l.linear("t_embedder.mlp.2")},
		TEmbedSkl: idolTimeEmbed{L1: l.linear("t_embedder_skl.mlp.0"), L2: l.linear("t_embedder_skl.mlp.2")},
		Input:     l.linear("input_layer"), InputSkl: l.linear("input_layer_skl"),
		Out: l.linear("out_layer"), OutSkl: l.linear("out_layer_skl"),
	}
	if m.c, err = newIdolCommon(a.ModelChannels, a.NumHeads, dev); err != nil {
		return nil, err
	}
	if m.cSkl, err = newIdolCommon(a.ModelChannelsSkl, a.NumHeads, dev); err != nil {
		return nil, err
	}
	m.Blocks = l.trellisBlocks("blocks", a.NumBlocks, false, a.QKRMSNorm, a.QKRMSNormCross)
	m.BlocksSkl = l.trellisBlocks("blocks_skl", a.NumBlocks, false, a.QKRMSNorm, a.QKRMSNormCross)
	if a.SklCrossFromSS {
		for i, b := range m.BlocksSkl {
			n := l.norm(fmt.Sprintf("blocks_skl.%d.context_norm", i))
			b.CtxNorm = &n
		}
	}
	for i := range a.NumBlocks {
		if a.AdapterSSToSkl {
			m.SSToSkl = append(m.SSToSkl, l.linear(fmt.Sprintf("adapter_ss_to_skl_layers.%d", i)))
		}
		if a.AdapterSklToSS {
			m.SklToSS = append(m.SklToSS, l.linear(fmt.Sprintf("adapter_skl_to_ss_layers.%d", i)))
		}
	}
	n := a.Resolution
	pos := func(name string, C int) *tensor.Tensor {
		if _, ok := l.hf[name]; ok {
			return l.param(name)
		}
		if l.err != nil {
			return nil
		}
		t, err := tensor.New(TrellisPosEmbed(n, C), []int{n * n * n, C}, dev)
		l.err = err
		return t
	}
	m.PosEmb, m.PosEmbSkl = pos("pos_emb", a.ModelChannels), pos("pos_emb_skl", a.ModelChannelsSkl)
	if l.err != nil {
		return nil, fmt.Errorf("anigen ss flow: %w", l.err)
	}
	if m.PosEmb, err = m.PosEmb.Reshape(1, n*n*n, a.ModelChannels); err != nil {
		return nil, err
	}
	if m.PosEmbSkl, err = m.PosEmbSkl.Reshape(1, n*n*n, a.ModelChannelsSkl); err != nil {
		return nil, err
	}
	return m, nil
}

// Forward returns the shape and skeleton velocities (B, out, R, R, R) and
// (B, out_skl, R, R, R) for the latents x, xSkl at times t (per batch
// element, in [0, 1000]) given the image tokens cond (B, L, cond_channels).
func (m *AniGenSSFlow) Forward(x, xSkl *tensor.Tensor, t []float32, cond *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	a := m.Args
	R := a.Resolution
	check := func(v *tensor.Tensor, ch int) error {
		if v.Rank() != 5 || v.Dim(1) != ch || v.Dim(2) != R || v.Dim(3) != R || v.Dim(4) != R {
			return fmt.Errorf("anigen ss flow: input %v, want (B, %d, %d, %d, %d)", v.Shape(), ch, R, R, R)
		}
		return nil
	}
	if err := check(x, a.InChannels); err != nil {
		return nil, nil, err
	}
	if err := check(xSkl, a.InChannelsSkl); err != nil {
		return nil, nil, err
	}
	o := &iop{}
	B, N := x.Dim(0), R*R*R
	tokens := func(v *tensor.Tensor, in *nn.Linear, pos *tensor.Tensor) *tensor.Tensor {
		return o.add(o.lin(in, o.perm(o.reshape(v, B, v.Dim(1), N), 0, 2, 1)), pos)
	}
	h, hs := tokens(x, m.Input, m.PosEmb), tokens(xSkl, m.InputSkl, m.PosEmbSkl)
	freq := o.do(func() (*tensor.Tensor, error) { return idolSinusoidal(t, 10000, false, m.c.dev) })
	temb, tembSkl := m.TEmbed.forward(o, freq), m.TEmbedSkl.forward(o, freq)
	for i := range m.Blocks {
		ctx := cond
		if a.SklCrossFromSS {
			ctx = h
		}
		f := m.Blocks[i].forward(o, m.c, h, temb, cond)
		fs := m.BlocksSkl[i].forward(o, m.cSkl, hs, tembSkl, ctx)
		hs = fs
		if m.SSToSkl != nil {
			hs = o.add(fs, o.lin(m.SSToSkl[i], f))
		}
		h = f
		if m.SklToSS != nil {
			h = o.add(f, o.lin(m.SklToSS[i], fs))
		}
	}
	out := func(v *tensor.Tensor, c *idolCommon, l *nn.Linear, ch int) *tensor.Tensor {
		v = o.lin(l, c.norm(o, idolFinalNorm, v))
		return o.reshape(o.perm(v, 0, 2, 1), B, ch, R, R, R)
	}
	v, vs := out(h, m.c, m.Out, a.OutChannels), out(hs, m.cSkl, m.OutSkl, a.OutChannelsSkl)
	return v, vs, o.err
}

// AniGenSSSampleOptions are the stage-1 sampler's parameters (AniGen's
// run(): 25 steps, cfg_scale_ss 7.5, rescale_t 1).
type AniGenSSSampleOptions struct {
	Steps    int     // default 25
	CFG      float64 // default 7.5 (negative disables)
	RescaleT float64 // default 1
	Step     func(i, n int)
}

// AniGenSSSample is AniGenFlowEulerCfgSampler.sample over both latents:
// from the noise at t = 1 to t = 0 over linspace(1, 0) (rescaled by t ↦
// s·t / (1 + (s − 1)·t)), x ← x − (t − t')·v with v = (1 + w)·v(cond) −
// w·v(negCond) for the shape and the skeleton alike. negCond nil means
// zeros (AniGen's get_cond).
func AniGenSSSample(m *AniGenSSFlow, noise, noiseSkl, cond, negCond *tensor.Tensor, o AniGenSSSampleOptions) (*tensor.Tensor, *tensor.Tensor, error) {
	if o.Steps == 0 {
		o.Steps = 25
	}
	if o.CFG == 0 {
		o.CFG = 7.5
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
	B := x.Dim(0)
	for i := range o.Steps {
		tt := make([]float32, B)
		for b := range tt {
			tt[b] = float32(1000 * ts[i])
		}
		v, vs, err := m.Forward(x, xs, tt, cond)
		if err != nil {
			return nil, nil, err
		}
		if o.CFG > 0 {
			nv, nvs, err := m.Forward(x, xs, tt, negCond)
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

// guide is (1 + w)·v − w·neg.
func guide(v, neg *tensor.Tensor, w float64) (*tensor.Tensor, error) {
	a, err := ops.Affine(v, 1+w, 0)
	if err != nil {
		return nil, err
	}
	b, err := ops.Affine(neg, w, 0)
	if err != nil {
		return nil, err
	}
	return ops.Sub(a, b)
}

// eulerStep is x − dt·v.
func eulerStep(x, v *tensor.Tensor, dt float64) (*tensor.Tensor, error) {
	s, err := ops.Affine(v, -dt, 0)
	if err != nil {
		return nil, err
	}
	return ops.Add(x, s)
}

// AniGenSSDecoderArgs are AniGenSparseStructureDecoder's arguments.
type AniGenSSDecoderArgs struct {
	TrellisDecoderArgs
	OutChannelsSkl    int     `json:"out_channels_skl"`
	LatentChannelsSkl int     `json:"latent_channels_skl"`
	EncodeGlobal      bool    `json:"encode_global"`
	EncodeGlobalSkl   bool    `json:"encode_global_skl"`
	NormalizeZ        bool    `json:"normalize_z"`
	NormalizeZSkl     bool    `json:"normalize_z_skl"`
	NormalizeScale    float64 `json:"normalize_scale"`
}

// AniGenSSDecoder is AniGenSparseStructureDecoder: the shape and skeleton
// branches are each a TRELLIS SparseStructureDecoder.
type AniGenSSDecoder struct {
	Args       AniGenSSDecoderArgs
	Shape, Skl *TrellisSSDecoder
}

// LoadAniGenSSDecoder loads the decoder of an AniGen sparse structure
// autoencoder folder (ckpts/anigen/ss_dae) onto dev.
func LoadAniGenSSDecoder(dir string, dev device.Device) (*AniGenSSDecoder, error) {
	a := AniGenSSDecoderArgs{TrellisDecoderArgs: TrellisDecoderArgs{NumResBlocksMiddle: 2, NormType: "layer"},
		EncodeGlobalSkl: true, NormalizeZSkl: true, NormalizeScale: 1}
	hf, err := anigenCheckpoint(dir, "decoder", "AniGenSparseStructureDecoder", "decoder_final", &a)
	if err != nil {
		return nil, err
	}
	if a.NormType != "layer" || len(a.Channels) == 0 {
		return nil, fmt.Errorf("anigen ss decoder: norm_type %q, channels %v (want layer norms)", a.NormType, a.Channels)
	}
	if a.EncodeGlobal || a.EncodeGlobalSkl {
		return nil, fmt.Errorf("anigen ss decoder: global-token latents are not supported (the released ss_dae has none)")
	}
	l := &idolLoader{hf: hf, dev: dev}
	m := &AniGenSSDecoder{Args: a, Shape: l.trellisSSDecoder(a.TrellisDecoderArgs, "")}
	sa := a.TrellisDecoderArgs
	sa.OutChannels, sa.LatentChannels = a.OutChannelsSkl, a.LatentChannelsSkl
	m.Skl = l.trellisSSDecoder(sa, "_skl")
	if l.err != nil {
		return nil, fmt.Errorf("anigen ss decoder: %w", l.err)
	}
	return m, nil
}

// Forward returns the shape and skeleton occupancy logits (B, out, 4R, 4R,
// 4R) of the latents z, zSkl (normalised over channels first where the
// config says so).
func (m *AniGenSSDecoder) Forward(z, zSkl *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	var err error
	if m.Args.NormalizeZ {
		if z, err = channelNormalize(z, m.Args.NormalizeScale); err != nil {
			return nil, nil, err
		}
	}
	if m.Args.NormalizeZSkl {
		if zSkl, err = channelNormalize(zSkl, m.Args.NormalizeScale); err != nil {
			return nil, nil, err
		}
	}
	h, err := m.Shape.Forward(z)
	if err != nil {
		return nil, nil, err
	}
	hs, err := m.Skl.Forward(zSkl)
	return h, hs, err
}

// channelNormalize is F.normalize(x, dim=1) · scale for (B, C, X, Y, Z).
func channelNormalize(x *tensor.Tensor, scale float64) (*tensor.Tensor, error) {
	B, C, X, Y, Z := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	h, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	v := tensor.MustSlice[float32](h)
	out := make([]float32, len(v))
	S := X * Y * Z
	for b := range B {
		for s := range S {
			n := 0.0
			for c := range C {
				f := float64(v[(b*C+c)*S+s])
				n += f * f
			}
			d := max(math.Sqrt(n), 1e-12)
			for c := range C {
				i := (b*C+c)*S + s
				out[i] = float32(float64(v[i]) / d * scale)
			}
		}
	}
	return tensor.New(out, x.Shape().Dims(), x.Device())
}

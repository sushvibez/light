package models

// Vidu S3 Editing Mini (shengshu-ai/Vidu-S3, GensPI/Vidu-S3): a 12.8B dense
// backbone that edits a video one latent frame at a time from a text
// prompt and one or two reference images, then a 6.5B refiner that
// upscales each low-resolution latent 2x and denoises it once, decoded by
// LightVAE (a pruned Wan2.2 decoder).
//
// What is new here and what Light already had:
//
//   - Text: T5Gemma 9B encoder hidden states (3584 wide); the backbone
//     only projects them (c_embed). Light has no T5Gemma encoder yet, so
//     the pipeline takes the hidden states (see diffusion.ViduS3Edit).
//   - Backbone (vidu_s3.go): new. Single-stream dense DiT with sandwich
//     RMS norms and tanh-gated AdaLN precomputed for the three Euler
//     timesteps (1, 0.75, 0). Reference and caption tokens are encoded
//     once (prefill) into per-layer K/V; each chunk then denoises one
//     target frame next to its source frame (the source attends only to
//     itself) with a rolling KV cache of earlier target frames (1 sink + 6
//     rolling, re-rotated after eviction). 3-axis split-half RoPE with base
//     256 plus a full-head "segment" rotation (references 2, source 1).
//   - Refiner (vidu_s3_refiner.go): new. A conv latent upscaler (Conv3d,
//     GroupNorm, pixel shuffle) and one t = 0.5 step of a self-attention
//     DiT over the previous HR frame (fed back from the decoded video) and
//     the new frame.
//   - Linear layers: the released refiner is groupwise W8A8 only, the
//     backbone W8A8 or BF16. W8A8 runs here as dequantised weights with the
//     activations fake-quantised per row and group (absmax / 127, as Vidu's
//     Triton kernel), which is the same arithmetic.
//   - VAE (vidu_s3_vae.go): Light's WanVAE (Wan2.2-TI2V-5B, 48 channels)
//     loaded from the original Wan2.2_VAE.pth names, with LightVAE's pruned
//     decoder (base 64 instead of 256) from its EMA checkpoint, and a
//     streaming decode session.
//   - Audio: Editing needs none (the Mini editing checkpoints carry a
//     dormant audio branch, which is not loaded). Avatar Mini's audio
//     stream and its encoders are in vidu_s3_avatar*.go and wav2vec2.go.

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// ViduS3Config is a Vidu S3 backbone or refiner config.json.
type ViduS3Config struct {
	HiddenSize       int    `json:"hidden_size"`
	VideoChannels    int    `json:"video_channels"`
	NumHeads         int    `json:"num_attention_heads"`
	NumLayers        int    `json:"num_layers"`
	FFNHidden        int    `json:"ffn_hidden_size"`
	GemmBackend      string `json:"gemm_backend"`
	Task             string `json:"task"`
	TextDim          int    `json:"text_dim"`
	CaptionLength    int    `json:"caption_length"`
	UpscalerChannels int    `json:"upscaler_channels"`
	UpscalerBlocks   int    `json:"upscaler_blocks"`
	// Avatar: the DAC latent and wav2vec widths of the audio stream, the
	// audio RoPE's position divisor and the number of identity embeddings
	// (0: none).
	DACChannels         int     `json:"dac_channels"`
	SpeechChannels      int     `json:"speech_channels"`
	RopeInterpolate     float64 `json:"rope_interpolate_factor"`
	ReferenceEmbeddings int     `json:"reference_embeddings"`
}

func (c ViduS3Config) avatar() bool { return c.Task == "avatar" }

func (c ViduS3Config) headDim() int { return c.HiddenSize / c.NumHeads }

func readViduS3Config(dir string) (ViduS3Config, error) {
	var cfg ViduS3Config
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return cfg, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("vidu s3 config: %w", err)
	}
	if cfg.Task != "" && cfg.Task != "editing" && cfg.Task != "avatar" {
		return cfg, fmt.Errorf("vidu s3: task %q (editing or avatar)", cfg.Task)
	}
	if cfg.avatar() && (cfg.DACChannels <= 0 || !(cfg.RopeInterpolate > 0)) {
		return cfg, fmt.Errorf("vidu s3: avatar config without dac_channels / rope_interpolate_factor")
	}
	if cfg.NumHeads <= 0 || cfg.HiddenSize%(16*cfg.NumHeads) != 0 || cfg.NumLayers <= 0 || cfg.VideoChannels <= 0 {
		return cfg, fmt.Errorf("vidu s3: hidden %d, heads %d, layers %d", cfg.HiddenSize, cfg.NumHeads, cfg.NumLayers)
	}
	return cfg, nil
}

// --- layers -----------------------------------------------------------------

// viduLin is an nn.Linear, or a groupwise W8A8 one (group > 0): the weight
// is the dequantised int8 · scale, and the input rows are quantised to
// int8 per group of `group` columns (scale max(|x|, 1e-6) / 127, rounded,
// clamped to ±127) before the product, as Vidu's int8_linear.
type viduLin struct {
	l     *nn.Linear
	group int
}

func (v *viduLin) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if v.group > 0 {
		x = viduFakeQuant(o, x, v.group)
	}
	return o.lin(v.l, x)
}

// viduFakeQuant quantises and dequantises the rows of x (…, K) per group.
func viduFakeQuant(o *iop, x *tensor.Tensor, group int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	dims := x.Shape().Dims()
	K := dims[len(dims)-1]
	if K%group != 0 {
		o.err = fmt.Errorf("vidu s3: W8A8 input width %d is not a multiple of group %d", K, group)
		return nil
	}
	M := x.NumElements() / K
	g := o.reshape(x, M, K/group, group)
	amax := o.do(func() (*tensor.Tensor, error) {
		a, err := ops.Abs(g)
		if err != nil {
			return nil, err
		}
		return ops.Max(a, ops.ReduceOptions{Axes: []int{2}, KeepDims: true})
	})
	if o.err != nil {
		return nil
	}
	scale := o.do(func() (*tensor.Tensor, error) { return ops.Clamp(amax, 1e-6, math.MaxFloat32) })
	scale = o.affine(scale, float64(float32(1.0/127.0)), 0)
	q := o.do(func() (*tensor.Tensor, error) { return ops.Div(g, scale) })
	q = viduRoundEven(o, q)
	q = o.do(func() (*tensor.Tensor, error) { return ops.Clamp(q, -127, 127) })
	return o.reshape(o.mul(q, scale), dims...)
}

// viduRoundEven rounds halves to even, as Vidu's Triton kernel
// (libdevice.nearbyint) and torch.round do; ops.Round rounds them away from
// zero. Ties happen: Vidu's tiny W8A8 backbone meets two (58.5, 72.5), and
// rounding them away moves its output by 6e-3 (BF16 activations make them
// likelier). A tie is |x − round(x)| = 0.5 (exact for |x| < 2²³); its even
// neighbour is 2·round(x/2).
func viduRoundEven(o *iop, x *tensor.Tensor) *tensor.Tensor {
	a := o.un(ops.Round, x)
	if o.err != nil {
		return nil
	}
	even := o.affine(o.un(ops.Round, o.affine(x, 0.5, 0)), 2, 0)
	tie := o.do(func() (*tensor.Tensor, error) {
		d, err := ops.Sub(x, a)
		if err != nil {
			return nil, err
		}
		if d, err = ops.Abs(d); err != nil {
			return nil, err
		}
		// Same shape as d: CUDA's compare kernels do not broadcast.
		half, err := tensor.Full(float32(0.5), d.Shape().Dims(), d.Device())
		if err != nil {
			return nil, err
		}
		return ops.EQ(d, half)
	})
	return o.do(func() (*tensor.Tensor, error) { return ops.Where(tie, even, a) })
}

// viduMLP is GatedMLP: fc2(silu(gate) · up), [gate | up] = fc1(x).
type viduMLP struct{ fc1, fc2 *viduLin }

func (m viduMLP) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	h := m.fc1.forward(o, x)
	if o.err != nil {
		return nil
	}
	F := h.Dim(h.Rank()-1) / 2
	gate := o.narrow(h, h.Rank()-1, 0, F)
	up := o.narrow(h, h.Rank()-1, F, F)
	gate = o.un(ops.SiLU, o.reshape(gate, gate.Shape().Dims()...))
	return m.fc2.forward(o, o.mul(gate, o.reshape(up, up.Shape().Dims()...)))
}

// viduLoader wraps idolLoader with W8A8 linears; with bf16 every linear
// is stored at BF16 as soon as it loads (one F32 weight alive at a time).
type viduLoader struct {
	*idolLoader
	bf16 bool
}

// lin loads <name>.weight (+ .bias), dequantising int8 weights with their
// weight_scale (out, in / group).
func (l viduLoader) lin(name string) *viduLin {
	v := l.lin32(name)
	if v != nil && l.bf16 {
		if err := viduUse16([]*viduLin{v}); err != nil {
			l.err = err
			return nil
		}
	}
	return v
}

func (l viduLoader) lin32(name string) *viduLin {
	if l.err != nil {
		return nil
	}
	w, ok := l.hf[name+".weight"]
	if !ok {
		l.err = fmt.Errorf("vidu s3: missing %s.weight", name)
		return nil
	}
	if w.DType() != dtype.I8 {
		lin := l.linear(name)
		if l.err != nil {
			return nil
		}
		return &viduLin{l: lin}
	}
	sc, ok := l.hf[name+".weight_scale"]
	if !ok {
		l.err = fmt.Errorf("vidu s3: int8 %s.weight without weight_scale", name)
		return nil
	}
	N, K := w.Dim(0), w.Dim(1)
	if sc.Rank() != 2 || sc.Dim(0) != N || sc.Dim(1) == 0 || K%sc.Dim(1) != 0 {
		l.err = fmt.Errorf("vidu s3: %s.weight_scale %v for weight %v", name, sc.Shape(), w.Shape())
		return nil
	}
	G := K / sc.Dim(1)
	wc, err := w.Contiguous()
	if err != nil {
		l.err = err
		return nil
	}
	q, err := tensor.ToSlice[int8](wc)
	if err != nil {
		l.err = err
		return nil
	}
	s := l.host(name + ".weight_scale")
	if l.err != nil {
		return nil
	}
	ng := K / G
	deq := make([]float32, N*K)
	for n := range N {
		for k := range K {
			deq[n*K+k] = float32(q[n*K+k]) * s[n*ng+k/G]
		}
	}
	t, err := tensor.New(deq, []int{N, K}, device.CPU())
	if err != nil {
		l.err = err
		return nil
	}
	l.hf[name+".weight"] = t
	delete(l.hf, name+".weight_scale")
	lin := l.linear(name)
	if l.err != nil {
		return nil
	}
	return &viduLin{l: lin, group: G}
}

func (l viduLoader) mlp(name string) viduMLP {
	return viduMLP{fc1: l.lin(name + ".linear_fc1"), fc2: l.lin(name + ".linear_fc2")}
}

// viduUse16 stores every linear's weight at BF16 (F32 accumulation; on
// CUDA the activations round to BF16 for a tensor-core GEMM), as Vidu runs.
func viduUse16(ls []*viduLin) error {
	for _, v := range ls {
		if v == nil || v.l.W.DType() == dtype.BF16 {
			continue
		}
		w, err := ops.Cast(v.l.W, dtype.BF16)
		if err != nil {
			return err
		}
		v.l.W, v.l.Mixed16 = w, true
	}
	return nil
}

// viduTimeFreq is TimestepEmbedding's input: [cos | sin] of t·1000 ·
// exp(−ln 10⁴ · i / 128), (1, 256).
func viduTimeFreq(t float64, dev device.Device) (*tensor.Tensor, error) {
	v := make([]float32, 256)
	phase := float32(t) * 1000
	for i := range 128 {
		f := float32(math.Exp(float64(float32(-math.Log(10000)*float64(i)) / 128)))
		a := float64(phase * f)
		v[i], v[128+i] = float32(math.Cos(a)), float32(math.Sin(a))
	}
	return tensor.New(v, []int{1, 256}, dev)
}

// viduTimeEmbed is TimestepEmbedding: linear2(silu(linear1(freq))).
func viduTimeEmbed(o *iop, l1, l2 *nn.Linear, t float64, dev device.Device) *tensor.Tensor {
	f := o.do(func() (*tensor.Tensor, error) { return viduTimeFreq(t, dev) })
	return o.lin(l2, o.un(ops.SiLU, o.lin(l1, f)))
}

// viduAdaLN is AdaLN: (1 + scale, tanh gate, 1 + mlp scale, tanh mlp
// gate) of modulate_proj(silu(emb)), each (1, D).
func viduAdaLN(o *iop, proj *nn.Linear, emb *tensor.Tensor) [4]*tensor.Tensor {
	m := o.lin(proj, o.un(ops.SiLU, emb))
	var out [4]*tensor.Tensor
	if o.err != nil {
		return out
	}
	D := m.Dim(1) / 4
	for i := range 4 {
		c := o.reshape(o.narrow(m, 1, i*D, D), 1, D)
		if i%2 == 0 {
			out[i] = o.affine(c, 1, 1)
		} else {
			out[i] = o.un(ops.Tanh, c)
		}
	}
	return out
}

// viduRope is a rotation table: cos and the signed sin, (n, 1, Dh) each,
// over the channel segments in segs (offset, width); every segment is
// rotated split-half with its own frequencies.
type viduRope struct {
	cos, sin *tensor.Tensor
	segs     [][2]int
}

// viduRopeMode is Vidu's frequency formula: "pow" 1 / 256^(2i/W) (Editing
// backbone), "exp" exp(−2i/W · ln 256) (refiner), "exp2" 2^(−16i/W)
// (Avatar backbone); the same values up to F32 rounding.
func viduRopeFreq(i, W int, mode string) float32 {
	inv := float32(1.0 / float64(W))
	if mode == "exp2" {
		return float32(math.Exp2(float64(float32(-16*i) * inv)))
	}
	if mode == "exp" {
		e := float32(-2*i) * inv
		return float32(math.Exp(float64(e * float32(math.Log(256)))))
	}
	e := float32(2*i) * inv
	return float32(1 / math.Pow(256, float64(e)))
}

// newViduRope builds a table for n tokens: pos(token, axis) the token's
// position on each segment's axis. Channels outside the segments pass
// through (cos 1, sin 0).
func newViduRope(n, Dh int, segs [][2]int, mode string, pos func(tok, axis int) float32, dev device.Device) (*viduRope, error) {
	c := make([]float32, n*Dh)
	s := make([]float32, n*Dh)
	for i := range c {
		c[i] = 1
	}
	for t := range n {
		for a, sg := range segs {
			p := pos(t, a)
			off, W := sg[0], sg[1]
			for l := range W {
				ang := float64(p * viduRopeFreq(l%(W/2), W, mode))
				sn := float32(math.Sin(ang))
				if l < W/2 {
					sn = -sn
				}
				c[t*Dh+off+l], s[t*Dh+off+l] = float32(math.Cos(ang)), sn
			}
		}
	}
	ct, err := tensor.New(c, []int{n, 1, Dh}, dev)
	if err != nil {
		return nil, err
	}
	st, err := tensor.New(s, []int{n, 1, Dh}, dev)
	if err != nil {
		return nil, err
	}
	return &viduRope{cos: ct, sin: st, segs: segs}, nil
}

// viduVideoSegs are the (t, y, x) segments of video_rotary: Dh/4, 3Dh/8, 3Dh/8.
func viduVideoSegs(Dh int) [][2]int {
	a, b := Dh/4, 3*Dh/8
	return [][2]int{{0, a}, {a, b}, {a + b, b}}
}

// viduGrid is one (frames, height, width) block of tokens in raster order.
type viduGrid struct{ T, H, W, T0 int }

// viduVideoRope is video_rotary over grids (each with its first frame
// index T0).
func viduVideoRope(grids []viduGrid, Dh int, mode string, dev device.Device) (*viduRope, error) {
	type p3 [3]float32
	var ps []p3
	for _, g := range grids {
		for t := range g.T {
			for y := range g.H {
				for x := range g.W {
					ps = append(ps, p3{float32(g.T0 + t), float32(y), float32(x)})
				}
			}
		}
	}
	return newViduRope(len(ps), Dh, viduVideoSegs(Dh), mode, func(tok, a int) float32 { return ps[tok][a] }, dev)
}

// viduSegmentRope is temporal_rotary(start, 1, Dh): one full-head row.
func viduSegmentRope(start, Dh int, dev device.Device) (*viduRope, error) {
	return newViduRope(1, Dh, [][2]int{{0, Dh}}, "pow", func(int, int) float32 { return float32(start) }, dev)
}

// apply rotates x (n, H, Dh): x·cos + partner(x)·sin, where partner swaps
// each segment's halves (the sign is in the sin table).
func (r *viduRope) apply(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	var parts []*tensor.Tensor
	end := 0
	for _, sg := range r.segs {
		h := sg[1] / 2
		parts = append(parts, o.narrow(x, 2, sg[0]+h, h), o.narrow(x, 2, sg[0], h))
		end = sg[0] + sg[1]
	}
	if Dh := x.Dim(2); end < Dh {
		parts = append(parts, o.narrow(x, 2, end, Dh-end))
	}
	rot := o.cat(2, parts...)
	return o.add(o.mul(x, r.cos), o.mul(rot, r.sin))
}

// viduAttend is softmax(q·kᵀ/√Dh)·v over q (n, H, Dh), k / v (m, H, Dh)
// → (n, H·Dh).
func viduAttend(o *iop, q, k, v *tensor.Tensor, bf16 bool) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	n, H, Dh := q.Dim(0), q.Dim(1), q.Dim(2)
	m := k.Dim(0)
	q4, k4, v4 := o.reshape(q, 1, n, H, Dh), o.reshape(k, 1, m, H, Dh), o.reshape(v, 1, m, H, Dh)
	if o.err != nil {
		return nil
	}
	a := o.do(func() (*tensor.Tensor, error) { return h3Attend(q4, k4, v4, bf16) })
	return o.reshape(a, n, H*Dh)
}

// viduQKV splits a fused (n, H·3·Dh) projection laid out (heads, 3, Dh).
func viduQKV(o *iop, x *tensor.Tensor, H, Dh int) (q, k, v *tensor.Tensor) {
	if o.err != nil {
		return nil, nil, nil
	}
	n := x.Dim(0)
	r := o.reshape(x, n, H, 3, Dh)
	part := func(i int) *tensor.Tensor { return o.reshape(o.narrow(r, 2, i, 1), n, H, Dh) }
	return part(0), part(1), part(2)
}

// --- backbone -----------------------------------------------------------------

type viduBlock struct {
	xqkv, xproj, cqkv, cproj *viduLin // cproj nil on the last block
	qn, kn, cqn, ckn         *tensor.Tensor
	xmlp, cmlp               viduMLP // cmlp.fc1 nil on the last block
	xmod                     [][4]*tensor.Tensor
	cmod                     [4]*tensor.Tensor
}

// ViduS3Backbone is ViduS3DenseBackbone (Mini) for Editing.
type ViduS3Backbone struct {
	Cfg ViduS3Config
	// Timesteps are the Euler schedule, increasing from 0 to 1.
	Timesteps []float64
	// SinkChunks and WindowChunks size the KV cache: the first SinkChunks
	// target frames stay, then the last WindowChunks (Vidu: 1 and 6).
	SinkChunks, WindowChunks int

	dev        device.Device
	bf16       bool
	patch      *viduLin
	patchNorm  *tensor.Tensor
	cEmbed     *viduLin
	blocks     []*viduBlock
	final      *viduLin
	finalScale []*tensor.Tensor
	onesD      *tensor.Tensor
}

// LoadViduS3Backbone loads an Editing Mini backbone folder (config.json +
// safetensors, the bf16 or quantized export) at F32 on dev.
func LoadViduS3Backbone(dir string, dev device.Device) (*ViduS3Backbone, error) {
	return LoadViduS3BackboneOpts(dir, dev, false)
}

// LoadViduS3BackboneOpts is LoadViduS3Backbone; storage16 loads the linear
// weights straight to BF16 (Use16), which a 12.8B model needs on one GPU.
func LoadViduS3BackboneOpts(dir string, dev device.Device, storage16 bool) (*ViduS3Backbone, error) {
	cfg, err := readViduS3Config(dir)
	if err != nil {
		return nil, err
	}
	if cfg.avatar() {
		return nil, fmt.Errorf("vidu s3: %s is an Avatar backbone (LoadViduS3AvatarBackbone)", dir)
	}
	if cfg.TextDim <= 0 {
		return nil, fmt.Errorf("vidu s3: %s is not a backbone (no text_dim)", dir)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	m := &ViduS3Backbone{Cfg: cfg, Timesteps: []float64{0, 0.75, 1}, SinkChunks: 1, WindowChunks: 6, dev: dev, bf16: storage16}
	l := viduLoader{idolLoader: &idolLoader{hf: hf, dev: dev}, bf16: storage16}
	m.patch = l.lin("patch_embed.0")
	m.patchNorm = l.param("patch_embed.1.weight")
	m.cEmbed = l.lin("c_embed.y_proj")
	t1, t2 := l.linear("timestep_embed.linear1"), l.linear("timestep_embed.linear2")
	finalMod := l.linear("final_layer.adaln_modulation.1")
	m.final = l.lin("final_layer.linear")
	type pending struct{ x, c *nn.Linear }
	var mods []pending
	for i := range cfg.NumLayers {
		p := fmt.Sprintf("vidu_blocks.%d.", i)
		a := p + "self_attention."
		b := &viduBlock{
			xqkv: l.lin(a + "x_qkv"), xproj: l.lin(a + "x_proj"), cqkv: l.lin(a + "c_qkv"),
			qn: l.param(a + "q_layernorm.weight"), kn: l.param(a + "k_layernorm.weight"),
			cqn: l.param(a + "c_q_layernorm.weight"), ckn: l.param(a + "c_k_layernorm.weight"),
			xmlp: l.mlp(p + "x_mlp"),
		}
		if i != cfg.NumLayers-1 {
			b.cproj = l.lin(a + "c_proj")
			b.cmlp = l.mlp(p + "c_mlp")
		}
		mods = append(mods, pending{l.linear(p + "x_adamod.modulate_proj"), l.linear(p + "c_adamod.modulate_proj")})
		m.blocks = append(m.blocks, b)
	}
	if l.err != nil {
		return nil, fmt.Errorf("vidu s3 backbone: %w", l.err)
	}
	// AdaLN of the timestep embeddings, precomputed as Vidu does (the
	// caption always at t = 0).
	o := &iop{}
	var embs []*tensor.Tensor
	for _, t := range m.Timesteps {
		embs = append(embs, viduTimeEmbed(o, t1, t2, t, dev))
	}
	for i, b := range m.blocks {
		for _, e := range embs {
			b.xmod = append(b.xmod, viduAdaLN(o, mods[i].x, e))
		}
		b.cmod = viduAdaLN(o, mods[i].c, embs[0])
	}
	for _, e := range embs {
		m.finalScale = append(m.finalScale, o.affine(o.lin(finalMod, o.un(ops.SiLU, e)), 1, 1))
	}
	if o.err != nil {
		return nil, fmt.Errorf("vidu s3 backbone: %w", o.err)
	}
	if m.onesD, err = tensor.Ones(dtype.F32, []int{cfg.HiddenSize}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// Use16 stores the linear weights at BF16 and runs attention in BF16 on
// CUDA, as Vidu runs (halves the 51 GB of F32 weights).
func (m *ViduS3Backbone) Use16() error {
	ls := []*viduLin{m.patch, m.cEmbed, m.final}
	for _, b := range m.blocks {
		ls = append(ls, b.xqkv, b.xproj, b.cqkv, b.cproj, b.xmlp.fc1, b.xmlp.fc2, b.cmlp.fc1, b.cmlp.fc2)
	}
	m.bf16 = true
	return viduUse16(ls)
}

// rms is the affine-free RMSNorm (eps 1e-6).
func (m *ViduS3Backbone) rms(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, m.onesD, 1e-6) })
}

func viduHeadNorm(o *iop, x, w *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, w, 1e-6) })
}

func (m *ViduS3Backbone) embed(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return viduHeadNorm(o, m.patch.forward(o, x), m.patchNorm)
}

// viduKV is one layer's keys and values, (n, H, Dh).
type viduKV struct{ k, v *tensor.Tensor }

// ViduS3EditState is an edit session: the prefilled reference and caption
// K/V and the KV cache of the target frames made so far.
type ViduS3EditState struct {
	refs, caps []viduKV
	cache      [][]viduKV
	chunk      int
	h, w       int
	mid        *tensor.Tensor // the last chunk's tokens at Timesteps[1]
	forcedOut  *tensor.Tensor // ChunkForced: the last step from the given mid
}

// ForcedOut is, after ChunkForced with a mid, the frame its last Euler
// step makes from that mid (one velocity evaluation on the other run's
// state); nil otherwise.
func (s *ViduS3EditState) ForcedOut() *tensor.Tensor { return s.forcedOut }

// Chunks is the number of frames made so far.
func (s *ViduS3EditState) Chunks() int { return s.chunk }

// Mid is the last chunk's state at Timesteps[1] (1, C, 1, h, w): the
// input of its last Euler step, whose K/V the cache keeps (nil before the
// first chunk).
func (s *ViduS3EditState) Mid() (*tensor.Tensor, error) {
	if s.mid == nil {
		return nil, nil
	}
	o := &iop{}
	return o.reshape(o.perm(s.mid, 1, 0), 1, s.mid.Dim(1), 1, s.h, s.w), o.err
}

// viduTokens turns a latent frame (1, C, 1, h, w) into (h·w, C) tokens.
func viduTokens(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C, h, w := x.Dim(1), x.Dim(3), x.Dim(4)
	return o.reshape(o.perm(o.reshape(x, C, h*w), 1, 0), h*w, C)
}

// Prefill starts an edit: references are one or two latent images (1, C,
// 1, h, w) (for text-only edits Vidu passes the first source frame),
// prompt the text encoder's hidden states (1, L, text_dim) and mask its
// attention mask (L values; nil keeps every row).
func (m *ViduS3Backbone) Prefill(references []*tensor.Tensor, prompt *tensor.Tensor, mask []float32) (*ViduS3EditState, error) {
	if len(references) < 1 || len(references) > 2 {
		return nil, fmt.Errorf("vidu s3: one or two references, got %d", len(references))
	}
	C, Dh, H := m.Cfg.VideoChannels, m.Cfg.headDim(), m.Cfg.NumHeads
	o := &iop{}
	// Caption rows where the mask is set.
	p, err := prompt.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if p.DType() != dtype.F32 {
		if p, err = ops.Cast(p, dtype.F32); err != nil {
			return nil, err
		}
	}
	if p, err = p.Contiguous(); err != nil {
		return nil, err
	}
	pv := tensor.MustSlice[float32](p)
	D := m.Cfg.TextDim
	L := p.NumElements() / D
	if p.NumElements() != L*D {
		return nil, fmt.Errorf("vidu s3: prompt %v is not (1, L, %d)", p.Shape(), D)
	}
	var rows []float32
	for i := range L {
		if mask == nil || mask[i] != 0 {
			rows = append(rows, pv[i*D:(i+1)*D]...)
		}
	}
	n := len(rows) / D
	if n == 0 || (m.Cfg.CaptionLength > 0 && n > m.Cfg.CaptionLength) {
		return nil, fmt.Errorf("vidu s3: %d caption tokens (capacity %d)", n, m.Cfg.CaptionLength)
	}
	capt, err := tensor.New(rows, []int{n, D}, m.dev)
	if err != nil {
		return nil, err
	}
	var grids []viduGrid
	var toks []*tensor.Tensor
	for _, r := range references {
		if r.Rank() != 5 || r.Dim(0) != 1 || r.Dim(1) != C || r.Dim(2) != 1 {
			return nil, fmt.Errorf("vidu s3: reference %v, want (1, %d, 1, h, w)", r.Shape(), C)
		}
		rd := o.do(func() (*tensor.Tensor, error) { return r.To(m.dev) })
		toks = append(toks, viduTokens(o, rd))
		grids = append(grids, viduGrid{T: 1, H: r.Dim(3), W: r.Dim(4)}) // all at T = 0 ("pinned")
	}
	if o.err != nil {
		return nil, o.err
	}
	refRope, err := viduVideoRope(grids, Dh, "pow", m.dev)
	if err != nil {
		return nil, err
	}
	seg, err := viduSegmentRope(2, Dh, m.dev)
	if err != nil {
		return nil, err
	}
	ref := m.embed(o, o.cat(0, toks...))
	cp := m.cEmbed.forward(o, capt)
	st := &ViduS3EditState{}
	for _, b := range m.blocks {
		rs, rg, rms, rmg := b.xmod[0][0], b.xmod[0][1], b.xmod[0][2], b.xmod[0][3]
		cs, cg, cms, cmg := b.cmod[0], b.cmod[1], b.cmod[2], b.cmod[3]
		rq, rk, rv := viduQKV(o, b.xqkv.forward(o, o.mul(m.rms(o, ref), rs)), H, Dh)
		rq = seg.apply(o, refRope.apply(o, viduHeadNorm(o, rq, b.qn)))
		rk = seg.apply(o, refRope.apply(o, viduHeadNorm(o, rk, b.kn)))
		cq, ck, cv := viduQKV(o, b.cqkv.forward(o, o.mul(m.rms(o, cp), cs)), H, Dh)
		cq, ck = viduHeadNorm(o, cq, b.cqn), viduHeadNorm(o, ck, b.ckn)
		rx := b.xproj.forward(o, viduAttend(o, rq, o.cat(0, rk, ck), o.cat(0, rv, cv), m.bf16))
		var cx *tensor.Tensor
		if b.cproj != nil {
			cx = b.cproj.forward(o, viduAttend(o, cq, ck, cv, m.bf16))
		}
		st.refs = append(st.refs, viduKV{rk, rv})
		st.caps = append(st.caps, viduKV{ck, cv})
		ref = o.add(ref, o.mul(m.rms(o, rx), rg))
		ref = o.add(ref, o.mul(m.rms(o, b.xmlp.forward(o, o.mul(m.rms(o, ref), rms))), rmg))
		if b.cmlp.fc1 != nil {
			cp = o.add(cp, o.mul(m.rms(o, cx), cg))
			cp = o.add(cp, o.mul(m.rms(o, b.cmlp.forward(o, o.mul(m.rms(o, cp), cms))), cmg))
		}
		if o.err != nil {
			return nil, o.err
		}
	}
	return st, nil
}

// viduPos are one chunk's rotation tables.
type viduPos struct {
	video, window, segment *viduRope
	sink                   int
}

// Chunk makes the next edited latent frame (1, C, 1, h, w) from the source
// frame (1, C, 1, h, w) and the unit noise (1, C, 1, h, w), with
// len(Timesteps) − 1 Euler steps, and adds it to the KV cache.
func (m *ViduS3Backbone) Chunk(st *ViduS3EditState, source, noise *tensor.Tensor) (*tensor.Tensor, error) {
	return m.ChunkForced(st, source, noise, nil)
}

// ChunkForced is Chunk with the KV cache teacher-forced: when mid (1, C, 1,
// h, w) is set, the cache keeps the K/V of mid at Timesteps[1] (another
// run's state there, see Mid) instead of this chunk's own, so the next
// chunk sees that run's history; the returned frame is still this chunk's.
func (m *ViduS3Backbone) ChunkForced(st *ViduS3EditState, source, noise, mid *tensor.Tensor) (*tensor.Tensor, error) {
	C, Dh := m.Cfg.VideoChannels, m.Cfg.headDim()
	if source == nil || noise == nil {
		return nil, fmt.Errorf("vidu s3: chunk needs a source frame and noise")
	}
	for _, t := range []*tensor.Tensor{source, noise, mid} {
		if t != nil && (t.Rank() != 5 || t.Dim(0) != 1 || t.Dim(1) != C || t.Dim(2) != 1) {
			return nil, fmt.Errorf("vidu s3: chunk input %v, want (1, %d, 1, h, w)", t.Shape(), C)
		}
	}
	h, w := source.Dim(3), source.Dim(4)
	for _, t := range []*tensor.Tensor{noise, mid} {
		if t != nil && (t.Dim(3) != h || t.Dim(4) != w) {
			return nil, fmt.Errorf("vidu s3: chunk input %v for source %v", t.Shape(), source.Shape())
		}
	}
	if st.chunk > 0 && (h != st.h || w != st.w) {
		return nil, fmt.Errorf("vidu s3: source size changed within an edit")
	}
	st.h, st.w = h, w
	o := &iop{}
	src := viduTokens(o, o.do(func() (*tensor.Tensor, error) { return source.To(m.dev) }))
	x := viduTokens(o, o.do(func() (*tensor.Tensor, error) { return noise.To(m.dev) }))
	if o.err != nil {
		return nil, o.err
	}
	n := len(st.cache)
	pos := viduPos{sink: min(m.SinkChunks, n)}
	var err error
	if pos.video, err = viduVideoRope([]viduGrid{{T: 1, H: h, W: w, T0: n}}, Dh, "pow", m.dev); err != nil {
		return nil, err
	}
	if n > pos.sink {
		if pos.window, err = viduVideoRope([]viduGrid{{T: n - pos.sink, H: h, W: w, T0: pos.sink}}, Dh, "pow", m.dev); err != nil {
			return nil, err
		}
	}
	if pos.segment, err = viduSegmentRope(1, Dh, m.dev); err != nil {
		return nil, err
	}
	cacheSink := st.chunk < m.SinkChunks
	var current []viduKV
	ts := m.Timesteps
	for step := len(ts) - 1; step > 0; step-- {
		if step == 1 {
			st.mid = x
		}
		v, kv := m.editStep(o, st, x, src, step, pos, cacheSink)
		x = o.add(x, o.affine(v, ts[step-1]-ts[step], 0))
		if step == 1 {
			current = kv
		}
		if o.err != nil {
			return nil, o.err
		}
	}
	if mid != nil {
		forced := viduTokens(o, o.do(func() (*tensor.Tensor, error) { return mid.To(m.dev) }))
		if forced != nil && forced.DType() != x.DType() {
			forced = o.do(func() (*tensor.Tensor, error) { return ops.Cast(forced, x.DType()) })
		}
		var v *tensor.Tensor
		v, current = m.editStep(o, st, forced, src, 1, pos, cacheSink)
		st.forcedOut = o.reshape(o.perm(o.add(forced, o.affine(v, ts[0]-ts[1], 0)), 1, 0), 1, C, 1, h, w)
		if o.err != nil {
			return nil, o.err
		}
	} else {
		st.forcedOut = nil
	}
	st.cache = append(st.cache, current)
	if len(st.cache) > m.SinkChunks+m.WindowChunks {
		keep := append([][]viduKV{}, st.cache[:m.SinkChunks]...)
		st.cache = append(keep, st.cache[len(st.cache)-m.WindowChunks:]...)
	}
	st.chunk++
	out := o.reshape(o.perm(x, 1, 0), 1, C, 1, h, w)
	return out, o.err
}

// editStep is one velocity evaluation at Timesteps[step]; it returns the
// target frame's per-layer K/V for the cache.
func (m *ViduS3Backbone) editStep(o *iop, st *ViduS3EditState, x, source *tensor.Tensor, step int, pos viduPos, cacheSink bool) (*tensor.Tensor, []viduKV) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.headDim()
	tg := m.embed(o, x)
	sr := m.embed(o, source)
	var saved []viduKV
	for i, b := range m.blocks {
		xs, xg, xms, xmg := b.xmod[step][0], b.xmod[step][1], b.xmod[step][2], b.xmod[step][3]
		ns, ng, nms, nmg := b.xmod[0][0], b.xmod[0][1], b.xmod[0][2], b.xmod[0][3]
		xq, xk, xv := viduQKV(o, b.xqkv.forward(o, o.mul(m.rms(o, tg), xs)), H, Dh)
		xq, xk = viduHeadNorm(o, xq, b.qn), viduHeadNorm(o, xk, b.kn)
		raw := viduKV{xk, xv}
		xq, xk = pos.video.apply(o, xq), pos.video.apply(o, xk)
		nq, nk, nv := viduQKV(o, b.xqkv.forward(o, o.mul(m.rms(o, sr), ns)), H, Dh)
		nq = pos.segment.apply(o, pos.video.apply(o, viduHeadNorm(o, nq, b.qn)))
		nk = pos.segment.apply(o, pos.video.apply(o, viduHeadNorm(o, nk, b.kn)))
		var keys, vals []*tensor.Tensor
		for _, c := range st.cache[:pos.sink] {
			keys, vals = append(keys, c[i].k), append(vals, c[i].v)
		}
		if win := st.cache[pos.sink:]; len(win) > 0 {
			var wk, wv []*tensor.Tensor
			for _, c := range win {
				wk, wv = append(wk, c[i].k), append(wv, c[i].v)
			}
			keys = append(keys, pos.window.apply(o, o.cat(0, wk...)))
			vals = append(vals, o.cat(0, wv...))
		}
		keys = append(keys, st.refs[i].k, st.caps[i].k, xk, nk)
		vals = append(vals, st.refs[i].v, st.caps[i].v, xv, nv)
		tx := b.xproj.forward(o, viduAttend(o, xq, o.cat(0, keys...), o.cat(0, vals...), m.bf16))
		sx := b.xproj.forward(o, viduAttend(o, nq, nk, nv, m.bf16))
		if cacheSink {
			saved = append(saved, viduKV{xk, xv})
		} else {
			saved = append(saved, raw)
		}
		tg = o.add(tg, o.mul(m.rms(o, tx), xg))
		sr = o.add(sr, o.mul(m.rms(o, sx), ng))
		tg = o.add(tg, o.mul(m.rms(o, b.xmlp.forward(o, o.mul(m.rms(o, tg), xms))), xmg))
		sr = o.add(sr, o.mul(m.rms(o, b.xmlp.forward(o, o.mul(m.rms(o, sr), nms))), nmg))
		if o.err != nil {
			return nil, nil
		}
	}
	v := m.final.forward(o, o.mul(m.rms(o, tg), m.finalScale[step]))
	return v, saved
}

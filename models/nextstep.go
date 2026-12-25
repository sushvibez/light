package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// NextStep (stepfun-ai/NextStep-1.1, NextStep-1-Large-Edit): a Qwen2.5-14B
// decoder over continuous image tokens. A token is a 2 x 2 patch of the
// 16-channel VAE latent (64 values), embedded by a linear projector; the
// decoder's state at each image position, through a second projector,
// conditions a flow-matching head (a 12-block AdaLN MLP, 1536 wide) that
// samples the next token by an Euler-Maruyama SDE from noise. The latent
// is decoded by a FLUX-style VAE (8x downsampling); editing encodes the
// reference image with the same VAE and puts its tokens in the prompt.

// NextStepConfig is the part of config.json the image path reads.
type NextStepConfig struct {
	BOI              int64 `json:"boi"`
	EOI              int64 `json:"eoi"`
	ImagePlaceholder int64 `json:"image_placeholder_id"`
	LatentChannels   int   `json:"latent_channels"`
	LatentPatch      int   `json:"latent_patch_size"`
	UseGenPosEmbed   bool  `json:"use_gen_pos_embed"`
}

// TokenDim is the values per image token (channels x patch²).
func (c NextStepConfig) TokenDim() int { return c.LatentChannels * c.LatentPatch * c.LatentPatch }

// LoadNextStepConfig reads config.json (NextStepConfig's defaults: 16
// latent channels, 2 x 2 patches).
func LoadNextStepConfig(repo string) (NextStepConfig, error) {
	c := NextStepConfig{LatentChannels: 16, LatentPatch: 2}
	if err := bitdanceJSON(repo, "config.json", &c); err != nil {
		return c, err
	}
	if c.BOI == 0 || c.EOI == 0 || c.ImagePlaceholder == 0 {
		return c, fmt.Errorf("nextstep: config.json has no boi / eoi / image_placeholder_id")
	}
	if c.UseGenPosEmbed {
		return c, fmt.Errorf("nextstep: use_gen_pos_embed is not supported (no release uses it)")
	}
	return c, nil
}

// --- flow-matching head -------------------------------------------------------

type nsResBlock struct {
	lnG, lnB          *tensor.Tensor
	shift, scale, gat *nn.Linear // adaLN_modulation.1, split
	m1, m2            *nn.Linear
}

// NextStepHead is FlowMatchingHead's SimpleMLPAdaLN: it maps a noisy token,
// the time t in [0, 1] (0 noise, 1 data) and the decoder's projected
// state to the velocity.
type NextStepHead struct {
	Dim, Z         int
	inProj         *nn.Linear
	t1, t2         *nn.Linear
	condEmbed      *nn.Linear
	blocks         []nsResBlock
	fShift, fScale *nn.Linear
	finalLinear    *nn.Linear
	ones, zeros    *tensor.Tensor
	dev            device.Device
}

func loadNextStepHead(w *bdWeights, p string) (*NextStepHead, error) {
	h := &NextStepHead{dev: w.dev}
	var err error
	if h.inProj, err = w.linear(p+"input_proj", 0, 0); err != nil {
		return nil, err
	}
	h.Dim, h.Z = h.inProj.W.Dim(0), h.inProj.W.Dim(1)
	if h.t1, err = w.linear(p+"time_embed.mlp.0", 0, 0); err != nil {
		return nil, err
	}
	if h.t2, err = w.linear(p+"time_embed.mlp.2", 0, 0); err != nil {
		return nil, err
	}
	if h.condEmbed, err = w.linear(p+"cond_embed", 0, 0); err != nil {
		return nil, err
	}
	C := h.Dim
	for i := 0; ; i++ {
		bp := fmt.Sprintf("%sres_blocks.%d.", p, i)
		if _, ok := w.hf[bp+"in_ln.weight"]; !ok {
			break
		}
		var b nsResBlock
		if b.lnG, err = w.vec(bp + "in_ln.weight"); err != nil {
			return nil, err
		}
		if b.lnB, err = w.vec(bp + "in_ln.bias"); err != nil {
			return nil, err
		}
		for j, dst := range []**nn.Linear{&b.shift, &b.scale, &b.gat} {
			if *dst, err = w.linear(bp+"adaLN_modulation.1", j*C, C); err != nil {
				return nil, err
			}
		}
		if b.m1, err = w.linear(bp+"mlp.0", 0, 0); err != nil {
			return nil, err
		}
		if b.m2, err = w.linear(bp+"mlp.2", 0, 0); err != nil {
			return nil, err
		}
		h.blocks = append(h.blocks, b)
	}
	if len(h.blocks) == 0 {
		return nil, fmt.Errorf("nextstep head: no res_blocks under %q", p)
	}
	if h.fShift, err = w.linear(p+"final_layer.adaLN_modulation.1", 0, C); err != nil {
		return nil, err
	}
	if h.fScale, err = w.linear(p+"final_layer.adaLN_modulation.1", C, C); err != nil {
		return nil, err
	}
	if h.finalLinear, err = w.linear(p+"final_layer.linear", 0, 0); err != nil {
		return nil, err
	}
	if h.ones, err = tensor.Ones(dtype.F32, []int{C}, w.dev); err != nil {
		return nil, err
	}
	if h.zeros, err = tensor.Zeros(dtype.F32, []int{C}, w.dev); err != nil {
		return nil, err
	}
	return h, nil
}

// nsTimestep is TimestepEmbedder.timestep_embedding(t, dim) in torch's
// float32 steps: [cos(t f), sin(t f)], f = exp(-ln(10⁴) i / (dim/2)).
func nsTimestep(ts []float32, dim int) []float32 {
	half := dim / 2
	out := make([]float32, len(ts)*dim)
	lnp := float32(-math.Log(10000))
	for b, t := range ts {
		for i := range half {
			f := float32(math.Exp(float64(lnp * float32(i) / float32(half))))
			a := float64(t * f)
			out[b*dim+i] = float32(math.Cos(a))
			out[b*dim+half+i] = float32(math.Sin(a))
		}
	}
	return out
}

// Forward is SimpleMLPAdaLN: x (N, Z) noisy tokens, ts (N) times, c (N,
// D) conditions, all F32 on the head's device. Returns the velocities (N,
// Z).
func (h *NextStepHead) Forward(x *tensor.Tensor, ts []float32, c *tensor.Tensor) (*tensor.Tensor, error) {
	N := x.Dim(0)
	tf, err := tensor.New(nsTimestep(ts, 256), []int{N, 256}, h.dev)
	if err != nil {
		return nil, err
	}
	te, err := h.t1.Forward(tf)
	if err != nil {
		return nil, err
	}
	if te, err = ops.SiLU(te); err != nil {
		return nil, err
	}
	if te, err = h.t2.Forward(te); err != nil {
		return nil, err
	}
	ce, err := h.condEmbed.Forward(c)
	if err != nil {
		return nil, err
	}
	y, err := ops.Add(te, ce)
	if err != nil {
		return nil, err
	}
	sy, err := ops.SiLU(y) // every adaLN_modulation starts with SiLU
	if err != nil {
		return nil, err
	}
	if x, err = h.inProj.Forward(x); err != nil {
		return nil, err
	}
	for _, b := range h.blocks {
		mod, err := bdLinears(sy, []*nn.Linear{b.shift, b.scale, b.gat})
		if err != nil {
			return nil, err
		}
		a, err := bdModulate(x, b.lnG, b.lnB, mod[1], mod[0])
		if err != nil {
			return nil, err
		}
		if a, err = b.m1.Forward(a); err != nil {
			return nil, err
		}
		if a, err = ops.SiLU(a); err != nil {
			return nil, err
		}
		if a, err = b.m2.Forward(a); err != nil {
			return nil, err
		}
		if a, err = ops.Mul(a, mod[2]); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, a); err != nil {
			return nil, err
		}
	}
	fm, err := bdLinears(sy, []*nn.Linear{h.fShift, h.fScale})
	if err != nil {
		return nil, err
	}
	if x, err = bdModulate(x, h.ones, h.zeros, fm[1], fm[0]); err != nil {
		return nil, err
	}
	return h.finalLinear.Forward(x)
}

// NextStepGuidance is one step's guidance: Text (cfg) and Image (cfg_img).
// With both, the release's condition rows are the prompt, the reference
// image with the negative prompt, and the negative prompt alone; with Text
// only, the prompt and the negative prompt.
type NextStepGuidance struct{ Text, Image float32 }

// NextStepTimesteps is the sampler's time grid: linspace(0, 1, steps+1)
// without its end, shifted t / (s − (s − 1) t), then 1, in float32.
func NextStepTimesteps(steps int, shift float32) []float32 {
	ts := bdLinspace(0, 1, steps+1)[:steps]
	for i, t := range ts {
		ts[i] = t / (shift - (shift-1)*t)
	}
	return append(ts, 1)
}

// Sample is FlowMatchingHead.sample: from noise, Euler-Maruyama steps on
// the velocity turned into the SDE drift, x += drift·dt + √(2(1−t))·√dt·ε.
// c is (G, D) on the head's device, G = 1, 2 or 3 condition rows (the
// conditional row first); g weighs them (Text with G ≥ 2, Image with G =
// 3). noise(n) returns the next n standard normals (the release draws Z at
// the start and Z per step with torch.randn). Returns the sampled token
// (Z) on the host.
func (h *NextStepHead) Sample(c *tensor.Tensor, g NextStepGuidance, steps int, shift float32, noise func(n int) []float32) ([]float32, error) {
	G, Z := c.Dim(0), h.Z
	if G < 1 || G > 3 {
		return nil, fmt.Errorf("nextstep head: %d condition rows", G)
	}
	x := append([]float32(nil), noise(Z)...)
	ts := NextStepTimesteps(steps, shift)
	comb := make([]float32, G*Z)
	tb := make([]float32, G)
	for i := range steps {
		t, dt := ts[i], ts[i+1]-ts[i]
		for r := range G {
			copy(comb[r*Z:], x)
			tb[r] = t
		}
		xt, err := tensor.New(comb, []int{G, Z}, h.dev)
		if err != nil {
			return nil, err
		}
		out, err := h.Forward(xt, tb, c)
		if err != nil {
			return nil, err
		}
		if out, err = out.To(device.CPU()); err != nil {
			return nil, err
		}
		if out, err = out.Contiguous(); err != nil {
			return nil, err
		}
		o := tensor.MustSlice[float32](out)
		v := make([]float32, Z)
		switch G {
		case 1:
			copy(v, o)
		case 2: // uncond + cfg (cond − uncond)
			for j := range v {
				v[j] = o[Z+j] + g.Text*(o[j]-o[Z+j])
			}
		case 3: // u2 + cfg_img (u1 − u2) + cfg (cond − u1)
			for j := range v {
				v[j] = o[2*Z+j] + g.Image*(o[Z+j]-o[2*Z+j]) + g.Text*(o[j]-o[Z+j])
			}
		}
		sigma := 1 - t
		variance := sigma*sigma - (t*-1)*sigma
		ns := float32(math.Sqrt(float64(2 * (1 - t))))
		sd := float32(math.Sqrt(float64(dt)))
		e := noise(Z)
		for j := range x {
			score := (t*v[j] - x[j]) / variance
			drift := v[j] + (1-t)*score
			x[j] = (x[j] + drift*dt) + ns*(e[j]*sd)
		}
	}
	return x, nil
}

// NextStepNorm is the pipeline's use_norm: a layer norm of the token over
// its values (eps 1e-6, no affine), in float32.
func NextStepNorm(x []float32) []float32 {
	var s float32
	for _, v := range x {
		s += v
	}
	mean := s / float32(len(x))
	var q float32
	for _, v := range x {
		d := v - mean
		q += d * d
	}
	r := float32(1 / math.Sqrt(float64(q/float32(len(x))+1e-6)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = (v - mean) * r
	}
	return out
}

// --- decoder and projectors -----------------------------------------------------

// NextStepAR is the Qwen2 decoder (no LM head) with the image token
// projectors (in: token → D; out: D → D, the head's condition) and the
// flow-matching head.
type NextStepAR struct {
	LM      *Llama
	Cfg     NextStepConfig
	In, Out *nn.Linear
	Head    *NextStepHead
	act     dtype.DType
	dev     device.Device
}

// LoadNextStepAR loads the decoder, the projectors and the head.
func LoadNextStepAR(repo string, dev device.Device, wdt dtype.DType) (*NextStepAR, error) {
	cfg, err := LoadNextStepConfig(repo)
	if err != nil {
		return nil, err
	}
	// model_type is "nextstep" (a LlamaConfig): Qwen2's layout with Q/K/V
	// biases (attention_bias) and none on o_proj.
	lm, err := loadQwen2Opts(repo, dev, wdt, CausalLMOptions{Layers: 1 << 20})
	if err != nil {
		return nil, fmt.Errorf("nextstep: %w", err)
	}
	m := &NextStepAR{LM: lm, Cfg: cfg, act: wdt, dev: dev}
	hf, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, err
	}
	w := &bdWeights{hf: hf, file: "model.safetensors", dev: dev, wdt: wdt}
	if m.In, err = w.linear("image_in_projector", 0, 0); err != nil {
		return nil, err
	}
	if m.Out, err = w.linear("image_out_projector", 0, 0); err != nil {
		return nil, err
	}
	if m.Head, err = loadNextStepHead(w, "image_head.net."); err != nil {
		return nil, err
	}
	if m.Head.Z != cfg.TokenDim() || m.In.W.Dim(1) != cfg.TokenDim() {
		return nil, fmt.Errorf("nextstep: head / projector take %d values per token, config %d", m.Head.Z, cfg.TokenDim())
	}
	return m, nil
}

// cast casts x to the decoder's activation type.
func (m *NextStepAR) cast(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.DType() != m.act {
		return ops.Cast(x, m.act)
	}
	return x, nil
}

// Embed is prepare_inputs_embeds for one row: ids (T) with the image
// placeholders replaced, in order, by tokens (n·TokenDim, F32 host)
// through the in-projector. Returns (1, T, D).
func (m *NextStepAR) Embed(ids []int64, tokens []float32) (*tensor.Tensor, error) {
	x, err := tensor.New(ids, []int{1, len(ids)}, m.LM.TokenEmb.Weight.Device())
	if err != nil {
		return nil, err
	}
	h, err := m.LM.Embed(x)
	if err != nil {
		return nil, err
	}
	if h, err = h.To(m.dev); err != nil {
		return nil, err
	}
	if h, err = m.cast(h); err != nil {
		return nil, err
	}
	var at []int
	for i, id := range ids {
		if id == m.Cfg.ImagePlaceholder {
			at = append(at, i)
		}
	}
	if len(at) == 0 {
		return h, nil
	}
	Z := m.Cfg.TokenDim()
	if len(tokens) != len(at)*Z {
		return nil, fmt.Errorf("nextstep: %d image placeholders, %d token values", len(at), len(tokens))
	}
	img, err := m.Project(tokens)
	if err != nil {
		return nil, err
	}
	parts := make([]*tensor.Tensor, 0, 2*len(at)+1)
	prev := 0
	for k, i := range at {
		if i > prev {
			p, err := h.Narrow(1, prev, i-prev)
			if err != nil {
				return nil, err
			}
			parts = append(parts, p)
		}
		p, err := img.Narrow(1, k, 1)
		if err != nil {
			return nil, err
		}
		parts = append(parts, p)
		prev = i + 1
	}
	if prev < len(ids) {
		p, err := h.Narrow(1, prev, len(ids)-prev)
		if err != nil {
			return nil, err
		}
		parts = append(parts, p)
	}
	return ops.Concat(parts, 1)
}

// Project is image_in_projector on tokens (n·TokenDim, F32 host): (1, n,
// D) in the decoder's activation type.
func (m *NextStepAR) Project(tokens []float32) (*tensor.Tensor, error) {
	Z := m.Cfg.TokenDim()
	x, err := tensor.New(tokens, []int{1, len(tokens) / Z, Z}, m.dev)
	if err != nil {
		return nil, err
	}
	if x, err = m.cast(x); err != nil {
		return nil, err
	}
	return m.In.Forward(x)
}

// Run feeds h (1, T, D) causally through the decoder against cache and
// returns the final-normed state of the last position through the
// out-projector (1, D) as F32: the head's condition.
func (m *NextStepAR) Run(h *tensor.Tensor, cache *KVCache) (*tensor.Tensor, error) {
	lm := m.LM
	B, T := h.Dim(0), h.Dim(1)
	prior := cache.Len
	var err error
	for i, blk := range lm.Blocks {
		if h, err = lm.runBlock(blk, h, B, T, prior, m.dev, cache, i); err != nil {
			return nil, err
		}
		prefillGC(m.dev, T, i)
	}
	if err := cache.advance(T); err != nil {
		return nil, err
	}
	if T > 1 {
		if h, err = h.Narrow(1, T-1, 1); err != nil {
			return nil, err
		}
		if h, err = h.Contiguous(); err != nil {
			return nil, err
		}
	}
	if h, err = lm.FinalNorm.Forward(h); err != nil {
		return nil, err
	}
	if h, err = m.Out.Forward(h); err != nil {
		return nil, err
	}
	if h, err = h.Reshape(1, h.Dim(2)); err != nil {
		return nil, err
	}
	if h.DType() != dtype.F32 {
		return ops.Cast(h, dtype.F32)
	}
	return h, nil
}

// --- VAE ------------------------------------------------------------------------

// NextStepVAEConfig is vae/config.json (AutoEncoderParams): NextStep-1.1
// writes encoder_norm, the Edit release norm_fn / norm_level; both are a
// layer norm of the encoder's mean over the channels.
type NextStepVAEConfig struct {
	Ch           int      `json:"ch"`
	ChMult       []int    `json:"ch_mult"`
	NumResBlocks int      `json:"num_res_blocks"`
	ZChannels    int      `json:"z_channels"`
	Scaling      *float32 `json:"scaling_factor"`
	Shift        *float32 `json:"shift_factor"`
	EncoderNorm  bool     `json:"encoder_norm"`
	NormFn       string   `json:"norm_fn"`
	NormLevel    string   `json:"norm_level"`
	Psz          *int     `json:"psz"`
}

// NextStepVAE is the release's AutoencoderKL (FLUX's layout, no
// quant_conv): Decode takes the scaled latent, Encode returns the normed
// mean (the posterior is deterministic in both releases).
type NextStepVAE struct {
	Cfg            NextStepVAEConfig
	Dec            *VAEDecoder
	Enc            *VAEEncoder
	Scaling, Shift float32
	normEnc        bool
}

// LoadNextStepVAE reads vae/config.json and vae/checkpoint.pt at F32.
func LoadNextStepVAE(repo string, dev device.Device) (*NextStepVAE, error) {
	p, err := hub.Download(repo, "main", "vae/config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	v := &NextStepVAE{Scaling: 0.3611, Shift: 0.1159} // AutoEncoderParams' defaults
	if err := json.Unmarshal(raw, &v.Cfg); err != nil {
		return nil, fmt.Errorf("nextstep vae config: %w", err)
	}
	c := v.Cfg
	if c.Scaling != nil {
		v.Scaling = *c.Scaling
	}
	if c.Shift != nil {
		v.Shift = *c.Shift
	}
	if c.Psz != nil && *c.Psz != 1 {
		return nil, fmt.Errorf("nextstep vae: psz %d is not supported", *c.Psz)
	}
	switch {
	case c.NormFn == "layer_norm" && (c.NormLevel == "channel"):
		v.normEnc = true
	case c.NormFn != "":
		return nil, fmt.Errorf("nextstep vae: norm_fn %q at level %q is not supported", c.NormFn, c.NormLevel)
	default:
		v.normEnc = c.EncoderNorm
	}
	cp, err := hub.Download(repo, "main", "vae/checkpoint.pt")
	if err != nil {
		return nil, err
	}
	w, err := pth.Load(cp, "", device.CPU())
	if err != nil {
		return nil, fmt.Errorf("nextstep vae: %w", err)
	}
	w = ldmVAEToDiffusers(w)
	cfg := VAEDecoderConfig{LatentChannels: c.ZChannels, LayersPerBlock: c.NumResBlocks}
	for _, m := range c.ChMult {
		cfg.BlockOut = append(cfg.BlockOut, c.Ch*m)
	}
	if v.Dec, err = loadVAEDecoder(w, cfg, dtype.F32, dev); err != nil {
		return nil, fmt.Errorf("nextstep vae: %w", err)
	}
	if _, ok := w["encoder.conv_in.weight"]; ok {
		if v.Enc, err = loadVAEEncoder(w, cfg, false, dtype.F32, dev); err != nil {
			return nil, fmt.Errorf("nextstep vae: %w", err)
		}
	}
	return v, nil
}

// Factor is the VAE's downsampling per side.
func (v *NextStepVAE) Factor() int { return 1 << (len(v.Cfg.ChMult) - 1) }

// Decode decodes latents (B, C, h, w) as the model samples them (the
// pipeline's latents / scaling + shift) to images in about [-1, 1].
func (v *NextStepVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	var err error
	if v.Scaling != 1 || v.Shift != 0 {
		if z, err = ops.Affine(z, float64(1/v.Scaling), float64(v.Shift)); err != nil {
			return nil, err
		}
	}
	return v.Dec.Decode(z)
}

// Encode encodes images (B, 3, H, W) in [-1, 1] to the model's latents:
// the encoder's mean, layer-normed over the channels at each position
// (eps 1e-6), then (· − shift) · scaling.
func (v *NextStepVAE) Encode(x *tensor.Tensor) (*tensor.Tensor, error) {
	if v.Enc == nil {
		return nil, fmt.Errorf("nextstep vae: the checkpoint has no encoder")
	}
	mean, err := v.Enc.Mode(x)
	if err != nil {
		return nil, err
	}
	if v.normEnc {
		if mean, err = mean.Permute(0, 2, 3, 1); err != nil {
			return nil, err
		}
		if mean, err = mean.Contiguous(); err != nil {
			return nil, err
		}
		C := mean.Dim(3)
		ones, err := tensor.Ones(dtype.F32, []int{C}, mean.Device())
		if err != nil {
			return nil, err
		}
		zeros, err := tensor.Zeros(dtype.F32, []int{C}, mean.Device())
		if err != nil {
			return nil, err
		}
		if mean, err = ops.LayerNorm(mean, ones, zeros, 1e-6); err != nil {
			return nil, err
		}
		if mean, err = mean.Permute(0, 3, 1, 2); err != nil {
			return nil, err
		}
		if mean, err = mean.Contiguous(); err != nil {
			return nil, err
		}
	}
	if v.Scaling != 1 || v.Shift != 0 {
		return ops.Affine(mean, float64(v.Scaling), float64(-v.Shift*v.Scaling))
	}
	return mean, nil
}

// --- tokens and images ---------------------------------------------------------

// NextStepPatchify is NextStep.patchify for one latent (C, h, w) F32 host:
// (h/p · w/p) tokens of C·p·p values, row-major patches, each (c, i, j).
func NextStepPatchify(z []float32, C, h, w, p int) []float32 {
	hh, ww := h/p, w/p
	out := make([]float32, 0, len(z))
	for a := range hh {
		for b := range ww {
			for c := range C {
				for i := range p {
					for j := range p {
						out = append(out, z[(c*h+a*p+i)*w+b*p+j])
					}
				}
			}
		}
	}
	return out
}

// NextStepUnpatchify inverts NextStepPatchify: tokens of a (gh, gw) grid to
// a latent (C, gh·p, gw·p).
func NextStepUnpatchify(tokens []float32, C, gh, gw, p int) []float32 {
	h, w := gh*p, gw*p
	z := make([]float32, C*h*w)
	k := 0
	for a := range gh {
		for b := range gw {
			for c := range C {
				for i := range p {
					for j := range p {
						z[(c*h+a*p+i)*w+b*p+j] = tokens[k]
						k++
					}
				}
			}
		}
	}
	return z
}

// NextStepPixels is the pipeline's pil2tensor (ToTensor, then Normalize
// 0.5 / 0.5): row-major RGB bytes to (3, h, w) F32 in [-1, 1].
func NextStepPixels(rgb []uint8, w, h int) []float32 {
	out := make([]float32, 3*w*h)
	for c := range 3 {
		for i := range w * h {
			out[c*w*h+i] = (float32(rgb[i*3+c])/255 - 0.5) / 0.5
		}
	}
	return out
}

// NextStepRGB is to_pil on a decoded image (3, H, W) in [-1, 1]:
// round(clamp(x/2 + 0.5, 0, 1)·255), row-major RGB bytes.
func NextStepRGB(px []float32, w, h int) []uint8 {
	out := make([]uint8, 3*w*h)
	for c := range 3 {
		for i := range w * h {
			v := min(max(px[c*w*h+i]/2+0.5, 0), 1)
			out[i*3+c] = uint8(math.RoundToEven(float64(v * 255)))
		}
	}
	return out
}

// nextstepARs is utils/aspect_ratio.HW_ASPECT_RATIOS: (h, w) in units of
// image_size / 16.
var nextstepARs = [][2]int{{8, 32}, {9, 28}, {10, 25}, {11, 23}, {12, 21}, {13, 19}, {14, 18}, {15, 17}, {16, 16},
	{17, 15}, {18, 14}, {19, 13}, {21, 12}, {23, 11}, {25, 10}, {28, 9}, {32, 8}}

// NextStepCrop is center_crop_arr_with_buckets(img, buckets=[size]) as the
// Edit release's card prepares the reference: the closest of its aspect
// ratios at about size² pixels, the image resized (Pillow LANCZOS) to
// cover it and center-cropped. Returns RGB bytes and the size.
func NextStepCrop(img image.Image, size int) ([]uint8, int, int, error) {
	// ar_base: round(mean(round(sqrt(h·w)))) over the table = 16.
	if size%16 != 0 {
		return nil, 0, 0, fmt.Errorf("nextstep: image size %d is not a multiple of 16", size)
	}
	rgb, w, h := rgbBytes(img)
	cur := float64(h) / float64(w)
	best, bd := 0, math.Inf(1)
	for i, a := range nextstepARs {
		if d := math.Abs(cur - float64(a[0])/float64(a[1])); d < bd {
			best, bd = i, d
		}
	}
	th := int(math.RoundToEven(float64(size) / 16 * float64(nextstepARs[best][0])))
	tw := int(math.RoundToEven(float64(size) / 16 * float64(nextstepARs[best][1])))
	scale := max(float64(th)/float64(h), float64(tw)/float64(w))
	nh, nw := int(math.RoundToEven(float64(h)*scale)), int(math.RoundToEven(float64(w)*scale))
	r := ResizeRGBLanczos(rgb, w, h, nw, nh)
	y0, x0 := (nh-th)/2, (nw-tw)/2
	out := make([]uint8, 0, th*tw*3)
	for y := range th {
		out = append(out, r[((y0+y)*nw+x0)*3:((y0+y)*nw+x0+tw)*3]...)
	}
	return out, tw, th, nil
}

// NextStepAreaText is the image header's text for an h x w token grid
// (DEFAULT_IMAGE_AREA_TOKEN + hw2str).
func NextStepAreaText(h, w int) string {
	return "<|image_area|>" + strconv.Itoa(h) + "*" + strconv.Itoa(w)
}

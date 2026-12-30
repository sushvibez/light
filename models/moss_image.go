package models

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

// MOSSImageConfig is the config.json of MOSS-Image's MOSSImageTransformer
// (OpenMOSS-Team/MOSS-Image-SFT and -Base, pipeline_moss_image.py).
type MOSSImageConfig struct {
	Dim            int     `json:"dim"`
	FFNDim         int     `json:"ffn_dim"`
	FreqDim        int     `json:"freq_dim"`
	LatentChannels int     `json:"latent_channels"`
	NumHeads       int     `json:"num_heads"`
	NumLayers      int     `json:"num_layers"`
	RopeBase       float64 `json:"rope_base"`
	TextDim        int     `json:"text_dim"`
}

// MOSSImageDefaultConfig is the released configuration.
func MOSSImageDefaultConfig() MOSSImageConfig {
	return MOSSImageConfig{Dim: 3072, FFNDim: 8192, FreqDim: 256, LatentChannels: 128, NumHeads: 24, NumLayers: 42, RopeBase: 1e4, TextDim: 4096}
}

func (c MOSSImageConfig) headDim() int { return c.Dim / c.NumHeads }

func (c MOSSImageConfig) check() error {
	if c.Dim <= 0 || c.NumHeads <= 0 || c.Dim%c.NumHeads != 0 || c.headDim()%8 != 0 || c.FreqDim%2 != 0 ||
		c.FFNDim <= 0 || c.LatentChannels <= 0 || c.NumLayers <= 0 || c.TextDim <= 0 || c.RopeBase <= 0 {
		return fmt.Errorf("moss-image: config %+v (dim divisible by heads, head dim by 8, even freq_dim)", c)
	}
	return nil
}

// mossImageEps is the eps of every RMSNorm of the model.
const mossImageEps = 1e-6

// MOSSImageTransformer is MOSS-Image's flow-matching DiT: the latents
// (FLUX.2 VAE latents, 2 x 2-packed to 128 channels) one token per position
// and the prompt's Qwen3.5 states, projected and refined by two plain
// attention blocks, run as one sequence (image, then text) through 42
// blocks of self-attention (q/k RMSNorm, rotate-half rotary positions over
// four axes) and an FFN with the "situ" gate, both modulated (shift, scale,
// gate) by one projection of the timestep shared by every block; a final
// modulated RMSNorm and a linear give the velocity of the image tokens.
type MOSSImageTransformer struct {
	Cfg           MOSSImageConfig
	VideoEmbedder *nn.Linear
	TextProj      *nn.Linear
	TextBlocks    []*mossTextBlock
	Time0, Time2  *nn.Linear // time_embedding.0 / .2
	SharedMod     *nn.Linear // shared_block_modulation: (shift, scale, gate) x (attention, FFN)
	Blocks        []*mossBlock
	FinalNorm     *nn.RMSNorm
	FinalLinear   *nn.Linear
	HeadMod       *nn.Linear // video_head_modulation: shift, scale
	one           *tensor.Tensor
	ropeKey       [3]int // text length, h, w of the cached tables
	ropeCos       *tensor.Tensor
	ropeSin       *tensor.Tensor
}

type mossTextBlock struct {
	Norm1, Norm2         *nn.RMSNorm
	QNorm, KNorm         *nn.RMSNorm
	QKV, Proj            *nn.Linear
	FFNGate, FFNUp, Down *nn.Linear
}

type mossBlock struct {
	Norm1, Norm2 *nn.RMSNorm
	QNorm, KNorm *nn.RMSNorm
	Q, K, V, O   *nn.Linear
	UpGate, Down *nn.Linear
}

// Mixed16 reports whether the transformer computes at 16 bits (BF16
// weights on CUDA).
func (m *MOSSImageTransformer) Mixed16() bool { return m.VideoEmbedder.Mixed16 }

// LoadMOSSImageTransformer loads a MOSSImageTransformer folder (config.json
// and diffusers-format safetensors) on dev, at F32, or at the 16-bit
// storage of nn.WithWeightStorage16 around the call.
func LoadMOSSImageTransformer(dir string, dev device.Device) (*MOSSImageTransformer, error) {
	cfg := MOSSImageDefaultConfig()
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var cls struct {
		Class string `json:"_class_name"`
	}
	if err := json.Unmarshal(raw, &cls); err != nil {
		return nil, fmt.Errorf("moss-image config: %w", err)
	}
	if cls.Class != "" && cls.Class != "MOSSImageTransformer" {
		return nil, fmt.Errorf("moss-image: %s holds a %s, not a MOSSImageTransformer", dir, cls.Class)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("moss-image config: %w", err)
	}
	if err := cfg.check(); err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	if checkpointIsQuantized(hf) {
		return nil, fmt.Errorf("moss-image: ggml-quantized transformers are not supported")
	}
	m, err := newMOSSImageTransformer(cfg, hf, dev)
	if err != nil {
		return nil, fmt.Errorf("LoadMOSSImageTransformer: %w", err)
	}
	return m, nil
}

func newMOSSImageTransformer(c MOSSImageConfig, hf map[string]*tensor.Tensor, dev device.Device) (*MOSSImageTransformer, error) {
	ks, err := newKrea2Source("moss-image", hf, c.Dim, mossImageEps, dev, false)
	if err != nil {
		return nil, err
	}
	s := ideogram4Source{ks}
	D, F, Dh := c.Dim, c.FFNDim, c.headDim()
	m := &MOSSImageTransformer{Cfg: c}
	lin := func(dst **nn.Linear, name string, in, out int, bias bool) {
		if err == nil {
			*dst, err = s.linear(name, in, out, bias)
		}
	}
	rms := func(dst **nn.RMSNorm, name string, n int) {
		if err == nil {
			*dst, err = s.rms(name, n, mossImageEps)
		}
	}
	lin(&m.VideoEmbedder, "video_embedder", c.LatentChannels, D, true)
	lin(&m.TextProj, "text_embedder.proj", c.TextDim, D, true)
	lin(&m.Time0, "time_embedding.0", c.FreqDim, D, true)
	lin(&m.Time2, "time_embedding.2", D, D, true)
	lin(&m.SharedMod, "shared_block_modulation", D, 6*D, true)
	lin(&m.HeadMod, "video_head_modulation", D, 2*D, true)
	lin(&m.FinalLinear, "final_linear_video", D, c.LatentChannels, false)
	rms(&m.FinalNorm, "final_norm_video", D)
	for i := range 2 {
		b, p := &mossTextBlock{}, fmt.Sprintf("text_embedder.blocks.%d.", i)
		lin(&b.QKV, p+"qkv", D, 3*D, true)
		lin(&b.Proj, p+"proj", D, D, true)
		lin(&b.FFNGate, p+"ffn_gate", D, F, true)
		lin(&b.FFNUp, p+"ffn_up", D, F, true)
		lin(&b.Down, p+"ffn_down", F, D, true)
		rms(&b.Norm1, p+"norm1", D)
		rms(&b.Norm2, p+"norm2", D)
		rms(&b.QNorm, p+"q_norm", Dh)
		rms(&b.KNorm, p+"k_norm", Dh)
		m.TextBlocks = append(m.TextBlocks, b)
	}
	for i := range c.NumLayers {
		b, p := &mossBlock{}, fmt.Sprintf("layers.%d.", i)
		lin(&b.Q, p+"proj.q", D, D, false)
		lin(&b.K, p+"proj.k", D, D, false)
		lin(&b.V, p+"proj.v", D, D, false)
		lin(&b.O, p+"proj.o", D, D, false)
		lin(&b.UpGate, p+"proj.ffn_up_gate", D, 2*F, false)
		lin(&b.Down, p+"proj.ffn_down", F, D, false)
		rms(&b.Norm1, p+"norm1", D)
		rms(&b.Norm2, p+"norm2", D)
		rms(&b.QNorm, p+"q_norm", Dh)
		rms(&b.KNorm, p+"k_norm", Dh)
		if err != nil {
			return nil, err
		}
		m.Blocks = append(m.Blocks, b)
	}
	if err != nil {
		return nil, err
	}
	if m.one, err = tensor.Ones(dtype.F32, []int{1}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// MOSSImageRoPEBands are the rotary frequencies of one axis, 1 / base^(i/n)
// for n = headDim / 8 bands, in F32 as the release builds them.
func MOSSImageRoPEBands(headDim int, base float64) []float32 {
	n := headDim / 8
	out := make([]float32, n)
	for i := range out {
		e := float32(float32(i) / float32(n))
		out[i] = float32(1 / float32(math.Pow(base, float64(e))))
	}
	return out
}

// rope builds the rotary tables (1, h·w + L, 1, Dh) of an h × w latent grid
// followed by L text tokens: coordinates (0, L, row − (h−1)/2, col − (w−1)/2)
// for the image and (0, i, 0, 0) for text token i, each axis rotated by its
// own Dh/8 bands; the phase's sines then cosines over (axis, band) are
// repeated for the two halves of a head. The last layout's are kept.
func (m *MOSSImageTransformer) rope(L, h, w int, dev device.Device) error {
	key := [3]int{L, h, w}
	if m.ropeCos != nil && m.ropeKey == key && m.ropeCos.Device().SameAs(dev) {
		return nil
	}
	Dh := m.Cfg.headDim()
	bands := MOSSImageRoPEBands(Dh, m.Cfg.RopeBase)
	nb, half := len(bands), Dh/2
	S := h*w + L
	cs, sn := make([]float32, S*Dh), make([]float32, S*Dh)
	ch, cw := float32(h-1)/2, float32(w-1)/2
	for s := range S {
		var pos [4]float32
		if s < h*w {
			pos = [4]float32{0, float32(L), float32(s/w) - ch, float32(s%w) - cw}
		} else {
			pos = [4]float32{0, float32(s - h*w), 0, 0}
		}
		for j := range half {
			a := float64(float32(pos[j/nb] * bands[j%nb]))
			co, si := float32(math.Cos(a)), float32(math.Sin(a))
			cs[s*Dh+j], cs[s*Dh+half+j] = co, co
			sn[s*Dh+j], sn[s*Dh+half+j] = si, si
		}
	}
	cos, err := tensor.New(cs, []int{1, S, 1, Dh}, dev)
	if err != nil {
		return err
	}
	sin, err := tensor.New(sn, []int{1, S, 1, Dh}, dev)
	if err != nil {
		return err
	}
	m.ropeKey, m.ropeCos, m.ropeSin = key, cos, sin
	return nil
}

// ropeRange is rows [start, start+n) of the cached tables.
func (m *MOSSImageTransformer) ropeRange(start, n int) (*tensor.Tensor, *tensor.Tensor, error) {
	c, err := narrowContig(m.ropeCos, 1, start, n)
	if err != nil {
		return nil, nil, err
	}
	s, err := narrowContig(m.ropeSin, 1, start, n)
	return c, s, err
}

// TextTokens refines the prompt's text-encoder states (1, L, text_dim) into
// text tokens (1, L, D) for an h × w latent grid (their rotary positions
// follow the grid's; the tokens do not depend on the timestep: compute
// them once per prompt and size).
func (m *MOSSImageTransformer) TextTokens(ctx *tensor.Tensor, h, w int) (*tensor.Tensor, error) {
	c := m.Cfg
	if ctx.Rank() != 3 || ctx.Dim(0) != 1 || ctx.Dim(2) != c.TextDim || ctx.Dim(1) == 0 {
		return nil, fmt.Errorf("moss-image: text states %v, want (1, L > 0, %d)", ctx.Shape(), c.TextDim)
	}
	L, dev := ctx.Dim(1), ctx.Device()
	if err := m.rope(L, h, w, dev); err != nil {
		return nil, err
	}
	cos, sin, err := m.ropeRange(h*w, L)
	if err != nil {
		return nil, err
	}
	x, err := m.TextProj.Forward(ctx)
	if err != nil {
		return nil, err
	}
	for i, b := range m.TextBlocks {
		if x, err = b.forward(x, cos, sin, c.headDim()); err != nil {
			return nil, fmt.Errorf("moss-image: text block %d: %w", i, err)
		}
	}
	return x, nil
}

// MOSSImageTimeEmbedding is the release's sinusoid of the timestep t (σ ·
// 1000) at width dim: [cos | sin] of t · 10000^(−i/(dim/2)), computed in
// F64 and rounded to F32.
func MOSSImageTimeEmbedding(t float32, dim int) []float32 {
	half := dim / 2
	out := make([]float32, dim)
	for i := range half {
		f := math.Pow(1e4, -float64(i)/float64(half))
		a := float64(t) * f
		out[i] = float32(math.Cos(a))
		out[half+i] = float32(math.Sin(a))
	}
	return out
}

// modulation returns the blocks' six modulations (shift, scale + 1, gate)
// for the attention and the FFN, each (1, 1, D), and the head's shift and
// scale + 1, from the timestep t (σ · 1000).
func (m *MOSSImageTransformer) modulation(t float32, dev device.Device) (blk [6]*tensor.Tensor, head [2]*tensor.Tensor, err error) {
	D := m.Cfg.Dim
	pe, err := tensor.New(MOSSImageTimeEmbedding(t, m.Cfg.FreqDim), []int{1, 1, m.Cfg.FreqDim}, dev)
	if err != nil {
		return blk, head, err
	}
	h, err := m.Time0.Forward(pe)
	if err != nil {
		return blk, head, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return blk, head, err
	}
	if h, err = m.Time2.Forward(h); err != nil {
		return blk, head, err
	}
	mod, err := m.SharedMod.Forward(h)
	if err != nil {
		return blk, head, err
	}
	for i := range blk {
		if blk[i], err = narrowContig(mod, 2, i*D, D); err != nil {
			return blk, head, err
		}
		if i%3 == 1 { // scale
			if blk[i], err = ops.Add(blk[i], m.one); err != nil {
				return blk, head, err
			}
		}
	}
	hm, err := m.HeadMod.Forward(h)
	if err != nil {
		return blk, head, err
	}
	for i := range head {
		if head[i], err = narrowContig(hm, 2, i*D, D); err != nil {
			return blk, head, err
		}
	}
	head[1], err = ops.Add(head[1], m.one)
	return blk, head, err
}

// Forward predicts the velocity (1, C, h, w) of latents x (1, C, h, w) at
// timestep t (σ · 1000, as the scheduler gives it) from the text tokens of
// TextTokens (1, L, D) for this grid; the blocks in skip are left out (the
// release's skip-layer guidance).
func (m *MOSSImageTransformer) Forward(x, text *tensor.Tensor, t float32, skip map[int]bool) (*tensor.Tensor, error) {
	c := m.Cfg
	if x.Rank() != 4 || x.Dim(0) != 1 || x.Dim(1) != c.LatentChannels {
		return nil, fmt.Errorf("moss-image: latents %v, want (1, %d, h, w)", x.Shape(), c.LatentChannels)
	}
	if text == nil || text.Rank() != 3 || text.Dim(0) != 1 || text.Dim(2) != c.Dim {
		return nil, fmt.Errorf("moss-image: text tokens %v, want (1, L, %d) from TextTokens", text.Shape(), c.Dim)
	}
	h, w, L, dev := x.Dim(2), x.Dim(3), text.Dim(1), x.Device()
	if err := m.rope(L, h, w, dev); err != nil {
		return nil, err
	}
	mod, head, err := m.modulation(t, dev)
	if err != nil {
		return nil, err
	}
	u, err := x.Reshape(1, c.LatentChannels, h*w)
	if err != nil {
		return nil, err
	}
	if u, err = u.Permute(0, 2, 1); err != nil {
		return nil, err
	}
	if u, err = u.Contiguous(); err != nil {
		return nil, err
	}
	if u, err = m.VideoEmbedder.Forward(u); err != nil {
		return nil, err
	}
	if u, err = ops.Concat([]*tensor.Tensor{u, text}, 1); err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		if skip[i] {
			continue
		}
		if u, err = b.forward(u, mod, m.ropeCos, m.ropeSin, c.headDim()); err != nil {
			return nil, fmt.Errorf("moss-image: block %d: %w", i, err)
		}
	}
	if u, err = narrowContig(u, 1, 0, h*w); err != nil {
		return nil, err
	}
	if u, err = normScaled(m.FinalNorm, u, head[1]); err != nil {
		return nil, err
	}
	if u, err = ops.Add(u, head[0]); err != nil {
		return nil, err
	}
	if u, err = m.FinalLinear.Forward(u); err != nil {
		return nil, err
	}
	if u, err = u.Permute(0, 2, 1); err != nil {
		return nil, err
	}
	if u, err = u.Contiguous(); err != nil {
		return nil, err
	}
	return u.Reshape(1, c.LatentChannels, h, w)
}

// mossSitu is the release's FFN gate (4·tanh(g/4)·σ(g)) · (25·tanh(h/25)).
func mossSitu(hidden, gate *tensor.Tensor) (*tensor.Tensor, error) {
	a, err := ops.Affine(gate, 0.25, 0)
	if err != nil {
		return nil, err
	}
	if a, err = ops.Tanh(a); err != nil {
		return nil, err
	}
	if a, err = ops.Affine(a, 4, 0); err != nil {
		return nil, err
	}
	s, err := ops.Sigmoid(gate)
	if err != nil {
		return nil, err
	}
	if a, err = ops.Mul(a, s); err != nil {
		return nil, err
	}
	b, err := ops.Affine(hidden, 1.0/25, 0)
	if err != nil {
		return nil, err
	}
	if b, err = ops.Tanh(b); err != nil {
		return nil, err
	}
	if b, err = ops.Affine(b, 25, 0); err != nil {
		return nil, err
	}
	return ops.Mul(a, b)
}

// mossHeads reshapes y (1, S, H·Dh) to heads, RMS-norms each (n) and
// rotates it.
func mossHeads(y *tensor.Tensor, n *nn.RMSNorm, cos, sin *tensor.Tensor, Dh int) (*tensor.Tensor, error) {
	y, err := y.Reshape(y.Dim(0), y.Dim(1), y.Dim(2)/Dh, Dh)
	if err != nil || n == nil {
		return y, err
	}
	if y, err = n.Forward(y); err != nil {
		return nil, err
	}
	return rotateHalfLast(y, cos, sin)
}

func (b *mossTextBlock) forward(x, cos, sin *tensor.Tensor, Dh int) (*tensor.Tensor, error) {
	n, err := b.Norm1.Forward(x)
	if err != nil {
		return nil, err
	}
	qkv, err := b.QKV.Forward(n)
	if err != nil {
		return nil, err
	}
	D := qkv.Dim(2) / 3
	var p [3]*tensor.Tensor
	for i, norm := range []*nn.RMSNorm{b.QNorm, b.KNorm, nil} {
		y, err := narrowContig(qkv, 2, i*D, D)
		if err != nil {
			return nil, err
		}
		if p[i], err = mossHeads(y, norm, cos, sin, Dh); err != nil {
			return nil, err
		}
	}
	a, err := attendRotated(p[0], p[1], p[2], b.Proj.Mixed16)
	if err != nil {
		return nil, err
	}
	if a, err = b.Proj.Forward(a); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, a); err != nil {
		return nil, err
	}
	if n, err = b.Norm2.Forward(x); err != nil {
		return nil, err
	}
	xr, err := b.FFNUp.Mixed16Input(n)
	if err != nil {
		return nil, err
	}
	up, err := forwardShared(b.FFNUp, n, xr)
	if err != nil {
		return nil, err
	}
	gate, err := forwardShared(b.FFNGate, n, xr)
	if err != nil {
		return nil, err
	}
	f, err := mossSitu(up, gate)
	if err != nil {
		return nil, err
	}
	if f, err = b.Down.Forward(f); err != nil {
		return nil, err
	}
	return ops.Add(x, f)
}

// mossFFTokens is how many tokens of a longer sequence the FFN (8192 wide,
// twice that before the gate) takes at once.
var mossFFTokens = 4608

func (b *mossBlock) forward(u *tensor.Tensor, mod [6]*tensor.Tensor, cos, sin *tensor.Tensor, Dh int) (*tensor.Tensor, error) {
	n, err := normScaled(b.Norm1, u, mod[1])
	if err != nil {
		return nil, err
	}
	if n, err = ops.Add(n, mod[0]); err != nil {
		return nil, err
	}
	xr, err := b.Q.Mixed16Input(n)
	if err != nil {
		return nil, err
	}
	var p [3]*tensor.Tensor
	for i, l := range []struct {
		lin  *nn.Linear
		norm *nn.RMSNorm
	}{{b.Q, b.QNorm}, {b.K, b.KNorm}, {b.V, nil}} {
		y, err := forwardShared(l.lin, n, xr)
		if err != nil {
			return nil, err
		}
		if p[i], err = mossHeads(y, l.norm, cos, sin, Dh); err != nil {
			return nil, err
		}
	}
	a, err := attendRotated(p[0], p[1], p[2], b.O.Mixed16)
	if err != nil {
		return nil, err
	}
	if a, err = b.O.Forward(a); err != nil {
		return nil, err
	}
	if u, err = gateAdd(u, mod[2], a); err != nil {
		return nil, err
	}
	if n, err = normScaled(b.Norm2, u, mod[4]); err != nil {
		return nil, err
	}
	if n, err = ops.Add(n, mod[3]); err != nil {
		return nil, err
	}
	f, err := b.ff(n)
	if err != nil {
		return nil, err
	}
	return gateAdd(u, mod[5], f)
}

// ff is ffAll in pieces along the tokens when there are many.
func (b *mossBlock) ff(x *tensor.Tensor) (*tensor.Tensor, error) {
	S := x.Dim(1)
	if S <= mossFFTokens {
		return b.ffAll(x)
	}
	var parts []*tensor.Tensor
	for s := 0; s < S; s += mossFFTokens {
		p, err := narrowContig(x, 1, s, min(mossFFTokens, S-s))
		if err != nil {
			return nil, err
		}
		if p, err = b.ffAll(p); err != nil {
			return nil, err
		}
		parts = append(parts, p)
	}
	return ops.Concat(parts, 1)
}

func (b *mossBlock) ffAll(x *tensor.Tensor) (*tensor.Tensor, error) {
	hg, err := b.UpGate.Forward(x)
	if err != nil {
		return nil, err
	}
	F := hg.Dim(2) / 2
	hidden, err := narrowContig(hg, 2, 0, F)
	if err != nil {
		return nil, err
	}
	gate, err := narrowContig(hg, 2, F, F)
	if err != nil {
		return nil, err
	}
	f, err := mossSitu(hidden, gate)
	if err != nil {
		return nil, err
	}
	return b.Down.Forward(f)
}

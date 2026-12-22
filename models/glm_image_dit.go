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

// GLMImageDiTConfig is diffusers' GlmImageTransformer2DModel config.
type GLMImageDiTConfig struct {
	PatchSize    int `json:"patch_size"`
	InChannels   int `json:"in_channels"`
	OutChannels  int `json:"out_channels"`
	NumLayers    int `json:"num_layers"`
	HeadDim      int `json:"attention_head_dim"`
	NumHeads     int `json:"num_attention_heads"`
	TextDim      int `json:"text_embed_dim"`
	TimeDim      int `json:"time_embed_dim"`
	ConditionDim int `json:"condition_dim"`
	Codes        int `json:"prior_vq_quantizer_codebook_size"`
}

func (c GLMImageDiTConfig) inner() int { return c.NumHeads * c.HeadDim }

// GLMImageTransformer is GLM-Image's decoder: the latent patches, each with
// the decoder's image token added, and the glyph encoder's states run
// through joint blocks with one set of weights for both streams and a
// modulation each from the timestep and the image size.
type GLMImageTransformer struct {
	Cfg            GLMImageDiTConfig
	ImgIn          *nn.Linear
	Glyph1, Glyph2 *nn.Linear
	Prior1, Prior2 *nn.Linear
	Time1, Time2   *nn.Linear
	Cond1, Cond2   *nn.Linear
	NormOut, Out   *nn.Linear
	Blocks         []*glmImageBlock

	codes    *tensor.Tensor // prior_token_embedding, in the checkpoint's memory
	ln       *glmImageNorms
	stream   *nn.ExpertCache[*glmImageBlock] // nil: Blocks are resident
	ropeKey  [3]int                          // the layout of cos and sin
	cos, sin *tensor.Tensor
	dev      device.Device
}

// glmImageNorms are the ones and zeros of the LayerNorms, which have no
// weights.
type glmImageNorms struct{ one, ones, zeros, onesD, zerosD *tensor.Tensor }

type glmImageBlock struct {
	Mod          *nn.Linear // norm1.linear: 12 vectors
	Q, K, V, Out *nn.Linear
	FF1, FF2     *nn.Linear
}

// GLMImageTransformerLoadOptions adjust LoadGLMImageTransformer.
type GLMImageTransformerLoadOptions struct {
	// KeepFP8 keeps F8E4M3 weights at 8 bits, widened inside each matmul.
	KeepFP8 bool
	// Stream keeps the blocks in the (memory-mapped) checkpoint and uploads
	// them per forward pass, Slots (default 2) at a time.
	Stream bool
	Slots  int
}

// Streamed reports whether the blocks are streamed per forward pass.
func (m *GLMImageTransformer) Streamed() bool { return m.stream != nil }

// LoadGLMImageTransformer loads a GlmImageTransformer2DModel folder on dev.
func LoadGLMImageTransformer(dir string, dev device.Device, o GLMImageTransformerLoadOptions) (*GLMImageTransformer, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	c := GLMImageDiTConfig{PatchSize: 2, InChannels: 16, OutChannels: 16, NumLayers: 30, HeadDim: 40, NumHeads: 64, TextDim: 1472, TimeDim: 512,
		ConditionDim: 256, Codes: 16384} // the class's defaults
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("glm-image transformer config: %w", err)
	}
	if c.HeadDim%4 != 0 || c.TimeDim%2 != 0 || c.ConditionDim%2 != 0 || c.PatchSize < 1 {
		return nil, fmt.Errorf("glm-image transformer config: %+v", c)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	D := c.inner()
	s, err := newKrea2Source("glm-image", hf, D, 0, dev, o.KeepFP8)
	if err != nil {
		return nil, err
	}
	m := &GLMImageTransformer{Cfg: c, dev: dev}
	P2 := c.PatchSize * c.PatchSize
	for _, l := range []struct {
		dst     **nn.Linear
		name    string
		in, out int
	}{
		{&m.ImgIn, "image_projector.proj", P2 * c.InChannels, D},
		{&m.Glyph1, "glyph_projector.net.0.proj", c.TextDim, D}, {&m.Glyph2, "glyph_projector.net.2", D, D},
		{&m.Prior1, "prior_projector.net.0.proj", D, D}, {&m.Prior2, "prior_projector.net.2", D, D},
		{&m.Time1, "time_condition_embed.timestep_embedder.linear_1", c.TimeDim, c.TimeDim},
		{&m.Time2, "time_condition_embed.timestep_embedder.linear_2", c.TimeDim, c.TimeDim},
		{&m.Cond1, "time_condition_embed.condition_embedder.linear_1", 4 * c.ConditionDim, c.TimeDim},
		{&m.Cond2, "time_condition_embed.condition_embedder.linear_2", c.TimeDim, c.TimeDim},
		{&m.NormOut, "norm_out.linear", c.TimeDim, 2 * D}, {&m.Out, "proj_out", D, P2 * c.OutChannels},
	} {
		if *l.dst, err = s.linear(l.name, l.in, l.out, true); err != nil {
			return nil, err
		}
	}
	if m.codes = hf["prior_token_embedding.weight"]; m.codes == nil || m.codes.Rank() != 2 || m.codes.Dim(0) != c.Codes || m.codes.Dim(1) != D {
		return nil, fmt.Errorf("glm-image: prior_token_embedding.weight is missing or not (%d, %d)", c.Codes, D)
	}
	m.ln = &glmImageNorms{}
	for _, t := range []struct {
		dst **tensor.Tensor
		n   int
		v   float32
	}{{&m.ln.one, 1, 1}, {&m.ln.ones, D, 1}, {&m.ln.zeros, D, 0}, {&m.ln.onesD, c.HeadDim, 1}, {&m.ln.zerosD, c.HeadDim, 0}} {
		x := make([]float32, t.n)
		for i := range x {
			x[i] = t.v
		}
		if *t.dst, err = tensor.New(x, []int{t.n}, dev); err != nil {
			return nil, err
		}
	}
	block := func(i int) (*glmImageBlock, error) {
		p := fmt.Sprintf("transformer_blocks.%d.", i)
		b := &glmImageBlock{}
		for _, l := range []struct {
			dst     **nn.Linear
			name    string
			in, out int
		}{{&b.Mod, "norm1.linear", c.TimeDim, 12 * D}, {&b.Q, "attn1.to_q", D, D}, {&b.K, "attn1.to_k", D, D}, {&b.V, "attn1.to_v", D, D},
			{&b.Out, "attn1.to_out.0", D, D}, {&b.FF1, "ff.net.0.proj", D, 4 * D}, {&b.FF2, "ff.net.2", 4 * D, D}} {
			var err error
			if *l.dst, err = s.linear(p+l.name, l.in, l.out, true); err != nil {
				return nil, err
			}
		}
		return b, nil
	}
	if o.Stream {
		slots := o.Slots
		if slots <= 0 {
			slots = 2
		}
		m.stream, err = nn.NewExpertCache(slots, block)
		return m, err
	}
	for i := range c.NumLayers {
		b, err := block(i)
		if err != nil {
			return nil, err
		}
		m.Blocks = append(m.Blocks, b)
	}
	return m, nil
}

// GLMImageCondition is what a forward pass reads besides the latents: it is
// the same at every step.
type GLMImageCondition struct {
	Text          *tensor.Tensor // (1, L, D); nil: no text (a source image)
	Prior         *tensor.Tensor // (1, patches, D), or (1, 1, D) when dropped
	Height, Width int            // target_size, in pixels
}

// Condition projects the glyph encoder's states (L, text width; nil: none)
// and the image tokens, one per patch in row order (nil: dropped, as the
// unconditional pass has them).
func (m *GLMImageTransformer) Condition(states *tensor.Tensor, prior []int64, height, width int) (*GLMImageCondition, error) {
	c := &GLMImageCondition{Height: height, Width: width}
	var err error
	if states != nil {
		if states.Rank() != 2 || states.Dim(1) != m.Cfg.TextDim {
			return nil, fmt.Errorf("glm-image: text states %v, want (tokens, %d)", states.Shape(), m.Cfg.TextDim)
		}
		h, err := states.Reshape(1, states.Dim(0), states.Dim(1))
		if err != nil {
			return nil, err
		}
		if h, err = m.Glyph1.Forward(h); err != nil {
			return nil, err
		}
		if h, err = ops.GeluErf(h); err != nil {
			return nil, err
		}
		if c.Text, err = m.Glyph2.Forward(h); err != nil {
			return nil, err
		}
	}
	var e *tensor.Tensor
	if prior == nil {
		if e, err = tensor.Zeros(dtype.F32, []int{1, 1, m.Cfg.inner()}, m.dev); err != nil {
			return nil, err
		}
	} else {
		for _, id := range prior {
			if id < 0 || id >= int64(m.Cfg.Codes) {
				return nil, fmt.Errorf("glm-image: image token %d of %d", id, m.Cfg.Codes)
			}
		}
		ids, err := tensor.New(prior, []int{len(prior)}, m.codes.Device())
		if err != nil {
			return nil, err
		}
		if e, err = ops.IndexSelect(m.codes, ids); err != nil {
			return nil, err
		}
		if e, err = ops.Cast(e, dtype.F32); err != nil {
			return nil, err
		}
		if e, err = e.Reshape(1, len(prior), m.Cfg.inner()); err != nil {
			return nil, err
		}
		if e, err = e.To(m.dev); err != nil {
			return nil, err
		}
	}
	c.Prior, err = mlpSiLU(m.Prior1, m.Prior2, e)
	return c, err
}

// GLMImageKV holds the keys and values the source images of an edit leave
// in every block (GlmImageKVCache): Encode adds an image, and a forward
// pass given the cache attends to them.
type GLMImageKV struct{ k, v []*tensor.Tensor }

// NewKV returns an empty cache.
func (m *GLMImageTransformer) NewKV() *GLMImageKV {
	return &GLMImageKV{k: make([]*tensor.Tensor, m.Cfg.NumLayers), v: make([]*tensor.Tensor, m.Cfg.NumLayers)}
}

// add appends a block's keys and values; with bf16 (attention at 16 bits,
// which rounds them anyway) they are kept rounded.
func (kv *GLMImageKV) add(i int, k, v *tensor.Tensor, bf16 bool) error {
	for _, t := range []struct {
		dst *[]*tensor.Tensor
		x   *tensor.Tensor
	}{{&kv.k, k}, {&kv.v, v}} {
		x := t.x
		var err error
		if bf16 {
			if x, err = ops.Cast(x, dtype.BF16); err != nil {
				return err
			}
		}
		if old := (*t.dst)[i]; old != nil {
			if x, err = ops.Concat([]*tensor.Tensor{old, x}, 1); err != nil {
				return err
			}
		}
		(*t.dst)[i] = x
	}
	return nil
}

// joined is x (B, S, H, Dh) behind what the cache holds.
func (kv *GLMImageKV) joined(old, x *tensor.Tensor) (*tensor.Tensor, error) {
	if old == nil {
		return x, nil
	}
	old, err := ops.Cast(old, x.DType())
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{old, x}, 1)
}

// Encode runs a source image's latents (1, C, h, w) at time 0 and adds its
// keys and values to kv. cond has no text.
func (m *GLMImageTransformer) Encode(x *tensor.Tensor, cond *GLMImageCondition, kv *GLMImageKV) error {
	_, err := m.forward(x, cond, 0, kv, true)
	return err
}

// Forward predicts the velocity (1, C, h, w) for latents x at timestep t
// (the pipeline passes the scheduler's, less one). kv may be nil.
func (m *GLMImageTransformer) Forward(x *tensor.Tensor, cond *GLMImageCondition, t float32, kv *GLMImageKV) (*tensor.Tensor, error) {
	return m.forward(x, cond, t, kv, false)
}

func (m *GLMImageTransformer) forward(x *tensor.Tensor, cond *GLMImageCondition, t float32, kv *GLMImageKV, write bool) (*tensor.Tensor, error) {
	c := m.Cfg
	if x.Rank() != 4 || x.Dim(0) != 1 || x.Dim(1) != c.InChannels || x.Dim(2)%c.PatchSize != 0 || x.Dim(3)%c.PatchSize != 0 {
		return nil, fmt.Errorf("glm-image: latents %v, want (1, %d, H, W)", x.Shape(), c.InChannels)
	}
	P, h, w, D := c.PatchSize, x.Dim(2)/c.PatchSize, x.Dim(3)/c.PatchSize, c.inner()
	if n := cond.Prior.Dim(1); n != h*w && n != 1 {
		return nil, fmt.Errorf("glm-image: %d image tokens for %d patches", n, h*w)
	}
	temb, err := m.timeEmbed(t, cond.Height, cond.Width)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	img := o.reshape(o.perm(o.reshape(x, c.InChannels, h, P, w, P), 1, 3, 0, 2, 4), 1, h*w, c.InChannels*P*P)
	img = o.add(o.lin(m.ImgIn, img), cond.Prior)
	if o.err != nil {
		return nil, o.err
	}
	txt, L := cond.Text, 0
	if txt != nil {
		L = txt.Dim(1)
	}
	if err := m.rope(L, h, w); err != nil {
		return nil, err
	}
	run := func(i int, b *glmImageBlock) error {
		if img, txt, err = b.forward(i, img, txt, temb, m, kv, write); err != nil {
			return fmt.Errorf("glm-image: block %d: %w", i, err)
		}
		return nil
	}
	if m.stream != nil {
		if err := m.stream.Each(seq(c.NumLayers), run); err != nil {
			return nil, err
		}
	}
	for i, b := range m.Blocks {
		if err := run(i, b); err != nil {
			return nil, err
		}
	}
	if write {
		return nil, nil
	}
	fm := o.reshape(o.lin(m.NormOut, temb), 2, 1, D) // scale, shift
	img = m.ln.modulate(o, img, o.narrowC(fm, 0, 1, 1), o.narrowC(fm, 0, 0, 1))
	img = o.lin(m.Out, img)
	C := c.OutChannels
	out := o.reshape(o.perm(o.reshape(img, h, w, C, P, P), 2, 0, 3, 1, 4), 1, C, h*P, w*P)
	return out, o.err
}

// modulate is (1 + scale) · LayerNorm(x) + shift.
func (n *glmImageNorms) modulate(o *iop, x, shift, scale *tensor.Tensor) *tensor.Tensor {
	return o.add(o.mul(o.ln(x, n.ones, n.zeros, 1e-5), o.add(scale, n.one)), shift)
}

// timeEmbed is SiLU(GlmImageCombinedTimestepSizeEmbeddings): the timestep,
// and the crop's corner (0, 0) with the size in pixels; (1, time width).
func (m *GLMImageTransformer) timeEmbed(t float32, height, width int) (*tensor.Tensor, error) {
	te, err := timestepEmbeddingN([]float32{t}, m.Cfg.TimeDim, m.dev)
	if err != nil {
		return nil, err
	}
	if te, err = mlpSiLU(m.Time1, m.Time2, te); err != nil {
		return nil, err
	}
	ce, err := timestepEmbeddingN([]float32{0, 0, float32(height), float32(width)}, m.Cfg.ConditionDim, m.dev)
	if err != nil {
		return nil, err
	}
	if ce, err = ce.Reshape(1, 4*m.Cfg.ConditionDim); err != nil {
		return nil, err
	}
	if ce, err = mlpSiLU(m.Cond1, m.Cond2, ce); err != nil {
		return nil, err
	}
	if te, err = ops.Add(te, ce); err != nil {
		return nil, err
	}
	return ops.SiLU(te)
}

// forward runs the block on the image stream and the text stream (nil when
// there is no text).
func (b *glmImageBlock) forward(i int, img, txt, temb *tensor.Tensor, m *GLMImageTransformer, kv *GLMImageKV, write bool) (*tensor.Tensor, *tensor.Tensor, error) {
	o := &iop{}
	D, N, L := m.Cfg.inner(), img.Dim(1), 0
	// Twelve vectors: shift, scale and gate of the attention, then of the
	// feed-forward, each for the image and then the text.
	md := o.reshape(o.lin(b.Mod, temb), 12, 1, D)
	vec := func(j, stream int) *tensor.Tensor { return o.narrowC(md, 0, 2*j+stream, 1) }
	if txt != nil {
		L = txt.Dim(1)
	}
	part := func(j int, f func(*tensor.Tensor) (*tensor.Tensor, error)) {
		h := m.ln.modulate(o, img, vec(j, 0), vec(j+1, 0))
		if L > 0 {
			h = o.cat(1, m.ln.modulate(o, txt, vec(j, 1), vec(j+1, 1)), h)
		}
		h = o.un(f, h)
		if L > 0 {
			txt = o.add(txt, o.mul(vec(j+2, 1), o.narrowC(h, 1, 0, L)))
			h = o.narrowC(h, 1, L, N)
		}
		img = o.add(img, o.mul(vec(j+2, 0), h))
	}
	part(0, func(x *tensor.Tensor) (*tensor.Tensor, error) { return b.attend(i, x, m, kv, write) })
	part(3, func(x *tensor.Tensor) (*tensor.Tensor, error) { return mlp(b.FF1, b.FF2, x) })
	return img, txt, o.err
}

// attend is joint attention over x (1, S, D), the text tokens first.
func (b *glmImageBlock) attend(i int, x *tensor.Tensor, m *GLMImageTransformer, kv *GLMImageKV, write bool) (*tensor.Tensor, error) {
	S, H, Dh := x.Dim(1), m.Cfg.NumHeads, m.Cfg.HeadDim
	xr, err := b.Q.Mixed16Input(x) // 16-bit compute: round x once for all three
	if err != nil {
		return nil, err
	}
	heads := func(l *nn.Linear, rotate bool) (*tensor.Tensor, error) {
		y, err := forwardShared(l, x, xr)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(1, S, H, Dh); err != nil || !rotate {
			return y, err
		}
		if y, err = ops.LayerNorm(y, m.ln.onesD, m.ln.zerosD, 1e-5); err != nil {
			return nil, err
		}
		return rotateHalfLast(y, m.cos, m.sin)
	}
	q, err := heads(b.Q, true)
	if err != nil {
		return nil, err
	}
	k, err := heads(b.K, true)
	if err != nil {
		return nil, err
	}
	v, err := heads(b.V, false)
	if err != nil {
		return nil, err
	}
	bf16 := b.Out.Mixed16
	switch {
	case kv == nil:
	case write:
		if err := kv.add(i, k, v, bf16 && device.IsCUDA(m.dev)); err != nil {
			return nil, err
		}
	default:
		if k, err = kv.joined(kv.k[i], k); err != nil {
			return nil, err
		}
		if v, err = kv.joined(kv.v[i], v); err != nil {
			return nil, err
		}
	}
	a, err := attendRotated(q, k, v, bf16)
	if err != nil {
		return nil, err
	}
	return b.Out.Forward(a)
}

// rope builds the cos / sin of L text tokens, which are not rotated, and an
// h x w grid: the row's frequencies, then the column's, repeated for
// rotate-half.
func (m *GLMImageTransformer) rope(L, h, w int) error {
	if key := [3]int{L, h, w}; m.cos != nil && m.ropeKey == key {
		return nil
	}
	Dh, S := m.Cfg.HeadDim, L+h*w
	half, quarter := Dh/2, Dh/4
	cs, sn := make([]float32, S*Dh), make([]float32, S*Dh)
	for i := range L * Dh {
		cs[i] = 1
	}
	for j := range quarter {
		inv := 1 / float32(math.Pow(10000, float64(float32(2*j)/float32(half))))
		for p := range h * w {
			for a, n := range [2]int{p / w, p % w} {
				x := float64(float32(n) * inv)
				c, s := float32(math.Cos(x)), float32(math.Sin(x))
				at := (L+p)*Dh + a*quarter + j
				cs[at], cs[at+half], sn[at], sn[at+half] = c, c, s, s
			}
		}
	}
	c, err := tensor.New(cs, []int{1, S, 1, Dh}, m.dev)
	if err != nil {
		return err
	}
	s, err := tensor.New(sn, []int{1, S, 1, Dh}, m.dev)
	if err != nil {
		return err
	}
	m.ropeKey, m.cos, m.sin = [3]int{L, h, w}, c, s
	return nil
}

// FP8Weights counts the block's weights held at 8 bits.
func (b *glmImageBlock) FP8Weights() int {
	n := 0
	for _, l := range []*nn.Linear{b.Mod, b.Q, b.K, b.V, b.Out, b.FF1, b.FF2} {
		if l.W.DType() == dtype.F8E4M3 {
			n++
		}
	}
	return n
}

package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// QwenImage21Config is diffusers' QwenImage21Transformer2DModel config.
type QwenImage21Config struct {
	PatchSize       int     `json:"patch_size"`
	InChannels      int     `json:"in_channels"`
	OutChannels     int     `json:"out_channels"`
	NumLayers       int     `json:"num_layers"`
	HeadDim         int     `json:"attention_head_dim"`
	NumHeads        int     `json:"num_attention_heads"`
	ContextInDim    int     `json:"context_in_dim"`
	MLPRatio        int     `json:"mlp_ratio"`
	AxesDims        []int   `json:"axes_dims_rope"`
	Eps             float64 `json:"eps"`
	CausalCondition *bool   `json:"causal_condition"`
}

func (c QwenImage21Config) inner() int { return c.NumHeads * c.HeadDim }

type qwenImage21Block struct {
	Attn             fluxAttn // to_q / to_k / to_v + QK RMSNorm
	Out              *nn.Linear
	Proj, Gate, Down *nn.Linear // SwiGLU: down(silu(gate(x)) · proj(x))
}

// QwenImage21Transformer is the Qwen-Image 2.1 single-stream DiT: text and
// image tokens share one sequence under a block-causal mask (causal over the
// sequence, bidirectional inside each image block), one modulation shared by
// every block (scale and tanh gate, no shift), 3-axis RoPE (frame, height,
// width) and, with causal_condition, text tokens modulated from t = 0.
//
// Nothing in front of the target image sees it, so the prefix (text and
// condition images) runs on its own (Prefix) and the target attends to the
// prefix's keys and values and to itself, without a mask. With
// causal_condition they do not depend on the timestep: one Prefix serves
// every step (diffusers' use_kv_cache).
type QwenImage21Transformer struct {
	Cfg            QwenImage21Config
	TimeL1, TimeL2 *nn.Linear
	TxtNorm        *tensor.Tensor // zero-centred RMSNorm weight + 1, (context_in_dim,)
	TxtIn, TxtOut  *nn.Linear
	ImgIn          *nn.Linear
	Modulation     *nn.Linear // D → 4D: [mod1 scale, mod1 gate, mod2 scale, mod2 gate]
	Blocks         []*qwenImage21Block
	NormOut        *nn.Linear // D → D (scale only)
	ProjOut        *nn.Linear
	ones, zeros    *tensor.Tensor
}

func (c *QwenImage21Config) check() error {
	if c.PatchSize == 0 {
		c.PatchSize = 1
	}
	if c.OutChannels == 0 {
		c.OutChannels = c.InChannels
	}
	if c.MLPRatio == 0 {
		c.MLPRatio = 3
	}
	if c.Eps == 0 {
		c.Eps = 1e-6
	}
	if c.PatchSize != 1 {
		return fmt.Errorf("qwen-image 2.1: patch_size %d not supported (1)", c.PatchSize)
	}
	sum := 0
	for _, d := range c.AxesDims {
		sum += d
	}
	if len(c.AxesDims) != 3 || sum != c.HeadDim {
		return fmt.Errorf("qwen-image 2.1: axes_dims_rope %v must be 3 axes summing to the head dim %d", c.AxesDims, c.HeadDim)
	}
	return nil
}

func (c QwenImage21Config) causal() bool { return c.CausalCondition == nil || *c.CausalCondition }

// QwenImage21Inputs are one text-to-image transformer call (batch 1): the
// target image's latent tokens on an h x w grid after the text.
type QwenImage21Inputs struct {
	Image    *tensor.Tensor // (1, h·w, in_channels)
	Text     *tensor.Tensor // (1, L, context_in_dim)
	TextLen  int            // valid text tokens; the rest are right padding (masked as keys)
	H, W     int            // the target's latent token grid
	Timestep float32        // in [0, 1]
}

// QwenImage21Ref is a condition image in the prefix: its latent tokens (1,
// H·W, in_channels) on an H x W grid (both even) take the place of the
// H·W/4 text states from At on, the text encoder's image slots.
type QwenImage21Ref struct {
	At, H, W int
	Latents  *tensor.Tensor
}

// qwenImage21Seg is a run of prefix tokens: text (causal) or one image
// (bidirectional inside). Either sees everything in front of it.
type qwenImage21Seg struct {
	start, n int
	text     bool
}

// QwenImage21Prefix is what the target image attends to: each block's keys
// (rotated) and values of the text and condition-image tokens. It is valid
// for the LoRAs in force when it was made.
type QwenImage21Prefix struct {
	h        *tensor.Tensor // (1, P, D): the projected tokens
	cos, sin *tensor.Tensor // (1, P, 1, head dim)
	segs     []qwenImage21Seg
	pos      int // the target's frame position
	k, v     []*tensor.Tensor
	t        float32 // the timestep of k and v, without causal_condition

	imgH, imgW     int // the grid of imgCos / imgSin
	imgCos, imgSin *tensor.Tensor
}

// qwenImage21Grid appends the positions of an h x w image block at frame f:
// the height and width are centred on zero.
func qwenImage21Grid(pos [][3]int, f, h, w int) [][3]int {
	for r := range h {
		for c := range w {
			pos = append(pos, [3]int{f, r - (h - h/2), c - (w - w/2)})
		}
	}
	return pos
}

// qwenImage21RoPE returns cos / sin (1, S, 1, HD) at (frame, height, width)
// positions. Angles are F32 products as in the reference, laid out per
// rotated pair (interleaved halves).
func qwenImage21RoPE(axes []int, pos [][3]int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	HD, S := axes[0]+axes[1]+axes[2], len(pos)
	inv := make([][]float32, 3)
	for a, d := range axes {
		inv[a] = make([]float32, d/2)
		for j := range d / 2 {
			inv[a][j] = float32(1 / math.Pow(10000, float64(float32(2*j)/float32(d))))
		}
	}
	cos := make([]float32, S*HD)
	sin := make([]float32, S*HD)
	for s, p := range pos {
		o := s * HD
		for a := range 3 {
			for _, f := range inv[a] {
				ang := float64(float32(p[a]) * f)
				c, sn := float32(math.Cos(ang)), float32(math.Sin(ang))
				cos[o], cos[o+1] = c, c
				sin[o], sin[o+1] = sn, sn
				o += 2
			}
		}
	}
	ct, err := tensor.New(cos, []int{1, S, 1, HD}, dev)
	if err != nil {
		return nil, nil, err
	}
	st, err := tensor.New(sin, []int{1, S, 1, HD}, dev)
	return ct, st, err
}

// Prefix prepares the text states (1, L, context_in_dim), the first textLen
// of them valid (0: all), and the condition images in the order they appear
// in the text. With images the text must not be padded.
func (m *QwenImage21Transformer) Prefix(text *tensor.Tensor, textLen int, refs ...QwenImage21Ref) (*QwenImage21Prefix, error) {
	L := text.Dim(1)
	if textLen <= 0 || textLen > L {
		textLen = L
	}
	if len(refs) > 0 && textLen < L {
		return nil, fmt.Errorf("qwen-image 2.1: padded text with condition images")
	}
	// Padded text only moves the target's position: no key, no effect on the
	// tokens in front of it.
	t, err := narrowContig(text, 1, 0, textLen)
	if err != nil {
		return nil, err
	}
	// Text projection: zero-centred RMSNorm (weight + 1), Linear, tanh GELU, Linear.
	if t, err = ops.RMSNorm(t, m.TxtNorm, m.Cfg.Eps); err != nil {
		return nil, err
	}
	if t, err = mlp(m.TxtIn, m.TxtOut, t); err != nil {
		return nil, err
	}
	p := &QwenImage21Prefix{}
	var parts []*tensor.Tensor
	var pos [][3]int
	at, n := 0, 0 // text states and prefix tokens so far
	textTo := func(end int) error {
		if end == at {
			return nil
		}
		x, err := narrowContig(t, 1, at, end-at)
		if err != nil {
			return err
		}
		parts = append(parts, x)
		p.segs = append(p.segs, qwenImage21Seg{n, end - at, true})
		for range end - at {
			pos = append(pos, [3]int{p.pos, p.pos, p.pos})
			p.pos++
		}
		n, at = n+end-at, end
		return nil
	}
	for _, r := range refs {
		if r.H <= 0 || r.W <= 0 || r.H%2 != 0 || r.W%2 != 0 || r.At < at || r.At+r.H*r.W/4 > textLen || r.Latents.Dim(1) != r.H*r.W {
			return nil, fmt.Errorf("qwen-image 2.1: a %d x %d condition image with latents %v at text state %d of %d", r.H, r.W, r.Latents.Shape(), r.At, textLen)
		}
		if err := textTo(r.At); err != nil {
			return nil, err
		}
		x, err := m.ImgIn.Forward(r.Latents)
		if err != nil {
			return nil, err
		}
		parts = append(parts, x)
		p.segs = append(p.segs, qwenImage21Seg{n, r.H * r.W, false})
		pos = qwenImage21Grid(pos, p.pos, r.H, r.W)
		p.pos += max(r.H, r.W)
		n, at = n+r.H*r.W, at+r.H*r.W/4
	}
	if err := textTo(textLen); err != nil {
		return nil, err
	}
	p.pos += L - textLen
	if p.h, err = ops.Concat(parts, 1); err != nil {
		return nil, err
	}
	if p.cos, p.sin, err = qwenImage21RoPE(m.Cfg.AxesDims, pos, text.Device()); err != nil {
		return nil, err
	}
	if m.Cfg.causal() {
		err = m.prefixKV(p, 0)
	}
	return p, err
}

// qwenImage21Mod is one modulation row: what every block and the output norm
// apply to tokens of one timestep, each (1, 1, D).
type qwenImage21Mod struct {
	scale1, gate1, scale2, gate2, out *tensor.Tensor // scales + 1, gates after tanh
}

// modulation computes the row of timestep t in [0, 1].
func (m *QwenImage21Transformer) modulation(t float32, dev device.Device) (*qwenImage21Mod, error) {
	D := m.Cfg.inner()
	pe, err := timestepEmbedding([]float32{t * 1000}, dev)
	if err != nil {
		return nil, err
	}
	temb, err := mlpSiLU(m.TimeL1, m.TimeL2, pe)
	if err != nil {
		return nil, err
	}
	if temb, err = ops.SiLU(temb); err != nil {
		return nil, err
	}
	mod, err := m.Modulation.Forward(temb) // (1, 4D)
	if err != nil {
		return nil, err
	}
	out, err := m.NormOut.Forward(temb) // (1, D)
	if err != nil {
		return nil, err
	}
	r := &qwenImage21Mod{}
	for i, dst := range []**tensor.Tensor{&r.scale1, &r.gate1, &r.scale2, &r.gate2, &r.out} {
		x := out
		if i < 4 {
			if x, err = narrowContig(mod, 1, i*D, D); err != nil {
				return nil, err
			}
		}
		if x, err = x.Reshape(1, 1, D); err != nil {
			return nil, err
		}
		if i == 1 || i == 3 {
			x, err = ops.Tanh(x)
		} else {
			x, err = ops.Add(x, m.ones)
		}
		if err != nil {
			return nil, err
		}
		*dst = x
	}
	return r, nil
}

// scaleNorm is LayerNorm(x) (no affine) · scale.
func (m *QwenImage21Transformer) scaleNorm(x, scale *tensor.Tensor) (*tensor.Tensor, error) {
	n, err := ops.LayerNorm(x, m.ones, m.zeros, m.Cfg.Eps)
	if err != nil {
		return nil, err
	}
	return ops.Mul(n, scale)
}

// qkv is the block's rotated q and k and its v for tokens h, (1, S, H, HD);
// at BF16 when the block attends on tensor cores.
func (m *QwenImage21Transformer) qkv(b *qwenImage21Block, h *tensor.Tensor, r *qwenImage21Mod, cos, sin *tensor.Tensor) (q, k, v *tensor.Tensor, err error) {
	n, err := m.scaleNorm(h, r.scale1)
	if err != nil {
		return nil, nil, nil, err
	}
	if q, k, v, err = b.Attn.qkv(n, m.Cfg.NumHeads, m.Cfg.HeadDim); err != nil {
		return nil, nil, nil, err
	}
	if q, err = applyFluxRoPE(q, cos, sin); err != nil {
		return nil, nil, nil, err
	}
	if k, err = applyFluxRoPE(k, cos, sin); err != nil {
		return nil, nil, nil, err
	}
	if b.Out.Mixed16 && device.IsCUDA(h.Device()) && (m.Cfg.HeadDim == 64 || m.Cfg.HeadDim == 128) {
		for _, t := range []**tensor.Tensor{&q, &k, &v} {
			if *t, err = ops.Cast(*t, dtype.BF16); err != nil {
				return nil, nil, nil, err
			}
		}
	}
	return q, k, v, nil
}

// qwenImage21Attend is softmax(q·kᵀ/√HD)·v for (1, S, H, HD) q and (1, Sk,
// H, HD) k and v, as (1, S, H·HD) F32. text masks the keys after Sk - S + i
// for query i: the queries are the last S tokens, causal among themselves.
func qwenImage21Attend(q, k, v *tensor.Tensor, text bool) (*tensor.Tensor, error) {
	S, Sk, H, HD := q.Dim(1), k.Dim(1), q.Dim(2), q.Dim(3)
	var err error
	var mask *tensor.Tensor
	if text && S > 1 {
		neg := float32(math.Inf(-1))
		x := make([]float32, S*Sk)
		for i := range S {
			for j := Sk - S + i + 1; j < Sk; j++ {
				x[i*Sk+j] = neg
			}
		}
		if mask, err = tensor.New(x, []int{1, 1, S, Sk}, q.Device()); err != nil {
			return nil, err
		}
	}
	if q.DType() == dtype.BF16 && (mask == nil || S == Sk) {
		o, err := ops.FlashAttentionBF16SeqMajor(q, k, v, mask != nil)
		if err != nil {
			return nil, err
		}
		return o.Reshape(1, S, H*HD)
	}
	for _, t := range []**tensor.Tensor{&q, &k, &v} {
		if (*t).DType() != dtype.F32 {
			if *t, err = ops.Cast(*t, dtype.F32); err != nil {
				return nil, err
			}
		}
		if *t, err = transposeContig(*t, 1, 2); err != nil {
			return nil, err
		}
	}
	o, err := nn.SDPA(q, k, v, mask)
	if err != nil {
		return nil, err
	}
	if o, err = transposeContig(o, 1, 2); err != nil {
		return nil, err
	}
	return o.Reshape(1, S, H*HD)
}

// after adds the attention output a (before to_out) and the SwiGLU to h.
func (m *QwenImage21Transformer) after(b *qwenImage21Block, h, a *tensor.Tensor, r *qwenImage21Mod) (*tensor.Tensor, error) {
	a, err := b.Out.Forward(a)
	if err != nil {
		return nil, err
	}
	if h, err = gateAdd(h, r.gate1, a); err != nil {
		return nil, err
	}
	n, err := m.scaleNorm(h, r.scale2)
	if err != nil {
		return nil, err
	}
	ff := krea2Block{Gate: b.Gate, Up: b.Proj, Down: b.Down} // the same SwiGLU
	if n, err = ff.ff(n); err != nil {
		return nil, err
	}
	return gateAdd(h, r.gate2, n)
}

// prefixKV runs the prefix tokens through the blocks at timestep t and
// keeps every block's keys and values.
func (m *QwenImage21Transformer) prefixKV(p *QwenImage21Prefix, t float32) error {
	r, err := m.modulation(t, p.h.Device())
	if err != nil {
		return err
	}
	p.k, p.v, p.t = nil, nil, t
	h := p.h
	for i, b := range m.Blocks {
		q, k, v, err := m.qkv(b, h, r, p.cos, p.sin)
		if err != nil {
			return fmt.Errorf("qwen-image 2.1 prefix block %d: %w", i, err)
		}
		p.k, p.v = append(p.k, k), append(p.v, v)
		if i == len(m.Blocks)-1 {
			break // only its keys and values are read
		}
		outs := make([]*tensor.Tensor, 0, len(p.segs))
		for _, s := range p.segs {
			var x [3]*tensor.Tensor
			for j, c := range []struct {
				t           *tensor.Tensor
				start, size int
			}{{q, s.start, s.n}, {k, 0, s.start + s.n}, {v, 0, s.start + s.n}} {
				if x[j], err = narrowContig(c.t, 1, c.start, c.size); err != nil {
					return err
				}
			}
			a, err := qwenImage21Attend(x[0], x[1], x[2], s.text)
			if err != nil {
				return fmt.Errorf("qwen-image 2.1 prefix block %d: %w", i, err)
			}
			outs = append(outs, a)
		}
		a, err := ops.Concat(outs, 1)
		if err != nil {
			return err
		}
		if h, err = m.after(b, h, a, r); err != nil {
			return fmt.Errorf("qwen-image 2.1 prefix block %d: %w", i, err)
		}
	}
	return nil
}

// Denoise predicts the velocity (1, h·w, out_channels) of the target's
// latent tokens x (1, h·w, in_channels) at timestep t in [0, 1], after the
// prefix p.
func (m *QwenImage21Transformer) Denoise(x *tensor.Tensor, h, w int, t float32, p *QwenImage21Prefix) (*tensor.Tensor, error) {
	if x.Rank() != 3 || x.Dim(0) != 1 || x.Dim(1) != h*w {
		return nil, fmt.Errorf("qwen-image 2.1: latents %v for a %d x %d grid", x.Shape(), h, w)
	}
	if p.k == nil || (!m.Cfg.causal() && p.t != t) {
		if err := m.prefixKV(p, t); err != nil {
			return nil, err
		}
	}
	var err error
	if p.imgCos == nil || p.imgH != h || p.imgW != w {
		if p.imgCos, p.imgSin, err = qwenImage21RoPE(m.Cfg.AxesDims, qwenImage21Grid(nil, p.pos, h, w), x.Device()); err != nil {
			return nil, err
		}
		p.imgH, p.imgW = h, w
	}
	r, err := m.modulation(t, x.Device())
	if err != nil {
		return nil, err
	}
	u, err := m.ImgIn.Forward(x)
	if err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		q, k, v, err := m.qkv(b, u, r, p.imgCos, p.imgSin)
		if err != nil {
			return nil, fmt.Errorf("qwen-image 2.1 block %d: %w", i, err)
		}
		if k, err = ops.Concat([]*tensor.Tensor{p.k[i], k}, 1); err != nil {
			return nil, err
		}
		if v, err = ops.Concat([]*tensor.Tensor{p.v[i], v}, 1); err != nil {
			return nil, err
		}
		a, err := qwenImage21Attend(q, k, v, false)
		if err != nil {
			return nil, fmt.Errorf("qwen-image 2.1 block %d: %w", i, err)
		}
		if u, err = m.after(b, u, a, r); err != nil {
			return nil, fmt.Errorf("qwen-image 2.1 block %d: %w", i, err)
		}
	}
	if u, err = m.scaleNorm(u, r.out); err != nil {
		return nil, err
	}
	return m.ProjOut.Forward(u)
}

// Forward predicts the target image's velocity (1, h·w, out_channels):
// Prefix and Denoise.
func (m *QwenImage21Transformer) Forward(in QwenImage21Inputs) (*tensor.Tensor, error) {
	p, err := m.Prefix(in.Text, in.TextLen)
	if err != nil {
		return nil, err
	}
	return m.Denoise(in.Image, in.H, in.W, in.Timestep, p)
}

// QwenImage21TransformerLoadOptions adjust LoadQwenImage21TransformerOpts.
type QwenImage21TransformerLoadOptions struct {
	// KeepFP8 keeps F8E4M3 weights at 8 bits, widened inside each matmul.
	KeepFP8 bool
}

// LoadQwenImage21Transformer loads a QwenImage21Transformer2DModel folder.
func LoadQwenImage21Transformer(dir string, dev device.Device) (*QwenImage21Transformer, error) {
	return LoadQwenImage21TransformerOpts(dir, dev, QwenImage21TransformerLoadOptions{})
}

// LoadQwenImage21TransformerOpts is LoadQwenImage21Transformer with options.
// The weights may be in ComfyUI's layout too (qwenImage21FromComfy); dir may
// also be one .safetensors file, which has the released configuration.
func LoadQwenImage21TransformerOpts(dir string, dev device.Device, o QwenImage21TransformerLoadOptions) (*QwenImage21Transformer, error) {
	st, err := os.Stat(dir)
	if err != nil {
		return nil, err
	}
	var hf map[string]*tensor.Tensor
	cfg := QwenImage21Config{PatchSize: 1, InChannels: 64, MLPRatio: 3, Eps: 1e-6}
	if !st.IsDir() {
		cfg.OutChannels, cfg.NumLayers, cfg.HeadDim, cfg.NumHeads = 64, 32, 128, 32
		cfg.ContextInDim, cfg.AxesDims = 4096, []int{16, 56, 56}
		hf, _, err = safetensors.LoadFiles([]string{dir}, device.CPU())
	} else {
		raw, e := os.ReadFile(filepath.Join(dir, "config.json"))
		if e != nil {
			return nil, e
		}
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return nil, fmt.Errorf("qwen-image 2.1 config: %w", err)
		}
		hf, err = loadCheckpointTensors(dir)
	}
	if err != nil {
		return nil, err
	}
	m, err := newQwenImage21Transformer(cfg, hf, dev, o)
	if err != nil {
		return nil, fmt.Errorf("LoadQwenImage21Transformer: %w", err)
	}
	return m, nil
}

// qwenImage21FromComfy brings a checkpoint in ComfyUI's layout to diffusers'
// names: an optional "model." / "diffusion_model." prefix, gate_layer and
// proj fused as img_mlp.gate_up (gate rows first; its FP8 scale is both
// halves'), and a <layer>.comfy_quant beside every quantized weight, the
// bytes of a JSON object that names its format.
func qwenImage21FromComfy(hf map[string]*tensor.Tensor) (map[string]*tensor.Tensor, error) {
	out := make(map[string]*tensor.Tensor, len(hf)+64)
	put := func(k string, t *tensor.Tensor) error {
		if out[k] != nil {
			return fmt.Errorf("two tensors for %s", k)
		}
		out[k] = t
		return nil
	}
	for k, t := range hf {
		n := strings.TrimPrefix(strings.TrimPrefix(k, "model."), "diffusion_model.")
		if strings.HasSuffix(n, ".comfy_quant") {
			if err := checkComfyQuant(n, t); err != nil {
				return nil, err
			}
			continue
		}
		const fused = ".img_mlp.gate_up."
		i := strings.Index(n, fused)
		if i < 0 {
			if err := put(n, t); err != nil {
				return nil, err
			}
			continue
		}
		half := func(name string, part int) error {
			x := t
			if t.Rank() == 2 && strings.HasSuffix(n, ".weight") {
				if t.Dim(0)%2 != 0 {
					return fmt.Errorf("%s: %v does not split in two", k, t.Shape())
				}
				var err error
				if x, err = t.Narrow(0, part*t.Dim(0)/2, t.Dim(0)/2); err != nil {
					return err
				}
			}
			return put(n[:i]+".img_mlp."+name+"."+n[i+len(fused):], x)
		}
		if err := half("gate_layer", 0); err != nil {
			return nil, err
		}
		if err := half("proj", 1); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// checkComfyQuant reads a ComfyUI comfy_quant tensor and accepts the plain
// scaled FP8 format.
func checkComfyQuant(name string, t *tensor.Tensor) error {
	if t.DType() != dtype.U8 {
		return fmt.Errorf("%s: %v, want the bytes of a JSON object", name, t.DType())
	}
	c, err := t.Contiguous()
	if err != nil {
		return err
	}
	raw := tensor.MustSlice[uint8](c)
	var q struct {
		Format string `json:"format"`
	}
	if err := json.Unmarshal(raw, &q); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	if q.Format != "float8_e4m3fn" {
		return fmt.Errorf("%s: ComfyUI quantization %q is not supported (float8_e4m3fn)", name, q.Format)
	}
	return nil
}

func newQwenImage21Transformer(cfg QwenImage21Config, hf map[string]*tensor.Tensor, dev device.Device, o QwenImage21TransformerLoadOptions) (*QwenImage21Transformer, error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	hf, err := qwenImage21FromComfy(hf)
	if err != nil {
		return nil, err
	}
	if checkpointIsQuantized(hf) {
		return nil, fmt.Errorf("ggml-quantized transformers are not supported")
	}
	s, err := newKrea2Source("qwen-image 2.1", hf, cfg.inner(), cfg.Eps, dev, o.KeepFP8)
	if err != nil {
		return nil, err
	}
	D, M := cfg.inner(), cfg.inner()*cfg.MLPRatio
	m := &QwenImage21Transformer{Cfg: cfg}
	lin := func(dst **nn.Linear, name string, in, out int) {
		if err == nil {
			*dst, err = s.linear(name, in, out, false)
		}
	}
	rms := func(dst **nn.RMSNorm, name string) {
		if err != nil {
			return
		}
		if *dst, err = nn.NewRMSNormWithDType(cfg.HeadDim, cfg.Eps, dtype.F32, dev); err == nil {
			(*dst).Weight, err = s.tensor(name+".weight", cfg.HeadDim)
		}
	}
	lin(&m.TimeL1, "time_text_embed.timestep_embedder.linear_1", 256, D)
	lin(&m.TimeL2, "time_text_embed.timestep_embedder.linear_2", D, D)
	lin(&m.TxtIn, "txt_in.in_layer", cfg.ContextInDim, D)
	lin(&m.TxtOut, "txt_in.out_layer", D, D)
	lin(&m.ImgIn, "img_in", cfg.InChannels, D)
	lin(&m.Modulation, "modulation.1", D, 4*D)
	lin(&m.NormOut, "norm_out.linear", D, D)
	lin(&m.ProjOut, "proj_out", D, cfg.OutChannels)
	for i := range cfg.NumLayers {
		p := fmt.Sprintf("transformer_blocks.%d.", i)
		b := &qwenImage21Block{}
		lin(&b.Attn.Q, p+"attn.to_q", D, D)
		lin(&b.Attn.K, p+"attn.to_k", D, D)
		lin(&b.Attn.V, p+"attn.to_v", D, D)
		rms(&b.Attn.NormQ, p+"attn.norm_q")
		rms(&b.Attn.NormK, p+"attn.norm_k")
		lin(&b.Out, p+"attn.to_out.0", D, D)
		lin(&b.Proj, p+"img_mlp.proj", D, M)
		lin(&b.Gate, p+"img_mlp.gate_layer", D, M)
		lin(&b.Down, p+"img_mlp.out", M, D)
		m.Blocks = append(m.Blocks, b)
	}
	if err != nil {
		return nil, err
	}
	// The text norm stores scale - 1.
	if m.TxtNorm, err = s.tensor("txt_in.text_norm.weight", cfg.ContextInDim); err != nil {
		return nil, err
	}
	if m.TxtNorm, err = ops.Affine(m.TxtNorm, 1, 1); err != nil {
		return nil, err
	}
	if m.ones, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	m.zeros, err = tensor.Zeros(dtype.F32, []int{D}, dev)
	return m, err
}

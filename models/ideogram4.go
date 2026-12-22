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

// Ideogram4Config is diffusers' Ideogram4Transformer2DModel config.
type Ideogram4Config struct {
	InChannels       int     `json:"in_channels"`
	NumLayers        int     `json:"num_layers"`
	HeadDim          int     `json:"attention_head_dim"`
	NumHeads         int     `json:"num_attention_heads"`
	IntermediateSize int     `json:"intermediate_size"`
	AdaLNDim         int     `json:"adaln_dim"`
	LLMFeaturesDim   int     `json:"llm_features_dim"`
	RopeTheta        float64 `json:"rope_theta"`
	MRopeSection     []int   `json:"mrope_section"`
	NormEps          float64 `json:"norm_eps"`
}

// Ideogram4DefaultConfig is the released configuration (ideogram-ai's
// ideogram-4 repos, both transformers).
func Ideogram4DefaultConfig() Ideogram4Config {
	return Ideogram4Config{InChannels: 128, NumLayers: 34, HeadDim: 256, NumHeads: 18, IntermediateSize: 12288, AdaLNDim: 512,
		LLMFeaturesDim: 53248, RopeTheta: 5e6, MRopeSection: []int{24, 20, 20}, NormEps: 1e-5}
}

func (c Ideogram4Config) inner() int { return c.NumHeads * c.HeadDim }

func (c Ideogram4Config) check() error {
	switch {
	case c.HeadDim <= 0 || c.HeadDim%2 != 0 || c.NumHeads <= 0:
		return fmt.Errorf("ideogram4: %d heads of %d", c.NumHeads, c.HeadDim)
	case len(c.MRopeSection) != 3 || c.MRopeSection[1]*3 > c.HeadDim/2 || c.MRopeSection[2]*3 > c.HeadDim/2:
		return fmt.Errorf("ideogram4: mrope_section %v for head dim %d", c.MRopeSection, c.HeadDim)
	case c.InChannels <= 0 || c.AdaLNDim <= 0 || c.LLMFeaturesDim <= 0 || c.IntermediateSize <= 0:
		return fmt.Errorf("ideogram4: config %+v", c)
	}
	return nil
}

// Ideogram4ImagePositionOffset is where the image tokens' grid coordinates
// start, so that they never meet the text tokens' positions.
const Ideogram4ImagePositionOffset = 65536

// Ideogram4Transformer is the Ideogram 4 flow-matching DiT: one sequence of
// text tokens (the features of several text-encoder layers, RMS-normed
// and projected) then image tokens (2 x 2-packed latents, projected), each
// plus a learned text / image embedding; every block runs self-attention
// (q/k RMSNorm, 3-axis interleaved rotary positions, rotate-half) and a
// SwiGLU, both RMS-normed before and after, scaled by 1 + s and gated by
// tanh(g) from a projection of one timestep vector (tanh-gated adaLN of
// width AdaLNDim); a final LayerNorm scaled the same way and a linear give
// the velocity of the image tokens.
//
// The reference packs the prompt left-padded to its window; the pads form
// their own attention segment, so running the real tokens alone, at text
// positions 0.., gives the same image tokens, without a mask. The
// unconditional model of the pipeline sees the image tokens only.
type Ideogram4Transformer struct {
	Cfg              Ideogram4Config
	InputProj        *nn.Linear
	LLMNorm          *nn.RMSNorm // nil when loaded without the text path
	LLMProj          *nn.Linear
	TimeIn, TimeOut  *nn.Linear // t_embedding.mlp_in / mlp_out
	AdaLNProj        *nn.Linear
	TextEmb, ImgEmb  *tensor.Tensor // (1, 1, D): embed_image_indicator rows 0 and 1
	Blocks           []*ideogram4Block
	FinalMod         *nn.Linear
	FinalLinear      *nn.Linear
	ones, zeros      *tensor.Tensor // (D)
	one              *tensor.Tensor // (1)
	stream           *ideogram4Stream
	ropeL, ropeH     int
	ropeW            int
	ropeCos, ropeSin *tensor.Tensor
}

type ideogram4Block struct {
	Q, K, V, Out         *nn.Linear
	NormQ, NormK         *nn.RMSNorm
	W1, W2, W3           *nn.Linear
	AttnNorm1, AttnNorm2 *nn.RMSNorm
	FFNNorm1, FFNNorm2   *nn.RMSNorm
	AdaLN                *nn.Linear
}

type ideogram4Stream struct {
	cache *nn.ExpertCache[*ideogram4Block]
}

// Ideogram4TransformerLoadOptions adjust LoadIdeogram4TransformerOpts.
type Ideogram4TransformerLoadOptions struct {
	// KeepFP8 keeps F8E4M3 weights at 8 bits, widened inside each matmul.
	KeepFP8 bool
	// Stream keeps the blocks in the (memory-mapped) checkpoint and uploads
	// them per forward pass, Slots (default 2) at a time.
	Stream bool
	Slots  int
	// NoText skips the text path (llm_cond_norm / llm_cond_proj, 245M
	// weights in the release): the unconditional model never uses it.
	NoText bool
}

// Streamed reports whether the blocks are streamed per forward pass.
func (m *Ideogram4Transformer) Streamed() bool { return m.stream != nil }

// Mixed16 reports whether the transformer computes at 16 bits (BF16
// weights on CUDA), as diffusers' BF16 run does.
func (m *Ideogram4Transformer) Mixed16() bool { return m.InputProj.Mixed16 }

// ideogram4FromComfy brings a checkpoint in the original / ComfyUI layout to
// diffusers' names: an optional "model." / "diffusion_model." prefix,
// attention.qkv fused (q, k, v rows; a per-tensor FP8 scale is all three's,
// a per-row one splits with the rows),
// attention.o for to_out.0, and a <layer>.comfy_quant beside every
// quantized weight.
func ideogram4FromComfy(hf map[string]*tensor.Tensor) (map[string]*tensor.Tensor, error) {
	out := make(map[string]*tensor.Tensor, len(hf)+128)
	put := func(k string, t *tensor.Tensor) error {
		if out[k] != nil {
			return fmt.Errorf("ideogram4: two tensors for %s", k)
		}
		out[k] = t
		return nil
	}
	for k, t := range hf {
		n := strings.TrimPrefix(strings.TrimPrefix(k, "model."), "diffusion_model.")
		switch {
		case strings.HasSuffix(n, ".comfy_quant"):
			if err := checkComfyQuant(n, t); err != nil {
				return nil, err
			}
			continue
		case n == "scaled_fp8" || strings.HasSuffix(n, ".input_scale"):
			continue
		}
		if i := strings.Index(n, ".attention.o."); i >= 0 {
			n = n[:i] + ".attention.to_out.0." + n[i+len(".attention.o."):]
		}
		const fused = ".attention.qkv."
		i := strings.Index(n, fused)
		if i < 0 {
			if err := put(n, t); err != nil {
				return nil, err
			}
			continue
		}
		for part, name := range []string{"to_q", "to_k", "to_v"} {
			x := t
			perRowScale := (strings.HasSuffix(n, ".weight_scale") || strings.HasSuffix(n, ".scale_weight")) && t.NumElements() > 1
			if (t.Rank() == 2 && strings.HasSuffix(n, ".weight")) || perRowScale {
				if t.Dim(0)%3 != 0 {
					return nil, fmt.Errorf("ideogram4: %s: %v does not split in three", k, t.Shape())
				}
				r := t.Dim(0) / 3
				var err error
				if x, err = t.Narrow(0, part*r, r); err != nil {
					return nil, err
				}
			}
			if err := put(n[:i]+".attention."+name+"."+n[i+len(fused):], x); err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}

// LoadIdeogram4Transformer loads a diffusers Ideogram4Transformer2DModel
// folder at F32 on dev.
func LoadIdeogram4Transformer(dir string, dev device.Device) (*Ideogram4Transformer, error) {
	return LoadIdeogram4TransformerOpts(dir, dev, Ideogram4TransformerLoadOptions{})
}

// LoadIdeogram4TransformerOpts is LoadIdeogram4Transformer with options. The
// weights may carry diffusers' names or the original / ComfyUI ones
// (Comfy-Org/Ideogram-4's scaled FP8 files); dir may also be one
// .safetensors file, which has the released configuration.
func LoadIdeogram4TransformerOpts(dir string, dev device.Device, o Ideogram4TransformerLoadOptions) (*Ideogram4Transformer, error) {
	st, err := os.Stat(dir)
	if err != nil {
		return nil, err
	}
	cfg := Ideogram4DefaultConfig()
	var hf map[string]*tensor.Tensor
	if !st.IsDir() {
		hf, _, err = safetensors.LoadFiles([]string{dir}, device.CPU())
	} else {
		raw, e := os.ReadFile(filepath.Join(dir, "config.json"))
		if e != nil {
			return nil, e
		}
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return nil, fmt.Errorf("ideogram4 config: %w", err)
		}
		hf, err = loadCheckpointTensors(dir)
	}
	if err != nil {
		return nil, err
	}
	m, err := newIdeogram4Transformer(cfg, hf, dev, o)
	if err != nil {
		return nil, fmt.Errorf("LoadIdeogram4Transformer: %w", err)
	}
	return m, nil
}

// ideogram4Source builds the model's layers from a checkpoint (krea2Source:
// per-tensor FP8 scales, 16-bit storage) with plain RMSNorm weights.
type ideogram4Source struct{ *krea2Source }

func (s ideogram4Source) rms(name string, n int, eps float64) (*nn.RMSNorm, error) {
	w, err := s.tensor(name+".weight", n)
	if err != nil {
		return nil, err
	}
	r, err := nn.NewRMSNormWithDType(n, eps, dtype.F32, s.dev)
	if err != nil {
		return nil, err
	}
	r.Weight = w
	return r, nil
}

func (s ideogram4Source) block(p string, c Ideogram4Config) (*ideogram4Block, error) {
	D, M := c.inner(), c.IntermediateSize
	b := &ideogram4Block{}
	for _, l := range []struct {
		dst     **nn.Linear
		name    string
		in, out int
		bias    bool
	}{
		{&b.Q, "attention.to_q", D, D, false}, {&b.K, "attention.to_k", D, D, false}, {&b.V, "attention.to_v", D, D, false},
		{&b.Out, "attention.to_out.0", D, D, false},
		{&b.W1, "feed_forward.w1", D, M, false}, {&b.W2, "feed_forward.w2", M, D, false}, {&b.W3, "feed_forward.w3", D, M, false},
		{&b.AdaLN, "adaln_modulation", c.AdaLNDim, 4 * D, true},
	} {
		var err error
		if *l.dst, err = s.linear(p+l.name, l.in, l.out, l.bias); err != nil {
			return nil, err
		}
	}
	for _, n := range []struct {
		dst  **nn.RMSNorm
		name string
		n    int
		eps  float64
	}{
		{&b.NormQ, "attention.norm_q", c.HeadDim, 1e-5}, {&b.NormK, "attention.norm_k", c.HeadDim, 1e-5},
		{&b.AttnNorm1, "attention_norm1", D, c.NormEps}, {&b.AttnNorm2, "attention_norm2", D, c.NormEps},
		{&b.FFNNorm1, "ffn_norm1", D, c.NormEps}, {&b.FFNNorm2, "ffn_norm2", D, c.NormEps},
	} {
		var err error
		if *n.dst, err = s.rms(p+n.name, n.n, n.eps); err != nil {
			return nil, err
		}
	}
	return b, nil
}

func newIdeogram4Transformer(cfg Ideogram4Config, hf map[string]*tensor.Tensor, dev device.Device, o Ideogram4TransformerLoadOptions) (*Ideogram4Transformer, error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	hf, err := ideogram4FromComfy(hf)
	if err != nil {
		return nil, err
	}
	if checkpointIsQuantized(hf) {
		return nil, fmt.Errorf("ideogram4: ggml-quantized transformers are not supported")
	}
	ks, err := newKrea2Source("ideogram4", hf, cfg.inner(), cfg.NormEps, dev, o.KeepFP8)
	if err != nil {
		return nil, err
	}
	s := ideogram4Source{ks}
	D := cfg.inner()
	m := &Ideogram4Transformer{Cfg: cfg}
	lin := func(dst **nn.Linear, name string, in, out int) {
		if err == nil {
			*dst, err = s.linear(name, in, out, true)
		}
	}
	lin(&m.InputProj, "input_proj", cfg.InChannels, D)
	lin(&m.TimeIn, "t_embedding.mlp_in", D, D)
	lin(&m.TimeOut, "t_embedding.mlp_out", D, D)
	lin(&m.AdaLNProj, "adaln_proj", D, cfg.AdaLNDim)
	lin(&m.FinalMod, "final_layer.adaln_modulation", cfg.AdaLNDim, D)
	lin(&m.FinalLinear, "final_layer.linear", D, cfg.InChannels)
	if !o.NoText {
		lin(&m.LLMProj, "llm_cond_proj", cfg.LLMFeaturesDim, D)
		if err == nil {
			m.LLMNorm, err = s.rms("llm_cond_norm", cfg.LLMFeaturesDim, 1e-6)
		}
	}
	if err != nil {
		return nil, err
	}
	emb, err := s.tensor("embed_image_indicator.weight", 2, D)
	if err != nil {
		return nil, err
	}
	for i, dst := range []**tensor.Tensor{&m.TextEmb, &m.ImgEmb} {
		r, err := narrowContig(emb, 0, i, 1)
		if err != nil {
			return nil, err
		}
		if *dst, err = r.Reshape(1, 1, D); err != nil {
			return nil, err
		}
	}
	if m.ones, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	if m.zeros, err = tensor.Zeros(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	if m.one, err = tensor.Ones(dtype.F32, []int{1}, dev); err != nil {
		return nil, err
	}
	block := func(i int) (*ideogram4Block, error) { return s.block(fmt.Sprintf("layers.%d.", i), cfg) }
	if o.Stream {
		slots := o.Slots
		if slots <= 0 {
			slots = 2
		}
		c, err := nn.NewExpertCache(slots, block)
		if err != nil {
			return nil, err
		}
		m.stream = &ideogram4Stream{cache: c}
		return m, nil
	}
	for i := range cfg.NumLayers {
		b, err := block(i)
		if err != nil {
			return nil, err
		}
		m.Blocks = append(m.Blocks, b)
	}
	return m, nil
}

// TextTokens turns the text features (L, LLMFeaturesDim) of the prompt's
// tokens into the text tokens (1, L, D): llm_cond_proj(llm_cond_norm(f))
// plus the text embedding. They do not depend on the timestep: compute
// them once per prompt.
func (m *Ideogram4Transformer) TextTokens(features *tensor.Tensor) (*tensor.Tensor, error) {
	c := m.Cfg
	if m.LLMNorm == nil {
		return nil, fmt.Errorf("ideogram4: loaded without the text path (NoText)")
	}
	if features.Rank() == 3 && features.Dim(0) == 1 {
		var err error
		if features, err = features.Reshape(features.Dim(1), features.Dim(2)); err != nil {
			return nil, err
		}
	}
	if features.Rank() != 2 || features.Dim(1) != c.LLMFeaturesDim {
		return nil, fmt.Errorf("ideogram4: text features %v, want (tokens, %d)", features.Shape(), c.LLMFeaturesDim)
	}
	L := features.Dim(0)
	f, err := features.Reshape(1, L, c.LLMFeaturesDim)
	if err != nil {
		return nil, err
	}
	if f, err = m.LLMNorm.Forward(f); err != nil {
		return nil, err
	}
	if f, err = m.LLMProj.Forward(f); err != nil {
		return nil, err
	}
	return ops.Add(f, m.TextEmb)
}

// ideogram4TimeEmbedding is Ideogram4EmbedScalar's sinusoid of model time
// t (0 = noise, 1 = data) at width dim, in F32 as torch computes it:
// [sin | cos] of 1e4·t · exp(−i · ln(1e4) / (dim/2 − 1)).
func ideogram4TimeEmbedding(t float32, dim int, dev device.Device) (*tensor.Tensor, error) {
	half := dim / 2
	scaled := float32(float32(1e4) * t)
	freq := float32(-math.Log(1e4) / float64(half-1))
	out := make([]float32, 2*half+dim%2)
	for i := range half {
		f := float32(math.Exp(float64(float32(float32(i) * freq))))
		a := float64(float32(scaled * f))
		out[i] = float32(math.Sin(a))
		out[half+i] = float32(math.Cos(a))
	}
	return tensor.New(out, []int{1, 1, len(out)}, dev)
}

// conditioning is the adaLN input silu(adaln_proj(t_embedding(t))), (1, 1, AdaLNDim).
func (m *Ideogram4Transformer) conditioning(t float32, dev device.Device) (*tensor.Tensor, error) {
	pe, err := ideogram4TimeEmbedding(t, m.Cfg.inner(), dev)
	if err != nil {
		return nil, err
	}
	h, err := m.TimeIn.Forward(pe)
	if err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	if h, err = m.TimeOut.Forward(h); err != nil {
		return nil, err
	}
	if h, err = m.AdaLNProj.Forward(h); err != nil {
		return nil, err
	}
	return ops.SiLU(h)
}

// Forward predicts the velocity (1, h·w, in_channels) of packed latents x
// (1, h·w, in_channels), an h × w grid of patches in row order, at model
// time t (0 = noise, 1 = data), after the text tokens of TextTokens (nil:
// the image tokens alone, as the unconditional model runs).
func (m *Ideogram4Transformer) Forward(x, text *tensor.Tensor, t float32, h, w int) (*tensor.Tensor, error) {
	c := m.Cfg
	if x.Rank() != 3 || x.Dim(0) != 1 || x.Dim(1) != h*w || x.Dim(2) != c.InChannels {
		return nil, fmt.Errorf("ideogram4: latents %v, want (1, %d, %d)", x.Shape(), h*w, c.InChannels)
	}
	dev, L := x.Device(), 0
	if text != nil {
		L = text.Dim(1)
	}
	ada, err := m.conditioning(t, dev)
	if err != nil {
		return nil, err
	}
	u, err := m.InputProj.Forward(x)
	if err != nil {
		return nil, err
	}
	if u, err = ops.Add(u, m.ImgEmb); err != nil {
		return nil, err
	}
	if text != nil {
		if u, err = ops.Concat([]*tensor.Tensor{text, u}, 1); err != nil {
			return nil, err
		}
	}
	if err := m.rope(L, h, w, dev); err != nil {
		return nil, err
	}
	run := func(i int, b *ideogram4Block) error {
		if u, err = b.forward(u, ada, m.ones, m.ropeCos, m.ropeSin, c.HeadDim); err != nil {
			return fmt.Errorf("ideogram4: block %d: %w", i, err)
		}
		return nil
	}
	if m.stream != nil {
		if err := m.stream.cache.Each(seq(c.NumLayers), run); err != nil {
			return nil, err
		}
	}
	for i, b := range m.Blocks {
		if err := run(i, b); err != nil {
			return nil, err
		}
	}
	if L > 0 {
		if u, err = narrowContig(u, 1, L, h*w); err != nil {
			return nil, err
		}
	}
	// final_layer: linear(LayerNorm(u) · (1 + adaln_modulation(silu(ada)))).
	sa, err := ops.SiLU(ada)
	if err != nil {
		return nil, err
	}
	scale, err := m.FinalMod.Forward(sa)
	if err != nil {
		return nil, err
	}
	if scale, err = ops.Add(scale, m.one); err != nil {
		return nil, err
	}
	if u, err = ops.LayerNorm(u, m.ones, m.zeros, 1e-6); err != nil {
		return nil, err
	}
	if u, err = ops.Mul(u, scale); err != nil {
		return nil, err
	}
	return m.FinalLinear.Forward(u)
}

// forward runs the block on u (1, S, D) with the adaLN input ada (1, 1, AdaLNDim).
func (b *ideogram4Block) forward(u, ada, ones, cos, sin *tensor.Tensor, Dh int) (*tensor.Tensor, error) {
	mod, err := b.AdaLN.Forward(ada) // (1, 1, 4D): scale, gate of the attention, then of the MLP
	if err != nil {
		return nil, err
	}
	D := mod.Dim(2) / 4
	var md [4]*tensor.Tensor
	for i := range md {
		if md[i], err = narrowContig(mod, 2, i*D, D); err != nil {
			return nil, err
		}
		if i%2 == 0 {
			md[i], err = ops.Add(md[i], ones)
		} else {
			md[i], err = ops.Tanh(md[i])
		}
		if err != nil {
			return nil, err
		}
	}
	n, err := normScaled(b.AttnNorm1, u, md[0])
	if err != nil {
		return nil, err
	}
	if n, err = b.attend(n, cos, sin, Dh); err != nil {
		return nil, err
	}
	if n, err = b.AttnNorm2.Forward(n); err != nil {
		return nil, err
	}
	if u, err = gateAdd(u, md[1], n); err != nil {
		return nil, err
	}
	if n, err = normScaled(b.FFNNorm1, u, md[2]); err != nil {
		return nil, err
	}
	if n, err = b.ff(n); err != nil {
		return nil, err
	}
	if n, err = b.FFNNorm2.Forward(n); err != nil {
		return nil, err
	}
	return gateAdd(u, md[3], n)
}

// attend is Ideogram4Attention on x (1, S, D), already normed and scaled.
func (b *ideogram4Block) attend(x, cos, sin *tensor.Tensor, Dh int) (*tensor.Tensor, error) {
	B, S := x.Dim(0), x.Dim(1)
	xr, err := b.Q.Mixed16Input(x) // 16-bit compute: round x once for all three
	if err != nil {
		return nil, err
	}
	heads := func(l *nn.Linear, n *nn.RMSNorm) (*tensor.Tensor, error) {
		y, err := forwardShared(l, x, xr)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(B, S, l.OutFeatures()/Dh, Dh); err != nil || n == nil {
			return y, err
		}
		if y, err = n.Forward(y); err != nil {
			return nil, err
		}
		return rotateHalfLast(y, cos, sin)
	}
	q, err := heads(b.Q, b.NormQ)
	if err != nil {
		return nil, err
	}
	k, err := heads(b.K, b.NormK)
	if err != nil {
		return nil, err
	}
	v, err := heads(b.V, nil)
	if err != nil {
		return nil, err
	}
	a, err := attendRotated(q, k, v, b.Out.Mixed16)
	if err != nil {
		return nil, err
	}
	return b.Out.Forward(a)
}

// ideogram4FFTokens is how many tokens of a longer sequence the SwiGLU,
// 12288 wide, takes at once.
var ideogram4FFTokens = 4096

// ff is the SwiGLU w2(silu(w1(x)) · w3(x)), in pieces along the tokens
// when there are many.
func (b *ideogram4Block) ff(x *tensor.Tensor) (*tensor.Tensor, error) {
	S := x.Dim(1)
	if S <= ideogram4FFTokens || x.Dim(0) != 1 {
		return b.ffAll(x)
	}
	var parts []*tensor.Tensor
	for s := 0; s < S; s += ideogram4FFTokens {
		p, err := narrowContig(x, 1, s, min(ideogram4FFTokens, S-s))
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

func (b *ideogram4Block) ffAll(x *tensor.Tensor) (*tensor.Tensor, error) {
	xr, err := b.W1.Mixed16Input(x)
	if err != nil {
		return nil, err
	}
	g, err := forwardShared(b.W1, x, xr)
	if err != nil {
		return nil, err
	}
	u, err := forwardShared(b.W3, x, xr)
	if err != nil {
		return nil, err
	}
	if xr != nil && b.W2.Mixed16 && b.W2.W.DType() == dtype.BF16 {
		h, err := ops.SiLUMulBF16(g, u)
		if err != nil {
			return nil, err
		}
		return b.W2.ForwardMixed16(h)
	}
	if g, err = ops.SiLU(g); err != nil {
		return nil, err
	}
	if g, err = ops.Mul(g, u); err != nil {
		return nil, err
	}
	return b.W2.Forward(g)
}

// Ideogram4RoPEAxes returns, per rotary frequency of a head of headDim,
// the position axis it reads (0: t, 1: h, 2: w): Ideogram4MRoPE's
// interleave, h at indices 1 mod 3 and w at 2 mod 3 below 3 · section.
func Ideogram4RoPEAxes(headDim int, section []int) []int {
	nf := headDim / 2
	axis := make([]int, nf)
	for j := range nf {
		switch {
		case j%3 == 1 && j < section[1]*3:
			axis[j] = 1
		case j%3 == 2 && j < section[2]*3:
			axis[j] = 2
		}
	}
	return axis
}

// ideogram4InvFreq is 1 / θ^(2j/Dh) as torch computes it in F32.
func ideogram4InvFreq(theta float64, headDim int) []float32 {
	inv := make([]float32, headDim/2)
	for j := range inv {
		e := float32(float32(2*j) / float32(headDim))
		p := float32(math.Pow(theta, float64(e)))
		inv[j] = float32(1 / p)
	}
	return inv
}

// rope builds the rotary tables (1, S, 1, Dh) of L text tokens at
// positions (i, i, i) and the image tokens at offset + (0, row, col); the
// last layout's are kept. Angles are F32 products, as the reference
// computes them with autocast off (the offset needs F32).
func (m *Ideogram4Transformer) rope(L, h, w int, dev device.Device) error {
	if m.ropeCos != nil && m.ropeL == L && m.ropeH == h && m.ropeW == w && m.ropeCos.Device().SameAs(dev) {
		return nil
	}
	c := m.Cfg
	Dh, nf := c.HeadDim, c.HeadDim/2
	inv, axis := ideogram4InvFreq(c.RopeTheta, Dh), Ideogram4RoPEAxes(Dh, c.MRopeSection)
	S := L + h*w
	cs, sn := make([]float32, S*Dh), make([]float32, S*Dh)
	for s := range S {
		var pos [3]float32
		if s < L {
			pos = [3]float32{float32(s), float32(s), float32(s)}
		} else {
			i := s - L
			pos = [3]float32{Ideogram4ImagePositionOffset, float32(Ideogram4ImagePositionOffset + i/w), float32(Ideogram4ImagePositionOffset + i%w)}
		}
		for j := range nf {
			a := float64(float32(pos[axis[j]] * inv[j]))
			co, si := float32(math.Cos(a)), float32(math.Sin(a))
			cs[s*Dh+j], cs[s*Dh+nf+j] = co, co
			sn[s*Dh+j], sn[s*Dh+nf+j] = si, si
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
	m.ropeL, m.ropeH, m.ropeW, m.ropeCos, m.ropeSin = L, h, w, cos, sin
	return nil
}

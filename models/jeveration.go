// Jeveration image decisions. Architecture adapted from Carol-lyh/Jeveration
// (Apache-2.0); see docs/design/jeveration.md for provenance and validation.
package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// JeverationWeights uses upstream parameter names. Linear matrices may be
// F16/BF16 storage with F32 activations on CPU (AVX2/FMA) and WebGPU.
type JeverationWeights map[string]*tensor.Tensor

// jevGraph accumulates the first tensor error; its helpers stop dispatching
// after failure. No partially computed tensor escapes a public entry point.
type jevGraph struct {
	w     JeverationWeights
	err   error
	plain map[jevNormKey][2]*tensor.Tensor // no-affine LayerNorm gamma/beta, per width and dtype
}

type jevNormKey struct {
	n  int
	dt dtype.DType
}

func (g *jevGraph) get(n string) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	t := g.w[n]
	if t == nil {
		g.err = fmt.Errorf("jeveration: missing %s", n)
	}
	return t
}
func (g *jevGraph) take(t *tensor.Tensor, e error) *tensor.Tensor {
	if g.err == nil {
		g.err = e
	}
	return t
}
func (g *jevGraph) add(a, b *tensor.Tensor) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	return g.take(ops.Add(a, b))
}
func (g *jevGraph) mul(a, b *tensor.Tensor) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	return g.take(ops.Mul(a, b))
}
func (g *jevGraph) affine(a *tensor.Tensor, s, b float64) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	return g.take(ops.Affine(a, s, b))
}
func (g *jevGraph) reshape(a *tensor.Tensor, d ...int) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	return g.take(a.Reshape(d...))
}
func (g *jevGraph) perm(a *tensor.Tensor, d ...int) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	a = g.take(a.Permute(d...))
	if g.err != nil {
		return nil
	}
	return g.take(a.Contiguous())
}
func (g *jevGraph) narrow(a *tensor.Tensor, dim, start, n int) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	a = g.take(a.Narrow(dim, start, n))
	if g.err != nil {
		return nil
	}
	return g.take(a.Contiguous())
}
func (g *jevGraph) cat(dim int, ts ...*tensor.Tensor) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	return g.take(ops.Concat(ts, dim))
}
func (g *jevGraph) act(a *tensor.Tensor, kind string) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	switch kind {
	case "silu":
		return g.take(ops.SiLU(a))
	case "tanh_gelu":
		return g.take(ops.Gelu(a))
	case "quick_gelu":
		s := g.take(ops.Affine(a, 1.702, 0))
		if g.err != nil {
			return nil
		}
		s = g.take(ops.Sigmoid(s))
		return g.mul(a, s)
	default:
		return g.take(ops.GeluErf(a))
	}
}
func (g *jevGraph) linear(x *tensor.Tensor, p string) *tensor.Tensor {
	w := g.get(p + ".weight")
	if g.err != nil {
		return nil
	}
	l, err := nn.NewLinearTied(w, false, w.Device())
	if err != nil {
		g.err = err
		return nil
	}
	l.B = g.w[p+".bias"]
	return g.take(l.Forward(x))
}
func (g *jevGraph) norm(x *tensor.Tensor, p string, eps float64) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	var gamma, beta *tensor.Tensor
	if p == "" {
		k := jevNormKey{x.Dim(-1), x.DType()}
		gb, ok := g.plain[k]
		if !ok {
			gb[0] = g.take(tensor.Ones(k.dt, []int{k.n}, x.Device()))
			gb[1] = g.take(tensor.Zeros(k.dt, []int{k.n}, x.Device()))
			if g.err != nil {
				return nil
			}
			if g.plain == nil {
				g.plain = map[jevNormKey][2]*tensor.Tensor{}
			}
			g.plain[k] = gb
		}
		gamma, beta = gb[0], gb[1]
	} else {
		gamma = g.get(p + ".weight")
		beta = g.get(p + ".bias")
	}
	if g.err != nil {
		return nil
	}
	return g.take(ops.LayerNorm(x, gamma, beta, eps))
}
func (g *jevGraph) mlp(x *tensor.Tensor, p, act string) *tensor.Tensor {
	return g.linear(g.act(g.linear(x, p+".0"), act), p+".2")
}
func (g *jevGraph) attention(qkv *tensor.Tensor, heads int, mask *tensor.Tensor) *tensor.Tensor {
	if g.err != nil {
		return nil
	}
	b, t, w := qkv.Dim(0), qkv.Dim(1), qkv.Dim(2)/3
	if w%heads != 0 {
		g.err = fmt.Errorf("jeveration: attention width %d not divisible by %d", w, heads)
		return nil
	}
	qs := make([]*tensor.Tensor, 3)
	for i := range qs {
		qs[i] = g.perm(g.reshape(g.narrow(qkv, 2, i*w, w), b, t, heads, w/heads), 0, 2, 1, 3)
	}
	if g.err != nil {
		return nil
	}
	o := g.take(nn.SDPA(qs[0], qs[1], qs[2], mask))
	return g.reshape(g.perm(o, 0, 2, 1, 3), b, t, w)
}
func (g *jevGraph) mod(x, shift, scale *tensor.Tensor) *tensor.Tensor {
	return g.add(g.mul(x, g.affine(scale, 1, 1)), shift)
}

// JeverationSinusoid is the upstream sin-then-cos time embedding (no 2*pi).
func JeverationSinusoid(t float32, dim int) []float32 {
	v := make([]float32, dim)
	for i := range dim / 2 {
		a := float64(t) * math.Exp(-math.Log(10000)*float64(i)/float64(dim/2))
		v[i] = float32(math.Sin(a))
		v[i+dim/2] = float32(math.Cos(a))
	}
	return v
}

// JeverationHead predicts all code logits jointly from backbone decisions.
// The number of blocks/heads is configurable for reference and backend tests.
func JeverationHead(w JeverationWeights, h, state, cond *tensor.Tensor, depth, heads int) (*tensor.Tensor, error) {
	if h == nil || state == nil || cond == nil || h.Rank() != 3 || state.Rank() != 3 || cond.Rank() != 2 || depth < 0 || heads < 1 {
		return nil, fmt.Errorf("jeveration: invalid head inputs")
	}
	g := &jevGraph{w: w}
	x := g.add(g.add(g.linear(h, "head.inp"), g.linear(state, "head.zin")), g.get("head.pos"))
	c := g.act(cond, "silu")
	if g.err != nil {
		return nil, g.err
	}
	b, n, width := x.Dim(0), x.Dim(1), x.Dim(2)
	for i := range depth {
		p := fmt.Sprintf("head.blocks.%d", i)
		a := g.reshape(g.linear(c, p+".ada"), b, 1, 6*width)
		parts := make([]*tensor.Tensor, 6)
		for j := range parts {
			parts[j] = g.narrow(a, 2, j*width, width)
		}
		z := g.mod(g.norm(x, "", 1e-6), parts[0], parts[1])
		z = g.linear(g.attention(g.linear(z, p+".qkv"), heads, nil), p+".proj")
		x = g.add(x, g.mul(parts[2], z))
		z = g.mod(g.norm(x, "", 1e-6), parts[3], parts[4])
		x = g.add(x, g.mul(parts[5], g.mlp(z, p+".mlp", "tanh_gelu")))
	}
	a := g.reshape(g.linear(c, "head.ada_f"), b, 1, 2*width)
	u := g.mod(g.norm(x, "", 1e-6), g.narrow(a, 2, 0, width), g.narrow(a, 2, width, width))
	proj := g.linear(u, "head.out")
	out := g.add(g.linear(proj, "code_head"), g.linear(u, "code_wide"))
	_ = n
	return out, g.err
}

// JeverationHeadHeads is upstream config.HEAD_HEADS; it cannot be read from
// weight shapes (the depth can, see jevCount).
const JeverationHeadHeads = 16

// jevCount counts consecutive prefix.N.suffix entries from N = 0.
func jevCount(w JeverationWeights, prefix, suffix string) int {
	n := 0
	for w[fmt.Sprintf("%s.%d.%s", prefix, n, suffix)] != nil {
		n++
	}
	return n
}

// JeverationRandomState draws masked/uniform-code positions plus Gaussian
// noise. Seeds are reproducible within Go, not bit-identical to torch RNG.
func JeverationRandomState(codebook, mask []float32, n, dim int, seed uint64) ([]float32, float32, error) {
	if dim < 1 || n < 1 || len(mask) != dim || len(codebook) == 0 || len(codebook)%dim != 0 {
		return nil, 0, fmt.Errorf("jeveration: invalid codebook/state dimensions")
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	out := make([]float32, n*dim)
	masked := 0
	for i := range n {
		m := rng.Float64() < .6
		row := rng.IntN(len(codebook) / dim)
		if m {
			masked++
		}
		for c := range dim {
			v := codebook[row*dim+c]
			if m {
				v = mask[c]
			}
			out[i*dim+c] = float32(math.Sqrt(.99)*float64(v) + .1*rng.NormFloat64())
		}
	}
	return out, float32(masked) / float32(n), nil
}

// JeverationDecide combines the random state, Qwen backbone and image head.
func JeverationDecide(m *Qwen35, w JeverationWeights, ids []int64, state []float32, t float32) (*tensor.Tensor, error) {
	zp, zin := w["z_pos"], w["z_in.weight"]
	if zp == nil || zin == nil || zp.Rank() != 2 || zin.Rank() != 2 {
		return nil, fmt.Errorf("jeveration: missing z_pos / z_in")
	}
	n, d := zp.Dim(0), zin.Dim(1) // decision tokens (codes), code width
	if len(ids) == 0 || len(state) != n*d {
		return nil, fmt.Errorf("jeveration: need prompt IDs and a %dx%d random state", n, d)
	}
	dev := zp.Device()
	g := &jevGraph{w: w}
	tk := g.take(tensor.New(ids, []int{1, len(ids)}, dev))
	var emb *tensor.Tensor
	if g.err == nil {
		emb = g.take(m.TokenEmb.Forward(tk))
	}
	z := g.take(tensor.New(state, []int{1, n, d}, dev))
	timeInput := func(v float32) *tensor.Tensor {
		return g.take(tensor.New(JeverationSinusoid(v, 256), []int{1, 256}, dev))
	}
	tc := g.add(g.mlp(timeInput(t), "t_mlp.net", "silu"), g.mlp(timeInput(0), "h_mlp.net", "silu"))
	tail := g.add(g.add(g.linear(z, "z_in"), g.get("z_pos")), g.reshape(tc, 1, 1, m.Cfg.HiddenSize))
	cv := append(JeverationSinusoid(t, 256), JeverationSinusoid(0, 256)...)
	cv = append(cv, JeverationSinusoid(0, 256)...)
	cv = append(cv, JeverationSinusoid(0, 256)...)
	cv = append(cv, JeverationSinusoid(1, 256)...)
	c := g.mlp(g.take(tensor.New(cv, []int{1, 1280}, dev)), "cond.net", "silu")
	x := g.cat(1, emb, tail)
	if g.err != nil {
		return nil, g.err
	}
	h, err := m.JeverationHidden(x, n)
	if err != nil {
		return nil, err
	}
	h = g.narrow(h, 1, len(ids), n)
	if g.err != nil {
		return nil, g.err
	}
	return JeverationHead(w, h, z, c, jevCount(w, "head.blocks", "ada.weight"), JeverationHeadHeads)
}

// JeverationDecoderConfig sizes the TA-TiTok pixel decoder.
type JeverationDecoderConfig struct {
	Depth, Heads int // transformer layers and attention heads
	Grid, Patch  int // output is (Grid*Patch)^2 pixels
}

// titokDecoderSizes is TiTok's vit_dec_model_size table: width, layers, heads.
var titokDecoderSizes = map[string][3]int{"small": {512, 8, 8}, "base": {768, 12, 12}, "large": {1024, 24, 16}}

// ParseTiTokDecoderConfig reads the decoder layout from TA-TiTok's
// config.json. imageSize overrides dataset.preprocessing.crop_size, as
// upstream Jeveration does (config.IMAGE_SIZE = 512); 0 keeps the file's.
func ParseTiTokDecoderConfig(raw []byte, imageSize int) (JeverationDecoderConfig, error) {
	var c struct {
		Model struct {
			VQ struct {
				Size   string `json:"vit_dec_model_size"`
				Patch  int    `json:"vit_dec_patch_size"`
				Legacy *bool  `json:"is_legacy"`
			} `json:"vq_model"`
		} `json:"model"`
		Dataset struct {
			Pre struct {
				Crop int `json:"crop_size"`
			} `json:"preprocessing"`
		} `json:"dataset"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return JeverationDecoderConfig{}, fmt.Errorf("tatitok config: %w", err)
	}
	vq := c.Model.VQ
	size, ok := titokDecoderSizes[vq.Size]
	if !ok {
		return JeverationDecoderConfig{}, fmt.Errorf("tatitok config: unknown vit_dec_model_size %q", vq.Size)
	}
	if vq.Legacy == nil || *vq.Legacy {
		return JeverationDecoderConfig{}, fmt.Errorf("tatitok config: legacy decoder unsupported")
	}
	if imageSize == 0 {
		imageSize = c.Dataset.Pre.Crop
	}
	if vq.Patch < 1 || imageSize < vq.Patch || imageSize%vq.Patch != 0 {
		return JeverationDecoderConfig{}, fmt.Errorf("tatitok config: image %d not a multiple of patch %d", imageSize, vq.Patch)
	}
	return JeverationDecoderConfig{Depth: size[1], Heads: size[2], Grid: imageSize / vq.Patch, Patch: vq.Patch}, nil
}

// JeverationDecoder runs the non-legacy TA-TiTok RGB decoder. Code vectors
// are (1,N,C), text guidance (1,77,768); output is (1,3,Grid*Patch,Grid*Patch).
// The width comes from the weights.
func JeverationDecoder(w JeverationWeights, z, text *tensor.Tensor, cfg JeverationDecoderConfig) (*tensor.Tensor, error) {
	depth, heads, grid, patch := cfg.Depth, cfg.Heads, cfg.Grid, cfg.Patch
	if z == nil || text == nil || z.Rank() != 3 || text.Rank() != 3 || z.Dim(0) != 1 || text.Dim(0) != 1 || grid < 1 || patch < 1 || heads < 1 {
		return nil, fmt.Errorf("jeveration: invalid decoder inputs")
	}
	if n := jevCount(w, "transformer", "ln_1.weight"); n != depth {
		return nil, fmt.Errorf("jeveration: decoder config has %d layers, weights %d", depth, n)
	}
	g := &jevGraph{w: w}
	x := g.add(g.linear(z, "decoder_embed"), g.get("latent_token_positional_embedding"))
	pos := g.get("positional_embedding")
	mask := g.get("mask_token")
	cls := g.get("class_embedding")
	if g.err != nil {
		return nil, g.err
	}
	width := pos.Dim(1)
	if pos.Dim(0) != grid*grid+1 {
		return nil, fmt.Errorf("jeveration: decoder grid %d does not match positional embedding %v", grid, pos.Shape())
	}
	mask = g.take(mask.Expand(1, grid*grid, width))
	cls = g.reshape(cls, 1, 1, width)
	q := g.add(g.cat(1, cls, mask), pos)
	tg := g.add(g.linear(text, "text_guidance_proj"), g.get("text_guidance_positional_embedding"))
	x = g.norm(g.cat(1, q, x, tg), "ln_pre", 1e-5)
	for i := range depth {
		p := fmt.Sprintf("transformer.%d", i)
		h := g.norm(x, p+".ln_1", 1e-5)
		qkv := g.linear(h, p+".attn.in_proj")
		x = g.add(x, g.linear(g.attention(qkv, heads, nil), p+".attn.out_proj"))
		h = g.norm(x, p+".ln_2", 1e-5)
		x = g.add(x, g.linear(g.act(g.linear(h, p+".mlp.c_fc"), "gelu"), p+".mlp.c_proj"))
	}
	x = g.norm(g.narrow(x, 1, 1, grid*grid), "ln_post", 1e-5)
	x = g.perm(g.reshape(x, 1, grid, grid, width), 0, 3, 1, 2)
	fw, fb := g.get("ffn.0.weight"), g.get("ffn.0.bias")
	if g.err != nil {
		return nil, g.err
	}
	if fw.Dim(0) != patch*patch*3 {
		return nil, fmt.Errorf("jeveration: legacy decoder unsupported")
	}
	if fw.DType() != dtype.F32 {
		fw = g.take(ops.Cast(fw, dtype.F32))
	}
	if g.err != nil {
		return nil, g.err
	}
	x = g.take(ops.Conv2d(x, fw, fb, [2]int{1, 1}, [2]int{}))
	x = g.reshape(x, 1, patch, patch, 3, grid, grid)
	x = g.reshape(g.perm(x, 0, 3, 4, 1, 5, 2), 1, 3, grid*patch, grid*patch)
	cw, cb := g.get("conv_out.weight"), g.get("conv_out.bias")
	if g.err != nil {
		return nil, g.err
	}
	if cw.DType() != dtype.F32 {
		cw = g.take(ops.Cast(cw, dtype.F32))
	}
	if g.err != nil {
		return nil, g.err
	}
	x = g.take(ops.Conv2d(x, cw, cb, [2]int{1, 1}, [2]int{1, 1}))
	return x, g.err
}

// JeverationCLIPHeadWidth is OpenCLIP's text-tower head width (heads =
// width / 64); the head count is not recoverable from weight shapes.
const JeverationCLIPHeadWidth = 64

// JeverationCLIP runs OpenCLIP's causal QuickGELU text tower and retains all
// context-length token states, including zero-padding positions (no pooled
// projection). Width, layers and context length come from the weights.
func JeverationCLIP(w JeverationWeights, ids []int64, dev device.Device) (*tensor.Tensor, error) {
	g := &jevGraph{w: w}
	tab, pe := g.get("token_embedding.weight"), g.get("positional_embedding")
	if g.err != nil {
		return nil, g.err
	}
	ctxLen, width, layers := pe.Dim(0), tab.Dim(1), jevCount(w, "transformer.resblocks", "ln_1.weight")
	if len(ids) != ctxLen || width%JeverationCLIPHeadWidth != 0 || layers == 0 {
		return nil, fmt.Errorf("jeveration CLIP: want %d tokens, width %d, %d layers", ctxLen, width, layers)
	}
	heads := width / JeverationCLIPHeadWidth
	tk := g.take(tensor.New(ids, []int{ctxLen}, dev))
	x := g.take(ops.IndexSelect(tab, tk))
	if g.err == nil && x.DType() != dtype.F32 {
		x = g.take(ops.Cast(x, dtype.F32))
	}
	x = g.reshape(g.add(x, pe), 1, ctxLen, width)
	md := make([]float32, ctxLen*ctxLen)
	for i := range ctxLen {
		for j := i + 1; j < ctxLen; j++ {
			md[i*ctxLen+j] = float32(math.Inf(-1))
		}
	}
	mask := g.take(tensor.New(md, []int{ctxLen, ctxLen}, dev))
	for i := range layers {
		p := fmt.Sprintf("transformer.resblocks.%d", i)
		h := g.norm(x, p+".ln_1", 1e-5)
		x = g.add(x, g.linear(g.attention(g.linear(h, p+".attn.in_proj"), heads, mask), p+".attn.out_proj"))
		h = g.norm(x, p+".ln_2", 1e-5)
		x = g.add(x, g.linear(g.act(g.linear(h, p+".mlp.c_fc"), "quick_gelu"), p+".mlp.c_proj"))
	}
	x = g.norm(x, "ln_final", 1e-5)
	return x, g.err
}

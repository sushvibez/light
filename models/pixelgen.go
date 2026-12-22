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

// PixelGen is the denoiser of PixelGen (Zehong-Ma/PixelGen, "Improving
// Pixel Diffusion with Perceptual Loss"): a JiT ("just image transformer")
// that works on pixels directly, no VAE. Given a noisy image x at flow time
// t (0 = noise, 1 = image) it predicts the clean image.
//
// Two variants:
//   - class to image (JiT, PixelGen-XL/16): adaLN-modulated blocks with
//     QK-norm, 2-D axial RoPE, SwiGLU; from block InContextStart on, InContextLen
//     copies of the class embedding are prepended as in-context tokens.
//   - text to image (JiT_T2I, PixelGen-XXL/16-T2I): the text features
//     (Qwen3 last hidden states, padded to TextMaxLen) are refined by a few
//     modulated self-attention blocks, then every image block attends to the
//     image and text keys together (RoPE on the image tokens only).
type PixelGen struct {
	Cfg PixelGenConfig
	// Text is true for the text-to-image model.
	Text bool

	dev  device.Device
	bf16 bool

	tMLP   [2]*nn.Linear
	yTable []float32 // (NumClasses+1, D): class embeddings, the last the null class
	icPos  *tensor.Tensor
	patch1 *nn.Linear // patch embedding (conv as a linear over c, ky, kx)
	patch2 *nn.Linear // bottleneck projection, nil without
	pos    *tensor.Tensor
	blocks []*pixelGenBlock
	refine []*pixelGenBlock
	yProj  *nn.Linear
	yNorm  *tensor.Tensor
	yPos   *tensor.Tensor
	normF  *tensor.Tensor
	modF   *nn.Linear
	out    *nn.Linear

	ones, zeros *tensor.Tensor
	rope        [2]*tensor.Tensor // image tokens
	ropeIC      [2]*tensor.Tensor // in-context tokens then image tokens
}

// PixelGenConfig is the transformer's config.json (BiliSakura's diffusers
// export: JiTTransformer2DModel / JiTTransformer2DT2IModel).
type PixelGenConfig struct {
	Class          string  `json:"_class_name"`
	SampleSize     int     `json:"sample_size"`
	PatchSize      int     `json:"patch_size"`
	InChannels     int     `json:"in_channels"`
	HiddenSize     int     `json:"hidden_size"`
	NumLayers      int     `json:"num_layers"`
	NumHeads       int     `json:"num_attention_heads"`
	MLPRatio       float64 `json:"mlp_ratio"`
	NumClasses     int     `json:"num_classes"`
	BottleneckDim  int     `json:"bottleneck_dim"`
	UseBottleneck  *bool   `json:"use_bottleneck"`
	InContextLen   int     `json:"in_context_len"`
	InContextStart int     `json:"in_context_start"`
	NormEps        float64 `json:"norm_eps"`
	NumTextLayers  int     `json:"num_text_layers"`
	TextEmbedDim   int     `json:"text_embed_dim"`
	TextMaxLen     int     `json:"text_max_length"`
}

type pixelGenBlock struct {
	n1, n2, qn, kn *tensor.Tensor
	qkv, kvY, proj *nn.Linear // kvY: the text keys and values (T2I image blocks)
	w12, w3, mod   *nn.Linear
}

const pixelGenEps = 1e-6

// pixelGenKey maps PixelGen's own checkpoint names (ema_denoiser.*,
// adaLN_modulation.1, final_layer.*) and the diffusers export's to one
// naming: the diffusers one.
func pixelGenKey(k string, text bool) string {
	for _, p := range []string{"ema_denoiser.", "denoiser.", "net.", "transformer."} {
		if strings.HasPrefix(k, p) {
			k = k[len(p):]
			break
		}
	}
	k = strings.ReplaceAll(k, ".adaLN_modulation.1.", ".adaLN_modulation.")
	k = strings.ReplaceAll(k, ".adaLN_modulation.0.", ".adaLN_modulation.")
	if !text {
		k = strings.Replace(k, "final_layer.norm_final", "norm_final", 1)
		k = strings.Replace(k, "final_layer.linear", "linear_final", 1)
		k = strings.Replace(k, "final_layer.adaLN_modulation", "adaLN_modulation_final", 1)
	}
	return k
}

// LoadPixelGen loads a PixelGen transformer folder (config.json and
// safetensors, F32 compute) onto dev.
func LoadPixelGen(dir string, dev device.Device) (*PixelGen, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg := PixelGenConfig{InChannels: 3, MLPRatio: 4, NumClasses: 1000, NormEps: pixelGenEps}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("pixelgen config: %w", err)
	}
	files, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil || len(files) == 0 {
		return nil, fmt.Errorf("pixelgen: no safetensors in %s", dir)
	}
	hf, _, err := safetensors.LoadFiles(files, device.CPU())
	if err != nil {
		return nil, err
	}
	text := cfg.Class == "JiTTransformer2DT2IModel" || cfg.NumTextLayers > 0
	if _, ok := hf["text_refine_blocks.0.norm1.weight"]; ok {
		text = true
	}
	w := make(map[string]*tensor.Tensor, len(hf))
	for k, v := range hf {
		w[pixelGenKey(k, text)] = v
	}
	return newPixelGen(cfg, text, w, dev)
}

func newPixelGen(cfg PixelGenConfig, text bool, hf map[string]*tensor.Tensor, dev device.Device) (*PixelGen, error) {
	D, H, p := cfg.HiddenSize, cfg.NumHeads, cfg.PatchSize
	if D == 0 || H == 0 || p == 0 || cfg.SampleSize%p != 0 || D%H != 0 || (D/H)%4 != 0 {
		return nil, fmt.Errorf("pixelgen: hidden %d, heads %d, patch %d, sample %d", D, H, p, cfg.SampleSize)
	}
	m := &PixelGen{Cfg: cfg, Text: text, dev: dev}
	l := &idolLoader{hf: hf, dev: dev}
	// Patch embeddings are convolutions with kernel = stride: linears over
	// each patch's (c, ky, kx) values.
	flat := func(name string) {
		if t, ok := hf[name]; ok && t.Rank() == 4 {
			r, err := t.Reshape(t.Dim(0), t.Dim(1)*t.Dim(2)*t.Dim(3))
			if err != nil {
				l.err = err
				return
			}
			hf[name] = r
		}
	}
	flat("x_embedder.proj1.weight")
	flat("x_embedder.proj2.weight")
	m.tMLP = [2]*nn.Linear{l.linear("t_embedder.mlp.0"), l.linear("t_embedder.mlp.2")}
	m.patch1 = l.linear("x_embedder.proj1")
	if _, ok := hf["x_embedder.proj2.weight"]; ok {
		m.patch2 = l.linear("x_embedder.proj2")
	}
	n := (cfg.SampleSize / p) * (cfg.SampleSize / p)
	if _, ok := hf["pos_embed"]; ok {
		m.pos = l.param("pos_embed")
	} else {
		pe := pixelGenSinCos(D, cfg.SampleSize/p)
		var err error
		if m.pos, err = tensor.New(pe, []int{1, n, D}, dev); err != nil {
			return nil, err
		}
	}
	block := func(pfx string, cross bool) *pixelGenBlock {
		b := &pixelGenBlock{n1: l.param(pfx + "norm1.weight"), n2: l.param(pfx + "norm2.weight"),
			qn: l.param(pfx + "attn.q_norm.weight"), kn: l.param(pfx + "attn.k_norm.weight"),
			proj: l.linear(pfx + "attn.proj"), w12: l.linear(pfx + "mlp.w12"), w3: l.linear(pfx + "mlp.w3"),
			mod: l.linear(pfx + "adaLN_modulation")}
		if cross {
			b.qkv, b.kvY = l.linear(pfx+"attn.qkv_x"), l.linear(pfx+"attn.kv_y")
		} else {
			b.qkv = l.linear(pfx + "attn.qkv")
		}
		return b
	}
	for i := range cfg.NumLayers {
		m.blocks = append(m.blocks, block(fmt.Sprintf("blocks.%d.", i), text))
	}
	if text {
		for i := range cfg.NumTextLayers {
			m.refine = append(m.refine, block(fmt.Sprintf("text_refine_blocks.%d.", i), false))
		}
		m.yProj, m.yNorm, m.yPos = l.linear("y_embedder.proj"), l.param("y_embedder.norm.weight"), l.param("y_pos_embedding")
		m.out = l.linear("final_layer.linear")
	} else {
		m.yTable = l.host("y_embedder.embedding_table.weight")
		if cfg.InContextLen > 0 {
			m.icPos = l.param("in_context_posemb")
		}
		m.normF, m.modF, m.out = l.param("norm_final.weight"), l.linear("adaLN_modulation_final"), l.linear("linear_final")
	}
	if l.err != nil {
		return nil, fmt.Errorf("pixelgen: %w", l.err)
	}
	if text {
		if m.yPos.Dim(1) != cfg.TextMaxLen && cfg.TextMaxLen != 0 {
			return nil, fmt.Errorf("pixelgen: y_pos_embedding %v, text_max_length %d", m.yPos.Shape(), cfg.TextMaxLen)
		}
		m.Cfg.TextMaxLen, m.Cfg.TextEmbedDim = m.yPos.Dim(1), m.yProj.InFeatures()
	} else if len(m.yTable)%D != 0 {
		return nil, fmt.Errorf("pixelgen: class table of %d values", len(m.yTable))
	} else {
		m.Cfg.NumClasses = len(m.yTable)/D - 1
	}
	var err error
	if m.ones, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	if m.zeros, err = tensor.Zeros(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	g := cfg.SampleSize / p
	if text {
		m.rope, err = pixelGenRopeT2I(D/H, g, g, dev)
	} else {
		if m.rope, err = pixelGenRopeC2I(D/H, g, 0, dev); err == nil && cfg.InContextLen > 0 {
			m.ropeIC, err = pixelGenRopeC2I(D/H, g, cfg.InContextLen, dev)
		}
	}
	return m, err
}

// Use16 stores the linear weights at BF16 (F32 accumulation, the
// activations rounded to BF16 for the GEMM on CUDA): half the memory, as
// PixelGen runs in bf16-mixed. Norms, embeddings and the residual stream
// stay F32.
func (m *PixelGen) Use16() error {
	ls := []*nn.Linear{m.tMLP[0], m.tMLP[1], m.patch1, m.out}
	for _, l := range []*nn.Linear{m.patch2, m.modF, m.yProj} {
		if l != nil {
			ls = append(ls, l)
		}
	}
	for _, b := range append(append([]*pixelGenBlock(nil), m.blocks...), m.refine...) {
		ls = append(ls, b.qkv, b.proj, b.w12, b.w3, b.mod)
		if b.kvY != nil {
			ls = append(ls, b.kvY)
		}
	}
	for _, l := range ls {
		if l.W.DType() == dtype.BF16 {
			continue
		}
		w, err := ops.Cast(l.W, dtype.BF16)
		if err != nil {
			return err
		}
		l.W, l.Mixed16 = w, true
	}
	m.bf16 = true
	return nil
}

// pixelGenSinCos is the fixed 2-D sin-cos position embedding (MAE / DiT),
// (g·g, D): the first half encodes the column, the second the row.
func pixelGenSinCos(D, g int) []float32 {
	out := make([]float32, g*g*D)
	half := D / 2
	q := half / 2
	for r := range g {
		for c := range g {
			row := out[(r*g+c)*D:]
			for a, pos := range []float64{float64(c), float64(r)} {
				for i := range q {
					om := 1 / math.Pow(10000, float64(i)/float64(q))
					row[a*half+i] = float32(math.Sin(pos * om))
					row[a*half+q+i] = float32(math.Cos(pos * om))
				}
			}
		}
	}
	return out
}

// pixelGenRopeTables turns per-token angles (L, hd/2) of interleaved pairs into
// cos / sin tables (L, 1, hd): x·cos + swap(x)·sin with swap(a, b) = (b, a)
// and sin = (-s, s).
func pixelGenRopeTables(ang [][]float32, hd int, dev device.Device) ([2]*tensor.Tensor, error) {
	L := len(ang)
	cs, sn := make([]float32, L*hd), make([]float32, L*hd)
	for l, a := range ang {
		for j := range hd / 2 {
			c, s := float32(1), float32(0)
			if a != nil {
				c, s = float32(math.Cos(float64(a[j]))), float32(math.Sin(float64(a[j])))
			}
			cs[l*hd+2*j], cs[l*hd+2*j+1] = c, c
			sn[l*hd+2*j], sn[l*hd+2*j+1] = -s, s
		}
	}
	var out [2]*tensor.Tensor
	var err error
	if out[0], err = tensor.New(cs, []int{L, 1, hd}, dev); err != nil {
		return out, err
	}
	out[1], err = tensor.New(sn, []int{L, 1, hd}, dev)
	return out, err
}

// pixelGenRopeC2I is JiT's VisionRotaryEmbeddingFast: the first hd/4 pairs
// turn with the patch row, the rest with the column, frequencies
// 10000^(-2i / (hd/2)); ic leading tokens (in-context) do not turn.
func pixelGenRopeC2I(hd, g, ic int, dev device.Device) ([2]*tensor.Tensor, error) {
	dim := hd / 2
	nf := dim / 2
	freq := make([]float32, nf)
	for i := range nf {
		freq[i] = float32(1 / math.Pow(10000, float64(float32(2*i)/float32(dim))))
	}
	ang := make([][]float32, ic, ic+g*g)
	for r := range g {
		for c := range g {
			a := make([]float32, hd/2)
			tr := float32(r) / float32(g) * float32(g)
			tc := float32(c) / float32(g) * float32(g)
			for i := range nf {
				a[i], a[nf+i] = tr*freq[i], tc*freq[i]
			}
			ang = append(ang, a)
		}
	}
	return pixelGenRopeTables(ang, hd, dev)
}

// torchLinspace is torch.linspace in F32: the first half counts up from
// start, the second down from end.
func torchLinspace(start, end float32, n int) []float32 {
	out := make([]float32, n)
	if n == 1 {
		out[0] = start
		return out
	}
	step := (end - start) / float32(n-1)
	half := n / 2
	for i := range n {
		if i < half {
			out[i] = start + step*float32(i)
		} else {
			out[i] = end - step*float32(n-1-i)
		}
	}
	return out
}

// pixelGenRopeT2I is JiT_T2I's precompute_freqs_cis_ex2d (scale 1): pair
// 2i turns with x = linspace(0, h, w)[col], pair 2i+1 with
// y = linspace(0, w, h)[row], both at frequency 10000^(-4i / hd).
func pixelGenRopeT2I(hd, h, w int, dev device.Device) ([2]*tensor.Tensor, error) {
	nf := hd / 4
	freq := make([]float32, nf)
	for i := range nf {
		freq[i] = float32(1 / math.Pow(10000, float64(float32(4*i)/float32(hd))))
	}
	xs, ys := torchLinspace(0, float32(h), w), torchLinspace(0, float32(w), h)
	ang := make([][]float32, 0, h*w)
	for r := range h {
		for c := range w {
			a := make([]float32, hd/2)
			for i := range nf {
				a[2*i], a[2*i+1] = xs[c]*freq[i], ys[r]*freq[i]
			}
			ang = append(ang, a)
		}
	}
	return pixelGenRopeTables(ang, hd, dev)
}

// timeEmbed is the sinusoidal timestep embedding (cos then sin) through
// the two-layer MLP: (B, D). PixelGen's T2I model uses max period 10.
func (m *PixelGen) timeEmbed(o *iop, t []float32) *tensor.Tensor {
	const F = 256
	maxp := 10000.0
	if m.Text {
		maxp = 10
	}
	half := F / 2
	v := make([]float32, len(t)*F)
	for b, tv := range t {
		for i := range half {
			f := float32(math.Exp(-math.Log(maxp) * float64(float32(i)) / float64(half)))
			a := float64(tv * f)
			v[b*F+i], v[b*F+half+i] = float32(math.Cos(a)), float32(math.Sin(a))
		}
	}
	e := o.do(func() (*tensor.Tensor, error) { return tensor.New(v, []int{len(t), F}, m.dev) })
	return o.lin(m.tMLP[1], o.un(ops.SiLU, o.lin(m.tMLP[0], e)))
}

// patchify turns (B, C, H, W) into (B, h·w, C·p·p) rows of (c, ky, kx).
func (m *PixelGen) patchify(o *iop, x *tensor.Tensor) *tensor.Tensor {
	B, C, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	p := m.Cfg.PatchSize
	h, w := H/p, W/p
	return o.reshape(o.perm(o.reshape(x, B, C, h, p, w, p), 0, 2, 4, 1, 3, 5), B, h*w, C*p*p)
}

// Velocity-free forward pieces.

// ForwardClass runs the class-to-image model on x (B, 3, S, S) at times t
// (one per row, 0 = noise) for class labels (NumClasses is the null class)
// and returns the predicted clean image (B, 3, S, S).
func (m *PixelGen) ForwardClass(x *tensor.Tensor, t []float32, labels []int) (*tensor.Tensor, error) {
	if m.Text {
		return nil, fmt.Errorf("pixelgen: ForwardClass on the text-to-image model")
	}
	if err := m.checkInput(x, len(t)); err != nil {
		return nil, err
	}
	if len(labels) != len(t) {
		return nil, fmt.Errorf("pixelgen: %d labels for batch %d", len(labels), len(t))
	}
	D := m.Cfg.HiddenSize
	o := &iop{}
	yv := make([]float32, len(labels)*D)
	for b, c := range labels {
		if c < 0 || c > m.Cfg.NumClasses {
			return nil, fmt.Errorf("pixelgen: class %d out of range 0..%d", c, m.Cfg.NumClasses)
		}
		copy(yv[b*D:(b+1)*D], m.yTable[c*D:(c+1)*D])
	}
	B := len(t)
	y := o.do(func() (*tensor.Tensor, error) { return tensor.New(yv, []int{B, D}, m.dev) })
	c := o.add(m.timeEmbed(o, t), y)
	cs := o.un(ops.SiLU, c)
	h := m.embed(o, x)
	rope := m.rope
	for i, b := range m.blocks {
		if m.Cfg.InContextLen > 0 && i == m.Cfg.InContextStart {
			ic := o.add(o.reshape(y, B, 1, D), o.do(func() (*tensor.Tensor, error) {
				return tensor.Zeros(dtype.F32, []int{B, m.Cfg.InContextLen, D}, m.dev)
			}))
			ic = o.add(ic, m.icPos)
			h = o.cat(1, ic, h)
			rope = m.ropeIC
		}
		h = m.block(o, b, h, cs, nil, rope)
	}
	if m.Cfg.InContextLen > 0 && o.err == nil {
		h = o.narrowC(h, 1, m.Cfg.InContextLen, h.Dim(1)-m.Cfg.InContextLen)
	}
	mv := o.lin(m.modF, cs)
	shift, scale := o.reshape(o.narrow(mv, 1, 0, D), B, 1, D), o.reshape(o.narrow(mv, 1, D, D), B, 1, D)
	h = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(h, m.normF, pixelGenEps) })
	h = o.add(o.mul(h, o.affine(scale, 1, 1)), shift)
	h = o.lin(m.out, h)
	if o.err != nil {
		return nil, o.err
	}
	// Rows are (ky, kx, c) here.
	p, S, C := m.Cfg.PatchSize, m.Cfg.SampleSize, m.Cfg.InChannels
	g := S / p
	return o.reshape(o.perm(o.reshape(h, B, g, g, p, p, C), 0, 5, 1, 3, 2, 4), B, C, S, S), o.err
}

// ForwardText runs the text-to-image model on x (B, 3, S, S) at times t
// with text features y (B, TextMaxLen, TextEmbedDim) and returns the
// predicted clean image.
func (m *PixelGen) ForwardText(x *tensor.Tensor, t []float32, y *tensor.Tensor) (*tensor.Tensor, error) {
	if !m.Text {
		return nil, fmt.Errorf("pixelgen: ForwardText on the class-to-image model")
	}
	if err := m.checkInput(x, len(t)); err != nil {
		return nil, err
	}
	B, D := len(t), m.Cfg.HiddenSize
	if y.Rank() != 3 || y.Dim(0) != B || y.Dim(1) != m.Cfg.TextMaxLen || y.Dim(2) != m.Cfg.TextEmbedDim {
		return nil, fmt.Errorf("pixelgen: text features %v, want (%d, %d, %d)", y.Shape(), B, m.Cfg.TextMaxLen, m.Cfg.TextEmbedDim)
	}
	o := &iop{}
	cs := o.reshape(o.un(ops.SiLU, m.timeEmbed(o, t)), B, 1, D)
	yy := o.lin(m.yProj, y)
	yy = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(yy, m.yNorm, pixelGenEps) })
	yy = o.add(yy, m.yPos)
	for _, b := range m.refine {
		yy = m.block(o, b, yy, cs, nil, [2]*tensor.Tensor{})
	}
	h := m.embed(o, x)
	for _, b := range m.blocks {
		h = m.block(o, b, h, cs, yy, m.rope)
	}
	h = o.ln(h, m.ones, m.zeros, pixelGenEps)
	h = o.lin(m.out, h)
	if o.err != nil {
		return nil, o.err
	}
	// Rows are (c, ky, kx) here (torch's fold).
	p, S, C := m.Cfg.PatchSize, m.Cfg.SampleSize, m.Cfg.InChannels
	g := S / p
	return o.reshape(o.perm(o.reshape(h, B, g, g, C, p, p), 0, 3, 1, 4, 2, 5), B, C, S, S), o.err
}

func (m *PixelGen) checkInput(x *tensor.Tensor, B int) error {
	S, C := m.Cfg.SampleSize, m.Cfg.InChannels
	if x.Rank() != 4 || x.Dim(0) != B || x.Dim(1) != C || x.Dim(2) != S || x.Dim(3) != S {
		return fmt.Errorf("pixelgen: input %v, want (%d, %d, %d, %d): the model runs at its sample size only", x.Shape(), B, C, S, S)
	}
	if x.DType() != dtype.F32 {
		return fmt.Errorf("pixelgen: input must be F32, got %v", x.DType())
	}
	return nil
}

// embed is the patch embedding plus the fixed position embedding.
func (m *PixelGen) embed(o *iop, x *tensor.Tensor) *tensor.Tensor {
	h := o.lin(m.patch1, m.patchify(o, x))
	if m.patch2 != nil {
		h = o.lin(m.patch2, h)
	}
	return o.add(h, m.pos)
}

// block is one adaLN block on (B, N, D) with the condition cs (B, D) or
// (B, 1, D), already through SiLU. With y (B, L, D) the attention also
// sees the text keys and values (T2I image blocks); rope[0] nil means
// none (text refine blocks).
func (m *PixelGen) block(o *iop, b *pixelGenBlock, x, cs, y *tensor.Tensor, rope [2]*tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, D := x.Dim(0), x.Dim(2)
	mv := o.lin(b.mod, cs)
	mod := func(i int) *tensor.Tensor { return o.reshape(o.narrow(o.reshape(mv, B, 6*D), 1, i*D, D), B, 1, D) }
	modn := func(w, sh, sc *tensor.Tensor) *tensor.Tensor {
		n := o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, w, pixelGenEps) })
		return o.add(o.mul(n, o.affine(sc, 1, 1)), sh)
	}
	a := m.attend(o, b, modn(b.n1, mod(0), mod(1)), y, rope)
	x = o.add(x, o.mul(mod(2), a))
	hid := o.lin(b.w12, modn(b.n2, mod(3), mod(4)))
	if o.err != nil {
		return nil
	}
	half := hid.Dim(2) / 2
	g := o.mul(o.un(ops.SiLU, o.narrowC(hid, 2, 0, half)), o.narrowC(hid, 2, half, half))
	return o.add(x, o.mul(mod(5), o.lin(b.w3, g)))
}

// heads splits (B, N, k·D) part i into (B, N, H, hd), RMS-normed by w.
func (m *PixelGen) heads(o *iop, t *tensor.Tensor, k, i int, w *tensor.Tensor) *tensor.Tensor {
	B, N := t.Dim(0), t.Dim(1)
	H := m.Cfg.NumHeads
	hd := m.Cfg.HiddenSize / H
	y := o.reshape(o.narrow(o.reshape(t, B, N, k, H, hd), 2, i, 1), B, N, H, hd)
	if w != nil {
		y = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(y, w, pixelGenEps) })
	}
	return y
}

func (m *PixelGen) applyRope(o *iop, y *tensor.Tensor, rope [2]*tensor.Tensor) *tensor.Tensor {
	if rope[0] == nil || o.err != nil {
		return y
	}
	B, N, H, hd := y.Dim(0), y.Dim(1), y.Dim(2), y.Dim(3)
	sw := o.do(func() (*tensor.Tensor, error) { return ops.Flip(o.reshape(y, B, N, H, hd/2, 2), -1) })
	return o.add(o.mul(y, rope[0]), o.mul(o.reshape(sw, B, N, H, hd), rope[1]))
}

func (m *PixelGen) attend(o *iop, b *pixelGenBlock, x, y *tensor.Tensor, rope [2]*tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, N, D := x.Dim(0), x.Dim(1), x.Dim(2)
	qkv := o.lin(b.qkv, x)
	q := m.applyRope(o, m.heads(o, qkv, 3, 0, b.qn), rope)
	k := m.applyRope(o, m.heads(o, qkv, 3, 1, b.kn), rope)
	v := m.heads(o, qkv, 3, 2, nil)
	if y != nil {
		kv := o.lin(b.kvY, y)
		k = o.cat(1, k, m.heads(o, kv, 2, 0, b.kn))
		v = o.cat(1, v, m.heads(o, kv, 2, 1, nil))
	}
	bh := func(t *tensor.Tensor) *tensor.Tensor { return o.perm(t, 0, 2, 1, 3) }
	q, k, v = bh(q), bh(k), bh(v)
	if o.err != nil {
		return nil
	}
	var a *tensor.Tensor
	if m.bf16 && device.IsCUDA(q.Device()) {
		c := func(t *tensor.Tensor) *tensor.Tensor {
			return o.do(func() (*tensor.Tensor, error) {
				ct, err := t.Contiguous()
				if err != nil {
					return nil, err
				}
				return ops.Cast(ct, dtype.BF16)
			})
		}
		qb, kb, vb := c(q), c(k), c(v)
		if o.err == nil && y == nil && ops.FlashAttentionBF16OK(qb, kb, vb) {
			a = o.do(func() (*tensor.Tensor, error) { return ops.FlashAttentionBF16(qb, kb, vb, false) })
		} else if o.err == nil && y != nil && ops.FlashAttentionBF16CrossOK(qb, kb, vb) {
			a = o.do(func() (*tensor.Tensor, error) { return ops.FlashAttentionBF16(qb, kb, vb, false) })
		}
		if a != nil {
			a = o.do(func() (*tensor.Tensor, error) { return ops.Cast(a, dtype.F32) })
		}
	}
	if a == nil {
		cq, ck, cv := o.reshape(q, B, q.Dim(1), N, q.Dim(3)), o.reshape(k, B, k.Dim(1), k.Dim(2), k.Dim(3)), o.reshape(v, B, v.Dim(1), v.Dim(2), v.Dim(3))
		if y == nil {
			a = o.do(func() (*tensor.Tensor, error) { return ops.FlashAttention(cq, ck, cv, false) })
		} else {
			a = o.do(func() (*tensor.Tensor, error) { return nn.SDPA(cq, ck, cv, nil) })
		}
	}
	return o.lin(b.proj, o.reshape(o.perm(a, 0, 2, 1, 3), B, N, D))
}

// HiddenStatesNoKeys is HiddenStates for a sequence whose every key is
// padding (an empty prompt under an all-zero attention_mask): PyTorch's
// SDPA gives the fully masked rows zeros, so each layer adds only its MLP.
// Returns the last hidden state (final norm applied), (B, T, D).
func (m *Llama) HiddenStatesNoKeys(tokens *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, err
	}
	if m.Cfg.EmbedMultiplier != 0 {
		if h, err = mulScalarF32(h, m.Cfg.EmbedMultiplier); err != nil {
			return nil, err
		}
	}
	if m.keptLayers() != m.fullLayers() || m.stream != nil {
		return nil, fmt.Errorf("Llama.HiddenStatesNoKeys: needs the whole resident model")
	}
	for _, blk := range m.Blocks {
		if blk.N2 == nil || blk.MoE != nil || blk.PostAttnNorm != nil || blk.OProj.B != nil {
			return nil, fmt.Errorf("Llama.HiddenStatesNoKeys: unsupported block layout")
		}
		n, err := blk.N2.Forward(h)
		if err != nil {
			return nil, err
		}
		f, err := m.feedForward(blk, n)
		if err != nil {
			return nil, err
		}
		if h, err = m.residual(h, f); err != nil {
			return nil, err
		}
	}
	return m.FinalNorm.Forward(h)
}

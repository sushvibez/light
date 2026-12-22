package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// GLMImageConfig is GlmImageForConditionalGeneration's config: the 9B
// decoder that writes an image as codebook tokens, and the vision tower and
// VQ codebook that turn a source image into the same tokens.
type GLMImageConfig struct {
	ImageStart int64 `json:"image_start_token_id"`
	ImageEnd   int64 `json:"image_end_token_id"`
	ImageToken int64 `json:"image_token_id"`
	Text       struct {
		VocabSize       int          `json:"vocab_size"`
		VisionVocabSize int          `json:"vision_vocab_size"` // the LM head's rows
		HiddenSize      int          `json:"hidden_size"`
		Intermediate    int          `json:"intermediate_size"`
		NumLayers       int          `json:"num_hidden_layers"`
		NumHeads        int          `json:"num_attention_heads"`
		NumKVHeads      int          `json:"num_key_value_heads"`
		RmsEps          float64      `json:"rms_norm_eps"`
		MaxPosition     int          `json:"max_position_embeddings"`
		HiddenAct       string       `json:"hidden_act"`
		Rope            glmImageRope `json:"rope_parameters"`
	} `json:"text_config"`
	Vision struct {
		Depth        int     `json:"depth"`
		HiddenSize   int     `json:"hidden_size"`
		NumHeads     int     `json:"num_heads"`
		HiddenAct    string  `json:"hidden_act"`
		LayerNormEps float64 `json:"layer_norm_eps"`
		PatchSize    int     `json:"patch_size"`
	} `json:"vision_config"`
	VQ struct {
		EmbedDim int `json:"embed_dim"`
		Codes    int `json:"num_embeddings"`
	} `json:"vq_config"`
}

type glmImageRope struct {
	Theta   float64 `json:"rope_theta"`
	Type    string  `json:"rope_type"`
	Section []int   `json:"mrope_section"`
	Partial float64 `json:"partial_rotary_factor"`
}

// LoadGLMImageConfig reads <dir>/config.json.
func LoadGLMImageConfig(dir string) (*GLMImageConfig, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	c := &GLMImageConfig{}
	if err := json.Unmarshal(raw, c); err != nil {
		return nil, fmt.Errorf("glm-image config: %w", err)
	}
	t, r := c.Text, c.Text.Rope
	if t.NumHeads <= 0 || t.HiddenSize%t.NumHeads != 0 || c.VQ.Codes <= 0 || c.VQ.Codes > t.VisionVocabSize {
		return nil, fmt.Errorf("glm-image config: %d heads over %d, %d codes of %d logits", t.NumHeads, t.HiddenSize, c.VQ.Codes, t.VisionVocabSize)
	}
	sum := 0
	for _, n := range r.Section {
		sum += n
	}
	if len(r.Section) != 3 || 2*sum != int(float64(t.HiddenSize/t.NumHeads)*r.Partial) || (r.Type != "" && r.Type != "default") {
		return nil, fmt.Errorf("glm-image config: rope %+v for head dim %d", r, t.HiddenSize/t.NumHeads)
	}
	if t.HiddenAct != "" && t.HiddenAct != "silu" {
		return nil, fmt.Errorf("glm-image config: hidden_act %q", t.HiddenAct)
	}
	return c, nil
}

// glmImageMaxPosition caps the decoder's positions: a 2048 x 2048 image is
// 4096 tokens, and so is a source image of that size.
const glmImageMaxPosition = 32768

// GLMImageAR is the decoder: GLM-4-0414's layers with three-stream (time,
// row, column) RoPE over the first half of each head and an LM head over
// the image vocabulary only.
type GLMImageAR struct {
	Cfg *GLMImageConfig
	LM  *Llama
}

// glmImageTensors reads the checkpoint of dir without touching the weights
// (they are memory-mapped).
func glmImageTensors(dir string) (map[string]*tensor.Tensor, *GLMImageConfig, error) {
	cfg, err := LoadGLMImageConfig(dir)
	if err != nil {
		return nil, nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	return hf, cfg, err
}

// LoadGLMImageAR loads the decoder of a vision_language_encoder folder at
// dt (F32, or BF16 as released). The token embedding stays in host memory.
//
// Light rotates whole heads by halves. The release rotates halves of the
// first partial_rotary_factor of a head, so the rows of q_proj and k_proj
// are reordered to put the two rotated halves in front of each half of the
// head: every q·k is the same.
func LoadGLMImageAR(dir string, dev device.Device, dt dtype.DType) (*GLMImageAR, error) {
	all, cfg, err := glmImageTensors(dir)
	if err != nil {
		return nil, err
	}
	hf := map[string]*tensor.Tensor{}
	for k, v := range all {
		if n, ok := strings.CutPrefix(k, "model.language_model."); ok {
			hf["model."+n] = v
		}
	}
	t := cfg.Text
	lc := LlamaConfig{VocabSize: t.VocabSize, HiddenSize: t.HiddenSize, IntermediateSize: t.Intermediate, NumLayers: t.NumLayers,
		NumHeads: t.NumHeads, NumKVHeads: t.NumKVHeads, HeadDim: t.HiddenSize / t.NumHeads, MaxPosition: min(t.MaxPosition, glmImageMaxPosition),
		RopeBase: t.Rope.Theta, RmsEps: t.RmsEps, QKVBias: true, PostNorms: true, WeightDType: dt, SkipInit: true, HiddenOnly: true, HostEmbedding: true}
	if err := splitPhi3Fused(hf, lc); err != nil {
		return nil, fmt.Errorf("glm-image: %w", err)
	}
	m, err := NewLlama(lc, dev)
	if err != nil {
		return nil, err
	}
	rot := int(float64(lc.HeadDim) * t.Rope.Partial)
	for i := range lc.NumLayers {
		p := fmt.Sprintf("model.layers.%d.self_attn.", i)
		for _, n := range []string{"q_proj.weight", "q_proj.bias", "k_proj.weight", "k_proj.bias"} {
			if hf[p+n] == nil {
				return nil, fmt.Errorf("glm-image: missing tensor %q", p+n)
			}
			if hf[p+n], err = splitRotaryRows(hf[p+n], lc.HeadDim, rot); err != nil {
				return nil, fmt.Errorf("%s: %w", p+n, err)
			}
		}
	}
	if err := mapHFToLlama(m, hf); err != nil {
		return nil, fmt.Errorf("glm-image: %w", err)
	}
	for i, b := range m.Blocks {
		p := fmt.Sprintf("model.layers.%d.", i)
		if err := copyExactCast(b.PostAttnNorm.Weight, hf, p+"post_self_attn_layernorm.weight"); err != nil {
			return nil, err
		}
		if err := copyExactCast(b.PostMLPNorm.Weight, hf, p+"post_mlp_layernorm.weight"); err != nil {
			return nil, err
		}
	}
	if m.LMHead, err = nn.NewLinearEmpty(t.HiddenSize, t.VisionVocabSize, false, dt, dev); err != nil {
		return nil, err
	}
	if err := copyExactCast(m.LMHead.W, all, "lm_head.weight"); err != nil {
		return nil, fmt.Errorf("glm-image: %w", err)
	}
	return &GLMImageAR{Cfg: cfg, LM: m}, nil
}

// splitRotaryRows reorders each group of head rows of w from [a b p q],
// where a and b are the halves of the first rot rows, to [a p b q].
func splitRotaryRows(w *tensor.Tensor, head, rot int) (*tensor.Tensor, error) {
	rows := w.Dim(0)
	if rows%head != 0 || rot%2 != 0 || rot > head || head%2 != 0 {
		return nil, fmt.Errorf("%d rows, head dim %d, %d rotated", rows, head, rot)
	}
	r2, h2 := rot/2, head/2
	idx := make([]int64, rows)
	for i := range idx {
		j := i % head
		switch {
		case j >= r2 && j < h2: // p
			j += r2
		case j >= h2 && j < h2+r2: // b
			j -= h2 - r2
		}
		idx[i] = int64(i - i%head + j)
	}
	it, err := tensor.New(idx, []int{rows}, w.Device())
	if err != nil {
		return nil, err
	}
	return ops.IndexSelect(w, it)
}

// ropeTables are the (T, HeadDim) cos / sin of three-stream positions, in
// the row order of splitRotaryRows; the dims that are not rotated get 1 and 0.
func (m *GLMImageAR) ropeTables(pos [3][]int64) (*[2]*tensor.Tensor, error) {
	lc, r := m.LM.Cfg, m.Cfg.Text.Rope
	rot := 2 * (r.Section[0] + r.Section[1] + r.Section[2])
	T, D, h2 := len(pos[0]), lc.HeadDim, lc.HeadDim/2
	var tab [2][]float32
	for i := range tab {
		tab[i] = make([]float32, T*D)
	}
	for i := range tab[0] {
		tab[0][i] = 1
	}
	for j := range rot / 2 {
		inv := float32(1 / math.Pow(r.Theta, float64(2*j)/float64(rot)))
		s := 0
		if j >= r.Section[0] {
			s = 1
		}
		if j >= r.Section[0]+r.Section[1] {
			s = 2
		}
		for t := range T {
			a := float64(float32(pos[s][t]) * inv)
			c, sn := float32(math.Cos(a)), float32(math.Sin(a))
			tab[0][t*D+j], tab[0][t*D+h2+j] = c, c
			tab[1][t*D+j], tab[1][t*D+h2+j] = sn, sn
		}
	}
	var out [2]*tensor.Tensor
	for i := range out {
		t, err := tensor.New(tab[i], []int{T, D}, device.CPU())
		if err != nil {
			return nil, err
		}
		if lc.WeightDType == dtype.BF16 {
			if t, err = ops.Cast(t, dtype.BF16); err != nil {
				return nil, err
			}
		}
		if out[i], err = t.To(m.LM.scaleDev); err != nil {
			return nil, err
		}
	}
	return &out, nil
}

// GLMImagePositions is get_rope_index for one prompt: text counts up on all
// three streams, an image between the two markers spreads its rows and
// columns over the last two, and so do the grids to generate, written last
// first (a small preview, then the image). grids are (rows, columns) of the
// source images, then of the targets. It returns the positions of the
// prompt and of the tokens to generate, the end marker's included.
func (c *GLMImageConfig) GLMImagePositions(ids []int64, grids [][2]int) (prompt, decode [3][]int64, err error) {
	add := func(p *[3][]int64, t, h, w int64) {
		p[0], p[1], p[2] = append(p[0], t), append(p[1], h), append(p[2], w)
	}
	image := func(p *[3][]int64, cur int64, g [2]int) int64 {
		for y := range g[0] {
			for x := range g[1] {
				add(p, cur, cur+int64(y), cur+int64(x))
			}
		}
		return cur + int64(max(g[0], g[1]))
	}
	var cur int64
	src := 0
	for i := 0; i < len(ids); {
		if ids[i] == c.ImageStart && i+1 < len(ids) { // the last one opens the image to generate
			if src >= len(grids) {
				return prompt, decode, fmt.Errorf("glm-image: more images in the prompt than grids")
			}
			g := grids[src]
			end := i + 1 + g[0]*g[1]
			if end >= len(ids) || ids[end] != c.ImageEnd {
				return prompt, decode, fmt.Errorf("glm-image: no %d x %d image at token %d", g[0], g[1], i)
			}
			add(&prompt, cur, cur, cur)
			cur = image(&prompt, cur+1, g)
			src, i = src+1, end
			continue
		}
		add(&prompt, cur, cur, cur)
		cur++
		i++
	}
	for j := len(grids) - 1; j >= src; j-- {
		cur = image(&decode, cur, grids[j])
	}
	add(&decode, cur, cur, cur)
	return prompt, decode, nil
}

// GLMImageGenerate controls GLMImageAR.Generate.
type GLMImageGenerate struct {
	Sample SampleOpts // the zero value is greedy
	// OnToken, when set, sees how many tokens are done; an error stops.
	OnToken func(done, total int) error
	// OnLogits, when set (tests), sees the logits a token is drawn from.
	OnLogits func(step int, logits []float32)
}

// Generate writes the image tokens of the target grids after the prompt
// (grids: GLMImagePositions'), without the end marker. Every token is drawn
// among the codes: the reference also lets the model end the image early or
// name a marker, and then fails on the incomplete grid.
func (m *GLMImageAR) Generate(ids []int64, grids [][2]int, o GLMImageGenerate) ([]int64, error) {
	prompt, decode, err := m.Cfg.GLMImagePositions(ids, grids)
	if err != nil {
		return nil, err
	}
	n := len(decode[0]) - 1
	if n <= 0 {
		return nil, fmt.Errorf("glm-image: no image to generate")
	}
	tabs, err := m.ropeTables(prompt)
	if err != nil {
		return nil, err
	}
	dec, err := m.ropeTables(decode)
	if err != nil {
		return nil, err
	}
	lm := m.LM
	cache := NewKVCache(lm.Cfg.NumLayers)
	cache.MinCapacity = len(ids) + n
	defer cache.Reset()
	lm.setLastOnly(true)
	defer func() { lm.setLastOnly(false); lm.mrope = nil }()
	out := make([]int64, 0, n)
	step := ids
	for i := range n {
		h, err := m.embed(step)
		if err != nil {
			return nil, err
		}
		lm.mrope = tabs
		logits, err := lm.ForwardEmbeds(h, cache)
		if err != nil {
			return nil, fmt.Errorf("glm-image token %d: %w", i, err)
		}
		if logits, err = logits.To(device.CPU()); err != nil {
			return nil, err
		}
		row := tensor.MustSlice[float32](logits)
		if o.OnLogits != nil {
			o.OnLogits(i, row)
		}
		id := int64(SampleLogits(row[:m.Cfg.VQ.Codes], o.Sample))
		out = append(out, id)
		if o.OnToken != nil {
			if err := o.OnToken(i+1, n); err != nil {
				return nil, err
			}
		}
		step = []int64{id}
		tabs = &[2]*tensor.Tensor{}
		for j := range tabs {
			if tabs[j], err = narrowContig(dec[j], 0, i, 1); err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}

// embed looks the tokens up in host memory.
func (m *GLMImageAR) embed(ids []int64) (*tensor.Tensor, error) {
	x, err := tensor.New(ids, []int{1, len(ids)}, m.LM.TokenEmb.Weight.Device())
	if err != nil {
		return nil, err
	}
	h, err := m.LM.Embed(x)
	if err != nil {
		return nil, err
	}
	return h.To(m.LM.scaleDev)
}

// --- source images -----------------------------------------------------------

// GLMImageVision turns a source image into codebook tokens: a ViT whose
// learned positions are sampled for the image's grid, a projection, and the
// nearest code by cosine.
type GLMImageVision struct {
	Cfg   *GLMImageConfig
	Patch *nn.Linear
	Enc   *vtEncoder
	Quant *nn.Linear
	Codes *tensor.Tensor // (width, codes), unit columns

	pos  []float32 // (side², D)
	side int
	dev  device.Device
}

// LoadGLMImageVision loads the vision tower and the codebook of a
// vision_language_encoder folder, at F32.
func LoadGLMImageVision(dir string, dev device.Device) (*GLMImageVision, error) {
	hf, cfg, err := glmImageTensors(dir)
	if err != nil {
		return nil, err
	}
	v := &GLMImageVision{Cfg: cfg, dev: dev}
	l := &idolLoader{hf: hf, dev: dev}
	D := cfg.Vision.HiddenSize
	names := strings.NewReplacer("norm1.", "layer_norm1.", "norm2.", "layer_norm2.", "attn.proj.", "self_attn.out_proj.")
	for k, t := range hf {
		n, ok := strings.CutPrefix(k, "model.visual.blocks.")
		if !ok {
			continue
		}
		if p, part, ok := strings.Cut(n, "attn.qkv."); ok {
			for i, q := range []string{"q", "k", "v"} {
				if t.Dim(0) != 3*D {
					return nil, fmt.Errorf("%s: shape %v, want %d rows", k, t.Shape(), 3*D)
				}
				if hf[p+"self_attn."+q+"_proj."+part], err = narrowContig(t, 0, i*D, D); err != nil {
					return nil, err
				}
			}
			continue
		}
		hf[names.Replace(n)] = t
	}
	for _, k := range []string{"model.visual.patch_embed.proj.weight", "model.vqmodel.quant_conv.weight"} {
		t := hf[k]
		if t == nil {
			return nil, fmt.Errorf("glm-image: missing tensor %q", k)
		}
		if hf[k], err = t.Reshape(t.Dim(0), t.NumElements()/t.Dim(0)); err != nil {
			return nil, err
		}
	}
	v.Patch = l.linear("model.visual.patch_embed.proj")
	v.Quant = l.linear("model.vqmodel.quant_conv")
	v.Enc = loadVTEncoder(l, "", cfg.Vision.Depth, cfg.Vision.NumHeads, cfg.Vision.LayerNormEps, cfg.Vision.HiddenAct)
	v.pos = l.host("model.visual.embeddings.position_embedding.weight")
	codes := l.host("model.vqmodel.quantize.embedding.weight")
	if l.err != nil {
		return nil, fmt.Errorf("glm-image vision: %w", l.err)
	}
	v.side = int(math.Round(math.Sqrt(float64(len(v.pos) / D))))
	K, W := cfg.VQ.Codes, cfg.VQ.EmbedDim
	if v.side*v.side*D != len(v.pos) || len(codes) != K*W {
		return nil, fmt.Errorf("glm-image vision: %d position values, %d codebook values", len(v.pos), len(codes))
	}
	t := make([]float32, K*W)
	for i := range K {
		row := codes[i*W : (i+1)*W]
		unitRow(row)
		for j, x := range row {
			t[j*K+i] = x
		}
	}
	v.Codes, err = tensor.New(t, []int{W, K}, dev)
	return v, err
}

// unitRow is F.normalize on one row.
func unitRow(x []float32) {
	var s float64
	for _, v := range x {
		s += float64(v) * float64(v)
	}
	n := float32(max(math.Sqrt(s), 1e-12))
	for i := range x {
		x[i] /= n
	}
}

// positions samples the learned position table bilinearly at the centres of
// an h x w grid (grid_sample without aligned corners, border padding).
func (v *GLMImageVision) positions(h, w int) (*tensor.Tensor, error) {
	D, S := v.Cfg.Vision.HiddenSize, v.side
	type tap struct {
		i, j int
		f    float32
	}
	taps := func(n int) []tap {
		ts := make([]tap, n)
		for i := range ts {
			g := (float32(i)+0.5)/float32(n)*2 - 1
			x := min(max(((g+1)*float32(S)-1)/2, 0), float32(S-1))
			i0 := int(x)
			ts[i] = tap{i0, min(i0+1, S-1), x - float32(i0)}
		}
		return ts
	}
	out := make([]float32, h*w*D)
	for y, ty := range taps(h) {
		for x, tx := range taps(w) {
			o := out[(y*w+x)*D : (y*w+x+1)*D]
			row := func(i, j int) []float32 { return v.pos[(i*S+j)*D : (i*S+j+1)*D] }
			a, b, c, d := row(ty.i, tx.i), row(ty.i, tx.j), row(ty.j, tx.i), row(ty.j, tx.j)
			wa, wb, wc, wd := (1-ty.f)*(1-tx.f), (1-ty.f)*tx.f, ty.f*(1-tx.f), ty.f*tx.f
			for k := range o {
				o[k] = a[k]*wa + b[k]*wb + c[k]*wc + d[k]*wd
			}
		}
	}
	return tensor.New(out, []int{1, h * w, D}, v.dev)
}

// Features runs the tower on one image's patches (grid[0]·grid[1] rows of
// 3·P·P values) and returns (patches, width).
func (v *GLMImageVision) Features(patches []float32, grid [2]int) (*tensor.Tensor, error) {
	N := grid[0] * grid[1]
	P := v.Cfg.Vision.PatchSize
	if len(patches) != N*3*P*P {
		return nil, fmt.Errorf("glm-image vision: %d patch values for a %d x %d grid", len(patches), grid[0], grid[1])
	}
	x, err := tensor.New(patches, []int{1, N, 3 * P * P}, v.dev)
	if err != nil {
		return nil, err
	}
	pos, err := v.positions(grid[0], grid[1])
	if err != nil {
		return nil, err
	}
	o := &iop{}
	h := v.Enc.forward(o, o.add(o.lin(v.Patch, x), pos), nil, nil)
	h = o.reshape(h, N, v.Cfg.Vision.HiddenSize)
	return h, o.err
}

// Tokens are the codes of one image's patches, in row order.
func (v *GLMImageVision) Tokens(patches []float32, grid [2]int) ([]int64, error) {
	h, err := v.Features(patches, grid)
	if err != nil {
		return nil, err
	}
	if h, err = v.Quant.Forward(h); err != nil {
		return nil, err
	}
	const piece = 512 // rows of 16384 scores at a time
	out := make([]int64, 0, h.Dim(0))
	for s := 0; s < h.Dim(0); s += piece {
		x, err := narrowContig(h, 0, s, min(piece, h.Dim(0)-s))
		if err != nil {
			return nil, err
		}
		if x, err = ops.MatMul(x, v.Codes); err != nil { // the row's length does not change the order
			return nil, err
		}
		if x, err = x.To(device.CPU()); err != nil {
			return nil, err
		}
		K, sc := x.Dim(1), tensor.MustSlice[float32](x)
		for i := range x.Dim(0) {
			out = append(out, int64(argmax(sc[i*K:(i+1)*K])))
		}
	}
	return out, nil
}

// GLMImageProcessor is the part of preprocessor_config.json the source
// images go through.
type GLMImageProcessor struct {
	MinPixels int `json:"min_pixels"`
	MaxPixels int `json:"max_pixels"`
	PatchSize int `json:"patch_size"`
}

// sides are the shortest and longest side smart_resize keeps to.
func (p GLMImageProcessor) sides() (short, long int) {
	return int(math.RoundToEven(math.Sqrt(float64(p.MinPixels)))), int(math.RoundToEven(math.Sqrt(float64(p.MaxPixels))))
}

// SourceSize is the size a w x h source image is used at: the nearest one
// with both sides multiples of unit (the pixels of one image token), the
// short side at least and the long side at most what the tower takes. The
// reference leaves such an image as it is, and for most others its tokens
// and its latents disagree in size.
func (p GLMImageProcessor) SourceSize(w, h, unit int) (int, int, error) {
	if w <= 0 || h <= 0 || max(w, h) > 4*min(w, h) {
		return 0, 0, fmt.Errorf("glm-image: a %d x %d source image: one side may be at most four times the other", w, h)
	}
	short, long := p.sides()
	s := 1.0
	if min(w, h) < short {
		s = float64(short) / float64(min(w, h))
	}
	if float64(max(w, h))*s > float64(long) {
		s = float64(long) / float64(max(w, h))
	}
	r := func(n int) int { return max(unit, int(math.RoundToEven(float64(n)*s/float64(unit)))*unit) }
	return r(w), r(h), nil
}

// Patches halves an image of a SourceSize size (bicubic, antialiased, as
// the reference's torchvision resize) and cuts it into normalised patches.
func (p GLMImageProcessor) Patches(rgb []uint8, w, h int) ([]float32, [2]int, error) {
	P := p.PatchSize
	if P <= 0 || w%(2*P) != 0 || h%(2*P) != 0 {
		return nil, [2]int{}, fmt.Errorf("glm-image: a %d x %d source image, want multiples of %d", w, h, 2*P)
	}
	ow, oh := w/2, h/2
	small := &image.RGBA{Pix: make([]uint8, 4*ow*oh), Stride: 4 * ow, Rect: image.Rect(0, 0, ow, oh)}
	for i, r := 0, TorchResizeRGB(rgb, w, h, ow, oh, true); i < ow*oh; i++ {
		copy(small.Pix[4*i:], r[3*i:3*i+3])
		small.Pix[4*i+3] = 255
	}
	out, g, err := Qwen35ImagePatches(small, Qwen35ImageConfig{PatchSize: P, TemporalPatchSize: 1, MergeSize: 1, MinPixels: 1, MaxPixels: ow * oh, TorchResize: true})
	return out, [2]int{g[1], g[2]}, err
}

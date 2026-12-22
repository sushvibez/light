package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// SAMConfig is transformers' SamConfig (the inference fields).
type SAMConfig struct {
	Vision struct {
		HiddenSize     int     `json:"hidden_size"`
		OutputChannels int     `json:"output_channels"`
		NumLayers      int     `json:"num_hidden_layers"`
		NumHeads       int     `json:"num_attention_heads"`
		ImageSize      int     `json:"image_size"`
		PatchSize      int     `json:"patch_size"`
		HiddenAct      string  `json:"hidden_act"`
		LayerNormEps   float64 `json:"layer_norm_eps"`
		WindowSize     int     `json:"window_size"`
		GlobalAttn     []int   `json:"global_attn_indexes"`
		UseAbsPos      *bool   `json:"use_abs_pos"`
		UseRelPos      *bool   `json:"use_rel_pos"`
	} `json:"vision_config"`
	Prompt struct {
		HiddenSize   int     `json:"hidden_size"`
		ImageSize    int     `json:"image_size"`
		PatchSize    int     `json:"patch_size"`
		LayerNormEps float64 `json:"layer_norm_eps"`
	} `json:"prompt_encoder_config"`
	Decoder struct {
		HiddenSize     int     `json:"hidden_size"`
		HiddenAct      string  `json:"hidden_act"`
		NumLayers      int     `json:"num_hidden_layers"`
		NumHeads       int     `json:"num_attention_heads"`
		DownsampleRate int     `json:"attention_downsample_rate"`
		NumMultimask   int     `json:"num_multimask_outputs"`
		IoUHeadDepth   int     `json:"iou_head_depth"`
		LayerNormEps   float64 `json:"layer_norm_eps"`
	} `json:"mask_decoder_config"`
}

// SAM is SamModel (Segment Anything; facebook/sam-vit-*): a ViT image
// encoder (windowed attention with a global layer every few, decomposed
// relative positions, a conv neck), a prompt encoder for points and boxes
// (random-Fourier positions), and the two-way-transformer mask decoder with
// its IoU head. Mask inputs (dense prompts) are not supported.
type SAM struct {
	Cfg   SAMConfig
	Proc  ImageProcessorConfig
	Patch *nn.Linear
	Pos   *tensor.Tensor // (1, g·g, D) or nil
	Enc   []*samLayer
	Neck1 *nn.Linear
	NeckN [2][2]*tensor.Tensor // layer_norm1 / 2 weight, bias
	Neck2 conv2dLayer

	gauss      []float32 // (2, F) random-Fourier matrix
	pointEmbed [4][]float32
	notAPoint  []float32
	noMask     *tensor.Tensor // (1, 1, C)
	imagePE    *tensor.Tensor // (1, g·g, C)

	tokens   *tensor.Tensor // iou_token then mask_tokens, (1 + masks, C)
	Two      []*samTwoWayLayer
	Final    *samAttention
	FinalNW  *tensor.Tensor
	FinalNB  *tensor.Tensor
	Up1, Up2 *patchConvT
	UpNW     *tensor.Tensor
	UpNB     *tensor.Tensor
	Hyper    []samMLP
	IoUHead  samMLP
	dev      device.Device
}

type samLayer struct {
	LN1W, LN1B, LN2W, LN2B *tensor.Tensor
	QKV, Proj, Lin1, Lin2  *nn.Linear
	RelH, RelW             *tensor.Tensor // (q, C, k) gathered tables (transposed), nil without rel pos
	Window                 int            // 0: global
	size                   int            // the attention grid side
}

type samAttention struct {
	Q, K, V, O *nn.Linear
	Heads      int
}

func (a *samAttention) forward(o *iop, q, k, v *tensor.Tensor) *tensor.Tensor {
	return o.lin(a.O, mha(o, o.lin(a.Q, q), o.lin(a.K, k), o.lin(a.V, v), a.Heads, nil))
}

type samTwoWayLayer struct {
	Self, T2I, I2T *samAttention
	N              [4][2]*tensor.Tensor
	Lin1, Lin2     *nn.Linear
	SkipPE         bool
}

// samMLP is SamFeedForward: proj_in, ReLU, layers (ReLU each), proj_out.
type samMLP struct{ L []*nn.Linear }

func (m samMLP) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	for i, l := range m.L {
		x = o.lin(l, x)
		if i < len(m.L)-1 {
			x = o.un(ops.Relu, x)
		}
	}
	return x
}

func (l *idolLoader) samMLP(name string, depth int) samMLP {
	m := samMLP{L: []*nn.Linear{l.linear(name + ".proj_in")}}
	for i := range depth - 2 {
		m.L = append(m.L, l.linear(fmt.Sprintf("%s.layers.%d", name, i)))
	}
	m.L = append(m.L, l.linear(name+".proj_out"))
	return m
}

func (l *idolLoader) samAttn(name string, heads int) *samAttention {
	return &samAttention{Q: l.linear(name + ".q_proj"), K: l.linear(name + ".k_proj"), V: l.linear(name + ".v_proj"),
		O: l.linear(name + ".out_proj"), Heads: heads}
}

// samRelTable is get_rel_pos for equal query / key sizes: R[q, k] =
// rel_pos[q − k + size − 1], returned transposed as (size, C, size).
func samRelTable(rel []float32, size, C int, dev device.Device) (*tensor.Tensor, error) {
	if len(rel) != (2*size-1)*C {
		return nil, fmt.Errorf("sam: relative position table of %d values, want %d", len(rel), (2*size-1)*C)
	}
	out := make([]float32, size*C*size)
	for q := range size {
		for k := range size {
			r := rel[(q-k+size-1)*C:]
			for c := range C {
				out[(q*C+c)*size+k] = r[c]
			}
		}
	}
	return tensor.New(out, []int{size, C, size}, dev)
}

// LoadSAM loads a SamModel folder (config.json, model.safetensors,
// preprocessor_config.json) at F32.
func LoadSAM(dir string, dev device.Device) (*SAM, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var cfg SAMConfig
	v := &cfg.Vision
	v.HiddenSize, v.OutputChannels, v.NumLayers, v.NumHeads, v.ImageSize, v.PatchSize = 768, 256, 12, 12, 1024, 16
	v.HiddenAct, v.LayerNormEps, v.WindowSize, v.GlobalAttn = "gelu", 1e-6, 14, []int{2, 5, 8, 11}
	p := &cfg.Prompt
	p.HiddenSize, p.ImageSize, p.PatchSize, p.LayerNormEps = 256, 1024, 16, 1e-6
	d := &cfg.Decoder
	d.HiddenSize, d.HiddenAct, d.NumLayers, d.NumHeads, d.DownsampleRate = 256, "relu", 2, 8, 2
	d.NumMultimask, d.IoUHeadDepth, d.LayerNormEps = 3, 3, 1e-6
	var mt struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &mt); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	if mt.ModelType != "sam" {
		return nil, fmt.Errorf("sam: model_type %q, want sam", mt.ModelType)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	paths, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(paths) == 0 {
		return nil, fmt.Errorf("sam: no safetensors in %s", dir)
	}
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	l := &idolLoader{hf: hf, dev: dev}
	m := &SAM{Cfg: cfg, dev: dev}
	D, g := v.HiddenSize, v.ImageSize/v.PatchSize
	pw := "vision_encoder.patch_embed.projection.weight"
	w, ok := hf[pw]
	if !ok {
		return nil, fmt.Errorf("sam: missing %s", pw)
	}
	if hf[pw], err = w.Reshape(w.Dim(0), w.Dim(1)*w.Dim(2)*w.Dim(3)); err != nil {
		return nil, err
	}
	m.Patch = l.linear("vision_encoder.patch_embed.projection")
	if v.UseAbsPos == nil || *v.UseAbsPos {
		pos := l.param("vision_encoder.pos_embed")
		if l.err == nil {
			m.Pos, l.err = pos.Reshape(1, g*g, D)
		}
	}
	global := map[int]bool{}
	for _, i := range v.GlobalAttn {
		global[i] = true
	}
	useRel := v.UseRelPos == nil || *v.UseRelPos
	for i := range v.NumLayers {
		pre := fmt.Sprintf("vision_encoder.layers.%d.", i)
		ly := &samLayer{
			LN1W: l.param(pre + "layer_norm1.weight"), LN1B: l.param(pre + "layer_norm1.bias"),
			LN2W: l.param(pre + "layer_norm2.weight"), LN2B: l.param(pre + "layer_norm2.bias"),
			QKV: l.linear(pre + "attn.qkv"), Proj: l.linear(pre + "attn.proj"),
			Lin1: l.linear(pre + "mlp.lin1"), Lin2: l.linear(pre + "mlp.lin2"),
			Window: v.WindowSize, size: v.WindowSize,
		}
		if global[i] {
			ly.Window, ly.size = 0, g
		}
		if useRel && l.err == nil {
			C := D / v.NumHeads
			if ly.RelH, err = samRelTable(l.host(pre+"attn.rel_pos_h"), ly.size, C, dev); err != nil {
				return nil, err
			}
			if ly.RelW, err = samRelTable(l.host(pre+"attn.rel_pos_w"), ly.size, C, dev); err != nil {
				return nil, err
			}
		}
		m.Enc = append(m.Enc, ly)
	}
	m.Neck1 = l.convAsLinear("vision_encoder.neck.conv1")
	m.Neck2 = l.conv2d("vision_encoder.neck.conv2", 1, 1)
	for i := range 2 {
		n := fmt.Sprintf("vision_encoder.neck.layer_norm%d.", i+1)
		m.NeckN[i] = [2]*tensor.Tensor{l.param(n + "weight"), l.param(n + "bias")}
	}
	// Prompt encoder (host) and the image-wide positional embedding.
	m.gauss = l.host("shared_image_embedding.positional_embedding")
	for i := range 4 {
		m.pointEmbed[i] = l.host(fmt.Sprintf("prompt_encoder.point_embed.%d.weight", i))
	}
	m.notAPoint = l.host("prompt_encoder.not_a_point_embed.weight")
	nm := l.param("prompt_encoder.no_mask_embed.weight")
	if l.err == nil {
		m.noMask, l.err = nm.Reshape(1, 1, nm.Dim(1))
	}
	C := cfg.Decoder.HiddenSize
	if l.err == nil {
		ge := p.ImageSize / p.PatchSize
		pts := make([][2]float64, 0, ge*ge)
		for y := range ge {
			for x := range ge {
				pts = append(pts, [2]float64{(float64(x) + 0.5) / float64(ge), (float64(y) + 0.5) / float64(ge)})
			}
		}
		pe := m.fourier(pts)
		if m.imagePE, err = tensor.New(pe, []int{1, ge * ge, len(pe) / (ge * ge)}, dev); err != nil {
			return nil, err
		}
	}
	// Mask decoder.
	iou, mtok := l.host("mask_decoder.iou_token.weight"), l.host("mask_decoder.mask_tokens.weight")
	if l.err == nil {
		if m.tokens, err = tensor.New(append(iou, mtok...), []int{(len(iou) + len(mtok)) / C, C}, dev); err != nil {
			return nil, err
		}
	}
	for i := range d.NumLayers {
		pre := fmt.Sprintf("mask_decoder.transformer.layers.%d.", i)
		t := &samTwoWayLayer{Self: l.samAttn(pre+"self_attn", d.NumHeads), T2I: l.samAttn(pre+"cross_attn_token_to_image", d.NumHeads),
			I2T: l.samAttn(pre+"cross_attn_image_to_token", d.NumHeads), Lin1: l.linear(pre + "mlp.lin1"), Lin2: l.linear(pre + "mlp.lin2"),
			SkipPE: i == 0}
		for j := range 4 {
			n := fmt.Sprintf("%slayer_norm%d.", pre, j+1)
			t.N[j] = [2]*tensor.Tensor{l.param(n + "weight"), l.param(n + "bias")}
		}
		m.Two = append(m.Two, t)
	}
	m.Final = l.samAttn("mask_decoder.transformer.final_attn_token_to_image", d.NumHeads)
	m.FinalNW, m.FinalNB = l.param("mask_decoder.transformer.layer_norm_final_attn.weight"), l.param("mask_decoder.transformer.layer_norm_final_attn.bias")
	m.Up1, m.Up2 = l.patchConvT("mask_decoder.upscale_conv1"), l.patchConvT("mask_decoder.upscale_conv2")
	m.UpNW, m.UpNB = l.param("mask_decoder.upscale_layer_norm.weight"), l.param("mask_decoder.upscale_layer_norm.bias")
	for i := range d.NumMultimask + 1 {
		m.Hyper = append(m.Hyper, l.samMLP(fmt.Sprintf("mask_decoder.output_hypernetworks_mlps.%d", i), 3))
	}
	m.IoUHead = l.samMLP("mask_decoder.iou_prediction_head", d.IoUHeadDepth)
	if l.err != nil {
		return nil, fmt.Errorf("sam: %w", l.err)
	}
	if m.Proc, err = LoadImageProcessor(dir, "sam"); err != nil {
		return nil, err
	}
	return m, nil
}

// fourier is SamPositionalEmbedding of points already in [0, 1]:
// [sin, cos](2π · (2p − 1) · G), F32 as torch computes it.
func (m *SAM) fourier(pts [][2]float64) []float32 {
	F := len(m.gauss) / 2
	twoPi := float32(2 * math.Pi)
	out := make([]float32, 0, len(pts)*2*F)
	for _, p := range pts {
		c0, c1 := float32(2*p[0]-1), float32(2*p[1]-1)
		row := make([]float32, 2*F)
		for f := range F {
			a := twoPi * (c0*m.gauss[f] + c1*m.gauss[F+f])
			row[f] = float32(math.Sin(float64(a)))
			row[F+f] = float32(math.Cos(float64(a)))
		}
		out = append(out, row...)
	}
	return out
}

// ImageEmbeddings is get_image_embeddings: the encoder + neck output
// (B, C, g, g) for normalised, padded pixels (B, 3, S, S).
func (m *SAM) ImageEmbeddings(pixels *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := m.encode(pixels)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	B, g := pixels.Dim(0), pixels.Dim(2)/m.Cfg.Vision.PatchSize
	return o.reshape(o.perm(x, 0, 2, 1), B, x.Dim(2), g, g), o.err
}

// encode returns the neck output channels-last, (B, g·g, C).
func (m *SAM) encode(pixels *tensor.Tensor) (*tensor.Tensor, error) {
	v := m.Cfg.Vision
	if pixels.Dim(2) != v.ImageSize || pixels.Dim(3) != v.ImageSize {
		return nil, fmt.Errorf("sam: pixels %v, want (B, 3, %d, %d)", pixels.Shape(), v.ImageSize, v.ImageSize)
	}
	o := &iop{}
	B := pixels.Dim(0)
	x, g, _ := patchify(o, pixels, v.PatchSize)
	x = o.lin(m.Patch, x)
	if m.Pos != nil {
		x = o.add(x, m.Pos)
	}
	for _, ly := range m.Enc {
		x = m.layer(o, ly, x, B, g)
	}
	x = o.ln(o.lin(m.Neck1, x), m.NeckN[0][0], m.NeckN[0][1], 1e-6)
	C := x.Dim(2)
	if o.err != nil {
		return nil, o.err
	}
	x = o.reshape(o.perm(o.reshape(x, B, g, g, C), 0, 3, 1, 2), B, C, g, g)
	x = m.Neck2.forward(o, x)
	x = o.reshape(o.perm(x, 0, 2, 3, 1), B, g*g, C)
	return o.ln(x, m.NeckN[1][0], m.NeckN[1][1], 1e-6), o.err
}

// layer is SamVisionLayer on tokens (B, g·g, D) in row-major grid order.
func (m *SAM) layer(o *iop, ly *samLayer, x *tensor.Tensor, B, g int) *tensor.Tensor {
	v := m.Cfg.Vision
	D := v.HiddenSize
	n := o.ln(x, ly.LN1W, ly.LN1B, v.LayerNormEps)
	if ly.Window == 0 {
		n = m.attend(o, ly, n, g)
	} else {
		ws := ly.Window
		gp := (g + ws - 1) / ws * ws
		t := o.reshape(n, B, g, g, D)
		if gp != g {
			t = o.do(func() (*tensor.Tensor, error) { return ops.Pad(t, 1, 0, gp-g) })
			t = o.do(func() (*tensor.Tensor, error) { return ops.Pad(t, 2, 0, gp-g) })
		}
		nw := gp / ws
		t = o.reshape(o.perm(o.reshape(t, B, nw, ws, nw, ws, D), 0, 1, 3, 2, 4, 5), B*nw*nw, ws*ws, D)
		t = m.attend(o, ly, t, ws)
		t = o.reshape(o.perm(o.reshape(t, B, nw, nw, ws, ws, D), 0, 1, 3, 2, 4, 5), B, gp, gp, D)
		if gp != g {
			t = o.narrow(o.narrow(t, 1, 0, g), 2, 0, g)
		}
		n = o.reshape(t, B, g*g, D)
	}
	x = o.add(x, n)
	h := o.ln(x, ly.LN2W, ly.LN2B, v.LayerNormEps)
	return o.add(x, o.lin(ly.Lin2, vtAct(o, v.HiddenAct, o.lin(ly.Lin1, h))))
}

// samHeadGroupTokens is the attention length above which the heads run
// one at a time (SAM-B's global layers: 4096 tokens, 64 MB of scores per
// head instead of 800 MB for all twelve).
var samHeadGroupTokens = 1024

// attend is SamVisionAttention on x (Bw, s·s, D): attention with the
// decomposed relative-position bias, a few heads at a time on large grids.
func (m *SAM) attend(o *iop, ly *samLayer, x *tensor.Tensor, s int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	v := m.Cfg.Vision
	Bw, L, D := x.Dim(0), x.Dim(1), x.Dim(2)
	NH := v.NumHeads
	Dh := D / NH
	qkv := o.perm(o.reshape(o.lin(ly.QKV, x), Bw, L, 3, NH, Dh), 2, 0, 3, 1, 4) // (3, Bw, NH, L, Dh)
	qkv = o.reshape(qkv, 3, Bw, NH, L, Dh)
	group := NH
	if L > samHeadGroupTokens {
		group = 1 // a global layer: (L, L) scores one head at a time
	}
	var outs []*tensor.Tensor
	for h0 := 0; h0 < NH; h0 += group {
		hn := min(group, NH-h0)
		part := func(i int) *tensor.Tensor {
			return o.reshape(o.narrow(o.narrow(qkv, 0, i, 1), 2, h0, hn), Bw, hn, L, Dh)
		}
		q, k, val := part(0), part(1), part(2)
		var bias *tensor.Tensor
		if ly.RelH != nil {
			bias = m.relBias(o, ly, q, Bw*hn, s, Dh)
			bias = o.reshape(bias, Bw, hn, L, L)
		}
		outs = append(outs, o.do(func() (*tensor.Tensor, error) { return nn.SDPA(q, k, val, bias) }))
	}
	a := outs[0]
	if len(outs) > 1 {
		a = o.cat(1, outs...)
	}
	a = o.reshape(o.perm(a, 0, 2, 1, 3), Bw, L, D)
	return o.lin(ly.Proj, a)
}

// relBias is get_decomposed_rel_pos for q (n, s·s, C): rel_h[b, h, w, k] =
// q[b, h, w]·R_h[h, k] plus rel_w[b, h, w, k] = q[b, h, w]·R_w[w, k],
// broadcast to (n, s·s, s·s).
func (m *SAM) relBias(o *iop, ly *samLayer, q *tensor.Tensor, n, s, C int) *tensor.Tensor {
	q4 := o.reshape(q, n, s, s, C)
	qh := o.reshape(o.perm(q4, 1, 0, 2, 3), s, n*s, C) // (h, b·w, C)
	rh := o.do(func() (*tensor.Tensor, error) { return ops.MatMul(qh, ly.RelH) })
	rh = o.perm(o.reshape(rh, s, n, s, s), 1, 0, 2, 3) // (b, h, w, kh)
	qw := o.reshape(o.perm(q4, 2, 0, 1, 3), s, n*s, C) // (w, b·h, C)
	rw := o.do(func() (*tensor.Tensor, error) { return ops.MatMul(qw, ly.RelW) })
	rw = o.perm(o.reshape(rw, s, n, s, s), 1, 2, 0, 3) // (b, h, w, kw)
	b := o.add(o.reshape(rh, n, s, s, s, 1), o.reshape(rw, n, s, s, 1, s))
	return o.reshape(b, n, s*s, s*s)
}

// SAMPrompt is one prompt in the processor's input frame (original image
// pixels): points with labels (1 foreground, 0 background) and / or a box
// (x1, y1, x2, y2).
type SAMPrompt struct {
	Points [][2]float64
	Labels []int
	Box    *[4]float64
}

// SAMResult holds one prompt's masks: the low-resolution logits (k, 4g,
// 4g), the IoU predictions (k) and the post-processed logits at the image
// size (k, H, W; > 0 is the mask).
type SAMResult struct {
	LowRes     []float32
	LowResSide int
	IoU        []float32
	Masks      []float32
	W, H       int
}

// SAMImage is an encoded image, reusable across prompts.
type SAMImage struct {
	Embed              *tensor.Tensor // (1, g·g, C), channels-last
	OrigH, OrigW       int
	ResizedH, ResizedW int
}

// EncodeImage preprocesses img and runs the image encoder.
func (m *SAM) EncodeImage(img image.Image) (*SAMImage, error) {
	p, err := PreprocessImage(img, m.Proc)
	if err != nil {
		return nil, err
	}
	px, err := tensor.New(p.Pixels, []int{1, 3, p.H, p.W}, m.dev)
	if err != nil {
		return nil, err
	}
	e, err := m.encode(px)
	if err != nil {
		return nil, err
	}
	return &SAMImage{Embed: e, OrigH: p.OrigH, OrigW: p.OrigW, ResizedH: p.ResizedH, ResizedW: p.ResizedW}, nil
}

// Segment runs the prompt encoder and the mask decoder for one prompt and
// post-processes the masks to the image size (multimask: the three
// masks; else the single one).
func (m *SAM) Segment(im *SAMImage, pr SAMPrompt, multimask bool) (*SAMResult, error) {
	if len(pr.Points) == 0 && pr.Box == nil {
		return nil, fmt.Errorf("sam: a prompt needs points or a box")
	}
	if len(pr.Labels) != len(pr.Points) {
		return nil, fmt.Errorf("sam: %d labels for %d points", len(pr.Labels), len(pr.Points))
	}
	// The processor's coordinate rescale to the resized image, then the
	// prompt encoder (pixel centres, normalised by the input size).
	sx, sy := float64(im.ResizedW)/float64(im.OrigW), float64(im.ResizedH)/float64(im.OrigH)
	S := float64(m.Cfg.Prompt.ImageSize)
	norm := func(x, y float64) [2]float64 { return [2]float64{(x*sx + 0.5) / S, (y*sy + 0.5) / S} }
	var pts [][2]float64
	var kinds []int // label, or 2 / 3 for box corners, -1 pad
	for i, p := range pr.Points {
		pts, kinds = append(pts, norm(p[0], p[1])), append(kinds, pr.Labels[i])
	}
	if len(pr.Points) > 0 && pr.Box == nil {
		pts, kinds = append(pts, [2]float64{0.5 / S, 0.5 / S}), append(kinds, -1) // the not-a-point pad
	}
	if b := pr.Box; b != nil {
		pts = append(pts, norm(b[0], b[1]), norm(b[2], b[3]))
		kinds = append(kinds, 2, 3)
	}
	sparse := m.fourier(pts)
	C := m.Cfg.Decoder.HiddenSize
	for i, k := range kinds {
		row := sparse[i*C : (i+1)*C]
		switch {
		case k == -1:
			copy(row, m.notAPoint)
		case k == -10:
			clear(row)
		case k >= 0 && k <= 3:
			for c := range row {
				row[c] += m.pointEmbed[k][c]
			}
		}
	}
	sp, err := tensor.New(sparse, []int{1, len(kinds), C}, m.dev)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	nt := m.tokens.Dim(0)
	q0 := o.cat(1, o.reshape(m.tokens, 1, nt, C), sp) // point_embeddings
	keys := o.add(im.Embed, m.noMask)
	pe := m.imagePE
	queries := q0
	for _, ly := range m.Two {
		if ly.SkipPE {
			queries = ly.Self.forward(o, queries, queries, queries)
		} else {
			q := o.add(queries, q0)
			queries = o.add(queries, ly.Self.forward(o, q, q, queries))
		}
		eps := m.Cfg.Decoder.LayerNormEps
		queries = o.ln(queries, ly.N[0][0], ly.N[0][1], eps)
		q, k := o.add(queries, q0), o.add(keys, pe)
		queries = o.add(queries, ly.T2I.forward(o, q, k, keys))
		queries = o.ln(queries, ly.N[1][0], ly.N[1][1], eps)
		queries = o.add(queries, o.lin(ly.Lin2, vtAct(o, m.Cfg.Decoder.HiddenAct, o.lin(ly.Lin1, queries))))
		queries = o.ln(queries, ly.N[2][0], ly.N[2][1], eps)
		q, k = o.add(queries, q0), o.add(keys, pe)
		keys = o.add(keys, ly.I2T.forward(o, k, q, queries))
		keys = o.ln(keys, ly.N[3][0], ly.N[3][1], eps)
	}
	q, k := o.add(queries, q0), o.add(keys, pe)
	queries = o.add(queries, m.Final.forward(o, q, k, keys))
	queries = o.ln(queries, m.FinalNW, m.FinalNB, 1e-5)
	if o.err != nil {
		return nil, o.err
	}
	g := int(math.Round(math.Sqrt(float64(keys.Dim(1)))))
	img := o.reshape(o.perm(keys, 0, 2, 1), 1, C, g, g)
	up := m.Up1.forward(o, img)
	c4 := up.Dim(1)
	up = o.reshape(o.perm(o.ln(o.perm(up, 0, 2, 3, 1), m.UpNW, m.UpNB, 1e-6), 0, 3, 1, 2), 1, c4, 2*g, 2*g)
	up = o.un(ops.GeluErf, up)
	up = o.un(ops.GeluErf, m.Up2.forward(o, up))
	side := 4 * g
	c8 := C / 8
	upf := o.reshape(up, c8, side*side)
	nm := len(m.Hyper)
	hyp := make([]*tensor.Tensor, nm)
	for i, h := range m.Hyper {
		hyp[i] = h.forward(o, o.reshape(o.narrow(queries, 1, 1+i, 1), 1, C))
	}
	masks := o.do(func() (*tensor.Tensor, error) { return ops.MatMul(o.cat(0, hyp...), upf) }) // (masks, side²)
	iou := m.IoUHead.forward(o, o.reshape(o.narrow(queries, 1, 0, 1), 1, C))
	first, n := 0, 1
	if multimask {
		first, n = 1, nm-1
	}
	masks = o.reshape(o.narrow(masks, 0, first, n), 1, n, side, side)
	iou = o.narrow(iou, 1, first, n)
	// post_process_masks: to the padded input size, crop, to the image size.
	S2 := m.Cfg.Vision.ImageSize
	if p := m.Proc.PadSize; p != nil && p["height"] > 0 {
		S2 = p["height"]
	}
	full := o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(masks, S2, S2, false) })
	full = o.narrow(o.narrow(full, 2, 0, im.ResizedH), 3, 0, im.ResizedW)
	full = o.reshape(full, 1, n, im.ResizedH, im.ResizedW)
	full = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(full, im.OrigH, im.OrigW, false) })
	if o.err != nil {
		return nil, o.err
	}
	host := func(t *tensor.Tensor) ([]float32, error) {
		h, err := t.To(device.CPU())
		if err != nil {
			return nil, err
		}
		if h, err = h.Contiguous(); err != nil {
			return nil, err
		}
		return append([]float32(nil), tensor.MustSlice[float32](h)...), nil
	}
	r := &SAMResult{LowResSide: side, W: im.OrigW, H: im.OrigH}
	if r.LowRes, err = host(masks); err != nil {
		return nil, err
	}
	if r.IoU, err = host(iou); err != nil {
		return nil, err
	}
	if r.Masks, err = host(full); err != nil {
		return nil, err
	}
	return r, nil
}

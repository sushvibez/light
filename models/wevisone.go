package models

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// WeVisOne-VL (Tencent/WeVisOne-VL, tencent/WeVisOne-VL-2B / -4B) is a
// Qwen3-VL checkpoint (Qwen3VLForConditionalGeneration, coordinate tokens
// <0> .. <1000> and an <OBJ> token in its vocabulary) plus a 9.6M-parameter
// pixel decoder, the mask_decoder.pt sidecar. Detection, grounding,
// pointing, counting and OCR are plain generation: boxes come back as text
// (ParseWeVisOnePredictions). For segmentation and matting the reply puts
// <OBJ> after each box; the reply is then teacher-forced through the model
// once more (WeVisOneTeacherForce) and the decoder turns each <OBJ>'s
// last-layer hidden state (before the final norm), its box and the vision
// tower's pre-merge features of four blocks into a full-resolution alpha
// matte (WeVisOneDecoder.Forward).

// WeVisOneDecoderConfig is the sidecar's cfg (Qwen3VLSegConfig).
type WeVisOneDecoderConfig struct {
	VisionFeatureLayers []int `json:"vision_feature_layers"`
	HiddenDim           int   `json:"hidden_dim"`
	MaskFeatureDim      int   `json:"mask_feature_dim"`
	NumFourierFreqs     int   `json:"num_fourier_freqs"`
	EncoderLayers       int   `json:"msda_encoder_layers"`
	NumLevels           int   `json:"msda_num_levels"`
	NumPoints           int   `json:"msda_num_points"`
	Layers              int   `json:"transformer_layers"`
	Heads               int   `json:"transformer_heads"`
	FFNDim              int   `json:"transformer_ffn_dim"`
	GroupNormGroups     int   `json:"group_norm_groups"`
	StemMidDim          int   `json:"stem_mid_dim"`
	AlphaDim            int   `json:"alpha_cascade_dim"`
	AlphaBlocks         int   `json:"alpha_cascade_blocks"`
	CNNImageSize        int   `json:"cnn_image_size"`
}

// WeVisOneDefaultDecoderConfig is the released decoder's configuration
// (configs/wevisone_vl_v1_decoder.json).
func WeVisOneDefaultDecoderConfig() WeVisOneDecoderConfig {
	return WeVisOneDecoderConfig{VisionFeatureLayers: []int{5, 11, 17, 23}, HiddenDim: 192, MaskFeatureDim: 64,
		NumFourierFreqs: 32, EncoderLayers: 3, NumLevels: 4, NumPoints: 4, Layers: 6, Heads: 8, FFNDim: 768,
		GroupNormGroups: 32, StemMidDim: 128, AlphaDim: 48, AlphaBlocks: 2, CNNImageSize: 1024}
}

// WeVisOneDecoder is WeVisOneMaskDecoder: a convolutional encoder over the
// four pre-merge ViT levels, a box-guided query decoder (self-attention and
// multi-scale deformable cross-attention, one query per <OBJ>), a pixel
// fusion path to S/2 with a shallow RGB stem, a dynamic-kernel coarse mask
// and the S/4 -> S/2 -> S/1 alpha cascade.
type WeVisOneDecoder struct {
	Cfg        WeVisOneDecoderConfig
	SegTokenID int64 // the <OBJ> id the sidecar records (0 when absent)

	inProj     []wvConvGN
	levelEmbed []float32 // (levels, d)
	enc        []*wvEncLayer

	content, boxFC1, boxFC2 *nn.Linear
	contentNorm, posNorm    wvLN
	dec                     []*wvDecLayer

	lateral      []conv2dLayer
	fpnOut       []wvConvGN
	up1, up2     conv2dLayer
	s2up         conv2dLayer
	stem1, stem2 wvConvGN
	fpnProj      conv2dLayer
	cnnProj      conv2dLayer
	smoothGN     wvGN
	smoothConv   conv2dLayer
	kern1, kern2 *nn.Linear
	alpha        *wvAlpha
	dev          device.Device
}

// WeVisOneMasks are the decoder's outputs for Q queries: full-resolution
// logits (Q, S, S), the S/2 refinement (Q, S/2, S/2) and the coarse
// dynamic-kernel logits (Q, S/2, S/2); the rest are intermediates for tests.
type WeVisOneMasks struct {
	Logits, Aux, Coarse *tensor.Tensor
	Memory              *tensor.Tensor // (1, levels·h·w, d)
	Content, QueryPos   *tensor.Tensor // (Q, d)
	Queries             *tensor.Tensor // (Q, d)
	PixelFeature        *tensor.Tensor // (1, mask_dim, S/2, S/2)
}

type wvGN struct {
	W, B *tensor.Tensor
	G    int
}

func (g wvGN) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.GroupNorm(x, g.W, g.B, g.G, 1e-5) })
}

type wvLN struct{ W, B *tensor.Tensor }

func (n wvLN) forward(o *iop, x *tensor.Tensor) *tensor.Tensor { return o.ln(x, n.W, n.B, 1e-5) }

// wvConvGN is a convolution followed by a GroupNorm (GELU at the call site).
type wvConvGN struct {
	C conv2dLayer
	N wvGN
}

func (c wvConvGN) forward(o *iop, x *tensor.Tensor, gelu bool) *tensor.Tensor {
	y := c.N.forward(o, c.C.forward(o, x))
	if gelu {
		y = o.un(ops.GeluErf, y)
	}
	return y
}

type wvEncLayer struct {
	dw     [9]*tensor.Tensor // the depthwise 3x3 taps, (1, d, 1, 1) each
	pw     conv2dLayer
	n1, n2 wvLN
	l1, l2 *nn.Linear
}

type wvDecLayer struct {
	q, k, v, out       *nn.Linear
	off, attnW         *nn.Linear
	value, outProj     *nn.Linear
	n1, n2, n3         wvLN
	l1, l2             *nn.Linear
	heads, levels, pts int
}

type wvAlphaBlock struct {
	n1, n2 wvGN
	c1, c2 conv2dLayer
}

type wvAlpha struct {
	semantic, rgbS4, rgbS2, rgbS1 wvConvGN
	coarseS4, coarseS2            wvConvGN
	prevS2, prevS1                wvConvGN
	fuseS4, fuseS2, fuseS1        []conv2dLayer // the 1x1 fusion conv split per input
	blocksS4, blocksS2, blocksS1  []wvAlphaBlock
	upS4, upS2                    *tensor.Tensor // ConvTranspose2d (C, C, 4, 4)
	qS4, qS2, qS1                 *nn.Linear
	outS4, outS2, outS1           conv2dLayer
	channels                      int
}

// wvGroups is _group_norm's group count: min(groups, channels), lowered
// until it divides channels.
func wvGroups(channels, groups int) int {
	g := min(groups, channels)
	for channels%g != 0 {
		g--
	}
	return g
}

// LoadWeVisOneDecoder loads the pixel decoder from the release's
// mask_decoder.pt ({"state_dict", "cfg", "seg_token_id", ...}) or from a
// .safetensors state dict (then cfg is the default unless a
// wevisone_decoder_config JSON is passed in cfgJSON) at F32 on dev.
func LoadWeVisOneDecoder(path string, cfgJSON []byte, dev device.Device) (*WeVisOneDecoder, error) {
	cfg := WeVisOneDefaultDecoderConfig()
	var sd map[string]*tensor.Tensor
	var seg int64
	var err error
	if strings.HasSuffix(path, ".safetensors") {
		if sd, _, err = safetensors.LoadFiles([]string{path}, device.CPU()); err != nil {
			return nil, err
		}
	} else {
		if sd, err = pth.Load(path, "state_dict", device.CPU()); err != nil {
			return nil, fmt.Errorf("wevisone decoder: %w", err)
		}
		if v, ok, err := pth.Value(path, "cfg"); err != nil {
			return nil, err
		} else if ok && cfgJSON == nil {
			if cfgJSON, err = json.Marshal(v); err != nil {
				return nil, err
			}
		}
		if v, ok, err := pth.Value(path, "seg_token_id"); err != nil {
			return nil, err
		} else if id, isInt := v.(int64); ok && isInt {
			seg = id
		}
	}
	if cfgJSON != nil {
		if err := json.Unmarshal(cfgJSON, &cfg); err != nil {
			return nil, fmt.Errorf("wevisone decoder config: %w", err)
		}
	}
	if len(cfg.VisionFeatureLayers) != cfg.NumLevels {
		return nil, fmt.Errorf("wevisone decoder: %d feature layers for %d levels", len(cfg.VisionFeatureLayers), cfg.NumLevels)
	}
	l := &idolLoader{hf: sd, dev: dev}
	d := &WeVisOneDecoder{Cfg: cfg, SegTokenID: seg, dev: dev}
	G := cfg.GroupNormGroups
	gn := func(name string, ch int) wvGN {
		return wvGN{W: l.param(name + ".weight"), B: l.param(name + ".bias"), G: wvGroups(ch, G)}
	}
	ln := func(name string) wvLN { return wvLN{W: l.param(name + ".weight"), B: l.param(name + ".bias")} }
	D, M := cfg.HiddenDim, cfg.MaskFeatureDim
	if M <= 0 {
		M = D
	}
	for i := range cfg.NumLevels {
		p := fmt.Sprintf("visual_encoder.input_proj.%d", i)
		d.inProj = append(d.inProj, wvConvGN{C: l.conv2d(p+".0", 1, 0), N: gn(p+".1", D)})
	}
	d.levelEmbed = l.host("visual_encoder.level_embed")
	for j := range cfg.EncoderLayers {
		p := fmt.Sprintf("visual_encoder.encoder.layers.%d.", j)
		e := &wvEncLayer{pw: l.conv2d(p+"pointwise", 1, 0), n1: ln(p + "norm1"), n2: ln(p + "norm2"),
			l1: l.linear(p + "linear1"), l2: l.linear(p + "linear2")}
		w := l.host(p + "depthwise.weight") // (d, 1, 3, 3)
		for t := range 9 {
			tap := make([]float32, D)
			for c := range D {
				if len(w) == 9*D {
					tap[c] = w[c*9+t]
				}
			}
			e.dw[t] = l.do(func() (*tensor.Tensor, error) { return tensor.New(tap, []int{1, D, 1, 1}, dev) })
		}
		d.enc = append(d.enc, e)
	}
	d.content = l.linear("query_builder.content_proj")
	d.boxFC1 = l.linear("query_builder.box_position.mlp.0")
	d.boxFC2 = l.linear("query_builder.box_position.mlp.2")
	d.contentNorm, d.posNorm = ln("query_builder.content_norm"), ln("query_builder.position_norm")
	for j := range cfg.Layers {
		p := fmt.Sprintf("transformer.layers.%d.", j)
		if w, ok := sd[p+"self_attn.in_proj_weight"]; ok && l.err == nil {
			b := sd[p+"self_attn.in_proj_bias"]
			for i, n := range []string{"q", "k", "v"} {
				ws := l.do(func() (*tensor.Tensor, error) { return narrowContig(w, 0, i*D, D) })
				sd[p+"self_attn."+n+".weight"] = ws
				if b != nil {
					sd[p+"self_attn."+n+".bias"] = l.do(func() (*tensor.Tensor, error) { return narrowContig(b, 0, i*D, D) })
				}
			}
		}
		d.dec = append(d.dec, &wvDecLayer{
			q: l.linear(p + "self_attn.q"), k: l.linear(p + "self_attn.k"), v: l.linear(p + "self_attn.v"),
			out: l.linear(p + "self_attn.out_proj"),
			off: l.linear(p + "cross_attn.sampling_offsets"), attnW: l.linear(p + "cross_attn.attention_weights"),
			value: l.linear(p + "cross_attn.value_proj"), outProj: l.linear(p + "cross_attn.output_proj"),
			n1: ln(p + "norm1"), n2: ln(p + "norm2"), n3: ln(p + "norm3"),
			l1: l.linear(p + "linear1"), l2: l.linear(p + "linear2"),
			heads: cfg.Heads, levels: cfg.NumLevels, pts: cfg.NumPoints,
		})
	}
	for i := range cfg.NumLevels {
		d.lateral = append(d.lateral, l.conv2d(fmt.Sprintf("pixel_fusion.fpn.lateral.%d", i), 1, 0))
	}
	for i := range cfg.NumLevels - 1 {
		p := fmt.Sprintf("pixel_fusion.fpn.output.%d", i)
		d.fpnOut = append(d.fpnOut, wvConvGN{C: l.conv2d(p+".0", 1, 1), N: gn(p+".1", D)})
	}
	d.up1 = l.conv2d("pixel_fusion.upsample.0.conv", 1, 1)
	d.up2 = l.conv2d("pixel_fusion.upsample.1.conv", 1, 1)
	d.s2up = l.conv2d("pixel_fusion.s2_upsample.conv", 1, 1)
	d.stem1 = wvConvGN{C: l.conv2d("pixel_fusion.cnn.net.0", 2, 1), N: gn("pixel_fusion.cnn.net.1", cfg.StemMidDim)}
	d.stem2 = wvConvGN{C: l.conv2d("pixel_fusion.cnn.net.3", 1, 1), N: gn("pixel_fusion.cnn.net.4", M)}
	d.fpnProj = l.conv2d("pixel_fusion.fpn_proj", 1, 0)
	d.cnnProj = l.conv2d("pixel_fusion.cnn_proj", 1, 0)
	d.smoothGN = gn("pixel_fusion.smooth.0", M)
	d.smoothConv = l.conv2d("pixel_fusion.smooth.2", 1, 1)
	d.kern1, d.kern2 = l.linear("mask_predictor.kernel.0"), l.linear("mask_predictor.kernel.2")

	C := cfg.AlphaDim
	aG := min(G, C)
	agn := func(name string) wvGN {
		return wvGN{W: l.param(name + ".weight"), B: l.param(name + ".bias"), G: wvGroups(C, aG)}
	}
	proj := func(name string) wvConvGN {
		return wvConvGN{C: l.conv2d("highres_refine."+name+".0", 1, 1), N: agn("highres_refine." + name + ".1")}
	}
	split := func(name string, parts int) []conv2dLayer {
		w, ok := sd["highres_refine."+name+".weight"]
		if !ok {
			l.err = fmt.Errorf("wevisone decoder: missing highres_refine.%s.weight", name)
			return nil
		}
		var out []conv2dLayer
		for i := range parts {
			k := fmt.Sprintf("highres_refine.%s.part%d.weight", name, i)
			sd[k] = l.do(func() (*tensor.Tensor, error) {
				n, err := w.Narrow(1, i*C, C)
				if err != nil {
					return nil, err
				}
				return n.Contiguous()
			})
			out = append(out, l.conv2d(strings.TrimSuffix(k, ".weight"), 1, 0))
		}
		return out
	}
	blocks := func(name string) []wvAlphaBlock {
		var bs []wvAlphaBlock
		for b := range cfg.AlphaBlocks {
			p := fmt.Sprintf("highres_refine.%s.%d.net.", name, b)
			bs = append(bs, wvAlphaBlock{n1: agn(p + "0"), c1: l.conv2d(p+"2", 1, 1), n2: agn(p + "3"), c2: l.conv2d(p+"5", 1, 1)})
		}
		return bs
	}
	d.alpha = &wvAlpha{
		semantic: proj("semantic"), rgbS4: proj("rgb_s4"), rgbS2: proj("rgb_s2"), rgbS1: proj("rgb_s1"),
		coarseS4: proj("coarse_s4"), coarseS2: proj("coarse_s2"), prevS2: proj("previous_s2"), prevS1: proj("previous_s1"),
		fuseS4: split("fuse_s4", 3), fuseS2: split("fuse_s2", 5), fuseS1: split("fuse_s1", 4),
		blocksS4: blocks("blocks_s4"), blocksS2: blocks("blocks_s2"), blocksS1: blocks("blocks_s1"),
		upS4: l.param("highres_refine.up_s4_to_s2.weight"), upS2: l.param("highres_refine.up_s2_to_s1.weight"),
		qS4: l.linear("highres_refine.query_s4"), qS2: l.linear("highres_refine.query_s2"), qS1: l.linear("highres_refine.query_s1"),
		outS4: l.conv2d("highres_refine.output_s4", 1, 0), outS2: l.conv2d("highres_refine.output_s2", 1, 0),
		outS1: l.conv2d("highres_refine.output_s1", 1, 0), channels: C,
	}
	if l.err != nil {
		return nil, fmt.Errorf("wevisone decoder: %w", l.err)
	}
	if len(d.levelEmbed) != cfg.NumLevels*D {
		return nil, fmt.Errorf("wevisone decoder: level_embed has %d values, want %d x %d (config mismatch?)", len(d.levelEmbed), cfg.NumLevels, D)
	}
	return d, nil
}

// Forward runs the decoder: image is the photo resized to
// Cfg.CNNImageSize² (Pillow bicubic) as (1, 3, S, S) in [0, 1], feats the
// pre-merge ViT maps (1, C, h, w) of Cfg.VisionFeatureLayers in order
// (WeVisOnePremergeMaps), tSeg the <OBJ> hidden states (Q, llm_dim) and
// boxes their normalised x1, y1, x2, y2.
func (d *WeVisOneDecoder) Forward(image *tensor.Tensor, feats []*tensor.Tensor, tSeg *tensor.Tensor, boxes [][4]float32) (*WeVisOneMasks, error) {
	cfg := d.Cfg
	S := cfg.CNNImageSize
	if image.Rank() != 4 || image.Dim(1) != 3 || image.Dim(2) != S || image.Dim(3) != S {
		return nil, fmt.Errorf("wevisone decoder: image must be (1, 3, %d, %d), got %v", S, S, image.Shape())
	}
	if len(feats) != cfg.NumLevels {
		return nil, fmt.Errorf("wevisone decoder: %d feature levels, want %d", len(feats), cfg.NumLevels)
	}
	Q := len(boxes)
	if tSeg.Rank() != 2 || tSeg.Dim(0) != Q {
		return nil, fmt.Errorf("wevisone decoder: %v <OBJ> states for %d boxes", tSeg.Shape(), Q)
	}
	h, w := feats[0].Dim(2), feats[0].Dim(3)
	for _, f := range feats {
		if f.Dim(2) != h || f.Dim(3) != w {
			return nil, fmt.Errorf("wevisone decoder: the levels must share one grid")
		}
	}
	o := &iop{}
	out := &WeVisOneMasks{}
	maps, memory := d.encode(o, feats)
	out.Memory = memory
	content, qpos := d.queryBuilder(o, tSeg, boxes)
	out.Content, out.QueryPos = content, qpos
	queries := d.transformer(o, content, qpos, boxes, memory, h, w)
	out.Queries = queries
	pixel := d.pixelFusion(o, image, maps)
	out.PixelFeature = pixel
	coarse := d.maskPredictor(o, queries, pixel)
	out.Coarse = coarse
	out.Logits, out.Aux = d.cascade(o, image, pixel, queries, coarse)
	if o.err != nil {
		return nil, fmt.Errorf("wevisone decoder: %w", o.err)
	}
	return out, nil
}

// encode is SameScaleMSDAEncoder: per-level 1x1 projection + GroupNorm,
// sine positions plus level embeddings, then the depthwise-conv encoder
// layers over all levels (they share one grid, so they run as a batch).
// It returns the encoded maps (1, d, h, w) per level and the flattened
// memory (1, levels·h·w, d).
func (d *WeVisOneDecoder) encode(o *iop, feats []*tensor.Tensor) ([]*tensor.Tensor, *tensor.Tensor) {
	L, D := d.Cfg.NumLevels, d.Cfg.HiddenDim
	h, w := feats[0].Dim(2), feats[0].Dim(3)
	var proj []*tensor.Tensor
	for i, f := range feats {
		proj = append(proj, d.inProj[i].forward(o, f, false))
	}
	x := o.cat(0, proj...)                             // (L, d, h, w)
	src := o.reshape(o.perm(x, 0, 2, 3, 1), L, h*w, D) // (L, hw, d)
	sine := wvSine2D(h, w, D)
	pos := make([]float32, L*h*w*D)
	for l := range L {
		for t := range h * w {
			for c := range D {
				pos[(l*h*w+t)*D+c] = sine[t*D+c] + d.levelEmbed[l*D+c]
			}
		}
	}
	posT := o.do(func() (*tensor.Tensor, error) { return tensor.New(pos, []int{L, h * w, D}, d.dev) })
	for _, e := range d.enc {
		xi := o.reshape(o.perm(o.add(src, posT), 0, 2, 1), L, D, h, w)
		mixed := e.pw.forward(o, o.un(ops.GeluErf, wvDepthwise3x3(o, xi, e.dw)))
		mixed = o.reshape(o.perm(mixed, 0, 2, 3, 1), L, h*w, D)
		src = e.n1.forward(o, o.add(src, mixed))
		src = e.n2.forward(o, o.add(src, o.lin(e.l2, o.un(ops.GeluErf, o.lin(e.l1, src)))))
	}
	var maps []*tensor.Tensor
	for l := range L {
		m := o.narrow(src, 0, l, 1)
		maps = append(maps, o.reshape(o.perm(m, 0, 2, 1), 1, D, h, w))
	}
	return maps, o.reshape(src, 1, L*h*w, D)
}

// wvDepthwise3x3 is a bias-free depthwise 3x3 convolution (padding 1) of x
// (N, C, H, W) as nine shifted multiply-adds.
func wvDepthwise3x3(o *iop, x *tensor.Tensor, taps [9]*tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	H, W := x.Dim(2), x.Dim(3)
	xp := o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, 1, 1) })
	xp = o.do(func() (*tensor.Tensor, error) { return ops.Pad(xp, 3, 1, 1) })
	var acc *tensor.Tensor
	for ky := range 3 {
		for kx := range 3 {
			s := o.do(func() (*tensor.Tensor, error) {
				v, err := xp.Narrow(2, ky, H)
				if err != nil {
					return nil, err
				}
				if v, err = v.Narrow(3, kx, W); err != nil {
					return nil, err
				}
				return v.Contiguous()
			})
			t := o.mul(s, taps[ky*3+kx])
			if acc == nil {
				acc = t
			} else {
				acc = o.add(acc, t)
			}
		}
	}
	return acc
}

// wvSine2D is PositionEmbeddingSine2D for an h x w grid as (h·w, d) rows:
// the first d/2 channels encode y, the rest x, sin / cos interleaved.
func wvSine2D(h, w, D int) []float32 {
	npf := D / 2
	twoPi := float32(2 * math.Pi)
	dimT := make([]float32, npf)
	for k := range npf {
		e := float32(2) * float32(k/2) / float32(npf)
		dimT[k] = float32(math.Pow(10000, float64(e)))
	}
	enc := func(v float32, dst []float32) {
		for k := range npf {
			p := v / dimT[k]
			if k%2 == 0 {
				dst[k] = float32(math.Sin(float64(p)))
			} else {
				dst[k] = float32(math.Cos(float64(p)))
			}
		}
	}
	out := make([]float32, h*w*D)
	for i := range h {
		y := (float32(i) + 0.5) / float32(max(h, 1)) * twoPi
		for j := range w {
			x := (float32(j) + 0.5) / float32(max(w, 1)) * twoPi
			row := out[(i*w+j)*D : (i*w+j+1)*D]
			enc(y, row[:npf])
			enc(x, row[npf:])
		}
	}
	return out
}

// wvBoxFourier is BoxFourierEncoder's fixed part for one box: the sin / cos
// features of x1, y1, 0.2·log(w) + 0.5 and 0.2·log(h) + 0.5 at frequencies
// 2^k, computed in F32 on the host (the high frequencies need exact F32
// phases, which GPU sin / cos do not give; every step is rounded to F32 on
// its own, as torch does). At 2^31 one ulp of log(w) moves the phase by
// hundreds of radians: torch's F32 log (MKL on the CPU, CUDA's logf on a
// GPU) is not correctly rounded on about 3.5% of box widths, so for those
// boxes the release's own high-frequency width / height features depend on
// the machine; Light uses the correctly rounded log.
func wvBoxFourier(b [4]float32, F int) []float32 {
	wd := max(b[2]-b[0], 1e-6)
	ht := max(b[3]-b[1], 1e-6)
	ew := float32(float32(0.2)*float32(math.Log(float64(wd)))) + 0.5
	eh := float32(float32(0.2)*float32(math.Log(float64(ht)))) + 0.5
	twoPi := float32(2 * math.Pi)
	out := make([]float32, 0, 8*F)
	for _, v := range []float32{b[0], b[1], ew, eh} {
		base := float32(twoPi * v)
		sin, cos := make([]float32, F), make([]float32, F)
		f := float32(1)
		for k := range F {
			p := float32(base * f)
			sin[k], cos[k] = float32(math.Sin(float64(p))), float32(math.Cos(float64(p)))
			f *= 2
		}
		out = append(append(out, sin...), cos...)
	}
	return out
}

// queryBuilder is MaskQueryBuilder: content = LN(proj(<OBJ> state)),
// position = LN(MLP(box Fourier features)).
func (d *WeVisOneDecoder) queryBuilder(o *iop, tSeg *tensor.Tensor, boxes [][4]float32) (*tensor.Tensor, *tensor.Tensor) {
	F := d.Cfg.NumFourierFreqs
	var feats []float32
	for _, b := range boxes {
		feats = append(feats, wvBoxFourier(b, F)...)
	}
	ft := o.do(func() (*tensor.Tensor, error) { return tensor.New(feats, []int{len(boxes), 8 * F}, d.dev) })
	content := d.contentNorm.forward(o, o.lin(d.content, tSeg))
	pos := d.posNorm.forward(o, o.lin(d.boxFC2, o.un(ops.GeluErf, o.lin(d.boxFC1, ft))))
	return content, pos
}

// transformer is DINOMaskDecoder: per layer self-attention among the
// queries, deformable cross-attention into the memory around each box,
// then the FFN, each post-norm.
func (d *WeVisOneDecoder) transformer(o *iop, content, qpos *tensor.Tensor, boxes [][4]float32, memory *tensor.Tensor, h, w int) *tensor.Tensor {
	Q, D := len(boxes), d.Cfg.HiddenDim
	refs := make([][4]float32, Q) // cx, cy, w, h of the clamped boxes
	for i, b := range boxes {
		var c [4]float32
		for k := range 4 {
			c[k] = min(max(b[k], 0), 1)
		}
		refs[i] = [4]float32{(c[0] + c[2]) * 0.5, (c[1] + c[3]) * 0.5, max(c[2]-c[0], 1e-4), max(c[3]-c[1], 1e-4)}
	}
	target := o.reshape(content, 1, Q, D)
	qp := o.reshape(qpos, 1, Q, D)
	for _, ly := range d.dec {
		qk := o.add(target, qp)
		sa := o.lin(ly.out, mha(o, o.lin(ly.q, qk), o.lin(ly.k, qk), o.lin(ly.v, target), ly.heads, nil))
		target = ly.n1.forward(o, o.add(target, sa))
		ca := ly.crossAttn(o, o.add(target, qp), refs, memory, h, w, d.dev)
		target = ly.n2.forward(o, o.add(target, ca))
		target = ly.n3.forward(o, o.add(target, o.lin(ly.l2, o.un(ops.GeluErf, o.lin(ly.l1, target)))))
	}
	return o.reshape(target, Q, D)
}

// crossAttn is MultiScaleDeformableAttention with box references
// (reference_points (cx, cy, w, h)): each head samples Points points per
// level at ref_xy + offset / Points · ref_wh / 2 with bilinear
// grid_sample (zero padding, align_corners false) and mixes them by its
// softmax weights. The projections run on the device; the sampling (a few
// hundred points per query) runs on the host.
func (ly *wvDecLayer) crossAttn(o *iop, query *tensor.Tensor, refs [][4]float32, memory *tensor.Tensor, h, w int, dev device.Device) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	Q := len(refs)
	H, L, P := ly.heads, ly.levels, ly.pts
	value := o.toHost(o.lin(ly.value, memory)) // (L·h·w, d)
	offs := o.toHost(o.lin(ly.off, query))     // (Q, H·L·P·2)
	logits := o.toHost(o.lin(ly.attnW, query)) // (Q, H·L·P)
	if o.err != nil {
		return nil
	}
	D := len(value) / (L * h * w)
	hd := D / H
	res := make([]float32, Q*D)
	acc := make([]float64, hd)
	for q := range Q {
		r := refs[q]
		for hh := range H {
			// Softmax over the head's L·P logits.
			lg := logits[(q*H+hh)*L*P : (q*H+hh+1)*L*P]
			mx := lg[0]
			for _, v := range lg {
				mx = max(mx, v)
			}
			wts := make([]float64, L*P)
			sum := 0.0
			for i, v := range lg {
				wts[i] = math.Exp(float64(v - mx))
				sum += wts[i]
			}
			clear(acc)
			for lv := range L {
				base := lv * h * w
				for p := range P {
					oi := (((q*H+hh)*L+lv)*P + p) * 2
					lx := r[0] + offs[oi]/float32(P)*r[2]*0.5
					ly2 := r[1] + offs[oi+1]/float32(P)*r[3]*0.5
					// grid_sample, align_corners false: pixel = loc·size − 0.5.
					gx := float64(lx)*float64(w) - 0.5
					gy := float64(ly2)*float64(h) - 0.5
					x0, y0 := int(math.Floor(gx)), int(math.Floor(gy))
					fx, fy := gx-float64(x0), gy-float64(y0)
					a := wts[lv*P+p] / sum
					for dy := range 2 {
						yy := y0 + dy
						if yy < 0 || yy >= h {
							continue
						}
						wy := fy
						if dy == 0 {
							wy = 1 - fy
						}
						for dx := range 2 {
							xx := x0 + dx
							if xx < 0 || xx >= w {
								continue
							}
							wx := fx
							if dx == 0 {
								wx = 1 - fx
							}
							k := a * wy * wx
							row := value[(base+yy*w+xx)*D+hh*hd : (base+yy*w+xx)*D+(hh+1)*hd]
							for c, v := range row {
								acc[c] += k * float64(v)
							}
						}
					}
				}
			}
			for c := range hd {
				res[q*D+hh*hd+c] = float32(acc[c])
			}
		}
	}
	t := o.do(func() (*tensor.Tensor, error) { return tensor.New(res, []int{1, Q, D}, dev) })
	return o.lin(ly.outProj, t)
}

// resize is F.interpolate(mode="bilinear", align_corners=False) to (oh, ow).
func wvResize(o *iop, x *tensor.Tensor, oh, ow int) *tensor.Tensor {
	if o.err != nil || x.Dim(2) == oh && x.Dim(3) == ow {
		return x
	}
	return o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(x, oh, ow, false) })
}

// pixelFusion is AdditivePixelFusion: the FPN over the encoded levels,
// two pixel-shuffle x2 stages, resized to S/4, smoothed, a residual x2
// stage to S/2, plus the RGB stem's projection.
func (d *WeVisOneDecoder) pixelFusion(o *iop, image *tensor.Tensor, maps []*tensor.Tensor) *tensor.Tensor {
	L := len(maps)
	fused := d.lateral[L-1].forward(o, maps[L-1])
	idx := 0
	for lv := L - 2; lv >= 0; lv-- {
		fused = o.add(fused, d.lateral[lv].forward(o, maps[lv]))
		fused = d.fpnOut[idx].forward(o, fused, true)
		idx++
	}
	shuffle := func(c conv2dLayer, x *tensor.Tensor) *tensor.Tensor {
		y := c.forward(o, x)
		return o.do(func() (*tensor.Tensor, error) { return ops.PixelShuffle(y, 2) })
	}
	fpn := o.un(ops.GeluErf, shuffle(d.up1, fused))
	fpn = o.un(ops.GeluErf, shuffle(d.up2, fpn))
	cnn := d.stem2.forward(o, d.stem1.forward(o, image, true), true)
	if o.err != nil {
		return nil
	}
	th, tw := max(1, cnn.Dim(2)/2), max(1, cnn.Dim(3)/2)
	if sh, sw := fpn.Dim(2), fpn.Dim(3); sh != th || sw != tw {
		ph, pw := min(sh, th), min(sw, tw)
		if ph != sh || pw != sw {
			fpn = o.do(func() (*tensor.Tensor, error) { return ops.AdaptiveAvgPool2d(fpn, ph, pw) })
		}
		fpn = wvResize(o, fpn, th, tw)
	}
	f := d.smoothConv.forward(o, o.un(ops.GeluErf, d.smoothGN.forward(o, d.fpnProj.forward(o, fpn))))
	if o.err != nil {
		return nil
	}
	f = o.add(wvResize(o, f, 2*f.Dim(2), 2*f.Dim(3)), shuffle(d.s2up, f))
	return o.add(f, d.cnnProj.forward(o, cnn))
}

// maskPredictor is DynamicMaskPredictor: per query an MLP gives a kernel
// over the pixel feature's channels and a bias; the coarse logits are
// their dot product at every S/2 pixel, (Q, S/2, S/2).
func (d *WeVisOneDecoder) maskPredictor(o *iop, queries, pixel *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	M, H, W := pixel.Dim(1), pixel.Dim(2), pixel.Dim(3)
	Q := queries.Dim(0)
	params := o.lin(d.kern2, o.un(ops.GeluErf, o.lin(d.kern1, queries))) // (Q, M+1)
	kern := o.do(func() (*tensor.Tensor, error) {
		v, err := params.Narrow(1, 0, M)
		if err != nil {
			return nil, err
		}
		return v.Contiguous()
	})
	bias := o.do(func() (*tensor.Tensor, error) {
		v, err := params.Narrow(1, M, 1)
		if err != nil {
			return nil, err
		}
		return v.Contiguous()
	})
	logits := o.add(o.matmul(kern, o.reshape(pixel, M, H*W)), bias)
	return o.reshape(logits, Q, H, W)
}

// cascade is FullCanvasAlphaCascadeHead, one query at a time: the fusion
// 1x1 convolutions are split per input so the shared parts (semantic and
// RGB features) are computed once.
func (d *WeVisOneDecoder) cascade(o *iop, image, pixel, queries, coarse *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
	if o.err != nil {
		return nil, nil
	}
	a := d.alpha
	C := a.channels
	S := image.Dim(2)
	s2h, s2w := coarse.Dim(1), coarse.Dim(2)
	if S != 2*s2h || image.Dim(3) != 2*s2w {
		o.err = fmt.Errorf("alpha cascade: image %v is not twice the coarse %dx%d canvas", image.Shape(), s2h, s2w)
		return nil, nil
	}
	s4h, s4w := max(1, s2h/2), max(1, s2w/2)
	semS2 := a.semantic.forward(o, pixel, true)
	semS4 := wvResize(o, semS2, s4h, s4w)
	rgbS4 := a.rgbS4.forward(o, wvResize(o, image, s4h, s4w), true)
	rgbS2 := a.rgbS2.forward(o, wvResize(o, image, s2h, s2w), true)
	shared4 := o.add(a.fuseS4[0].forward(o, semS4), a.fuseS4[1].forward(o, rgbS4))
	shared2 := o.add(a.fuseS2[1].forward(o, semS2), a.fuseS2[2].forward(o, rgbS2))
	semS1 := wvResize(o, semS2, S, image.Dim(3))
	rgbS1 := a.rgbS1.forward(o, image, true)
	shared1 := o.add(a.fuseS1[1].forward(o, semS1), a.fuseS1[2].forward(o, rgbS1))
	cond := func(f, q *tensor.Tensor, lin *nn.Linear) *tensor.Tensor {
		p := o.toHost(o.lin(lin, q)) // (1, 2C)
		if o.err != nil {
			return nil
		}
		mul, add := make([]float32, C), make([]float32, C)
		for c := range C {
			mul[c] = 1 + 0.1*float32(math.Tanh(float64(p[c])))
			add[c] = 0.1 * p[C+c]
		}
		mt := o.do(func() (*tensor.Tensor, error) { return tensor.New(mul, []int{1, C, 1, 1}, d.dev) })
		at := o.do(func() (*tensor.Tensor, error) { return tensor.New(add, []int{1, C, 1, 1}, d.dev) })
		return o.add(o.mul(f, mt), at)
	}
	run := func(bs []wvAlphaBlock, f *tensor.Tensor) *tensor.Tensor {
		for _, b := range bs {
			r := b.c1.forward(o, o.un(ops.GeluErf, b.n1.forward(o, f)))
			r = b.c2.forward(o, o.un(ops.GeluErf, b.n2.forward(o, r)))
			f = o.add(f, r)
		}
		return f
	}
	convT := func(x, w *tensor.Tensor) *tensor.Tensor {
		return o.do(func() (*tensor.Tensor, error) {
			return ops.ConvTranspose2d(x, w, nil, ops.ConvTranspose2dOpts{Stride: [2]int{2, 2}, Padding: [2]int{1, 1}})
		})
	}
	var s1s, s2s []*tensor.Tensor
	for i := range queries.Dim(0) {
		q := o.narrow(queries, 0, i, 1)
		c := o.reshape(o.narrow(coarse, 0, i, 1), 1, 1, s2h, s2w)
		cS4 := wvResize(o, c, s4h, s4w)
		f4 := o.add(shared4, a.fuseS4[2].forward(o, a.coarseS4.forward(o, cS4, true)))
		f4 = run(a.blocksS4, cond(f4, q, a.qS4))
		l4 := o.add(cS4, a.outS4.forward(o, f4))

		prev2 := wvResize(o, l4, s2h, s2w)
		f2 := o.add(shared2, a.fuseS2[0].forward(o, convT(f4, a.upS4)))
		f2 = o.add(f2, a.fuseS2[3].forward(o, a.coarseS2.forward(o, c, true)))
		f2 = o.add(f2, a.fuseS2[4].forward(o, a.prevS2.forward(o, o.un(ops.Sigmoid, prev2), true)))
		f2 = run(a.blocksS2, cond(f2, q, a.qS2))
		l2 := o.add(c, a.outS2.forward(o, f2))

		prev1 := wvResize(o, l2, S, image.Dim(3))
		f1 := o.add(shared1, a.fuseS1[0].forward(o, convT(f2, a.upS2)))
		f1 = o.add(f1, a.fuseS1[3].forward(o, a.prevS1.forward(o, o.un(ops.Sigmoid, prev1), true)))
		f1 = run(a.blocksS1, cond(f1, q, a.qS1))
		l1 := o.add(prev1, a.outS1.forward(o, f1))
		s1s, s2s = append(s1s, l1), append(s2s, l2)
	}
	s1 := o.reshape(o.cat(0, s1s...), len(s1s), S, image.Dim(3))
	s2 := o.reshape(o.cat(0, s2s...), len(s2s), s2h, s2w)
	return s1, s2
}

// WeVisOneMaskProbs is the engine's _masks_from_logits: sigmoid, then a
// bilinear resize (align_corners false) of each (S, S) map to the photo's
// height x width; one row-major slice per query on the host.
func WeVisOneMaskProbs(logits *tensor.Tensor, width, height int) ([][]float32, error) {
	o := &iop{}
	Q := logits.Dim(0)
	p := o.un(ops.Sigmoid, o.reshape(logits, 1, Q, logits.Dim(1), logits.Dim(2)))
	p = wvResize(o, p, height, width)
	v := o.toHost(p)
	if o.err != nil {
		return nil, o.err
	}
	out := make([][]float32, Q)
	for i := range Q {
		out[i] = v[i*width*height : (i+1)*width*height]
	}
	return out, nil
}

// WeVisOneCanvas is the decoder's RGB input: the photo resized to size x
// size with Pillow's bicubic, scaled to [0, 1], as (1, 3, size, size).
func WeVisOneCanvas(rgb []uint8, w, h, size int, dev device.Device) (*tensor.Tensor, error) {
	r := ResizeRGB(rgb, w, h, size, size)
	px := make([]float32, 3*size*size)
	for i := range size * size {
		for c := range 3 {
			px[c*size*size+i] = float32(r[i*3+c]) / 255
		}
	}
	return tensor.New(px, []int{1, 3, size, size}, dev)
}

// WeVisOnePremergeMaps restores row-major (1, C, h, w) maps from pre-merge
// ViT tokens (h·w, C), which the processor orders merge x merge block by
// block (feature_bridge.premerge_tokens_to_2d).
func WeVisOnePremergeMaps(tokens []*tensor.Tensor, h, w, merge int) ([]*tensor.Tensor, error) {
	if h%merge != 0 || w%merge != 0 {
		return nil, fmt.Errorf("wevisone: pre-merge grid %dx%d not divisible by merge %d", h, w, merge)
	}
	o := &iop{}
	var out []*tensor.Tensor
	for _, t := range tokens {
		if t.Rank() != 2 || t.Dim(0) != h*w {
			return nil, fmt.Errorf("wevisone: pre-merge tokens %v do not match grid %dx%d", t.Shape(), h, w)
		}
		C := t.Dim(1)
		x := o.reshape(t, h/merge, w/merge, merge, merge, C)
		x = o.reshape(o.perm(x, 0, 2, 1, 3, 4), h, w, C)
		out = append(out, o.reshape(o.perm(x, 2, 0, 1), 1, C, h, w))
	}
	return out, o.err
}

// ForwardTaps runs the tower on one image's patches and also returns the
// outputs of blocks taps (the inputs of the deepstack / final mergers that
// WeVisOne's decoder reads), as (N, hidden) pre-merge tokens in the
// processor's order.
func (m *Qwen35Vision) ForwardTaps(pixels *tensor.Tensor, grid [][3]int, taps []int) (merged *tensor.Tensor, deep, tapped []*tensor.Tensor, err error) {
	deep = make([]*tensor.Tensor, len(m.Deepstack))
	tapped = make([]*tensor.Tensor, len(taps))
	for _, t := range taps {
		if t < 0 || t >= len(m.Blocks) {
			return nil, nil, nil, fmt.Errorf("qwen3-vl vision: tap %d outside %d blocks", t, len(m.Blocks))
		}
	}
	h, err := m.encodeTap(pixels, grid, len(m.Blocks), func(i int, h *tensor.Tensor) error {
		for j, idx := range m.Cfg.DeepstackIndexes {
			if idx == i {
				f, err := m.Deepstack[j].forward(h, m.Cfg.SpatialMergeSize)
				if err != nil {
					return err
				}
				deep[j] = f
			}
		}
		for j, t := range taps {
			if t == i {
				tapped[j] = h
			}
		}
		return nil
	})
	if err != nil {
		return nil, nil, nil, err
	}
	if merged, err = m.merge(h); err != nil {
		return nil, nil, nil, err
	}
	return merged, deep, tapped, nil
}

// WeVisOneFeatures are the decoder inputs taken from one teacher-forced
// pass of a Qwen3-VL WeVisOne checkpoint.
type WeVisOneFeatures struct {
	Maps   []*tensor.Tensor // pre-merge ViT maps (1, C, h, w), one per decoder level
	GridHW [2]int           // the pre-merge grid
	TSeg   *tensor.Tensor   // (n<OBJ>, llm_dim): last decoder layer, before the final norm
	Hidden *tensor.Tensor   // (1, T, llm_dim): the whole sequence's last-layer states
}

// WeVisOneTeacherForce runs one prompt + reply (ids, the image placeholders
// already expanded to the image's merged-token count) through the vision
// tower and the LM without a cache and returns the decoder's inputs: the
// pre-merge maps of blocks layers and the hidden states at the seg (<OBJ>)
// positions, as the release's VisualFeatureCapture / LastHiddenCapture
// hooks take them.
func WeVisOneTeacherForce(lm *Llama, vis *Qwen35Vision, layers []int, pixels *tensor.Tensor, grid [3]int, ids []int64, seg int64) (*WeVisOneFeatures, error) {
	if !lm.IsQwen3VL() {
		return nil, fmt.Errorf("wevisone: the LM is not Qwen3-VL")
	}
	if grid[0] != 1 {
		return nil, fmt.Errorf("wevisone: video grids are not supported (t=%d)", grid[0])
	}
	merged, deep, taps, err := vis.ForwardTaps(pixels, [][3]int{grid}, layers)
	if err != nil {
		return nil, err
	}
	merge := vis.Cfg.SpatialMergeSize
	maps, err := WeVisOnePremergeMaps(taps, grid[1], grid[2], merge)
	if err != nil {
		return nil, err
	}
	for i, m := range maps {
		if m.DType() != dtype.F32 {
			if maps[i], err = ops.Cast(m, dtype.F32); err != nil {
				return nil, err
			}
		}
	}
	pos, _, err := Qwen35RopeIndex(ids, lm.Cfg.ImageTokenID, [][3]int{grid}, merge)
	if err != nil {
		return nil, err
	}
	dev := pixels.Device()
	x, err := tensor.New(ids, []int{1, len(ids)}, dev)
	if err != nil {
		return nil, err
	}
	lm.CaptureLayer, lm.lastOnly = len(lm.Blocks), true
	_, err = lm.ForwardQwen3VL(x, merged, deep, pos, nil)
	hidden := lm.Captured
	lm.CaptureLayer, lm.Captured, lm.lastOnly = 0, nil, false
	if err != nil {
		return nil, err
	}
	var rows []*tensor.Tensor
	o := &iop{}
	for i, id := range ids {
		if id == seg {
			rows = append(rows, o.narrow(hidden, 1, i, 1))
		}
	}
	f := &WeVisOneFeatures{Maps: maps, GridHW: [2]int{grid[1], grid[2]}, Hidden: hidden}
	if len(rows) > 0 {
		f.TSeg = o.reshape(o.cat(1, rows...), len(rows), hidden.Dim(2))
	}
	if o.err != nil {
		return nil, o.err
	}
	if f.TSeg != nil && f.TSeg.DType() != dtype.F32 {
		if f.TSeg, err = ops.Cast(f.TSeg, dtype.F32); err != nil {
			return nil, err
		}
	}
	return f, nil
}

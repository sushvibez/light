package models

// Moondream 2 (vikhyatk/moondream2, Apache 2.0), ported from the repo's own
// code (revision 5d6c926f, the "model.*" safetensors layout): no
// transformers class exists.
//
//   - Vision: the image as a 378 x 378 global crop plus overlapping local
//     crops (overlap_crop_image: up to max_crops tiles of 266 pixels with a
//     56-pixel margin, Pillow LANCZOS), each through a SigLIP-style encoder
//     (14-pixel patches as a Linear, learned positions, pre-LN blocks,
//     tanh GELU, no class token). The local crops' token grids are stitched
//     back (reconstruct_from_crops, the margins kept only at the outer
//     edges), average-pooled to 27 x 27 and concatenated with the global
//     crop's tokens on the channel axis; a 2-layer MLP projects the 729
//     tokens to the text width.
//   - Text: Phi-1.5-style blocks (one LayerNorm feeding attention and MLP in
//     parallel, x + attn + mlp), partial rotary on the first 32 of each
//     head's dims (theta 10000; moondream's interleaved output is a
//     permutation shared by q and k, so it equals the NeoX form), a
//     LayerNorm and biased lm_head. BOS and the image tokens (730) attend
//     to each other both ways; everything after is causal.
//   - Region: coordinates and sizes enter as Fourier features through a
//     Linear (2 pi x W, cos then sin) and leave through MLPs over the last
//     hidden state: 1024 coordinate bins, 2 x 1024 log-scale size bins
//     (size = 2^(bin/1023 * 10 - 10)).
//
// caption, query, detect and point follow MoondreamModel; the reasoning
// mode, spatial references in a query, LoRA variants and gaze detection
// are not ported.

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// MoondreamConfig is MoondreamConfig of the repo's config.py, defaults
// those of moondream2 (its config.json's "config" is empty).
type MoondreamConfig struct {
	Text struct {
		Dim       int `json:"dim"`
		FFDim     int `json:"ff_dim"`
		Layers    int `json:"n_layers"`
		Vocab     int `json:"vocab_size"`
		MaxCtx    int `json:"max_context"`
		Heads     int `json:"n_heads"`
		KVHeads   int `json:"n_kv_heads"`
		PrefixLen int `json:"prefix_attn"`
	} `json:"text"`
	Vision struct {
		Dim       int `json:"enc_dim"`
		Patch     int `json:"enc_patch_size"`
		Layers    int `json:"enc_n_layers"`
		FFDim     int `json:"enc_ff_dim"`
		Heads     int `json:"enc_n_heads"`
		ProjOut   int `json:"proj_out_dim"`
		CropSize  int `json:"crop_size"`
		InCh      int `json:"in_channels"`
		MaxCrops  int `json:"max_crops"`
		Margin    int `json:"overlap_margin"`
		ProjInner int `json:"proj_inner_dim"`
	} `json:"vision"`
	Region struct {
		Dim       int `json:"dim"`
		CoordFeat int `json:"coord_feat_dim"`
		CoordOut  int `json:"coord_out_dim"`
		SizeFeat  int `json:"size_feat_dim"`
		SizeOut   int `json:"size_out_dim"`
		Inner     int `json:"inner_dim"`
	} `json:"region"`
	Tokenizer struct {
		BOS       int32 `json:"bos_id"`
		EOS       int32 `json:"eos_id"`
		Answer    int32 `json:"answer_id"`
		Thinking  int32 `json:"thinking_id"`
		Coord     int32 `json:"coord_id"`
		Size      int32 `json:"size_id"`
		Templates struct {
			Caption map[string][]int32 `json:"caption"`
			Query   MoondreamTemplate  `json:"query"`
			Detect  MoondreamTemplate  `json:"detect"`
			Point   MoondreamTemplate  `json:"point"`
		} `json:"templates"`
	} `json:"tokenizer"`
}

// MoondreamTemplate is a task's prompt around its text.
type MoondreamTemplate struct {
	Prefix []int32 `json:"prefix"`
	Suffix []int32 `json:"suffix"`
}

func defaultMoondreamConfig() MoondreamConfig {
	var c MoondreamConfig
	t := &c.Text
	t.Dim, t.FFDim, t.Layers, t.Vocab, t.MaxCtx, t.Heads, t.KVHeads, t.PrefixLen = 2048, 8192, 24, 51200, 2048, 32, 32, 730
	v := &c.Vision
	v.Dim, v.Patch, v.Layers, v.FFDim, v.Heads, v.ProjOut, v.CropSize, v.InCh, v.MaxCrops, v.Margin, v.ProjInner =
		1152, 14, 27, 4304, 16, 2048, 378, 3, 12, 4, 8192
	r := &c.Region
	r.Dim, r.CoordFeat, r.CoordOut, r.SizeFeat, r.SizeOut, r.Inner = 2048, 256, 1024, 512, 2048, 8192
	k := &c.Tokenizer
	k.BOS, k.EOS, k.Answer, k.Thinking, k.Coord, k.Size = 0, 0, 3, 4, 5, 6
	k.Templates.Caption = map[string][]int32{
		"short": {1, 32708, 2, 12492, 3}, "normal": {1, 32708, 2, 6382, 3}, "long": {1, 32708, 2, 4059, 3}}
	k.Templates.Query = MoondreamTemplate{Prefix: []int32{1, 15381, 2}, Suffix: []int32{3}}
	k.Templates.Detect = MoondreamTemplate{Prefix: []int32{1, 7235, 476, 2}, Suffix: []int32{3}}
	k.Templates.Point = MoondreamTemplate{Prefix: []int32{1, 2581, 2}, Suffix: []int32{3}}
	return c
}

// LoadMoondreamConfig reads dir/config.json: the defaults, overridden by
// its "config" object (text, vision, region, tokenizer), as
// MoondreamConfig.from_dict does.
func LoadMoondreamConfig(dir string) (MoondreamConfig, error) {
	c := defaultMoondreamConfig()
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return c, err
	}
	var j struct {
		Config json.RawMessage `json:"config"`
	}
	if err := json.Unmarshal(raw, &j); err != nil {
		return c, fmt.Errorf("moondream: %s: %w", dir, err)
	}
	if len(j.Config) > 0 {
		if err := json.Unmarshal(j.Config, &c); err != nil {
			return c, fmt.Errorf("moondream: config: %w", err)
		}
	}
	if c.Text.Dim%c.Text.Heads != 0 || c.Text.Heads != c.Text.KVHeads || c.Text.Dim/c.Text.Heads < 32 {
		return c, fmt.Errorf("moondream: text dim %d, %d heads, %d kv heads not supported", c.Text.Dim, c.Text.Heads, c.Text.KVHeads)
	}
	if c.Vision.CropSize%c.Vision.Patch != 0 || c.Vision.Dim%c.Vision.Heads != 0 || c.Vision.ProjOut != c.Text.Dim {
		return c, fmt.Errorf("moondream: vision config %+v does not fit", c.Vision)
	}
	return c, nil
}

// IsMoondreamRepo reports whether name is a Moondream 2 checkpoint (a repo
// id, the alias "moondream" or a folder holding one).
func IsMoondreamRepo(name string) bool {
	if name == "moondream" || name == "moondream2" || name == "vikhyatk/moondream2" {
		return true
	}
	raw, err := os.ReadFile(filepath.Join(name, "config.json"))
	if err != nil {
		return false
	}
	var j struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &j) == nil && j.ModelType == "moondream1"
}

type mdBlock struct {
	LN1, LN2       idolNorm // the text blocks use LN1 only
	QKV, Proj      *nn.Linear
	FC1, FC2       *nn.Linear
	heads, rotDims int
}

// Moondream is a loaded Moondream 2.
type Moondream struct {
	Cfg MoondreamConfig
	dev device.Device

	PatchEmb       *nn.Linear
	PosEmb         *tensor.Tensor // (1, grid², enc dim)
	VBlocks        []*mdBlock
	VPostLN        idolNorm
	ProjFC1        *nn.Linear
	ProjFC2        *nn.Linear
	Blocks         []*mdBlock
	PostLN         idolNorm
	LMHead         *nn.Linear
	wte            *tensor.Tensor // host (vocab, dim), checkpoint dtype
	CoordEnc       *nn.Linear
	CoordFC1       *nn.Linear
	CoordFC2       *nn.Linear
	SizeEnc        *nn.Linear
	SizeFC1        *nn.Linear
	SizeFC2        *nn.Linear
	coordW, sizeW  []float32 // Fourier frequencies (1, n) and (2, n)
	coordN, sizeN  int
	ropeDims, grid int
}

const mdLNEps = 1e-5

// LoadMoondream loads dir/model.safetensors (the "model.*" names of
// vikhyatk/moondream2) at F32 on dev.
func LoadMoondream(dir string, dev device.Device) (*Moondream, error) {
	cfg, err := LoadMoondreamConfig(dir)
	if err != nil {
		return nil, err
	}
	l, err := newIdolLoader(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return nil, err
	}
	l.dev = dev
	m := &Moondream{Cfg: cfg, dev: dev, ropeDims: 32, grid: cfg.Vision.CropSize / cfg.Vision.Patch}
	norm := func(name string) idolNorm {
		return idolNorm{W: l.param(name + ".weight"), B: l.param(name + ".bias"), Eps: mdLNEps}
	}
	const v, t, r = "model.vision.", "model.text.", "model.region."
	m.PatchEmb = l.linear(v + "patch_emb")
	m.PosEmb = l.param(v + "pos_emb")
	for i := range cfg.Vision.Layers {
		p := fmt.Sprintf("%sblocks.%d.", v, i)
		m.VBlocks = append(m.VBlocks, &mdBlock{LN1: norm(p + "ln1"), LN2: norm(p + "ln2"), QKV: l.linear(p + "attn.qkv"),
			Proj: l.linear(p + "attn.proj"), FC1: l.linear(p + "mlp.fc1"), FC2: l.linear(p + "mlp.fc2"), heads: cfg.Vision.Heads})
	}
	m.VPostLN = norm(v + "post_ln")
	m.ProjFC1, m.ProjFC2 = l.linear(v+"proj_mlp.fc1"), l.linear(v+"proj_mlp.fc2")
	for i := range cfg.Text.Layers {
		p := fmt.Sprintf("%sblocks.%d.", t, i)
		m.Blocks = append(m.Blocks, &mdBlock{LN1: norm(p + "ln"), QKV: l.linear(p + "attn.qkv"), Proj: l.linear(p + "attn.proj"),
			FC1: l.linear(p + "mlp.fc1"), FC2: l.linear(p + "mlp.fc2"), heads: cfg.Text.Heads, rotDims: m.ropeDims})
	}
	m.PostLN = norm(t + "post_ln")
	m.LMHead = l.linear(t + "lm_head")
	m.CoordEnc, m.SizeEnc = l.linear(r+"coord_encoder"), l.linear(r+"size_encoder")
	m.CoordFC1, m.CoordFC2 = l.linear(r+"coord_decoder.fc1"), l.linear(r+"coord_decoder.fc2")
	m.SizeFC1, m.SizeFC2 = l.linear(r+"size_decoder.fc1"), l.linear(r+"size_decoder.fc2")
	m.coordW, m.sizeW = l.host(r+"coord_features"), l.host(r+"size_features")
	if l.err != nil {
		return nil, fmt.Errorf("moondream: %w", l.err)
	}
	m.coordN, m.sizeN = len(m.coordW), len(m.sizeW)/2
	m.wte = l.hf[t+"wte"]
	if m.wte == nil || m.wte.Rank() != 2 || m.wte.Dim(1) != cfg.Text.Dim {
		return nil, fmt.Errorf("moondream: missing or misshapen %swte", t)
	}
	if g := m.PosEmb.Dim(1); g != m.grid*m.grid {
		return nil, fmt.Errorf("moondream: %d positions for a %d x %d grid", g, m.grid, m.grid)
	}
	return m, nil
}

// --- image crops -------------------------------------------------------------

// moondreamTiling is select_tiling: tiles of crop pixels over an h x w
// image (the margins already taken off).
func moondreamTiling(h, w, crop, maxCrops int) (int, int) {
	if h <= crop || w <= crop {
		return 1, 1
	}
	minH, minW := (h+crop-1)/crop, (w+crop-1)/crop
	if minH*minW > maxCrops {
		ratio := math.Sqrt(float64(maxCrops) / float64(minH*minW))
		return max(1, int(math.Floor(float64(minH)*ratio))), max(1, int(math.Floor(float64(minW)*ratio)))
	}
	th := int(math.Floor(math.Sqrt(float64(maxCrops) * float64(h) / float64(w))))
	tw := int(math.Floor(math.Sqrt(float64(maxCrops) * float64(w) / float64(h))))
	th, tw = max(th, minH), max(tw, minW)
	if th*tw > maxCrops {
		if tw > th {
			tw = maxCrops / th
		} else {
			th = maxCrops / tw
		}
	}
	return max(1, th), max(1, tw)
}

// MoondreamCrops is overlap_crop_image without pyvips: the global crop
// (the image resized to crop x crop) followed by the local crops in row
// order, each crop x crop x 3 bytes (HWC), and the tiling (rows, cols).
func MoondreamCrops(img image.Image, crop, patch, margin, maxCrops int) ([][]uint8, [2]int) {
	src, w, h := rgbBytes(img)
	marginPx := patch * margin
	window := (crop/patch - 2*margin) * patch
	th, tw := moondreamTiling(h-2*marginPx, w-2*marginPx, window, maxCrops)
	tH, tW := th*window+2*marginPx, tw*window+2*marginPx
	big := ResizeRGBLanczos(src, w, h, tW, tH)
	crops := [][]uint8{ResizeRGBLanczos(src, w, h, crop, crop)}
	for i := range th {
		for j := range tw {
			c := make([]uint8, crop*crop*3)
			y0, x0 := i*window, j*window
			for y := 0; y < crop && y0+y < tH; y++ {
				n := min(crop, tW-x0)
				copy(c[y*crop*3:y*crop*3+n*3], big[((y0+y)*tW+x0)*3:((y0+y)*tW+x0+n)*3])
			}
			crops = append(crops, c)
		}
	}
	return crops, [2]int{th, tw}
}

// patches is create_patches over the normalised crops: (n, grid², 3·p·p),
// each patch channel-major then row then column.
func (m *Moondream) patches(crops [][]uint8) (*tensor.Tensor, error) {
	S, P, g := m.Cfg.Vision.CropSize, m.Cfg.Vision.Patch, m.grid
	pd := 3 * P * P
	out := make([]float32, len(crops)*g*g*pd)
	for n, c := range crops {
		if len(c) != S*S*3 {
			return nil, fmt.Errorf("moondream: crop of %d bytes, want %d", len(c), S*S*3)
		}
		for py := range g {
			for px := range g {
				base := ((n*g+py)*g + px) * pd
				for ch := range 3 {
					for y := range P {
						for x := range P {
							v := float32(c[((py*P+y)*S+px*P+x)*3+ch]) / 255
							out[base+(ch*P+y)*P+x] = (v - 0.5) / 0.5
						}
					}
				}
			}
		}
	}
	return tensor.New(out, []int{len(crops), g * g, pd}, m.dev)
}

// --- shared layers -----------------------------------------------------------

func (b *mdBlock) mlp(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return mdMLP(o, b.FC1, b.FC2, x)
}

func mdMLP(o *iop, fc1, fc2 *nn.Linear, x *tensor.Tensor) *tensor.Tensor {
	return o.lin(fc2, o.un(ops.Gelu, o.lin(fc1, x)))
}

// heads splits (1, S, H·hd) into (1, H, S, hd).
func mdHeads(o *iop, x *tensor.Tensor, heads int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	S, D := x.Dim(1), x.Dim(2)
	return o.f2cont(o.perm(o.reshape(x, 1, S, heads, D/heads), 0, 2, 1, 3))
}

func mdMerge(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	H, S, hd := x.Dim(1), x.Dim(2), x.Dim(3)
	return o.reshape(o.perm(x, 0, 2, 1, 3), 1, S, H*hd)
}

// --- vision ------------------------------------------------------------------

// encodeCrop is vision_encoder on one crop's patches (1, grid², 3·p·p).
func (m *Moondream) encodeCrop(o *iop, x *tensor.Tensor) *tensor.Tensor {
	D := m.Cfg.Vision.Dim
	x = o.add(o.lin(m.PatchEmb, x), m.PosEmb)
	for _, b := range m.VBlocks {
		h := o.ln(x, b.LN1.W, b.LN1.B, b.LN1.Eps)
		qkv := o.lin(b.QKV, h)
		q, k, v := mdHeads(o, o.narrow(qkv, 2, 0, D), b.heads), mdHeads(o, o.narrow(qkv, 2, D, D), b.heads), mdHeads(o, o.narrow(qkv, 2, 2*D, D), b.heads)
		a := o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, nil, 0) })
		x = o.add(x, o.lin(b.Proj, mdMerge(o, a)))
		x = o.add(x, b.mlp(o, o.ln(x, b.LN2.W, b.LN2.B, b.LN2.Eps)))
	}
	return o.ln(x, m.VPostLN.W, m.VPostLN.B, m.VPostLN.Eps)
}

// ImageEmbeds runs the vision tower on an image's crops: the global and
// local crops through the encoder, the local token grids stitched and
// pooled, and the projection: (grid², text dim).
func (m *Moondream) ImageEmbeds(img image.Image) (*tensor.Tensor, error) {
	vc := m.Cfg.Vision
	crops, tiling := MoondreamCrops(img, vc.CropSize, vc.Patch, vc.Margin, vc.MaxCrops)
	return m.CropEmbeds(crops, tiling)
}

// CropEmbeds is ImageEmbeds from MoondreamCrops' output.
func (m *Moondream) CropEmbeds(crops [][]uint8, tiling [2]int) (*tensor.Tensor, error) {
	D, g, mg := m.Cfg.Vision.Dim, m.grid, m.Cfg.Vision.Margin
	if len(crops) != 1+tiling[0]*tiling[1] {
		return nil, fmt.Errorf("moondream: %d crops for a %d x %d tiling", len(crops), tiling[0], tiling[1])
	}
	px, err := m.patches(crops)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	feats := make([]*tensor.Tensor, len(crops))
	for i := range crops {
		feats[i] = m.encodeCrop(o, o.f2cont(o.narrow(px, 0, i, 1)))
	}
	if o.err != nil {
		return nil, o.err
	}
	// reconstruct_from_crops on the local token grids (patch size 1), then
	// adaptive_avg_pool2d to grid x grid, on the host.
	th, tw := tiling[0], tiling[1]
	step := g - 2*mg
	oh, ow := step*th+2*mg, step*tw+2*mg
	rec := make([]float32, oh*ow*D)
	for i := range th * tw {
		f, err := feats[1+i].To(device.CPU())
		if err == nil {
			f, err = f.Contiguous()
		}
		if err != nil {
			return nil, err
		}
		fv := tensor.MustSlice[float32](f)
		ty, tx := i/tw, i%tw
		x0, x1, y0, y1 := mg, g-mg, mg, g-mg
		if tx == 0 {
			x0 = 0
		}
		if tx == tw-1 {
			x1 = g
		}
		if ty == 0 {
			y0 = 0
		}
		if ty == th-1 {
			y1 = g
		}
		for y := y0; y < y1; y++ {
			for x := x0; x < x1; x++ {
				oy, ox := ty*step+y, tx*step+x
				copy(rec[(oy*ow+ox)*D:(oy*ow+ox+1)*D], fv[(y*g+x)*D:(y*g+x+1)*D])
			}
		}
	}
	pooled := make([]float32, g*g*D)
	acc := make([]float64, D)
	for py := range g {
		ys, ye := py*oh/g, ((py+1)*oh+g-1)/g
		for px := range g {
			xs, xe := px*ow/g, ((px+1)*ow+g-1)/g
			clear(acc)
			for y := ys; y < ye; y++ {
				for x := xs; x < xe; x++ {
					for c, v := range rec[(y*ow+x)*D : (y*ow+x+1)*D] {
						acc[c] += float64(v)
					}
				}
			}
			n := float64((ye - ys) * (xe - xs))
			for c := range D {
				pooled[(py*g+px)*D+c] = float32(acc[c] / n)
			}
		}
	}
	rt, err := tensor.New(pooled, []int{1, g * g, D}, m.dev)
	if err != nil {
		return nil, err
	}
	x := mdMLP(o, m.ProjFC1, m.ProjFC2, o.cat(2, feats[0], rt))
	return o.reshape(x, g*g, m.Cfg.Text.Dim), o.err
}

// --- text --------------------------------------------------------------------

// MoondreamState is the text model's KV cache: keys and values per layer
// (1, heads, Pos, hd). States share tensors and are never written in
// place, so a copy (Clone) branches the conversation.
type MoondreamState struct {
	K, V []*tensor.Tensor
	Pos  int
}

// Clone is a branch of s.
func (s *MoondreamState) Clone() *MoondreamState {
	return &MoondreamState{K: append([]*tensor.Tensor(nil), s.K...), V: append([]*tensor.Tensor(nil), s.V...), Pos: s.Pos}
}

// Embed is text_encoder: the token embeddings (1, len, dim).
func (m *Moondream) Embed(ids []int32) (*tensor.Tensor, error) {
	D, V := m.Cfg.Text.Dim, m.wte.Dim(0)
	out := make([]float32, len(ids)*D)
	for i, id := range ids {
		if id < 0 || int(id) >= V {
			return nil, fmt.Errorf("moondream: token %d outside the %d-token vocabulary", id, V)
		}
		r, err := m.wte.Narrow(0, int(id), 1)
		if err == nil {
			r, err = r.Contiguous()
		}
		if err == nil && r.DType() != dtype.F32 {
			r, err = ops.Cast(r, dtype.F32)
		}
		if err != nil {
			return nil, err
		}
		copy(out[i*D:(i+1)*D], tensor.MustSlice[float32](r))
	}
	return tensor.New(out, []int{1, len(ids), D}, m.dev)
}

// Forward runs the text blocks on embeddings x (1, S, dim) after s's
// tokens, appending to s: the hidden states before post_ln (1, S, dim).
// bidirectional lets the S tokens see each other both ways (the BOS +
// image prefix); otherwise they are causal.
func (m *Moondream) Forward(s *MoondreamState, x *tensor.Tensor, bidirectional bool) (*tensor.Tensor, error) {
	S, D := x.Dim(1), m.Cfg.Text.Dim
	if s.Pos+S > m.Cfg.Text.MaxCtx {
		return nil, fmt.Errorf("moondream: %d tokens exceed the %d-token context", s.Pos+S, m.Cfg.Text.MaxCtx)
	}
	if s.K == nil {
		s.K, s.V = make([]*tensor.Tensor, len(m.Blocks)), make([]*tensor.Tensor, len(m.Blocks))
	}
	pos := make([]int64, S)
	for i := range pos {
		pos[i] = int64(s.Pos + i)
	}
	o := &iop{}
	pt := o.do(func() (*tensor.Tensor, error) { return tensor.New(pos, []int{S}, m.dev) })
	var mask *tensor.Tensor
	if S > 1 && !bidirectional {
		mask = o.do(func() (*tensor.Tensor, error) { return nn.SlidingWindowMask(S, s.Pos+S, s.Pos+S, m.dev) })
	}
	K, V := append([]*tensor.Tensor(nil), s.K...), append([]*tensor.Tensor(nil), s.V...)
	for i, b := range m.Blocks {
		h := o.ln(x, b.LN1.W, b.LN1.B, b.LN1.Eps)
		qkv := o.lin(b.QKV, h)
		q, k, v := mdHeads(o, o.narrow(qkv, 2, 0, D), b.heads), mdHeads(o, o.narrow(qkv, 2, D, D), b.heads), mdHeads(o, o.narrow(qkv, 2, 2*D, D), b.heads)
		q = o.do(func() (*tensor.Tensor, error) { return ops.RoPEPartial(q, pt, 10000, b.rotDims) })
		k = o.do(func() (*tensor.Tensor, error) { return ops.RoPEPartial(k, pt, 10000, b.rotDims) })
		if K[i] != nil {
			k, v = o.cat(2, K[i], k), o.cat(2, V[i], v)
		}
		K[i], V[i] = k, v
		a := o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, mask, 0) })
		x = o.add(o.add(x, o.lin(b.Proj, mdMerge(o, a))), b.mlp(o, h))
	}
	if o.err != nil {
		return nil, o.err
	}
	s.K, s.V, s.Pos = K, V, s.Pos+S
	return x, nil
}

// Logits is lm_head on the last position of hidden (1, S, dim).
func (m *Moondream) Logits(hidden *tensor.Tensor) ([]float32, error) {
	o := &iop{}
	h := o.f2cont(o.narrow(hidden, 1, hidden.Dim(1)-1, 1))
	return m.host(o, o.lin(m.LMHead, o.ln(h, m.PostLN.W, m.PostLN.B, m.PostLN.Eps)))
}

func (m *Moondream) host(o *iop, t *tensor.Tensor) ([]float32, error) {
	if o.err != nil {
		return nil, o.err
	}
	c, err := t.To(device.CPU())
	if err == nil {
		c, err = c.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...), nil
}

// EncodeImage is encode_image: BOS and the image embeddings through the
// text model with bidirectional attention, returning the cache.
func (m *Moondream) EncodeImage(img image.Image) (*MoondreamState, error) {
	emb, err := m.ImageEmbeds(img)
	if err != nil {
		return nil, err
	}
	return m.PrefillImage(emb)
}

// PrefillImage is EncodeImage from ImageEmbeds' output.
func (m *Moondream) PrefillImage(emb *tensor.Tensor) (*MoondreamState, error) {
	bos, err := m.Embed([]int32{m.Cfg.Tokenizer.BOS})
	if err != nil {
		return nil, err
	}
	o := &iop{}
	x := o.cat(1, bos, o.reshape(emb, 1, emb.Dim(0), emb.Dim(1)))
	if o.err != nil {
		return nil, o.err
	}
	s := &MoondreamState{}
	_, err = m.Forward(s, x, true)
	return s, err
}

// Prefill runs prompt tokens after s: the next-token logits and the last
// hidden state (1, 1, dim).
func (m *Moondream) Prefill(s *MoondreamState, ids []int32) ([]float32, *tensor.Tensor, error) {
	emb, err := m.Embed(ids)
	if err != nil {
		return nil, nil, err
	}
	return m.step(s, emb)
}

func (m *Moondream) step(s *MoondreamState, emb *tensor.Tensor) ([]float32, *tensor.Tensor, error) {
	h, err := m.Forward(s, emb, false)
	if err != nil {
		return nil, nil, err
	}
	logits, err := m.Logits(h)
	if err != nil {
		return nil, nil, err
	}
	o := &iop{}
	last := o.f2cont(o.narrow(h, 1, h.Dim(1)-1, 1))
	return logits, last, o.err
}

// --- generation --------------------------------------------------------------

// MoondreamSampling steers Answer: Temperature 0 is greedy; otherwise
// softmax(logits / T) cut to the top-p mass, as _apply_top_p does.
type MoondreamSampling struct {
	MaxTokens   int     // default 768
	Temperature float64 // moondream's default 0.5
	TopP        float64 // moondream's default 0.3
	Rand        *rand.Rand
	OnToken     func(id int32) // called for each generated token
}

func mdArgmax(v []float32) int32 {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return int32(best)
}

func (o MoondreamSampling) pick(logits []float32) int32 {
	if o.Temperature <= 0 {
		return mdArgmax(logits)
	}
	mx := logits[mdArgmax(logits)]
	p := make([]float64, len(logits))
	sum := 0.0
	for i, x := range logits {
		p[i] = math.Exp(float64(x-mx) / o.Temperature)
		sum += p[i]
	}
	idx := make([]int, len(p))
	for i := range idx {
		idx[i] = i
		p[i] /= sum
	}
	sort.SliceStable(idx, func(a, b int) bool { return p[idx[a]] > p[idx[b]] })
	cum, kept := 0.0, 0.0
	n := 0
	for _, i := range idx {
		if cum > o.TopP && n > 0 { // probs_sum - probs_sort > top_p
			break
		}
		cum += p[i]
		kept += p[i]
		n++
	}
	r := o.Rand
	if r == nil {
		r = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	u := r.Float64() * kept
	for _, i := range idx[:n] {
		if u -= p[i]; u <= 0 {
			return int32(i)
		}
	}
	return int32(idx[n-1])
}

// Answer is _generate_answer: the prompt after s, then tokens until EOS
// or MaxTokens, the answer token never produced. It returns the tokens
// (EOS excluded).
func (m *Moondream) Answer(s *MoondreamState, prompt []int32, opt MoondreamSampling) ([]int32, error) {
	if opt.MaxTokens <= 0 {
		opt.MaxTokens = 768
	}
	logits, _, err := m.Prefill(s, prompt)
	if err != nil {
		return nil, err
	}
	next := opt.pick(logits)
	var out []int32
	for next != m.Cfg.Tokenizer.EOS && len(out) < opt.MaxTokens {
		out = append(out, next)
		if opt.OnToken != nil {
			opt.OnToken(next)
		}
		if logits, _, err = m.Prefill(s, []int32{next}); err != nil {
			return out, err
		}
		logits[m.Cfg.Tokenizer.Answer] = float32(math.Inf(-1))
		next = opt.pick(logits)
	}
	return out, nil
}

// CaptionPrompt, QueryPrompt, DetectPrompt and PointPrompt are the task
// templates around the tokens of the text (the question, or " " + the
// object for detect / point, as MoondreamModel encodes it).
func (m *Moondream) CaptionPrompt(length string) ([]int32, error) {
	p, ok := m.Cfg.Tokenizer.Templates.Caption[length]
	if !ok {
		return nil, fmt.Errorf("moondream: no caption length %q (short, normal, long)", length)
	}
	return p, nil
}

func mdWrap(t MoondreamTemplate, ids []int32) []int32 {
	out := append(append([]int32(nil), t.Prefix...), ids...)
	return append(out, t.Suffix...)
}

// QueryPrompt wraps a question; without an image (s empty) the caller
// puts BOS first, as query() does.
func (m *Moondream) QueryPrompt(question []int32) []int32 {
	return mdWrap(m.Cfg.Tokenizer.Templates.Query, question)
}
func (m *Moondream) DetectPrompt(object []int32) []int32 {
	return mdWrap(m.Cfg.Tokenizer.Templates.Detect, object)
}
func (m *Moondream) PointPrompt(object []int32) []int32 {
	return mdWrap(m.Cfg.Tokenizer.Templates.Point, object)
}

// --- region ------------------------------------------------------------------

// fourier is fourier_features: 2 pi x @ W as F32, then cos and sin.
func mdFourier(x []float32, w []float32, n int) []float32 {
	out := make([]float32, 2*n)
	tp := float32(2 * math.Pi)
	for j := range n {
		var f float32
		for i, xi := range x {
			f += tp * xi * w[i*n+j]
		}
		out[j], out[n+j] = float32(math.Cos(float64(f))), float32(math.Sin(float64(f)))
	}
	return out
}

func (m *Moondream) encodeRegion(lin *nn.Linear, feats []float32) (*tensor.Tensor, error) {
	t, err := tensor.New(feats, []int{1, 1, len(feats)}, m.dev)
	if err != nil {
		return nil, err
	}
	return lin.Forward(t)
}

// EncodeCoordinate is encode_coordinate: one coordinate in [0, 1] as a
// text-model input (1, 1, dim).
func (m *Moondream) EncodeCoordinate(c float32) (*tensor.Tensor, error) {
	return m.encodeRegion(m.CoordEnc, mdFourier([]float32{c}, m.coordW, m.coordN))
}

// EncodeSize is encode_size: a width and height in [0, 1].
func (m *Moondream) EncodeSize(w, h float32) (*tensor.Tensor, error) {
	return m.encodeRegion(m.SizeEnc, mdFourier([]float32{w, h}, m.sizeW, m.sizeN))
}

// CoordLogits is decode_coordinate on a hidden state (1, 1, dim).
func (m *Moondream) CoordLogits(hidden *tensor.Tensor) ([]float32, error) {
	o := &iop{}
	return m.host(o, mdMLP(o, m.CoordFC1, m.CoordFC2, hidden))
}

// SizeLogits is decode_size: (2, bins) flattened, width first.
func (m *Moondream) SizeLogits(hidden *tensor.Tensor) ([]float32, error) {
	o := &iop{}
	return m.host(o, mdMLP(o, m.SizeFC1, m.SizeFC2, hidden))
}

// MoondreamObject is a detected box or a point, in [0, 1] of the image.
type MoondreamObject struct {
	X, Y                   float64 // the centre
	XMin, YMin, XMax, YMax float64 // detect only
}

// Points is detect (withSize) or point: the prompt after s, then objects
// as _generate_points decodes them (greedy), until EOS or maxObjects
// (moondream's default 50).
func (m *Moondream) Points(s *MoondreamState, prompt []int32, withSize bool, maxObjects int) ([]MoondreamObject, error) {
	if maxObjects <= 0 {
		maxObjects = 50
	}
	logits, hidden, err := m.Prefill(s, prompt)
	if err != nil {
		return nil, err
	}
	next := mdArgmax(logits)
	var out []MoondreamObject
	coord := func(h *tensor.Tensor) (float32, *tensor.Tensor, error) {
		l, err := m.CoordLogits(h)
		if err != nil {
			return 0, nil, err
		}
		c := float32(mdArgmax(l)) / float32(len(l))
		e, err := m.EncodeCoordinate(c)
		return c, e, err
	}
	for next != m.Cfg.Tokenizer.EOS && len(out) < maxObjects {
		x, emb, err := coord(hidden)
		if err != nil {
			return out, err
		}
		if _, hidden, err = m.step(s, emb); err != nil {
			return out, err
		}
		y, emb, err := coord(hidden)
		if err != nil {
			return out, err
		}
		obj := MoondreamObject{X: float64(x), Y: float64(y)}
		if withSize {
			if _, hidden, err = m.step(s, emb); err != nil {
				return out, err
			}
			sl, err := m.SizeLogits(hidden)
			if err != nil {
				return out, err
			}
			n := len(sl) / 2
			size := func(bin int32) float32 {
				return float32(math.Pow(2, float64(float32(float32(bin)/1023)*10-10)))
			}
			w, h := size(mdArgmax(sl[:n])), size(mdArgmax(sl[n:]))
			if emb, err = m.EncodeSize(w, h); err != nil {
				return out, err
			}
			obj.XMin, obj.XMax = float64(x)-float64(w)/2, float64(x)+float64(w)/2
			obj.YMin, obj.YMax = float64(y)-float64(h)/2, float64(y)+float64(h)/2
		}
		out = append(out, obj)
		if logits, hidden, err = m.step(s, emb); err != nil {
			return out, err
		}
		next = mdArgmax(logits)
	}
	return out, nil
}

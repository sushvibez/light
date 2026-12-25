package models

import (
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Inkling2Vision is Inkling-2's image encoder (transformers'
// Inkling2VisionModel, model_type inkling2_vision): one language-model token
// per tile of (patch * merge)^2 pixels, cut from the image without resizing.
//
//   - each tile is merge x merge native patches, embedded by a linear layer
//     (no bias), plus a learned grid x grid position table resampled to the
//     image's patch grid (bilinear, half-pixel centres, clamped at the
//     border);
//   - every image gets a leading class token; a pre-LayerNorm, then
//     pre-norm ViT layers with layer-scaled residuals, biased q / k / v / out
//     projections, non-causal attention within each image, 2D axial RoPE on
//     interleaved channel pairs (width angles on the first half, height on
//     the second; patches at 1-based (row, col), the class token at (0, 0))
//     and an exact-GELU MLP;
//   - the class tokens are dropped and each tile's merge^2 patch states,
//     concatenated, go through a two-layer GELU projector to the language
//     model's width.
type Inkling2Vision struct {
	Cfg Inkling2VisionConfig

	PatchEmbed      *nn.Linear
	PosEmbed        *tensor.Tensor // (grid^2, D)
	Cls             *tensor.Tensor // class_embedding + cls_position_embedding, (1, D)
	PreW, PreB      *tensor.Tensor
	Layers          []ink2VisionLayer
	ProjIn, ProjOut *nn.Linear
	dev             device.Device
}

type ink2VisionLayer struct {
	LN1W, LN1B, LN2W, LN2B *tensor.Tensor
	Q, K, V, O, FC1, FC2   *nn.Linear
	LS1, LS2               *tensor.Tensor
}

// Inkling2VisionConfig is config.json's vision_config (release keys
// native_patch_size / adapter_merge_size, or transformers' names) and the
// top-level image_token_id.
type Inkling2VisionConfig struct {
	Hidden, Layers, Heads, Inter int
	Patch, Merge, Grid           int
	ProjHidden, TextHidden       int
	Eps, RopeTheta               float64
	ImageToken                   int
}

// Device is where the tower's weights live.
func (v *Inkling2Vision) Device() device.Device { return v.dev }

// Tile is the side in pixels of the square one image token covers.
func (c Inkling2VisionConfig) Tile() int { return c.Patch * c.Merge }

func parseInkling2VisionConfig(raw []byte) (Inkling2VisionConfig, error) {
	var top struct {
		ImageToken *int                       `json:"image_token_id"`
		Vision     map[string]json.RawMessage `json:"vision_config"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return Inkling2VisionConfig{}, err
	}
	if top.Vision == nil {
		return Inkling2VisionConfig{}, fmt.Errorf("inkling2: config.json has no vision_config")
	}
	num := func(def float64, keys ...string) float64 {
		for _, k := range keys {
			if v, ok := top.Vision[k]; ok {
				var f float64
				if json.Unmarshal(v, &f) == nil {
					return f
				}
			}
		}
		return def
	}
	c := Inkling2VisionConfig{
		Hidden:     int(num(1024, "hidden_size")),
		Layers:     int(num(23, "num_hidden_layers")),
		Heads:      int(num(16, "num_attention_heads")),
		Patch:      int(num(20, "native_patch_size", "patch_size")),
		Merge:      int(num(2, "adapter_merge_size", "spatial_merge_size")),
		Grid:       int(num(32, "posemb_grid_size")),
		ProjHidden: int(num(4096, "projection_hidden_dim")),
		TextHidden: int(num(4608, "text_hidden_size")),
		Eps:        num(1e-5, "layer_norm_eps"),
		RopeTheta:  10000,
		ImageToken: 200054,
	}
	c.Inter = int(num(float64(c.Hidden)*num(4, "mlp_ratio"), "intermediate_size"))
	if rp, ok := top.Vision["rope_parameters"]; ok {
		var r struct {
			Theta float64 `json:"rope_theta"`
			Type  string  `json:"rope_type"`
		}
		if json.Unmarshal(rp, &r) == nil {
			if r.Type != "" && r.Type != "axial" {
				return c, fmt.Errorf("inkling2: vision rope_type %q not supported", r.Type)
			}
			if r.Theta > 0 {
				c.RopeTheta = r.Theta
			}
		}
	}
	if top.ImageToken != nil {
		c.ImageToken = *top.ImageToken
	}
	if b, ok := top.Vision["projector_bias"]; ok && string(b) == "true" {
		return c, fmt.Errorf("inkling2: projector_bias not supported")
	}
	if act, ok := top.Vision["hidden_act"]; ok && string(act) != `"gelu"` {
		return c, fmt.Errorf("inkling2: vision hidden_act %s not supported", act)
	}
	if c.Hidden%c.Heads != 0 || (c.Hidden/c.Heads)%4 != 0 {
		return c, fmt.Errorf("inkling2: vision head dim %d / %d not a multiple of 4", c.Hidden, c.Heads)
	}
	return c, nil
}

// LoadInkling2Vision loads the image encoder (model.visual.*) of an
// Inkling-2 snapshot onto dev at F32.
func LoadInkling2Vision(dir string, dev device.Device) (*Inkling2Vision, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg, err := parseInkling2VisionConfig(raw)
	if err != nil {
		return nil, err
	}
	paths, _ := filepath.Glob(filepath.Join(dir, "model*.safetensors"))
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	const pre = "model.visual."
	l := &idolLoader{hf: hf, dev: dev}
	v := &Inkling2Vision{Cfg: cfg, dev: dev}
	e := pre + "backbone.embeddings."
	v.PatchEmbed = l.linear(e + "patch_embedding")
	v.PosEmbed = l.param(e + "position_embedding")
	cls, clsPos := l.host(e+"class_embedding"), l.host(e+"cls_position_embedding")
	if l.err == nil {
		for i := range cls {
			cls[i] += clsPos[i]
		}
		var t *tensor.Tensor
		if t, l.err = tensor.New(cls, []int{1, cfg.Hidden}, device.CPU()); l.err == nil {
			v.Cls, l.err = t.To(dev)
		}
	}
	v.PreW, v.PreB = l.param(pre+"backbone.ln_pre.weight"), l.param(pre+"backbone.ln_pre.bias")
	for i := 0; i < cfg.Layers; i++ {
		p := fmt.Sprintf("%sbackbone.layers.%d.", pre, i)
		v.Layers = append(v.Layers, ink2VisionLayer{
			LN1W: l.param(p + "ln_1.weight"), LN1B: l.param(p + "ln_1.bias"),
			LN2W: l.param(p + "ln_2.weight"), LN2B: l.param(p + "ln_2.bias"),
			Q: l.linear(p + "self_attn.q_proj"), K: l.linear(p + "self_attn.k_proj"),
			V: l.linear(p + "self_attn.v_proj"), O: l.linear(p + "self_attn.out_proj"),
			FC1: l.linear(p + "mlp.c_fc"), FC2: l.linear(p + "mlp.c_proj"),
			LS1: l.param(p + "ls_1.gamma"), LS2: l.param(p + "ls_2.gamma"),
		})
	}
	v.ProjIn, v.ProjOut = l.linear(pre+"proj_in"), l.linear(pre+"proj_out")
	if l.err != nil {
		return nil, fmt.Errorf("inkling2 vision: %w", l.err)
	}
	if v.PosEmbed.Dim(0) != cfg.Grid*cfg.Grid {
		return nil, fmt.Errorf("inkling2 vision: position table %v, want %d rows", v.PosEmbed.Shape(), cfg.Grid*cfg.Grid)
	}
	return v, nil
}

// Inkling2ImagePixels is Inkling2ImageProcessor for one image: the image is
// padded right and bottom to whole tiles with -1 on the 0-255 scale, scaled
// to [-1, 1] (mean and std 0.5), and cut into rows x cols tiles in raster
// order, each tile * tile * 3 values in (y, x, channel) order. Transparent
// images are composited onto the processor's grey checkerboard (8 px
// squares of 204 and 153).
func Inkling2ImagePixels(img image.Image, tile int) (pix []float32, rows, cols int) {
	b := img.Bounds()
	W, H := b.Dx(), b.Dy()
	rows, cols = (H+tile-1)/tile, (W+tile-1)/tile
	op, ok := img.(interface{ Opaque() bool })
	opaque := ok && op.Opaque()
	pad := float32((float32(-1)*float32(1.0/255) - 0.5) / 0.5)
	norm := func(v int) float32 { return (float32(v)*float32(1.0/255) - 0.5) / 0.5 }
	S := tile * tile * 3
	pix = make([]float32, rows*cols*S)
	for i := range pix {
		pix[i] = pad
	}
	for y := 0; y < H; y++ {
		for x := 0; x < W; x++ {
			c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			rgb := [3]int{int(c.R), int(c.G), int(c.B)}
			if !opaque && c.A != 255 {
				bg := 153
				if (y/8+x/8)%2 == 0 {
					bg = 204
				}
				a := int(c.A)
				for k := range rgb {
					rgb[k] = (rgb[k]*a + bg*(255-a) + 127) / 255
				}
			}
			off := ((y/tile)*cols+x/tile)*S + ((y%tile)*tile+x%tile)*3
			for k := range rgb {
				pix[off+k] = norm(rgb[k])
			}
		}
	}
	return pix, rows, cols
}

// Encode returns one language-model embedding (N, TextHidden) per image
// token for pixels (N, tile, tile, 3) from Inkling2ImagePixels; grids holds
// each image's (rows, cols) in token units, the images' tokens in order.
func (v *Inkling2Vision) Encode(pixels *tensor.Tensor, grids [][2]int) (*tensor.Tensor, error) {
	cfg := v.Cfg
	m, p, D := cfg.Merge, cfg.Patch, cfg.Hidden
	N := 0
	for _, g := range grids {
		N += g[0] * g[1]
	}
	if pixels.NumElements() != N*cfg.Tile()*cfg.Tile()*3 {
		return nil, fmt.Errorf("inkling2 vision: pixels %v for %d tokens of %d px", pixels.Shape(), N, cfg.Tile())
	}
	o := &iop{}
	x := o.reshape(pixels, N, m, p, m, p, 3)
	x = o.reshape(o.cont(o.perm(x, 0, 1, 3, 2, 4, 5)), N*m*m, p*p*3)
	x = o.lin(v.PatchEmbed, x)

	// Host tables: position-embedding resampling weights, rope angles and
	// the sequence layout (a class token, then the patches, per image).
	G := cfg.Grid
	Np := N * m * m
	interp := make([]float32, Np*G*G)
	hd := D / cfg.Heads
	nf := hd / 4
	inv := make([]float64, nf)
	for j := range inv {
		inv[j] = 1 / math.Pow(cfg.RopeTheta, float64(2*j)/float64(hd/2))
	}
	T := Np + len(grids)
	cosT, sinT := make([]float32, T*hd), make([]float32, T*hd)
	taps := func(i, size int) ([2]int, [2]float32) {
		src := (float32(i)+0.5)*float32(G)/float32(size) - 0.5
		fl := float32(math.Floor(float64(src)))
		var t [2]int
		var w [2]float32
		for k := 0; k < 2; k++ {
			t[k] = min(max(int(fl)+k, 0), G-1)
			d := src - fl - float32(k)
			if d < 0 {
				d = -d
			}
			w[k] = max(1-d, 0)
		}
		return t, w
	}
	order := make([]int, 0, T) // sequence row -> -1 for a class token, else patch index
	setRope := func(row, h, w int) {
		for j := 0; j < hd/2; j++ {
			a := float64(w) * inv[j%nf]
			if j >= nf {
				a = float64(h) * inv[j-nf]
			}
			c, s := float32(math.Cos(float64(float32(a)))), float32(math.Sin(float64(float32(a))))
			cosT[row*hd+2*j], cosT[row*hd+2*j+1] = c, c
			sinT[row*hd+2*j], sinT[row*hd+2*j+1] = s, s
		}
	}
	pi := 0
	for _, g := range grids {
		Hp, Wp := g[0]*m, g[1]*m
		setRope(len(order), 0, 0)
		order = append(order, -1)
		for t := 0; t < g[0]*g[1]; t++ {
			for in := 0; in < m*m; in++ {
				r := (t/g[1])*m + in/m
				c := (t%g[1])*m + in%m
				ht, hw := taps(r, Hp)
				wt, ww := taps(c, Wp)
				for a := 0; a < 2; a++ {
					for b := 0; b < 2; b++ {
						interp[pi*G*G+ht[a]*G+wt[b]] += hw[a] * ww[b]
					}
				}
				setRope(len(order), r+1, c+1)
				order = append(order, pi)
				pi++
			}
		}
	}
	up := func(d []float32, dims ...int) *tensor.Tensor {
		return o.do(func() (*tensor.Tensor, error) {
			t, err := tensor.New(d, dims, device.CPU())
			if err != nil {
				return nil, err
			}
			return t.To(v.dev)
		})
	}
	x = o.add(x, o.mm(up(interp, Np, G*G), v.PosEmbed))

	// Interleave the class tokens: rows of [x; cls] picked by order.
	idx := make([]int64, T)
	for i, r := range order {
		if r < 0 {
			idx[i] = int64(Np)
		} else {
			idx[i] = int64(r)
		}
	}
	idxT := o.do(func() (*tensor.Tensor, error) {
		t, err := tensor.New(idx, []int{T}, device.CPU())
		if err != nil {
			return nil, err
		}
		return t.To(v.dev)
	})
	h := o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(o.cat(0, x, v.Cls), idxT) })
	h = o.ln(h, v.PreW, v.PreB, cfg.Eps)
	cosD, sinD := up(cosT, T, 1, hd), up(sinT, T, 1, hd)
	rope := func(t *tensor.Tensor) *tensor.Tensor {
		t = o.reshape(t, T, cfg.Heads, hd/2, 2)
		x1, x2 := o.narrow(t, 3, 0, 1), o.narrow(t, 3, 1, 1)
		rot := o.reshape(o.cat(3, o.affine(x2, -1, 0), x1), T, cfg.Heads, hd)
		t = o.reshape(t, T, cfg.Heads, hd)
		return o.reshape(o.add(o.mul(t, cosD), o.mul(rot, sinD)), T, D)
	}
	for _, ly := range v.Layers {
		y := o.ln(h, ly.LN1W, ly.LN1B, cfg.Eps)
		q, k, vv := rope(o.lin(ly.Q, y)), rope(o.lin(ly.K, y)), o.lin(ly.V, y)
		var parts []*tensor.Tensor
		start := 0
		for _, g := range grids {
			n := g[0]*g[1]*m*m + 1
			parts = append(parts, o.attend(o.narrowC(q, 0, start, n), o.narrowC(k, 0, start, n), o.narrowC(vv, 0, start, n),
				cfg.Heads, cfg.Heads, hd, hd, nil))
			start += n
		}
		a := parts[0]
		if len(parts) > 1 {
			a = o.cat(0, parts...)
		}
		h = o.add(h, o.mul(o.lin(ly.O, a), ly.LS1))
		y = o.lin(ly.FC2, o.un(ops.GeluErf, o.lin(ly.FC1, o.ln(h, ly.LN2W, ly.LN2B, cfg.Eps))))
		h = o.add(h, o.mul(y, ly.LS2))
	}
	// Drop the class tokens; each token's merge^2 patches side by side.
	keep := make([]int64, 0, Np)
	for i, r := range order {
		if r >= 0 {
			keep = append(keep, int64(i))
		}
	}
	keepT := o.do(func() (*tensor.Tensor, error) {
		t, err := tensor.New(keep, []int{Np}, device.CPU())
		if err != nil {
			return nil, err
		}
		return t.To(v.dev)
	})
	pt := o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(h, keepT) })
	out := o.lin(v.ProjOut, o.un(ops.GeluErf, o.lin(v.ProjIn, o.reshape(pt, N, m*m*D))))
	if o.err != nil {
		return nil, fmt.Errorf("inkling2 vision: %w", o.err)
	}
	return out, nil
}

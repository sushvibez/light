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
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// MagvitVAE is EasyAnimate's AutoencoderKLMagvit as EasyAnimate V4 (and
// so CatV2TON) configures it: a causal-3D-convolution VAE, 8x spatial and
// 4x temporal compression, run in frame chunks (cache_compression_vae).
// The encoder takes an odd first frame alone, then chunks of
// mini_batch_encoder frames, each on its own with zero temporal padding;
// the decoder takes chunks of mini_batch_decoder latent frames, each of its
// causal convolutions carrying the last two frames it saw into the next
// chunk (replicate padding in front of the first), and doubles the frames
// of a chunk by linear interpolation in its two spatio-temporal
// upsamplers. A single latent frame decodes on its own to a single frame.
// Wide latents are decoded in overlapping tiles (use_tiling_decoder).
type MagvitVAE struct {
	Cfg             MagvitConfig
	encIn, encOut   *mvConv
	down            []mvDown
	encMid, decMid  mvMid
	encNG, encNB    *tensor.Tensor
	decIn, decOut   *mvConv
	up              []mvUp
	decNG, decNB    *tensor.Tensor
	quant, postQuan *mvConv
	dev             device.Device
}

// MagvitConfig is the VAE's config.json (the fields used).
type MagvitConfig struct {
	InChannels          int      `json:"in_channels"`
	OutChannels         int      `json:"out_channels"`
	Ch                  int      `json:"ch"`
	ChMult              []int    `json:"ch_mult"`
	DownBlockTypes      []string `json:"down_block_types"`
	UpBlockTypes        []string `json:"up_block_types"`
	MidBlockType        string   `json:"mid_block_type"`
	MidUseAttention     bool     `json:"mid_block_use_attention"`
	MidAttentionType    string   `json:"mid_block_attention_type"`
	MidAttentionHeads   int      `json:"mid_block_num_attention_heads"`
	LayersPerBlock      int      `json:"layers_per_block"`
	ActFn               string   `json:"act_fn"`
	LatentChannels      int      `json:"latent_channels"`
	NormNumGroups       int      `json:"norm_num_groups"`
	ScalingFactor       float64  `json:"scaling_factor"`
	SliceMagVAE         bool     `json:"slice_mag_vae"`
	SliceCompressionVAE bool     `json:"slice_compression_vae"`
	CacheCompressionVAE bool     `json:"cache_compression_vae"`
	UseTiling           bool     `json:"use_tiling"`
	UseTilingEncoder    bool     `json:"use_tiling_encoder"`
	UseTilingDecoder    bool     `json:"use_tiling_decoder"`
	MiniBatchEncoder    int      `json:"mini_batch_encoder"`
	MiniBatchDecoder    int      `json:"mini_batch_decoder"`
	SpatialGroupNorm    bool     `json:"spatial_group_norm"`
	TileSampleMinSize   int      `json:"tile_sample_min_size"`
	TileOverlapFactor   float64  `json:"tile_overlap_factor"`
}

// mvConv is a CausalConv3d (or a plain Conv3d when causal is false: the
// 1x1x1 shortcuts and (post_)quant_conv).
type mvConv struct {
	W, B   *tensor.Tensor
	stride [3]int
	pad    int // spatial zero padding
	causal bool
}

type mvRes struct {
	n1g, n1b, n2g, n2b *tensor.Tensor
	c1, c2, short      *mvConv
}

type mvAttn struct {
	ng, nb     *tensor.Tensor
	q, k, v, o *nn.Linear
}

type mvMid struct {
	res  []*mvRes
	attn []*mvAttn // nil entries when the block has no attention
}

type mvDown struct {
	res      []*mvRes
	down     *mvConv
	temporal bool // a spatio-temporal downsampler (stride 2 in time too)
}

type mvUp struct {
	res      []*mvRes
	up       *mvConv
	temporal bool // a spatio-temporal upsampler (doubles a chunk's frames)
}

// mvMode is how the causal convolutions pad time: mvSym is zero padding
// on both sides (padding_flag 1 / 2: the encoder, and a lone latent frame
// in the decoder), mvFirst replicate padding in front and a cache of the
// last frames (5: the decoder's first chunk), mvNext the cached frames in
// front (6: its later chunks).
type mvMode int

const (
	mvSym mvMode = iota
	mvFirst
	mvNext
)

// mvRun is one decoder pass: the padding mode and each convolution's
// cached frames.
type mvRun struct {
	mode  mvMode
	cache map[*mvConv]*tensor.Tensor
}

// LoadMagvitVAE reads an AutoencoderKLMagvit folder (config.json,
// diffusion_pytorch_model.safetensors) at F32.
func LoadMagvitVAE(dir string, dev device.Device) (*MagvitVAE, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg := MagvitConfig{InChannels: 3, OutChannels: 3, Ch: 128, ChMult: []int{1, 2, 4, 4}, MidBlockType: "MidBlock3D",
		MidUseAttention: true, MidAttentionType: "3d", MidAttentionHeads: 1, LayersPerBlock: 2, ActFn: "silu",
		LatentChannels: 4, NormNumGroups: 32, ScalingFactor: 0.1825, SliceMagVAE: true, MiniBatchEncoder: 9,
		MiniBatchDecoder: 3, TileSampleMinSize: 384, TileOverlapFactor: 0.25}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("magvit vae config: %w", err)
	}
	n := len(cfg.ChMult)
	switch {
	case !cfg.CacheCompressionVAE || cfg.SliceCompressionVAE:
		return nil, fmt.Errorf("magvit vae: only cache_compression_vae (EasyAnimate V4) is supported")
	case cfg.SpatialGroupNorm || cfg.UseTiling || cfg.UseTilingEncoder:
		return nil, fmt.Errorf("magvit vae: spatial_group_norm, use_tiling and use_tiling_encoder are not supported")
	case cfg.ActFn != "silu" && cfg.ActFn != "swish":
		return nil, fmt.Errorf("magvit vae: act_fn %q", cfg.ActFn)
	case cfg.MidBlockType != "MidBlock3D" || (cfg.MidUseAttention && cfg.MidAttentionType != "3d"):
		return nil, fmt.Errorf("magvit vae: mid block %s with %s attention", cfg.MidBlockType, cfg.MidAttentionType)
	case len(cfg.DownBlockTypes) != n || len(cfg.UpBlockTypes) != n || n == 0:
		return nil, fmt.Errorf("magvit vae: %d down and %d up blocks for %d channel multipliers", len(cfg.DownBlockTypes), len(cfg.UpBlockTypes), n)
	case cfg.MiniBatchEncoder <= 0 || cfg.MiniBatchDecoder <= 0:
		return nil, fmt.Errorf("magvit vae: mini batches %d, %d", cfg.MiniBatchEncoder, cfg.MiniBatchDecoder)
	}
	if cfg.MidAttentionHeads != 1 {
		return nil, fmt.Errorf("magvit vae: %d mid-block attention heads", cfg.MidAttentionHeads)
	}
	hf, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "diffusion_pytorch_model.safetensors")}, device.CPU())
	if err != nil {
		return nil, err
	}
	l := &idolLoader{hf: hf, dev: dev}
	conv := func(name string, stride [3]int, pad int, causal bool) *mvConv {
		c := &mvConv{W: l.param(name + ".weight"), B: l.param(name + ".bias"), stride: stride, pad: pad, causal: causal}
		if l.err == nil && c.W.Rank() != 5 {
			l.err = fmt.Errorf("%s.weight is %v", name, c.W.Shape())
		}
		return c
	}
	one := [3]int{1, 1, 1}
	res := func(p string) *mvRes {
		r := &mvRes{n1g: l.param(p + ".norm1.weight"), n1b: l.param(p + ".norm1.bias"),
			n2g: l.param(p + ".norm2.weight"), n2b: l.param(p + ".norm2.bias"),
			c1: conv(p+".conv1", one, 1, true), c2: conv(p+".conv2", one, 1, true)}
		if _, ok := hf[p+".shortcut.weight"]; ok {
			r.short = conv(p+".shortcut", one, 0, false)
		}
		return r
	}
	mid := func(p string) mvMid {
		m := mvMid{}
		for i := range cfg.LayersPerBlock {
			m.res = append(m.res, res(fmt.Sprintf("%s.convs.%d", p, i)))
			if i == 0 {
				continue
			}
			if !cfg.MidUseAttention {
				m.attn = append(m.attn, nil)
				continue
			}
			a := fmt.Sprintf("%s.attentions.%d", p, i-1)
			m.attn = append(m.attn, &mvAttn{ng: l.param(a + ".group_norm.weight"), nb: l.param(a + ".group_norm.bias"),
				q: l.linear(a + ".to_q"), k: l.linear(a + ".to_k"), v: l.linear(a + ".to_v"), o: l.linear(a + ".to_out")})
		}
		return m
	}
	v := &MagvitVAE{Cfg: cfg, dev: dev}
	v.encIn = conv("encoder.conv_in", one, 1, true)
	for i, t := range cfg.DownBlockTypes {
		d := mvDown{}
		for j := range cfg.LayersPerBlock {
			d.res = append(d.res, res(fmt.Sprintf("encoder.down_blocks.%d.convs.%d", i, j)))
		}
		last := i == n-1
		switch t {
		case "SpatialDownBlock3D":
		case "SpatialTemporalDownBlock3D":
			d.temporal = true
		default:
			return nil, fmt.Errorf("magvit vae: down block %s", t)
		}
		if !last {
			s := [3]int{1, 2, 2}
			if d.temporal {
				s[0] = 2
			}
			d.down = conv(fmt.Sprintf("encoder.down_blocks.%d.downsampler.conv", i), s, 0, true)
		}
		v.down = append(v.down, d)
	}
	v.encMid = mid("encoder.mid_block")
	v.encNG, v.encNB = l.param("encoder.conv_norm_out.weight"), l.param("encoder.conv_norm_out.bias")
	v.encOut = conv("encoder.conv_out", one, 1, true)
	v.decIn = conv("decoder.conv_in", one, 1, true)
	v.decMid = mid("decoder.mid_block")
	for i, t := range cfg.UpBlockTypes {
		u := mvUp{}
		for j := range cfg.LayersPerBlock + 1 {
			u.res = append(u.res, res(fmt.Sprintf("decoder.up_blocks.%d.convs.%d", i, j)))
		}
		switch t {
		case "SpatialUpBlock3D":
		case "SpatialTemporalUpBlock3D":
			u.temporal = true
		default:
			return nil, fmt.Errorf("magvit vae: up block %s", t)
		}
		if i != n-1 {
			u.up = conv(fmt.Sprintf("decoder.up_blocks.%d.upsampler.conv", i), one, 1, true)
		}
		v.up = append(v.up, u)
	}
	v.decNG, v.decNB = l.param("decoder.conv_norm_out.weight"), l.param("decoder.conv_norm_out.bias")
	v.decOut = conv("decoder.conv_out", one, 1, true)
	v.quant = conv("quant_conv", one, 0, false)
	v.postQuan = conv("post_quant_conv", one, 0, false)
	if l.err != nil {
		return nil, fmt.Errorf("magvit vae: %w", l.err)
	}
	return v, nil
}

// Factor is the pixels per latent along each side.
func (v *MagvitVAE) Factor() int { return 1 << (len(v.Cfg.ChMult) - 1) }

func (c *mvConv) forward(o *iop, x *tensor.Tensor, run *mvRun) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	if c.causal {
		kt := c.W.Dim(2)
		tp := kt - 1
		mode := mvSym
		if run != nil {
			mode = run.mode
		}
		switch mode {
		case mvSym:
			// temporal_padding_origin: ceil(((kt − 1) + (1 − stride_w)) / 2).
			p := int(math.Ceil(float64(kt-1+1-c.stride[2]) / 2))
			if p > 0 {
				x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, p, p) })
			}
		case mvFirst:
			x = o.do(func() (*tensor.Tensor, error) { return replicatePadDim(x, 2, tp, 0) })
			run.cache[c] = o.do(func() (*tensor.Tensor, error) { return narrowContig(x, 2, x.Dim(2)-tp, tp) })
		case mvNext:
			prev := run.cache[c]
			if prev == nil {
				o.err = fmt.Errorf("magvit vae: no cached frames")
				return nil
			}
			if c.stride[0] == 2 {
				prev = o.narrow(prev, 2, prev.Dim(2)-(tp-1), tp-1)
			}
			x = o.cat(2, prev, x)
			run.cache[c] = o.do(func() (*tensor.Tensor, error) { return narrowContig(x, 2, x.Dim(2)-tp, tp) })
		}
	}
	return o.do(func() (*tensor.Tensor, error) {
		return ops.Conv3d(x, c.W, c.B, c.stride, [3]int{0, c.pad, c.pad})
	})
}

// gn is GroupNorm over a (1, C, T, H, W) tensor's channel groups and all
// of T, H, W.
func (v *MagvitVAE) gn(o *iop, x, g, b *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	y := o.do(func() (*tensor.Tensor, error) {
		return ops.GroupNorm(o.reshape(x, 1, C, T*H, W), g, b, v.Cfg.NormNumGroups, 1e-6)
	})
	return o.reshape(y, 1, C, T, H, W)
}

func (v *MagvitVAE) res(o *iop, r *mvRes, x *tensor.Tensor, run *mvRun) *tensor.Tensor {
	h := r.c1.forward(o, o.un(ops.SiLU, v.gn(o, x, r.n1g, r.n1b)), run)
	h = r.c2.forward(o, o.un(ops.SiLU, v.gn(o, h, r.n2g, r.n2b)), run)
	if r.short != nil {
		x = r.short.forward(o, x, run)
	}
	return o.add(h, x)
}

// attn is Attention3D: GroupNorm, one head over all of a chunk's tokens,
// the residual added.
func (v *MagvitVAE) attn(o *iop, a *mvAttn, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	L := T * H * W
	n := o.reshape(o.perm(o.reshape(v.gn(o, x, a.ng, a.nb), C, L), 1, 0), 1, L, C)
	head := func(l *nn.Linear) *tensor.Tensor { return o.reshape(o.lin(l, n), 1, 1, L, C) }
	q, k, val := head(a.q), head(a.k), head(a.v)
	y := o.do(func() (*tensor.Tensor, error) { return nn.SDPA(q, k, val, nil) })
	y = o.lin(a.o, o.reshape(y, 1, L, C))
	y = o.reshape(o.perm(o.reshape(y, L, C), 1, 0), 1, C, T, H, W)
	return o.add(y, x)
}

func (v *MagvitVAE) mid(o *iop, m *mvMid, x *tensor.Tensor, run *mvRun) *tensor.Tensor {
	x = v.res(o, m.res[0], x, run)
	for i, a := range m.attn {
		if a != nil {
			x = v.attn(o, a, x)
		}
		x = v.res(o, m.res[i+1], x, run)
	}
	return x
}

// encodeChunk is Encoder.single_forward on frames (1, 3, t, H, W).
func (v *MagvitVAE) encodeChunk(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = v.encIn.forward(o, x, nil)
	for i := range v.down {
		d := &v.down[i]
		for _, r := range d.res {
			x = v.res(o, r, x, nil)
		}
		if d.down != nil {
			// F.pad(x, (0, 1, 0, 1)): one zero column right, one row below.
			x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 4, 0, 1) })
			x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 3, 0, 1) })
			x = d.down.forward(o, x, nil)
		}
	}
	x = v.mid(o, &v.encMid, x, nil)
	x = o.un(ops.SiLU, v.gn(o, x, v.encNG, v.encNB))
	return v.encOut.forward(o, x, nil)
}

// EncodeMean encodes frames (1, 3, T, H, W) in [−1, 1] to the posterior
// means (1, C, T', H/8, W/8), unscaled: an odd first frame alone, then
// chunks of mini_batch_encoder frames.
func (v *MagvitVAE) EncodeMean(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 5 || x.Dim(0) != 1 || x.Dim(1) != v.Cfg.InChannels {
		return nil, fmt.Errorf("magvit vae: encode %v", x.Shape())
	}
	f := v.Factor()
	if x.Dim(3)%f != 0 || x.Dim(4)%f != 0 {
		return nil, fmt.Errorf("magvit vae: %d x %d is not a multiple of %d", x.Dim(4), x.Dim(3), f)
	}
	o := &iop{}
	T := x.Dim(2)
	var parts []*tensor.Tensor
	start := 0
	if T%2 != 0 {
		parts = append(parts, v.encodeChunk(o, o.narrow(x, 2, 0, 1)))
		start = 1
	}
	for i := start; i < T; i += v.Cfg.MiniBatchEncoder {
		parts = append(parts, v.encodeChunk(o, o.do(func() (*tensor.Tensor, error) {
			return narrowContig(x, 2, i, min(v.Cfg.MiniBatchEncoder, T-i))
		})))
	}
	h := o.cat(2, parts...)
	m := v.quant.forward(o, h, nil)
	m = o.do(func() (*tensor.Tensor, error) { return narrowContig(m, 1, 0, v.Cfg.LatentChannels) })
	return m, o.err
}

// upTime is F.interpolate(scale_factor=(2, 1, 1), mode="trilinear") on
// (1, C, T, H, W): frame 2i = ¾·x[i] + ¼·x[i−1], 2i+1 = ¾·x[i] + ¼·x[i+1],
// the edges clamped.
func upTime(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	prev, next := o.narrow(x, 2, 0, 1), o.narrow(x, 2, T-1, 1)
	if T > 1 {
		prev = o.cat(2, prev, o.narrow(x, 2, 0, T-1))
		next = o.cat(2, o.narrow(x, 2, 1, T-1), next)
	}
	x3 := o.affine(x, 0.75, 0)
	even := o.add(x3, o.affine(prev, 0.25, 0))
	odd := o.add(x3, o.affine(next, 0.25, 0))
	y := o.cat(3, o.reshape(even, C, T, 1, H*W), o.reshape(odd, C, T, 1, H*W))
	return o.reshape(y, 1, C, 2*T, H, W)
}

// upSpace is nearest 2x in H and W.
func upSpace(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	y := o.do(func() (*tensor.Tensor, error) {
		return ops.UpsampleNearest(o.reshape(x, 1, C*T, H, W), [2]int{2, 2})
	})
	return o.reshape(y, 1, C, T, 2*H, 2*W)
}

// decodeChunk is Decoder.single_forward on latents (1, C, t, h, w) after
// post_quant_conv.
func (v *MagvitVAE) decodeChunk(o *iop, x *tensor.Tensor, run *mvRun) *tensor.Tensor {
	x = v.decIn.forward(o, x, run)
	x = v.mid(o, &v.decMid, x, run)
	for i := range v.up {
		u := &v.up[i]
		for _, r := range u.res {
			x = v.res(o, r, x, run)
		}
		if u.up == nil {
			continue
		}
		x = u.up.forward(o, upSpace(o, x), run)
		if u.temporal && run.mode != mvSym {
			x = upTime(o, x)
		}
	}
	x = o.un(ops.SiLU, v.gn(o, x, v.decNG, v.decNB))
	return v.decOut.forward(o, x, run)
}

// decodeAll is post_quant_conv and the chunked decoder on unscaled latents.
func (v *MagvitVAE) decodeAll(o *iop, z *tensor.Tensor) *tensor.Tensor {
	z = v.postQuan.forward(o, z, nil)
	if o.err != nil {
		return nil
	}
	T := z.Dim(2)
	run := &mvRun{cache: map[*mvConv]*tensor.Tensor{}}
	if T == 1 {
		run.mode = mvSym
		return v.decodeChunk(o, z, run)
	}
	mb := v.Cfg.MiniBatchDecoder
	var parts []*tensor.Tensor
	for i := 0; i < T; i += mb {
		run.mode = mvNext
		if i == 0 {
			run.mode = mvFirst
		}
		c := o.do(func() (*tensor.Tensor, error) { return narrowContig(z, 2, i, min(mb, T-i)) })
		parts = append(parts, v.decodeChunk(o, c, run))
	}
	return o.cat(2, parts...)
}

// Decode turns unscaled latents (1, C, T, h, w) into frames (1, 3, T', 8h,
// 8w), unclamped; tiled when use_tiling_decoder is set and the latents are
// wider or taller than tile_sample_min_size / 8.
func (v *MagvitVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	if z.Rank() != 5 || z.Dim(0) != 1 || z.Dim(1) != v.Cfg.LatentChannels {
		return nil, fmt.Errorf("magvit vae: decode %v", z.Shape())
	}
	tl := v.Cfg.TileSampleMinSize / v.Factor()
	if v.Cfg.UseTilingDecoder && (z.Dim(4) > tl || z.Dim(3) > tl) {
		return v.tiledDecode(z)
	}
	o := &iop{}
	out := v.decodeAll(o, z)
	return out, o.err
}

// tiledDecode is AutoencoderKLMagvit.tiled_decode: latent tiles of
// tile_sample_min_size / 8 every (1 − overlap) of that, each decoded
// alone, blended into the tile above and to the left (in place, in raster
// order, as the original), cropped and joined; then the bottom-right tile
// decoded again and blended in with weights min(x, y) rising from 0 to 1.
func (v *MagvitVAE) tiledDecode(z *tensor.Tensor) (*tensor.Tensor, error) {
	f := v.Factor()
	tl := v.Cfg.TileSampleMinSize / f
	ts := v.Cfg.TileSampleMinSize
	ov := int(float64(tl) * (1 - v.Cfg.TileOverlapFactor))
	blend := int(float64(ts) * v.Cfg.TileOverlapFactor)
	limit := ts - blend
	if ov <= 0 {
		return nil, fmt.Errorf("magvit vae: tile overlap leaves no stride")
	}
	h, w := z.Dim(3), z.Dim(4)
	type tile struct {
		v          []float32
		C, T, H, W int
	}
	dec := func(zz *tensor.Tensor) (tile, error) {
		o := &iop{}
		d := v.decodeAll(o, zz)
		if o.err != nil {
			return tile{}, o.err
		}
		c, err := d.To(device.CPU())
		if err != nil {
			return tile{}, err
		}
		return tile{append([]float32(nil), tensor.MustSlice[float32](c)...), d.Dim(1), d.Dim(2), d.Dim(3), d.Dim(4)}, nil
	}
	var rows [][]*tile
	for i := 0; i < h; i += ov {
		var row []*tile
		for j := 0; j < w; j += ov {
			o := &iop{}
			zz := o.do(func() (*tensor.Tensor, error) { return narrowContig(z, 3, i, min(tl, h-i)) })
			zz = o.do(func() (*tensor.Tensor, error) { return narrowContig(zz, 4, j, min(tl, w-j)) })
			if o.err != nil {
				return nil, o.err
			}
			t, err := dec(zz)
			if err != nil {
				return nil, err
			}
			row = append(row, &t)
		}
		rows = append(rows, row)
	}
	at := func(t *tile, c, f, y, x int) int { return ((c*t.T+f)*t.H+y)*t.W + x }
	for i, row := range rows {
		for j, t := range row {
			if i > 0 { // blend_v
				a := rows[i-1][j]
				e := min(a.H, t.H, blend)
				for y := range e {
					wb := float32(y) / float32(e)
					for c := range t.C {
						for fr := range t.T {
							for x := range t.W {
								t.v[at(t, c, fr, y, x)] = a.v[at(a, c, fr, a.H-e+y, x)]*(1-wb) + t.v[at(t, c, fr, y, x)]*wb
							}
						}
					}
				}
			}
			if j > 0 { // blend_h
				a := row[j-1]
				e := min(a.W, t.W, blend)
				for x := range e {
					wb := float32(x) / float32(e)
					for c := range t.C {
						for fr := range t.T {
							for y := range t.H {
								t.v[at(t, c, fr, y, x)] = a.v[at(a, c, fr, y, a.W-e+x)]*(1-wb) + t.v[at(t, c, fr, y, x)]*wb
							}
						}
					}
				}
			}
		}
	}
	// The cropped tiles joined: rows of tiles, each limit x limit at most.
	C, T := rows[0][0].C, rows[0][0].T
	H, W := 0, 0
	for _, row := range rows {
		H += min(row[0].H, limit)
	}
	for _, t := range rows[0] {
		W += min(t.W, limit)
	}
	out := make([]float32, C*T*H*W)
	y0 := 0
	for _, row := range rows {
		x0 := 0
		rh := min(row[0].H, limit)
		for _, t := range row {
			if t.C != C || t.T != T {
				return nil, fmt.Errorf("magvit vae: tiles of %d x %d and %d x %d frames", t.C, t.T, C, T)
			}
			rw := min(t.W, limit)
			for c := range C {
				for fr := range T {
					for y := range min(rh, t.H) {
						for x := range rw {
							out[((c*T+fr)*H+y0+y)*W+x0+x] = t.v[at(t, c, fr, y, x)]
						}
					}
				}
			}
			x0 += rw
		}
		y0 += rh
	}
	// The lower-right corner.
	o := &iop{}
	zz := o.do(func() (*tensor.Tensor, error) { return narrowContig(z, 3, max(0, h-tl), min(tl, h)) })
	zz = o.do(func() (*tensor.Tensor, error) { return narrowContig(zz, 4, max(0, w-tl), min(tl, w)) })
	if o.err != nil {
		return nil, o.err
	}
	lr, err := dec(zz)
	if err != nil {
		return nil, err
	}
	if lr.H > H || lr.W > W || lr.C != C || lr.T != T {
		return nil, fmt.Errorf("magvit vae: corner tile %d x %d in %d x %d", lr.W, lr.H, W, H)
	}
	lin := func(n int) []float32 { // torch.linspace(0, 1, n)
		s := make([]float32, n)
		if n == 1 {
			return s
		}
		step := float32(1) / float32(n-1)
		for i := range n {
			if i < n/2 {
				s[i] = float32(i) * step
			} else {
				s[i] = 1 - float32(n-1-i)*step
			}
		}
		return s
	}
	xs, ys := lin(lr.W), lin(lr.H)
	for c := range C {
		for fr := range T {
			for y := range lr.H {
				for x := range lr.W {
					wt := min(xs[x], ys[y])
					p := ((c*T+fr)*H+H-lr.H+y)*W + W - lr.W + x
					out[p] = wt*lr.v[at(&lr, c, fr, y, x)] + (1-wt)*out[p]
				}
			}
		}
	}
	return tensor.New(out, []int{1, C, T, H, W}, v.dev)
}

// toF32 returns a tensor on the CPU at F32.
func toF32Host(t *tensor.Tensor) ([]float32, error) {
	if t.DType() != dtype.F32 {
		var err error
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
	}
	c, err := t.To(device.CPU())
	if err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...), nil
}

package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// CogVideoXVAEConfig is diffusers' AutoencoderKLCogVideoX config.
type CogVideoXVAEConfig struct {
	BlockOut         []int    `json:"block_out_channels"`
	LatentChannels   int      `json:"latent_channels"`
	InChannels       int      `json:"in_channels"`
	OutChannels      int      `json:"out_channels"`
	LayersPerBlock   int      `json:"layers_per_block"`
	NormGroups       int      `json:"norm_num_groups"`
	NormEps          float64  `json:"norm_eps"`
	TemporalCompress int      `json:"temporal_compression_ratio"`
	ScalingFactor    float64  `json:"scaling_factor"`
	ShiftFactor      *float64 `json:"shift_factor"`
	SampleHeight     int      `json:"sample_height"`
	SampleWidth      int      `json:"sample_width"`
	UseQuantConv     bool     `json:"use_quant_conv"`
	UsePostQuantConv bool     `json:"use_post_quant_conv"`
	InvertScale      bool     `json:"invert_scale_latents"`
	UpBlockTypes     []string `json:"up_block_types"`
	DownBlockTypes   []string `json:"down_block_types"`
}

// cogConv is CogVideoXCausalConv3d (pad_mode "constant", as the decoder
// uses it) or a plain 1 x 1 x 1 / per-frame conv (kT = 1): kT − 1 copies of
// the first frame in front of a stream's first chunk, the previous chunk's
// last kT − 1 input frames in front of the others; zero padding in space.
type cogConv struct {
	c  *wanConv
	kT int
}

// cogStream is one decode pass's conv caches.
type cogStream map[*cogConv]*tensor.Tensor

func (c *cogConv) forward(x *tensor.Tensor, s cogStream) (*tensor.Tensor, error) {
	if c.kT == 1 {
		return c.c.conv(x)
	}
	in := x
	var err error
	if prev := s[c]; prev != nil {
		in, err = ops.Concat([]*tensor.Tensor{prev, x}, 2)
	} else {
		var first *tensor.Tensor
		if first, err = narrowContig(x, 2, 0, 1); err == nil {
			parts := make([]*tensor.Tensor, 0, c.kT)
			for range c.kT - 1 {
				parts = append(parts, first)
			}
			in, err = ops.Concat(append(parts, x), 2)
		}
	}
	if err != nil {
		return nil, err
	}
	if s[c], err = lastFrames(in, c.kT-1); err != nil {
		return nil, err
	}
	return c.c.conv(in)
}

// cogSpatialNorm is CogVideoXSpatialNorm3D: GroupNorm(f) · conv_y(zq) +
// conv_b(zq), zq the chunk's latents resized (nearest) to f, the first
// frame on its own when f has an odd count above one.
type cogSpatialNorm struct {
	Gamma, Beta  *tensor.Tensor
	ConvY, ConvB *cogConv
	groups       int
}

// cogGroupNorm is GroupNorm over (1, C, T, H, W).
func cogGroupNorm(x, gamma, beta *tensor.Tensor, groups int, eps float64) (*tensor.Tensor, error) {
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	y, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(1, C, T*H, W); err != nil {
		return nil, err
	}
	if y, err = ops.GroupNorm(y, gamma, beta, groups, eps); err != nil {
		return nil, err
	}
	return y.Reshape(1, C, T, H, W)
}

// cogNearest is F.interpolate(z, size=(T, H, W)) (mode nearest) for
// (1, C, t, h, w): frame i reads frame floor(i · t/T), the spatial sizes
// whole multiples.
func cogNearest(z *tensor.Tensor, T, H, W int) (*tensor.Tensor, error) {
	C, t, h, w := z.Dim(1), z.Dim(2), z.Dim(3), z.Dim(4)
	if H%h != 0 || W%w != 0 {
		return nil, fmt.Errorf("cogvideox vae: latents %dx%d do not scale to %dx%d", h, w, H, W)
	}
	var err error
	if t != T {
		scale := float32(t) / float32(T)
		parts := make([]*tensor.Tensor, T)
		for i := range T {
			src := min(int(float32(i)*scale), t-1)
			if parts[i], err = narrowContig(z, 2, src, 1); err != nil {
				return nil, err
			}
		}
		if z, err = ops.Concat(parts, 2); err != nil {
			return nil, err
		}
	}
	if H == h && W == w {
		return z, nil
	}
	if z, err = z.Contiguous(); err != nil {
		return nil, err
	}
	if z, err = z.Reshape(1, C*T, h, w); err != nil {
		return nil, err
	}
	if z, err = ops.UpsampleNearest(z, [2]int{H / h, W / w}); err != nil {
		return nil, err
	}
	return z.Reshape(1, C, T, H, W)
}

func (n *cogSpatialNorm) forward(f, zq *tensor.Tensor, s cogStream) (*tensor.Tensor, error) {
	T, H, W := f.Dim(2), f.Dim(3), f.Dim(4)
	var z *tensor.Tensor
	var err error
	if T > 1 && T%2 == 1 && zq.Dim(2) > 1 {
		zf, err := narrowContig(zq, 2, 0, 1)
		if err != nil {
			return nil, err
		}
		zr, err := narrowContig(zq, 2, 1, zq.Dim(2)-1)
		if err != nil {
			return nil, err
		}
		if zf, err = cogNearest(zf, 1, H, W); err != nil {
			return nil, err
		}
		if zr, err = cogNearest(zr, T-1, H, W); err != nil {
			return nil, err
		}
		if z, err = ops.Concat([]*tensor.Tensor{zf, zr}, 2); err != nil {
			return nil, err
		}
	} else if z, err = cogNearest(zq, T, H, W); err != nil {
		return nil, err
	}
	y, err := n.ConvY.forward(z, s)
	if err != nil {
		return nil, err
	}
	b, err := n.ConvB.forward(z, s)
	if err != nil {
		return nil, err
	}
	g, err := cogGroupNorm(f, n.Gamma, n.Beta, n.groups, 1e-6)
	if err != nil {
		return nil, err
	}
	if g, err = ops.Mul(g, y); err != nil {
		return nil, err
	}
	return ops.Add(g, b)
}

// cogRes is CogVideoXResnetBlock3D with spatial norms (the decoder's).
type cogRes struct {
	Norm1, Norm2 cogSpatialNorm
	Conv1, Conv2 *cogConv
	Shortcut     *cogConv // 1 x 1 x 1, nil when in == out
}

func (r *cogRes) forward(x, zq *tensor.Tensor, s cogStream) (*tensor.Tensor, error) {
	h, err := r.Norm1.forward(x, zq, s)
	if err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	if h, err = r.Conv1.forward(h, s); err != nil {
		return nil, err
	}
	if h, err = r.Norm2.forward(h, zq, s); err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	if h, err = r.Conv2.forward(h, s); err != nil {
		return nil, err
	}
	if r.Shortcut != nil {
		if x, err = r.Shortcut.forward(x, s); err != nil {
			return nil, err
		}
	}
	return ops.Add(h, x)
}

// cogUp is CogVideoXUpBlock3D: resnets, then CogVideoXUpsample3D (nearest
// x2 in space, and in time when compressTime, the first of an odd frame
// count kept single; a 3 x 3 conv per frame).
type cogUp struct {
	Res          []*cogRes
	Up           *cogConv // nil in the last block
	compressTime bool
}

// cogDoubleFrames repeats each frame of (1, C, T, H, W) twice.
func cogDoubleFrames(x *tensor.Tensor) (*tensor.Tensor, error) {
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	y, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(1, C, T, 1, H*W); err != nil {
		return nil, err
	}
	if y, err = ops.Concat([]*tensor.Tensor{y, y}, 3); err != nil {
		return nil, err
	}
	return y.Reshape(1, C, 2*T, H, W)
}

func (u *cogUp) upsample(x *tensor.Tensor, s cogStream) (*tensor.Tensor, error) {
	T, H, W := x.Dim(2), x.Dim(3), x.Dim(4)
	var err error
	if u.compressTime && T > 1 {
		if T%2 == 1 {
			first, err := narrowContig(x, 2, 0, 1)
			if err != nil {
				return nil, err
			}
			rest, err := narrowContig(x, 2, 1, T-1)
			if err != nil {
				return nil, err
			}
			if rest, err = cogDoubleFrames(rest); err != nil {
				return nil, err
			}
			if x, err = ops.Concat([]*tensor.Tensor{first, rest}, 2); err != nil {
				return nil, err
			}
		} else if x, err = cogDoubleFrames(x); err != nil {
			return nil, err
		}
	}
	if x, err = cogNearest(x, x.Dim(2), 2*H, 2*W); err != nil {
		return nil, err
	}
	return u.Up.forward(x, s)
}

// CogVideoXVAE is AutoencoderKLCogVideoX's decoder (the encoder is not
// ported): a causal conv in, two mid resnets, up blocks of resnets whose
// norms are modulated by the latents (spatial norms) and upsamplers (x2 in
// time in the first log2(temporal_compression_ratio)), a spatial norm and a
// causal conv out. Decode runs latent frames in diffusers' batches (the
// first 2 + T mod 2, then 2) with the conv caches carried between them.
type CogVideoXVAE struct {
	Cfg     CogVideoXVAEConfig
	ConvIn  *cogConv
	Mid     []*cogRes
	Ups     []*cogUp
	NormOut cogSpatialNorm
	ConvOut *cogConv
}

// SpatialScale is the pixels per latent along each side.
func (v *CogVideoXVAE) SpatialScale() int { return 1 << (len(v.Cfg.BlockOut) - 1) }

// TemporalScale is the frames per latent frame after the first.
func (v *CogVideoXVAE) TemporalScale() int { return v.Cfg.TemporalCompress }

// readCogVideoXVAEConfig reads an AutoencoderKLCogVideoX folder's config.
func readCogVideoXVAEConfig(dir string) (CogVideoXVAEConfig, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return CogVideoXVAEConfig{}, err
	}
	cfg := CogVideoXVAEConfig{BlockOut: []int{128, 256, 256, 512}, LatentChannels: 16, InChannels: 3, OutChannels: 3,
		LayersPerBlock: 3, NormGroups: 32, NormEps: 1e-6, TemporalCompress: 4, ScalingFactor: 1.15258426,
		SampleHeight: 480, SampleWidth: 720}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("cogvideox vae config: %w", err)
	}
	switch {
	case cfg.UsePostQuantConv || cfg.UseQuantConv || cfg.ShiftFactor != nil && *cfg.ShiftFactor != 0:
		return cfg, fmt.Errorf("cogvideox vae: quant_conv / post_quant_conv / shift_factor not supported")
	case len(cfg.BlockOut) < 2 || cfg.TemporalCompress < 1 || cfg.TemporalCompress&(cfg.TemporalCompress-1) != 0:
		return cfg, fmt.Errorf("cogvideox vae: unsupported config %+v", cfg)
	}
	for _, t := range cfg.UpBlockTypes {
		if t != "CogVideoXUpBlock3D" {
			return cfg, fmt.Errorf("cogvideox vae: up block %q not supported", t)
		}
	}
	for _, t := range cfg.DownBlockTypes {
		if t != "CogVideoXDownBlock3D" {
			return cfg, fmt.Errorf("cogvideox vae: down block %q not supported", t)
		}
	}
	return cfg, nil
}

// cogWeights loads a VAE's tensors as F32 on dev; the first error sticks.
type cogWeights struct {
	w   map[string]*tensor.Tensor
	dev device.Device
	err error
}

func (l *cogWeights) get(name string) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	src, ok := l.w[name]
	if !ok {
		l.err = fmt.Errorf("missing %s", name)
		return nil
	}
	var t *tensor.Tensor
	if t, l.err = ops.Cast(src, dtype.F32); l.err != nil {
		return nil
	}
	t, l.err = t.To(l.dev)
	return t
}

// conv loads a causal Conv3d (or a Conv2d as kT = 1) with a k x k kernel.
func (l *cogWeights) conv(name string, in, out, k int) *cogConv {
	wt, b := l.get(name+".weight"), l.get(name+".bias")
	if l.err != nil {
		return nil
	}
	d := wt.Shape().Dims()
	if len(d) == 4 {
		d = []int{d[0], d[1], 1, d[2], d[3]}
	}
	if len(d) != 5 || d[0] != out || d[1] != in || d[3] != k || d[4] != k {
		l.err = fmt.Errorf("%s: weight %v, want (%d, %d, ., %d, %d)", name, wt.Shape(), out, in, k, k)
		return nil
	}
	if wt, l.err = wt.Reshape(d...); l.err != nil {
		return nil
	}
	return &cogConv{c: &wanConv{W: wt, B: b, stride: [3]int{1, 1, 1}, padHW: [2]int{k / 2, k / 2}}, kT: d[2]}
}

// LoadCogVideoXVAE loads an AutoencoderKLCogVideoX folder's decoder as F32
// on dev (LoadCogVideoXVAEEncoder loads the encoder).
func LoadCogVideoXVAE(dir string, dev device.Device) (*CogVideoXVAE, error) {
	cfg, err := readCogVideoXVAEConfig(dir)
	if err != nil {
		return nil, err
	}
	w, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	l := &cogWeights{w: w, dev: dev}
	get, conv := l.get, l.conv
	z, G := cfg.LatentChannels, cfg.NormGroups
	snorm := func(p string, c int) cogSpatialNorm {
		return cogSpatialNorm{Gamma: get(p + ".norm_layer.weight"), Beta: get(p + ".norm_layer.bias"),
			ConvY: conv(p+".conv_y.conv", z, c, 1), ConvB: conv(p+".conv_b.conv", z, c, 1), groups: G}
	}
	res := func(p string, in, out int) *cogRes {
		r := &cogRes{Norm1: snorm(p+".norm1", in), Conv1: conv(p+".conv1.conv", in, out, 3),
			Norm2: snorm(p+".norm2", out), Conv2: conv(p+".conv2.conv", out, out, 3)}
		if in != out {
			r.Shortcut = conv(p+".conv_shortcut", in, out, 1)
		}
		return r
	}
	n := len(cfg.BlockOut)
	rev := make([]int, n)
	for i, c := range cfg.BlockOut {
		rev[n-1-i] = c
	}
	v := &CogVideoXVAE{Cfg: cfg}
	v.ConvIn = conv("decoder.conv_in.conv", z, rev[0], 3)
	for i := range 2 {
		v.Mid = append(v.Mid, res(fmt.Sprintf("decoder.mid_block.resnets.%d", i), rev[0], rev[0]))
	}
	levels := 0
	for r := cfg.TemporalCompress; r > 1; r >>= 1 {
		levels++
	}
	prev := rev[0]
	for i := range n {
		u := &cogUp{compressTime: i < levels}
		for j := range cfg.LayersPerBlock + 1 {
			in := rev[i]
			if j == 0 {
				in = prev
			}
			u.Res = append(u.Res, res(fmt.Sprintf("decoder.up_blocks.%d.resnets.%d", i, j), in, rev[i]))
		}
		if i < n-1 {
			u.Up = conv(fmt.Sprintf("decoder.up_blocks.%d.upsamplers.0.conv", i), rev[i], rev[i], 3)
		}
		prev = rev[i]
		v.Ups = append(v.Ups, u)
	}
	v.NormOut = snorm("decoder.norm_out", rev[n-1])
	v.ConvOut = conv("decoder.conv_out.conv", rev[n-1], cfg.OutChannels, 3)
	if l.err != nil {
		return nil, fmt.Errorf("LoadCogVideoXVAE: %w", l.err)
	}
	return v, nil
}

// decodeChunk is CogVideoXDecoder3D.forward on a batch of latent frames.
func (v *CogVideoXVAE) decodeChunk(z *tensor.Tensor, s cogStream) (*tensor.Tensor, error) {
	h, err := v.ConvIn.forward(z, s)
	if err != nil {
		return nil, err
	}
	for i, r := range v.Mid {
		if h, err = r.forward(h, z, s); err != nil {
			return nil, fmt.Errorf("mid resnet %d: %w", i, err)
		}
	}
	for i, u := range v.Ups {
		for j, r := range u.Res {
			if h, err = r.forward(h, z, s); err != nil {
				return nil, fmt.Errorf("up block %d resnet %d: %w", i, j, err)
			}
		}
		if u.Up != nil {
			if h, err = u.upsample(h, s); err != nil {
				return nil, fmt.Errorf("up block %d upsampler: %w", i, err)
			}
		}
	}
	if h, err = v.NormOut.forward(h, z, s); err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	return v.ConvOut.forward(h, s)
}

// Decode turns latents (1, C, T, h, w), already divided by the scaling
// factor, into a clip (1, 3, 1 + 4(T − 1), 8h, 8w) in about [−1, 1], in
// diffusers' frame batches (no tiling; DecodeTiled tiles).
func (v *CogVideoXVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	if z.Rank() != 5 || z.Dim(0) != 1 || z.Dim(1) != v.Cfg.LatentChannels {
		return nil, fmt.Errorf("cogvideox vae: latents %v, want (1, %d, T, h, w)", z.Shape(), v.Cfg.LatentChannels)
	}
	z, err := toF32Dev(z, v.ConvIn.c.W.Device())
	if err != nil {
		return nil, err
	}
	return v.decodeFrames(z)
}

// decodeFrames is _decode without tiling: latent frames in batches (the
// first 2 + T mod 2, then 2) with the conv caches carried between them.
func (v *CogVideoXVAE) decodeFrames(z *tensor.Tensor) (*tensor.Tensor, error) {
	const batch = 2
	T := z.Dim(2)
	nb, rem := max(T/batch, 1), T%batch
	s := cogStream{}
	var out []*tensor.Tensor
	for i := range nb {
		start, end := batch*i, min(batch*(i+1)+rem, T)
		if i > 0 {
			start += rem
		}
		c, err := narrowContig(z, 2, start, end-start)
		if err != nil {
			return nil, err
		}
		y, err := v.decodeChunk(c, s)
		if err != nil {
			return nil, fmt.Errorf("cogvideox vae frames %d-%d: %w", start, end, err)
		}
		out = append(out, y)
	}
	if len(out) == 1 {
		return out[0], nil
	}
	return ops.Concat(out, 2)
}

// CogVideoXTiling is AutoencoderKLCogVideoX.enable_tiling's settings: tiles
// of SampleHeight x SampleWidth pixels (latent tiles of those over the
// spatial scale, truncated), overlapping by the given fractions.
type CogVideoXTiling struct {
	SampleHeight, SampleWidth   int
	OverlapHeight, OverlapWidth float64
}

// Tiling is enable_tiling()'s defaults: tiles of half the config's
// sample_height x sample_width (240 x 360 pixels for the released VAEs),
// overlapping by 1/6 of the height and 1/5 of the width.
func (v *CogVideoXVAE) Tiling() CogVideoXTiling {
	return CogVideoXTiling{SampleHeight: v.Cfg.SampleHeight / 2, SampleWidth: v.Cfg.SampleWidth / 2,
		OverlapHeight: 1.0 / 6, OverlapWidth: 1.0 / 5}
}

// DecodeTiled is diffusers' decode with tiling enabled (tiled_decode):
// latents larger than one latent tile are decoded in overlapping spatial
// tiles, each through all its frame batches with its own conv caches; then
// each tile is blended with the (already blended) tile above and the one
// to its left over the overlap's pixels and cut to the tile stride. Group
// normalisation sees one tile at a time, so the clip differs slightly from
// Decode's. Latents within one tile decode as Decode. Tiles are blended on
// the host; the clip is returned on the VAE's device.
func (v *CogVideoXVAE) DecodeTiled(z *tensor.Tensor, t CogVideoXTiling) (*tensor.Tensor, error) {
	if z.Rank() != 5 || z.Dim(0) != 1 || z.Dim(1) != v.Cfg.LatentChannels {
		return nil, fmt.Errorf("cogvideox vae: latents %v, want (1, %d, T, h, w)", z.Shape(), v.Cfg.LatentChannels)
	}
	dev := v.ConvIn.c.W.Device()
	z, err := toF32Dev(z, dev)
	if err != nil {
		return nil, err
	}
	scale := float64(v.SpatialScale())
	tlh, tlw := int(float64(t.SampleHeight)/scale), int(float64(t.SampleWidth)/scale)
	H, W := z.Dim(3), z.Dim(4)
	if W <= tlw && H <= tlh {
		return v.decodeFrames(z)
	}
	strideH, strideW := int(float64(tlh)*(1-t.OverlapHeight)), int(float64(tlw)*(1-t.OverlapWidth))
	blendH, blendW := int(float64(t.SampleHeight)*t.OverlapHeight), int(float64(t.SampleWidth)*t.OverlapWidth)
	limitH, limitW := t.SampleHeight-blendH, t.SampleWidth-blendW
	if tlh < 1 || tlw < 1 || strideH < 1 || strideW < 1 {
		return nil, fmt.Errorf("cogvideox vae: tiling %+v too small", t)
	}
	// Each tile on the host as n = C·T planes of h x w.
	type tile struct {
		n, h, w int
		px      []float32
	}
	var rows [][]*tile
	for i := 0; i < H; i += strideH {
		var row []*tile
		for j := 0; j < W; j += strideW {
			c, err := z.Narrow(3, i, min(tlh, H-i))
			if err == nil {
				c, err = c.Narrow(4, j, min(tlw, W-j))
			}
			if err == nil {
				c, err = c.Contiguous()
			}
			if err != nil {
				return nil, err
			}
			o, err := v.decodeFrames(c)
			if err != nil {
				return nil, fmt.Errorf("cogvideox vae tile at latent %d, %d: %w", i, j, err)
			}
			if o, err = o.To(device.CPU()); err == nil {
				o, err = o.Contiguous()
			}
			if err != nil {
				return nil, err
			}
			px, err := tensor.ToSlice[float32](o)
			if err != nil {
				return nil, err
			}
			row = append(row, &tile{o.Dim(1) * o.Dim(2), o.Dim(3), o.Dim(4), px})
		}
		rows = append(rows, row)
	}
	n := rows[0][0].n
	// Blend in place in diffusers' order: a tile's neighbours above and to
	// the left are already blended when it is.
	for i, row := range rows {
		for j, b := range row {
			if i > 0 { // blend_v with the tile above (same width)
				a := rows[i-1][j]
				e := min(a.h, b.h, blendH)
				for c := range n {
					for y := range e {
						wa, wb := float32(1-float64(y)/float64(e)), float32(float64(y)/float64(e))
						ar, br := a.px[(c*a.h+a.h-e+y)*a.w:][:b.w], b.px[(c*b.h+y)*b.w:][:b.w]
						for x := range br {
							br[x] = ar[x]*wa + br[x]*wb
						}
					}
				}
			}
			if j > 0 { // blend_h with the tile to the left (same height)
				a := row[j-1]
				e := min(a.w, b.w, blendW)
				for c := range n {
					for y := range b.h {
						ar, br := a.px[(c*a.h+y)*a.w+a.w-e:][:e], b.px[(c*b.h+y)*b.w:][:e]
						for x := range br {
							wa, wb := float32(1-float64(x)/float64(e)), float32(float64(x)/float64(e))
							br[x] = ar[x]*wa + br[x]*wb
						}
					}
				}
			}
		}
	}
	outH, outW := 0, 0
	for _, row := range rows {
		outH += min(row[0].h, limitH)
	}
	for _, b := range rows[0] {
		outW += min(b.w, limitW)
	}
	out := make([]float32, n*outH*outW)
	y0 := 0
	for _, row := range rows {
		x0, ch := 0, min(row[0].h, limitH)
		for _, b := range row {
			cw := min(b.w, limitW)
			for c := range n {
				for y := range ch {
					copy(out[(c*outH+y0+y)*outW+x0:][:cw], b.px[(c*b.h+y)*b.w:][:cw])
				}
			}
			x0 += cw
		}
		y0 += ch
	}
	C := v.Cfg.OutChannels
	clip, err := tensor.New(out, []int{1, C, n / C, outH, outW}, device.CPU())
	if err != nil {
		return nil, err
	}
	return clip.To(dev)
}

// DecodeNeed estimates the device memory Decode needs for latents of T
// frames of h x w: cogDecodeFactor F32 activations of the last up block
// (BlockOut[0] channels at full resolution) over the largest frame batch's
// output frames (2 + T mod 2 latent frames: 9 or 8 frames).
func (v *CogVideoXVAE) DecodeNeed(T, h, w int) int64 {
	s := int64(v.SpatialScale())
	return cogDecodeFactor * int64(v.Cfg.BlockOut[0]) * 4 * int64(v.batchFrames(T)) * int64(h) * s * int64(w) * s
}

// batchFrames is the output frames of Decode's largest frame batch.
func (v *CogVideoXVAE) batchFrames(T int) int {
	b := min(T, 2+T%2)
	if b%2 == 1 {
		return 1 + (b-1)*v.Cfg.TemporalCompress
	}
	return b * v.Cfg.TemporalCompress
}

// DecodeTooLarge reports whether one of Decode's convolutions on latents
// of T frames of h x w would see 2^31 elements or more, past what cuDNN
// takes (bounded by each up block's channels at its output resolution over
// the largest frame batch's frames plus the 2 cached ones): at 1360x768 the
// third up block's upsampler (256 channels, 9 frames at full size) is.
func (v *CogVideoXVAE) DecodeTooLarge(T, h, w int) bool {
	n := len(v.Cfg.BlockOut)
	f := int64(v.batchFrames(T) + 2)
	for i := range n {
		s := int64(1) << min(i+1, n-1)
		if int64(v.Cfg.BlockOut[n-1-i])*f*int64(h)*s*int64(w)*s >= 1<<31 {
			return true
		}
	}
	return false
}

// cogDecodeFactor is DecodeNeed's count of full-size activations (diffusers'
// own estimate in tiled_decode is 24 at 16 bits, 12 at F32).
const cogDecodeFactor = 12

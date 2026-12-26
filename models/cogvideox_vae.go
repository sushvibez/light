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
		LayersPerBlock: 3, NormGroups: 32, NormEps: 1e-6, TemporalCompress: 4, ScalingFactor: 1.15258426}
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
// diffusers' frame batches (no tiling).
func (v *CogVideoXVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	if z.Rank() != 5 || z.Dim(0) != 1 || z.Dim(1) != v.Cfg.LatentChannels {
		return nil, fmt.Errorf("cogvideox vae: latents %v, want (1, %d, T, h, w)", z.Shape(), v.Cfg.LatentChannels)
	}
	dev := v.ConvIn.c.W.Device()
	var err error
	if z, err = toF32Dev(z, dev); err != nil {
		return nil, err
	}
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

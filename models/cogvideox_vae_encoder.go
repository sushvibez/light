package models

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// cogEncRes is CogVideoXResnetBlock3D with GroupNorms (the encoder's).
type cogEncRes struct {
	N1W, N1B, N2W, N2B *tensor.Tensor
	Conv1, Conv2       *cogConv
	Shortcut           *cogConv // 1 x 1 x 1, nil when in == out
	groups             int
	eps                float64
}

func (r *cogEncRes) forward(x *tensor.Tensor, s cogStream) (*tensor.Tensor, error) {
	h, err := cogGroupNorm(x, r.N1W, r.N1B, r.groups, r.eps)
	if err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	if h, err = r.Conv1.forward(h, s); err != nil {
		return nil, err
	}
	if h, err = cogGroupNorm(h, r.N2W, r.N2B, r.groups, r.eps); err != nil {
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

// cogDown is CogVideoXDownBlock3D: resnets, then CogVideoXDownsample3D
// (when Down is set): in the first log2(temporal_compression_ratio)
// blocks frames averaged in pairs (the first of an odd count kept single),
// then a zero pad on the right and bottom and a 3 x 3 stride-2 conv per
// frame.
type cogDown struct {
	Res          []*cogEncRes
	Down         *cogConv
	compressTime bool
}

// cogHalveFrames averages frames 2i and 2i + 1 of (1, C, T, H, W), T even
// (F.avg_pool1d over time).
func cogHalveFrames(x *tensor.Tensor) (*tensor.Tensor, error) {
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	y, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(1, C, T/2, 2, H*W); err != nil {
		return nil, err
	}
	a, err := narrowContig(y, 3, 0, 1)
	if err != nil {
		return nil, err
	}
	b, err := narrowContig(y, 3, 1, 1)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Add(a, b); err != nil {
		return nil, err
	}
	if y, err = ops.Affine(y, 0.5, 0); err != nil {
		return nil, err
	}
	return y.Reshape(1, C, T/2, H, W)
}

func (d *cogDown) downsample(x *tensor.Tensor) (*tensor.Tensor, error) {
	T := x.Dim(2)
	var err error
	if d.compressTime && T > 1 {
		if T%2 == 1 {
			first, err := narrowContig(x, 2, 0, 1)
			if err != nil {
				return nil, err
			}
			rest, err := narrowContig(x, 2, 1, T-1)
			if err != nil {
				return nil, err
			}
			if rest, err = cogHalveFrames(rest); err != nil {
				return nil, err
			}
			if x, err = ops.Concat([]*tensor.Tensor{first, rest}, 2); err != nil {
				return nil, err
			}
		} else if x, err = cogHalveFrames(x); err != nil {
			return nil, err
		}
	}
	if x, err = ops.Pad(x, 3, 0, 1); err != nil {
		return nil, err
	}
	if x, err = ops.Pad(x, 4, 0, 1); err != nil {
		return nil, err
	}
	return d.Down.c.conv(x)
}

// CogVideoXVAEEncoder is AutoencoderKLCogVideoX's encoder
// (CogVideoXEncoder3D): a causal conv in, down blocks of GroupNorm resnets
// and downsamplers (x2 in time in the first log2(temporal_compression_ratio)),
// two mid resnets, a GroupNorm, SiLU and a causal conv out to the
// posterior's mean and log-variance. Encode runs frames in diffusers'
// batches (the first 8 + T mod 8, then 8) with the conv caches carried
// between them.
type CogVideoXVAEEncoder struct {
	Cfg              CogVideoXVAEConfig
	ConvIn           *cogConv
	Downs            []*cogDown
	Mid              []*cogEncRes
	NormOutW, NormOB *tensor.Tensor
	ConvOut          *cogConv
}

// LoadCogVideoXVAEEncoder loads an AutoencoderKLCogVideoX folder's encoder
// as F32 on dev.
func LoadCogVideoXVAEEncoder(dir string, dev device.Device) (*CogVideoXVAEEncoder, error) {
	cfg, err := readCogVideoXVAEConfig(dir)
	if err != nil {
		return nil, err
	}
	w, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	l := &cogWeights{w: w, dev: dev}
	G, eps := cfg.NormGroups, cfg.NormEps
	res := func(p string, in, out int) *cogEncRes {
		r := &cogEncRes{N1W: l.get(p + ".norm1.weight"), N1B: l.get(p + ".norm1.bias"),
			N2W: l.get(p + ".norm2.weight"), N2B: l.get(p + ".norm2.bias"),
			Conv1: l.conv(p+".conv1.conv", in, out, 3), Conv2: l.conv(p+".conv2.conv", out, out, 3), groups: G, eps: eps}
		if in != out {
			r.Shortcut = l.conv(p+".conv_shortcut", in, out, 1)
		}
		return r
	}
	levels := 0
	for r := cfg.TemporalCompress; r > 1; r >>= 1 {
		levels++
	}
	bo := cfg.BlockOut
	n := len(bo)
	e := &CogVideoXVAEEncoder{Cfg: cfg}
	e.ConvIn = l.conv("encoder.conv_in.conv", cfg.InChannels, bo[0], 3)
	prev := bo[0]
	for i := range n {
		d := &cogDown{compressTime: i < levels}
		for j := range cfg.LayersPerBlock {
			in := bo[i]
			if j == 0 {
				in = prev
			}
			d.Res = append(d.Res, res(fmt.Sprintf("encoder.down_blocks.%d.resnets.%d", i, j), in, bo[i]))
		}
		if i < n-1 {
			if d.Down = l.conv(fmt.Sprintf("encoder.down_blocks.%d.downsamplers.0.conv", i), bo[i], bo[i], 3); d.Down != nil {
				d.Down.c.stride, d.Down.c.padHW = [3]int{1, 2, 2}, [2]int{0, 0}
			}
		}
		prev = bo[i]
		e.Downs = append(e.Downs, d)
	}
	for i := range 2 {
		e.Mid = append(e.Mid, res(fmt.Sprintf("encoder.mid_block.resnets.%d", i), bo[n-1], bo[n-1]))
	}
	e.NormOutW, e.NormOB = l.get("encoder.norm_out.weight"), l.get("encoder.norm_out.bias")
	e.ConvOut = l.conv("encoder.conv_out.conv", bo[n-1], 2*cfg.LatentChannels, 3)
	if l.err != nil {
		return nil, fmt.Errorf("LoadCogVideoXVAEEncoder: %w", l.err)
	}
	return e, nil
}

// encodeChunk is CogVideoXEncoder3D.forward on a batch of frames.
func (e *CogVideoXVAEEncoder) encodeChunk(x *tensor.Tensor, s cogStream) (*tensor.Tensor, error) {
	h, err := e.ConvIn.forward(x, s)
	if err != nil {
		return nil, err
	}
	for i, d := range e.Downs {
		for j, r := range d.Res {
			if h, err = r.forward(h, s); err != nil {
				return nil, fmt.Errorf("down block %d resnet %d: %w", i, j, err)
			}
		}
		if d.Down != nil {
			if h, err = d.downsample(h); err != nil {
				return nil, fmt.Errorf("down block %d downsampler: %w", i, err)
			}
		}
	}
	for i, r := range e.Mid {
		if h, err = r.forward(h, s); err != nil {
			return nil, fmt.Errorf("mid resnet %d: %w", i, err)
		}
	}
	if h, err = cogGroupNorm(h, e.NormOutW, e.NormOB, e.Cfg.NormGroups, 1e-6); err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	return e.ConvOut.forward(h, s)
}

// Encode turns a clip (1, 3, T, H, W) in [−1, 1] (T = 1, 8k or 8k + 1, as
// diffusers expects) into the posterior's parameters (1, 2C, 1 + (T −
// 1)/4, H/8, W/8): the mean, then the log-variance (unclamped), in
// diffusers' frame batches (no tiling).
func (e *CogVideoXVAEEncoder) Encode(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 5 || x.Dim(0) != 1 || x.Dim(1) != e.Cfg.InChannels {
		return nil, fmt.Errorf("cogvideox vae: clip %v, want (1, %d, T, H, W)", x.Shape(), e.Cfg.InChannels)
	}
	dev := e.ConvIn.c.W.Device()
	var err error
	if x, err = toF32Dev(x, dev); err != nil {
		return nil, err
	}
	const batch = 8
	T := x.Dim(2)
	nb, rem := max(T/batch, 1), T%batch
	s := cogStream{}
	var out []*tensor.Tensor
	for i := range nb {
		start, end := batch*i, min(batch*(i+1)+rem, T)
		if i > 0 {
			start += rem
		}
		c, err := narrowContig(x, 2, start, end-start)
		if err != nil {
			return nil, err
		}
		y, err := e.encodeChunk(c, s)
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

// CogVideoXPosteriorSample is DiagonalGaussianDistribution(moments).sample:
// mean + exp(logvar/2)·eps, the log-variance clamped to [−30, 20], for the
// moments (1, 2C, ...) of Encode and eps shaped as the mean.
func CogVideoXPosteriorSample(moments, eps *tensor.Tensor) (*tensor.Tensor, error) {
	C := moments.Dim(1) / 2
	mean, err := narrowContig(moments, 1, 0, C)
	if err != nil {
		return nil, err
	}
	lv, err := narrowContig(moments, 1, C, C)
	if err != nil {
		return nil, err
	}
	if !eps.Shape().Equal(mean.Shape()) {
		return nil, fmt.Errorf("cogvideox vae: noise %v, want %v", eps.Shape(), mean.Shape())
	}
	if eps, err = toF32Dev(eps, mean.Device()); err != nil {
		return nil, err
	}
	if lv, err = ops.Clamp(lv, -30, 20); err != nil {
		return nil, err
	}
	if lv, err = ops.Affine(lv, 0.5, 0); err != nil {
		return nil, err
	}
	std, err := ops.Exp(lv)
	if err != nil {
		return nil, err
	}
	if std, err = ops.Mul(std, eps); err != nil {
		return nil, err
	}
	return ops.Add(mean, std)
}

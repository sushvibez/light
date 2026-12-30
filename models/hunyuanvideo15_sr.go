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

// HunyuanVideo 1.5's latent upsamplers for its super-resolution stage
// (the release's hyvideo/models/transformers/modules/upsample.py; weights in
// tencent/HunyuanVideo-1.5 upsampler/<version>). Both run on latents already
// resized (bilinear) to the target size and refine them at F32:
// SRTo720pUpsampler is a causal 3D convolution stack with residual
// conv-SiLU-conv-SiLU-conv blocks; SRTo1080pUpsampler is VAE-style residual
// blocks (channel RMSNorm, SiLU, causal 3D convolutions) after an input
// convolution with a repeated-channel shortcut, then RMSNorm, SiLU and an
// output convolution.

// HunyuanVideo15UpsamplerConfig is upsampler/<version>/config.json.
type HunyuanVideo15UpsamplerConfig struct {
	Class string `json:"_class_name"`
	// SRTo720pUpsampler.
	InChannels     int  `json:"in_channels"`
	OutChannels    int  `json:"out_channels"`
	Hidden         int  `json:"hidden_channels"`
	Blocks         int  `json:"num_blocks"`
	GlobalResidual bool `json:"global_residual"`
	// SRTo1080pUpsampler.
	ZChannels  int   `json:"z_channels"`
	BlockOut   []int `json:"block_out_channels"`
	ResBlocks  int   `json:"num_res_blocks"`
	IsResidual bool  `json:"is_residual"`
}

// HunyuanVideo15Upsampler is a loaded latent upsampler.
type HunyuanVideo15Upsampler struct {
	Cfg HunyuanVideo15UpsamplerConfig
	// SRTo720pUpsampler: In, the blocks' three convolutions, Out.
	// SRTo1080pUpsampler: In, Res, Norm, Out.
	In, Out *hvConv
	Blocks  [][3]*hvConv
	Res     []*hv15Res
	Norm    *tensor.Tensor
}

// LoadHunyuanVideo15Upsampler reads an upsampler folder at F32.
func LoadHunyuanVideo15Upsampler(dir string, dev device.Device) (*HunyuanVideo15Upsampler, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	c := HunyuanVideo15UpsamplerConfig{Hidden: 64, Blocks: 6, ResBlocks: 2}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("hunyuanvideo15 upsampler config: %w", err)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	var ferr error
	get := func(name string) *tensor.Tensor {
		if ferr != nil {
			return nil
		}
		w, ok := hf[name]
		if !ok {
			ferr = fmt.Errorf("hunyuanvideo15 upsampler: missing %s", name)
			return nil
		}
		var t *tensor.Tensor
		if t, ferr = tensor.Empty(dtype.F32, w.Shape().Dims(), dev); ferr == nil {
			ferr = copyExactCast(t, hf, name)
		}
		return t
	}
	conv := func(name string) *hvConv {
		return &hvConv{W: get(name + ".weight"), B: get(name + ".bias"), stride: [3]int{1, 1, 1}}
	}
	gamma := func(name string) *tensor.Tensor {
		g := get(name)
		if ferr != nil {
			return nil
		}
		g, ferr = g.Reshape(g.NumElements())
		return g
	}
	u := &HunyuanVideo15Upsampler{Cfg: c}
	switch c.Class {
	case "SRTo720pUpsampler":
		u.In = conv("in_conv.conv")
		for i := range c.Blocks {
			p := fmt.Sprintf("blocks.%d.block.", i)
			u.Blocks = append(u.Blocks, [3]*hvConv{conv(p + "0.conv"), conv(p + "2.conv"), conv(p + "4.conv")})
		}
		u.Out = conv("out_conv.conv")
	case "SRTo1080pUpsampler":
		if c.IsResidual {
			return nil, fmt.Errorf("hunyuanvideo15 upsampler: is_residual is not supported")
		}
		if len(c.BlockOut) == 0 || c.ZChannels <= 0 || c.BlockOut[0]%c.ZChannels != 0 {
			return nil, fmt.Errorf("hunyuanvideo15 upsampler: block_out_channels %v for %d channels", c.BlockOut, c.ZChannels)
		}
		u.In = conv("conv_in.conv")
		for i := range c.BlockOut {
			for j := range c.ResBlocks + 1 {
				p := fmt.Sprintf("up.%d.block.%d.", i, j)
				r := &hv15Res{N1: gamma(p + "norm1.gamma"), N2: gamma(p + "norm2.gamma"), C1: conv(p + "conv1.conv"), C2: conv(p + "conv2.conv")}
				if _, ok := hf[p+"nin_shortcut.weight"]; ok {
					r.Short = conv(p + "nin_shortcut")
				}
				u.Res = append(u.Res, r)
			}
		}
		u.Norm = gamma("norm_out.gamma")
		u.Out = conv("conv_out.conv")
	default:
		return nil, fmt.Errorf("hunyuanvideo15 upsampler: class %q not supported", c.Class)
	}
	if ferr != nil {
		return nil, ferr
	}
	for k := range hf {
		return nil, fmt.Errorf("hunyuanvideo15 upsampler: unused tensor %s", k)
	}
	return u, nil
}

// Forward refines latents x (1, C, T, H, W) (F32, already at the target
// size) to (1, out_channels, T, H, W).
func (u *HunyuanVideo15Upsampler) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 5 {
		return nil, fmt.Errorf("hunyuanvideo15 upsampler: input %v, want (1, C, T, H, W)", x.Shape())
	}
	if u.Res == nil { // SRTo720pUpsampler
		y, err := u.In.forward(x)
		if err != nil {
			return nil, err
		}
		for _, b := range u.Blocks {
			h, err := b[0].forward(y)
			if err == nil {
				h, err = ops.SiLU(h)
			}
			if err == nil {
				h, err = b[1].forward(h)
			}
			if err == nil {
				h, err = ops.SiLU(h)
			}
			if err == nil {
				h, err = b[2].forward(h)
			}
			if err == nil {
				y, err = ops.Add(y, h)
			}
			if err != nil {
				return nil, err
			}
		}
		if y, err = u.Out.forward(y); err != nil {
			return nil, err
		}
		if u.Cfg.GlobalResidual && y.Shape().Equal(x.Shape()) {
			return ops.Add(y, x)
		}
		return y, nil
	}
	h, err := u.In.forward(x)
	if err != nil {
		return nil, err
	}
	z, err := repeatChannels(x, u.Cfg.BlockOut[0]/u.Cfg.ZChannels)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Add(h, z); err != nil {
		return nil, err
	}
	for _, r := range u.Res {
		if h, err = r.forward(h); err != nil {
			return nil, err
		}
	}
	if h, err = chanRMSAct(h, u.Norm, dtype.F32); err != nil {
		return nil, err
	}
	return u.Out.forward(h)
}

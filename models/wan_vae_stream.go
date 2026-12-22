package models

import (
	"fmt"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// WanEncodeSession encodes a video a few frames at a time with the causal
// cache kept between calls (the Wan repo's WanVAE_.stream_encode): the first
// call encodes frame 0, then the rest of its frames as one chunk; later calls
// take 4 frames at a time. Every call's latents equal the matching frames of
// one Encode of the whole clip.
type WanEncodeSession struct {
	v     *WanVAE
	s     *wanStream
	first bool
}

// NewEncodeSession starts a streaming encode.
func (v *WanVAE) NewEncodeSession() *WanEncodeSession {
	return &WanEncodeSession{v: v, s: newWanStream(), first: true}
}

// Encode returns the posterior mean (1, z, f, H/s, W/s), not normalised, of
// frames (1, C, F, H, W) in [-1, 1]: f = 1 + (F − 1)/4 on the first call (F −
// 1 a multiple of 4), F/4 after it (F a multiple of 4).
func (e *WanEncodeSession) Encode(x *tensor.Tensor) (*tensor.Tensor, error) {
	v := e.v
	if v.EncConvIn == nil {
		return nil, fmt.Errorf("wan vae: encoder not loaded")
	}
	if x.Rank() != 5 || x.Dim(0) != 1 {
		return nil, fmt.Errorf("wan vae: encode wants (1, C, F, H, W), got %v", x.Shape())
	}
	F := x.Dim(2)
	if (e.first && (F-1)%4 != 0) || (!e.first && (F == 0 || F%4 != 0)) {
		return nil, fmt.Errorf("wan vae: stream encode of %d frames (first call: 1 + 4k, then 4k)", F)
	}
	x, err := wanPatchify(x, v.Cfg.patch())
	if err != nil {
		return nil, err
	}
	var spans [][2]int
	if e.first {
		spans = append(spans, [2]int{0, 1})
		if F > 1 {
			spans = append(spans, [2]int{1, F - 1})
		}
	} else {
		for t := 0; t < F; t += 4 {
			spans = append(spans, [2]int{t, 4})
		}
	}
	e.first = false
	var outs []*tensor.Tensor
	for _, sp := range spans {
		c, err := narrowContig(x, 2, sp[0], sp[1])
		if err != nil {
			return nil, err
		}
		o, err := v.encodeChunk(c, e.s)
		if err != nil {
			return nil, err
		}
		if o, err = narrowContig(o, 1, 0, v.Cfg.ZDim); err != nil {
			return nil, err
		}
		outs = append(outs, o)
	}
	if len(outs) == 1 {
		return outs[0], nil
	}
	return ops.Concat(outs, 2)
}

// Wan21VAEConfig is the Wan2.1 VAE (Wan2.1_VAE.pth): base 96, 16 latent
// channels, 8x spatial and 4x temporal compression, with Wan2.1's latent
// statistics.
func Wan21VAEConfig() WanVAEConfig {
	return WanVAEConfig{BaseDim: 96, ZDim: 16, DimMult: []int{1, 2, 4, 4}, NumResBlocks: 2,
		TemperalDownsample: []bool{false, true, true}, InChannels: 3, OutChannels: 3,
		LatentsMean: []float32{-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
			0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921},
		LatentsStd: []float32{2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
			3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160}}
}

// wan21OriginalNames maps the Wan repo's Wan2.1 VAE names (WanVAE_ with flat
// encoder.downsamples / decoder.upsamples lists, middle, head, conv1 / conv2)
// to the diffusers names buildWanVAE reads (the flat encoder list keeps its
// indices; the decoder's groups into up_blocks).
func wan21OriginalNames(cfg WanVAEConfig) map[string]string {
	m := map[string]string{}
	wb := func(o, d string) {
		m[o+"weight"], m[o+"bias"] = d+"weight", d+"bias"
	}
	res := func(o, d string) {
		m[o+"residual.0.gamma"] = d + "norm1.gamma"
		wb(o+"residual.2.", d+"conv1.")
		m[o+"residual.3.gamma"] = d + "norm2.gamma"
		wb(o+"residual.6.", d+"conv2.")
		wb(o+"shortcut.", d+"conv_shortcut.")
	}
	mid := func(o, d string) {
		res(o+"middle.0.", d+"mid_block.resnets.0.")
		m[o+"middle.1.norm.gamma"] = d + "mid_block.attentions.0.norm.gamma"
		wb(o+"middle.1.to_qkv.", d+"mid_block.attentions.0.to_qkv.")
		wb(o+"middle.1.proj.", d+"mid_block.attentions.0.proj.")
		res(o+"middle.2.", d+"mid_block.resnets.1.")
		m[o+"head.0.gamma"] = d + "norm_out.gamma"
		wb(o+"head.2.", d+"conv_out.")
		wb(o+"conv1.", d+"conv_in.")
	}
	resample := func(o, d string) {
		wb(o+"resample.1.", d+"resample.1.")
		wb(o+"time_conv.", d+"time_conv.")
	}
	last, nres := len(cfg.DimMult)-1, cfg.NumResBlocks
	k := 0
	for i := range len(cfg.DimMult) {
		for range nres {
			res(fmt.Sprintf("encoder.downsamples.%d.", k), fmt.Sprintf("encoder.down_blocks.%d.", k))
			k++
		}
		if i != last {
			resample(fmt.Sprintf("encoder.downsamples.%d.", k), fmt.Sprintf("encoder.down_blocks.%d.", k))
			k++
		}
	}
	k = 0
	for i := range len(cfg.DimMult) {
		for j := range nres + 1 {
			res(fmt.Sprintf("decoder.upsamples.%d.", k), fmt.Sprintf("decoder.up_blocks.%d.resnets.%d.", i, j))
			k++
		}
		if i != last {
			resample(fmt.Sprintf("decoder.upsamples.%d.", k), fmt.Sprintf("decoder.up_blocks.%d.upsamplers.0.", i))
			k++
		}
	}
	mid("encoder.", "encoder.")
	mid("decoder.", "decoder.")
	wb("conv1.", "quant_conv.")
	wb("conv2.", "post_quant_conv.")
	return m
}

// LoadWanVAEOriginal loads a Wan2.1 VAE checkpoint in the Wan repo's naming
// (Wan2.1_VAE.pth, or a .safetensors with the same names) with config cfg
// (Wan21VAEConfig for the released one), encoder and decoder, F32 on dev.
func LoadWanVAEOriginal(path string, cfg WanVAEConfig, dev device.Device) (*WanVAE, error) {
	if cfg.IsResidual || cfg.patch() != 1 {
		return nil, fmt.Errorf("wan vae: the original-name loader is for Wan2.1's layout")
	}
	var src map[string]*tensor.Tensor
	var err error
	if strings.HasSuffix(strings.ToLower(path), ".safetensors") {
		src, _, err = safetensors.LoadFiles([]string{path}, device.CPU())
	} else {
		src, err = pth.Load(path, "", device.CPU())
	}
	if err != nil {
		return nil, err
	}
	w := map[string]*tensor.Tensor{}
	for o, d := range wan21OriginalNames(cfg) {
		if t, ok := src[o]; ok {
			w[d] = t
		}
	}
	return buildWanVAE(cfg, w, dev, true)
}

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

// viduWanMean / viduWanStd are Wan2.2-TI2V-5B's latent statistics, as
// Vidu's Wan2_2_VAE holds them.
var viduWanMean = []float32{
	-0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891,
	0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
	-0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313, -0.1649, 0.0117, 0.0723,
	-0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
}

var viduWanStd = []float32{
	0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
	0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
	0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
	0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
}

// ViduS3VAEConfig is Wan2.2-TI2V-5B's VAE with LightVAE's decoder: base
// 160, 48 latent channels, 16x spatial / 4x temporal, and the decoder at
// base 64 (256 pruned by 75 %). decBase 0 keeps Wan2.2's own 256.
func ViduS3VAEConfig(decBase int) WanVAEConfig {
	if decBase == 0 {
		decBase = 256
	}
	p := 2
	return WanVAEConfig{BaseDim: 160, DecoderBaseDim: &decBase, ZDim: 48, DimMult: []int{1, 2, 4, 4}, NumResBlocks: 2,
		TemperalDownsample: []bool{false, true, true}, IsResidual: true, InChannels: 12, OutChannels: 12,
		PatchSize: &p, LatentsMean: viduWanMean, LatentsStd: viduWanStd}
}

// viduWanNames maps the Wan repo's Wan2.2 VAE names (WanVAE_: encoder /
// decoder downsamples / upsamples / middle / head, conv1 / conv2) to the
// diffusers names buildWanVAE reads.
func viduWanNames(cfg WanVAEConfig) map[string]string {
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
	last := len(cfg.DimMult) - 1
	nres := cfg.NumResBlocks
	for i := range len(cfg.DimMult) {
		for j := range nres {
			res(fmt.Sprintf("encoder.downsamples.%d.downsamples.%d.", i, j), fmt.Sprintf("encoder.down_blocks.%d.resnets.%d.", i, j))
		}
		if i != last {
			resample(fmt.Sprintf("encoder.downsamples.%d.downsamples.%d.", i, nres), fmt.Sprintf("encoder.down_blocks.%d.downsampler.", i))
		}
		for j := range nres + 1 {
			res(fmt.Sprintf("decoder.upsamples.%d.upsamples.%d.", i, j), fmt.Sprintf("decoder.up_blocks.%d.resnets.%d.", i, j))
		}
		if i != last {
			resample(fmt.Sprintf("decoder.upsamples.%d.upsamples.%d.", i, nres+1), fmt.Sprintf("decoder.up_blocks.%d.upsampler.", i))
		}
	}
	mid("encoder.", "encoder.")
	mid("decoder.", "decoder.")
	wb("conv1.", "quant_conv.")
	wb("conv2.", "post_quant_conv.")
	return m
}

func loadViduWanFile(path string) (map[string]*tensor.Tensor, error) {
	if strings.HasSuffix(path, ".safetensors") {
		t, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
		return t, err
	}
	return pth.Load(path, "", device.CPU())
}

// LoadViduS3VAE loads the Wan2.2 VAE as Vidu S3 runs it: the encoder from
// Wan2.2_VAE.pth (Wan-AI/Wan2.2-TI2V-5B, original names; .pth or
// .safetensors) and the decoder from LightVAE's decoder.safetensors
// (GensPI/Vidu-S3 lightvae/, EMA weights), or from the Wan file when
// lightPath is "". F32 on dev.
func LoadViduS3VAE(wanPath, lightPath string, dev device.Device) (*WanVAE, error) {
	cfg := ViduS3VAEConfig(0)
	if lightPath != "" {
		cfg = ViduS3VAEConfig(64)
	}
	return LoadViduS3VAEWith(cfg, wanPath, lightPath, dev)
}

// LoadViduS3VAEWith is LoadViduS3VAE for another configuration.
func LoadViduS3VAEWith(cfg WanVAEConfig, wanPath, lightPath string, dev device.Device) (*WanVAE, error) {
	src, err := loadViduWanFile(wanPath)
	if err != nil {
		return nil, err
	}
	names := viduWanNames(cfg)
	w := map[string]*tensor.Tensor{}
	for o, d := range names {
		if lightPath != "" && (strings.HasPrefix(o, "decoder.") || strings.HasPrefix(o, "conv2.")) {
			continue
		}
		if t, ok := src[o]; ok {
			w[d] = t
		}
	}
	if lightPath != "" {
		light, _, err := safetensors.LoadFiles([]string{lightPath}, device.CPU())
		if err != nil {
			return nil, err
		}
		n := 0
		for o, d := range names {
			if !strings.HasPrefix(o, "decoder.") && !strings.HasPrefix(o, "conv2.") {
				continue
			}
			// The distilled checkpoint's EMA keys are "model_ema." plus
			// "ae.student.<name>" with every dot removed; raw ones keep them.
			key := "model_ema." + strings.ReplaceAll("ae.student."+o, ".", "")
			t, ok := light[key]
			if !ok {
				t, ok = light["ae.student."+o]
			}
			if ok {
				w[d] = t
				n++
			}
		}
		if n == 0 {
			return nil, fmt.Errorf("vidu s3: no LightVAE decoder tensors in %s", lightPath)
		}
	}
	return buildWanVAE(cfg, w, dev, true)
}

// WanDecodeSession decodes latents a few frames at a time with the causal
// cache kept between calls (Vidu's streaming_decode_chunk): the first
// latent frame of the session gives 1 frame, every later one 4.
type WanDecodeSession struct {
	v     *WanVAE
	s     *wanStream
	first bool
}

// NewDecodeSession starts a streaming decode.
func (v *WanVAE) NewDecodeSession() *WanDecodeSession {
	return &WanDecodeSession{v: v, s: newWanStream(), first: true}
}

// Decode decodes de-normalised latents (1, z, T, h, w) to frames (1, C,
// f, H, W) in [-1, 1], one latent frame at a time.
func (d *WanDecodeSession) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	if z.Rank() != 5 || z.Dim(0) != 1 || z.Dim(1) != d.v.Cfg.ZDim {
		return nil, fmt.Errorf("wan vae: decode wants (1, %d, T, h, w), got %v", d.v.Cfg.ZDim, z.Shape())
	}
	var outs []*tensor.Tensor
	for t := range z.Dim(2) {
		c, err := narrowContig(z, 2, t, 1)
		if err != nil {
			return nil, err
		}
		o, err := d.v.decodeChunk(c, d.s, d.first)
		if err != nil {
			return nil, err
		}
		d.first = false
		outs = append(outs, o)
	}
	if len(outs) == 1 {
		return outs[0], nil
	}
	return ops.Concat(outs, 2)
}

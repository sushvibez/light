package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// QwenImageVAEConfig is diffusers' AutoencoderKLQwenImage21 config (the
// Wan-2.2-style VAE of Qwen-Image 2.1) or AutoencoderKLQwenImage's (the
// first Qwen-Image VAE: the Wan 2.1 network, also Krea 2's).
type QwenImageVAEConfig struct {
	Class              string    `json:"_class_name"`
	BaseDim            int       `json:"base_dim"`
	DecoderBaseDim     *int      `json:"decoder_base_dim"`
	ZDim               int       `json:"z_dim"`
	DimMult            []int     `json:"dim_mult"`
	NumResBlocks       int       `json:"num_res_blocks"`
	TemperalDownsample []bool    `json:"temperal_downsample"`
	IsResidual         *bool     `json:"is_residual"`
	InChannels         int       `json:"in_channels"`
	OutChannels        int       `json:"out_channels"`
	InputChannels      int       `json:"input_channels"` // AutoencoderKLQwenImage: in and out
	AttnScales         []float64 `json:"attn_scales"`
	PatchSize          *int      `json:"patch_size"`
	LatentsMean        []float32 `json:"latents_mean"`
	LatentsStd         []float32 `json:"latents_std"`
}

// QwenImageVAE is Qwen-Image's VAE: the Wan VAE (see WanVAE), in 2.1 with
// 2-D "causal" convolutions (kT = 1), run on one frame — the first chunk of
// diffusers' frame-by-frame encode / decode. The encoder is loaded when the
// checkpoint has it (image-to-image).
type QwenImageVAE struct {
	Cfg QwenImageVAEConfig
	wan *WanVAE
}

// Scale is the spatial factor from latents to pixels (patching included).
func (v *QwenImageVAE) Scale() int { return v.wan.SpatialScale() }

// Decode maps latents (1, z_dim, h, w) — already de-normalised with the
// latents mean / std — to an image (1, 3, h·s, w·s) in [-1, 1].
func (v *QwenImageVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	z5, err := z.Reshape(1, z.Dim(1), 1, z.Dim(2), z.Dim(3))
	if err != nil {
		return nil, err
	}
	x, err := v.wan.decodeChunk(z5, newWanStream(), true)
	if err != nil {
		return nil, fmt.Errorf("qwen-image vae: %w", err)
	}
	return x.Reshape(1, x.Dim(1), x.Dim(3), x.Dim(4))
}

// HasEncoder reports whether the encoder weights were loaded.
func (v *QwenImageVAE) HasEncoder() bool { return v.wan.EncConvIn != nil }

// EncodeMean maps an image (1, in_channels, H, W) in [-1, 1] to the
// posterior mean (1, z_dim, H/s, W/s) — latent_dist.mode(), before the
// latents mean / std normalisation.
func (v *QwenImageVAE) EncodeMean(x *tensor.Tensor) (*tensor.Tensor, error) {
	x5, err := x.Reshape(1, x.Dim(1), 1, x.Dim(2), x.Dim(3))
	if err != nil {
		return nil, err
	}
	z, err := v.wan.EncodeMean(x5)
	if err != nil {
		return nil, fmt.Errorf("qwen-image vae: %w", err)
	}
	return z.Reshape(1, z.Dim(1), z.Dim(3), z.Dim(4))
}

// LoadQwenImageVAE loads an AutoencoderKLQwenImage21 or
// AutoencoderKLQwenImage folder (by its _class_name): the decoder,
// and the encoder when the checkpoint has it.
func LoadQwenImageVAE(dir string, dev device.Device) (*QwenImageVAE, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg := QwenImageVAEConfig{BaseDim: 96, ZDim: 64, DimMult: []int{1, 2, 4, 8, 8}, NumResBlocks: 2,
		TemperalDownsample: []bool{false, true, true, true}, InChannels: 4, OutChannels: 4}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("qwen-image vae config: %w", err)
	}
	v1 := cfg.Class == "AutoencoderKLQwenImage"
	if v1 {
		cfg = QwenImageVAEConfig{BaseDim: 96, ZDim: 16, DimMult: []int{1, 2, 4, 4}, NumResBlocks: 2,
			TemperalDownsample: []bool{false, true, true}, InputChannels: 3, LatentsMean: qwenImageLatentsMean, LatentsStd: qwenImageLatentsStd}
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return nil, fmt.Errorf("qwen-image vae config: %w", err)
		}
		cfg.InChannels, cfg.OutChannels = cfg.InputChannels, cfg.InputChannels
	} else if cfg.IsResidual != nil && !*cfg.IsResidual {
		return nil, fmt.Errorf("qwen-image vae: is_residual=false not supported")
	}
	w, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	wan, err := buildWanVAE(WanVAEConfig{BaseDim: cfg.BaseDim, DecoderBaseDim: cfg.DecoderBaseDim, ZDim: cfg.ZDim,
		DimMult: cfg.DimMult, NumResBlocks: cfg.NumResBlocks, TemperalDownsample: cfg.TemperalDownsample,
		AttnScales: cfg.AttnScales, IsResidual: !v1, InChannels: cfg.InChannels, OutChannels: cfg.OutChannels, PatchSize: cfg.PatchSize,
		LatentsMean: cfg.LatentsMean, LatentsStd: cfg.LatentsStd}, w, dev, w["encoder.conv_in.weight"] != nil)
	if err != nil {
		return nil, fmt.Errorf("LoadQwenImageVAE: %w", err)
	}
	return &QwenImageVAE{Cfg: cfg, wan: wan}, nil
}

// AutoencoderKLQwenImage's default latents mean and std.
var (
	qwenImageLatentsMean = []float32{-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
		0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921}
	qwenImageLatentsStd = []float32{2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
		3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160}
)

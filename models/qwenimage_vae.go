package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"light/device"
	"light/tensor"
)

// QwenImageVAEConfig is diffusers' AutoencoderKLQwenImage21 config (the
// Wan-2.2-style VAE of Qwen-Image 2.1).
type QwenImageVAEConfig struct {
	BaseDim            int       `json:"base_dim"`
	DecoderBaseDim     *int      `json:"decoder_base_dim"`
	ZDim               int       `json:"z_dim"`
	DimMult            []int     `json:"dim_mult"`
	NumResBlocks       int       `json:"num_res_blocks"`
	TemperalDownsample []bool    `json:"temperal_downsample"`
	IsResidual         *bool     `json:"is_residual"`
	InChannels         int       `json:"in_channels"`
	OutChannels        int       `json:"out_channels"`
	PatchSize          *int      `json:"patch_size"`
	LatentsMean        []float32 `json:"latents_mean"`
	LatentsStd         []float32 `json:"latents_std"`
}

// QwenImageVAE is Qwen-Image 2.1's VAE: the Wan VAE (see WanVAE) with 2-D
// "causal" convolutions (kT = 1), run on one frame — the first chunk of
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

// LoadQwenImageVAE loads an AutoencoderKLQwenImage21 folder: the decoder,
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
	if cfg.IsResidual != nil && !*cfg.IsResidual {
		return nil, fmt.Errorf("qwen-image vae: is_residual=false not supported")
	}
	w, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	wan, err := buildWanVAE(WanVAEConfig{BaseDim: cfg.BaseDim, DecoderBaseDim: cfg.DecoderBaseDim, ZDim: cfg.ZDim,
		DimMult: cfg.DimMult, NumResBlocks: cfg.NumResBlocks, TemperalDownsample: cfg.TemperalDownsample,
		IsResidual: true, InChannels: cfg.InChannels, OutChannels: cfg.OutChannels, PatchSize: cfg.PatchSize,
		LatentsMean: cfg.LatentsMean, LatentsStd: cfg.LatentsStd}, w, dev, w["encoder.conv_in.weight"] != nil)
	if err != nil {
		return nil, fmt.Errorf("LoadQwenImageVAE: %w", err)
	}
	return &QwenImageVAE{Cfg: cfg, wan: wan}, nil
}

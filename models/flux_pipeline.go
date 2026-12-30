package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// FluxVAE is a Flux / SD3 AutoencoderKL decoder with its latent
// normalisation (latents are divided by ScalingFactor and shifted by
// ShiftFactor before decoding).
type FluxVAE struct {
	Decoder       *VAEDecoder
	Encoder       *VAEEncoder // nil when the checkpoint has no encoder weights
	ScalingFactor float32
	ShiftFactor   float32
	// FLUX.2 (AutoencoderKLFlux2): the BatchNorm statistics of the 2 x 2
	// patchified latents (running mean, sqrt(running var + eps)); nil
	// otherwise.
	BNMean, BNStd []float32
	// GLM-Image: the latents' statistics per channel (latents_mean,
	// latents_std) in place of the two factors; nil when the config has none.
	LatentsMean, LatentsStd []float32
}

type autoencoderKLConfig struct {
	LatentChannels   int     `json:"latent_channels"`
	BlockOut         []int   `json:"block_out_channels"`
	DecoderBlockOut  []int   `json:"decoder_block_out_channels"` // AutoencoderKLFlux2's smaller decoder (nil: BlockOut)
	LayersPerBlock   int     `json:"layers_per_block"`
	UsePostQuantConv *bool   `json:"use_post_quant_conv"`
	UseQuantConv     *bool   `json:"use_quant_conv"`
	ScalingFactor    float32 `json:"scaling_factor"`
	ShiftFactor      float32 `json:"shift_factor"`
	BatchNormEps     float64 `json:"batch_norm_eps"`

	MidAttention *bool     `json:"mid_block_add_attention"`
	LatentsMean  []float32 `json:"latents_mean"`
	LatentsStd   []float32 `json:"latents_std"`
}

// LoadFluxVAE loads the decoder of an AutoencoderKL from a directory with
// config.json and its safetensors (a pipeline's `vae/` folder), at F32.
func LoadFluxVAE(dir string, dev device.Device) (*FluxVAE, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var c autoencoderKLConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("vae config: %w", err)
	}
	cfg := VAEDecoderConfig{LatentChannels: c.LatentChannels, BlockOut: c.BlockOut, LayersPerBlock: c.LayersPerBlock, PostQuantConv: true}
	if c.UsePostQuantConv != nil {
		cfg.PostQuantConv = *c.UsePostQuantConv
	}
	cfg.NoMidAttention = c.MidAttention != nil && !*c.MidAttention
	w, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	dcfg := cfg
	if len(c.DecoderBlockOut) > 0 { // FLUX.2's small decoder (MOSS-Image)
		dcfg.BlockOut = c.DecoderBlockOut
	}
	d, err := loadVAEDecoder(w, dcfg, dtype.F32, dev)
	if err != nil {
		return nil, fmt.Errorf("LoadFluxVAE: %w", err)
	}
	v := &FluxVAE{Decoder: d, ScalingFactor: c.ScalingFactor, ShiftFactor: c.ShiftFactor, LatentsMean: c.LatentsMean, LatentsStd: c.LatentsStd}
	if _, ok := w["encoder.conv_in.weight"]; ok {
		qc := c.UseQuantConv == nil || *c.UseQuantConv
		if v.Encoder, err = loadVAEEncoder(w, cfg, qc, dtype.F32, dev); err != nil {
			return nil, fmt.Errorf("LoadFluxVAE: %w", err)
		}
	}
	if err := v.loadBN(w, c.BatchNormEps); err != nil {
		return nil, fmt.Errorf("LoadFluxVAE: %w", err)
	}
	return v, nil
}

// loadBN reads FLUX.2's latent BatchNorm statistics (bn.running_mean /
// running_var) when w has them.
func (v *FluxVAE) loadBN(w map[string]*tensor.Tensor, eps float64) error {
	mean, ok := w["bn.running_mean"]
	if !ok {
		return nil
	}
	vr, ok := w["bn.running_var"]
	if !ok {
		return fmt.Errorf("bn.running_mean without bn.running_var")
	}
	f32 := func(t *tensor.Tensor) ([]float32, error) {
		c, err := ops.Cast(t, dtype.F32)
		if err != nil {
			return nil, err
		}
		if c, err = c.To(device.CPU()); err != nil {
			return nil, err
		}
		return append([]float32(nil), tensor.MustSlice[float32](c)...), nil
	}
	var err error
	if v.BNMean, err = f32(mean); err != nil {
		return err
	}
	vs, err := f32(vr)
	if err != nil {
		return err
	}
	v.BNStd = make([]float32, len(vs))
	for i, x := range vs {
		v.BNStd[i] = float32(math.Sqrt(float64(x + float32(eps))))
	}
	return nil
}

// Flux2VAEConfig is the FLUX.2 autoencoder's geometry (AutoencoderKLFlux2:
// 32 latent channels, blocks 128 / 256 / 512 / 512, two resnets each).
var Flux2VAEConfig = VAEDecoderConfig{LatentChannels: 32, BlockOut: []int{128, 256, 512, 512}, LayersPerBlock: 2, PostQuantConv: true}

// LoadFluxVAEEncoderFile loads only the encoder (with quant_conv) and the
// latent BatchNorm statistics of an AutoencoderKL from one safetensors file
// in diffusers' names (TripoSplat's vae/flux2-vae.safetensors), at F32;
// the decoder half is skipped.
func LoadFluxVAEEncoderFile(path string, cfg VAEDecoderConfig, bnEps float64, dev device.Device) (*FluxVAE, error) {
	w, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		return nil, err
	}
	v := &FluxVAE{ScalingFactor: 1}
	if v.Encoder, err = loadVAEEncoder(w, cfg, true, dtype.F32, dev); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := v.loadBN(w, bnEps); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return v, nil
}

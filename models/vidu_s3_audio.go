package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// ViduS3AudioVAEConfig is Vidu S3's audio_vae/config.json (a 48 kHz stereo
// DAC VAE: 960 samples a latent frame, 64 normalised latent channels).
type ViduS3AudioVAEConfig struct {
	SampleRate        int       `json:"sample_rate"`
	IOChannels        int       `json:"io_channels"`
	LatentDim         int       `json:"latent_dim"`
	DownsamplingRatio int       `json:"downsampling_ratio"`
	NormLatents       bool      `json:"norm_latents"`
	LatentsMean       []float32 `json:"latents_mean"`
	LatentsVar        []float32 `json:"latents_var"`
	Encoder           struct {
		InChannels int   `json:"in_channels"`
		LatentDim  int   `json:"latent_dim"`
		DModel     int   `json:"d_model"`
		Strides    []int `json:"strides"`
	} `json:"encoder"`
}

type dacEncRes struct {
	s1, s2       *dacSnake
	conv1, conv2 *kConv
}

type dacEncBlock struct {
	res   [3]*dacEncRes
	snake *dacSnake
	conv  *kConv
}

// ViduS3AudioVAE is the encoder half of Vidu S3's DAC audio VAE
// (engine/audio_vae/dac.py: DACEncoderWrapper): weight-normed convs, blocks
// of three dilated Snake residual units and a strided conv, a 1x1
// projection whose first half of channels is the latent mean, normalised
// with the config's statistics.
type ViduS3AudioVAE struct {
	Cfg    ViduS3AudioVAEConfig
	dev    device.Device
	conv0  *kConv
	blocks []*dacEncBlock
	snake  *dacSnake
	conv1  *kConv
	proj   *kConv
	mean   *tensor.Tensor // (1, latent, 1)
	invStd *tensor.Tensor
}

// LoadViduS3AudioVAE loads audio_vae/ (config.json + model.safetensors; the
// decoder's tensors are not read).
func LoadViduS3AudioVAE(dir string, dev device.Device) (*ViduS3AudioVAE, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg := ViduS3AudioVAEConfig{SampleRate: 48000, IOChannels: 2, LatentDim: 64, DownsamplingRatio: 960}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("vidu s3 audio vae config: %w", err)
	}
	e := cfg.Encoder
	if e.DModel <= 0 || len(e.Strides) == 0 || e.LatentDim < cfg.LatentDim {
		return nil, fmt.Errorf("vidu s3 audio vae: incomplete encoder config")
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	// The first conv was exported with parametrized weight norm.
	for k, v := range hf {
		if s, ok := strings.CutSuffix(k, ".parametrizations.weight.original0"); ok {
			hf[s+".weight_g"] = v
		} else if s, ok := strings.CutSuffix(k, ".parametrizations.weight.original1"); ok {
			hf[s+".weight_v"] = v
		}
	}
	l := &kokoroLoader{hf: hf, dev: dev}
	m := &ViduS3AudioVAE{Cfg: cfg, dev: dev}
	p := "encoder.encoder.block."
	if m.conv0, err = l.conv(p+"0.", 1, 3, 1); err != nil {
		return nil, err
	}
	for i, s := range e.Strides {
		bp := p + strconv.Itoa(i+1) + ".block."
		b := &dacEncBlock{}
		for j, dil := range []int{1, 3, 9} {
			rp := bp + strconv.Itoa(j) + ".block."
			r := &dacEncRes{}
			if r.s1, err = l.dacSnake(rp + "0.alpha"); err != nil {
				return nil, err
			}
			if r.conv1, err = l.conv(rp+"1.", 1, 3*dil, dil); err != nil {
				return nil, err
			}
			if r.s2, err = l.dacSnake(rp + "2.alpha"); err != nil {
				return nil, err
			}
			if r.conv2, err = l.conv(rp+"3.", 1, 0, 1); err != nil {
				return nil, err
			}
			b.res[j] = r
		}
		if b.snake, err = l.dacSnake(bp + "3.alpha"); err != nil {
			return nil, err
		}
		if b.conv, err = l.conv(bp+"4.", s, (s+1)/2, 1); err != nil {
			return nil, err
		}
		m.blocks = append(m.blocks, b)
	}
	n := len(e.Strides)
	if m.snake, err = l.dacSnake(p + strconv.Itoa(n+1) + ".alpha"); err != nil {
		return nil, err
	}
	if m.conv1, err = l.conv(p+strconv.Itoa(n+2)+".", 1, 1, 1); err != nil {
		return nil, err
	}
	if m.proj, err = l.conv("encoder.proj_out.", 1, 0, 1); err != nil {
		return nil, err
	}
	L := cfg.LatentDim
	mean, inv := make([]float32, L), make([]float32, L)
	for i := range L {
		inv[i] = 1
	}
	if cfg.NormLatents {
		if len(cfg.LatentsMean) != L || len(cfg.LatentsVar) != L {
			return nil, fmt.Errorf("vidu s3 audio vae: norm_latents needs %d means and variances", L)
		}
		for i := range L {
			mean[i] = cfg.LatentsMean[i]
			inv[i] = 1 / float32(math.Sqrt(float64(cfg.LatentsVar[i])))
		}
	}
	if m.mean, err = tensor.New(mean, []int{1, L, 1}, dev); err != nil {
		return nil, err
	}
	if m.invStd, err = tensor.New(inv, []int{1, L, 1}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// Encode turns (1, io_channels, n) audio at the VAE's rate into normalised
// latents (1, latent_dim, frames); the caller pads (Vidu does not).
func (m *ViduS3AudioVAE) Encode(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 3 || x.Dim(0) != 1 || x.Dim(1) != m.Cfg.IOChannels {
		return nil, fmt.Errorf("vidu s3 audio vae: audio %v, want (1, %d, n)", x.Shape(), m.Cfg.IOChannels)
	}
	o := &iop{}
	h := o.do(func() (*tensor.Tensor, error) { return x.To(m.dev) })
	h = o.do(func() (*tensor.Tensor, error) { return m.conv0.forward(h) })
	for _, b := range m.blocks {
		for _, r := range b.res {
			y := o.do(func() (*tensor.Tensor, error) { return r.s1.forward(h) })
			y = o.do(func() (*tensor.Tensor, error) { return r.conv1.forward(y) })
			y = o.do(func() (*tensor.Tensor, error) { return r.s2.forward(y) })
			y = o.do(func() (*tensor.Tensor, error) { return r.conv2.forward(y) })
			h = o.add(h, y)
		}
		h = o.do(func() (*tensor.Tensor, error) { return b.snake.forward(h) })
		h = o.do(func() (*tensor.Tensor, error) { return b.conv.forward(h) })
		if o.err != nil {
			return nil, o.err
		}
	}
	h = o.do(func() (*tensor.Tensor, error) { return m.snake.forward(h) })
	h = o.do(func() (*tensor.Tensor, error) { return m.conv1.forward(h) })
	h = o.do(func() (*tensor.Tensor, error) { return m.proj.forward(h) })
	if o.err != nil {
		return nil, o.err
	}
	z := o.reshape(o.narrow(h, 1, 0, m.Cfg.LatentDim), 1, m.Cfg.LatentDim, h.Dim(2))
	return o.mul(o.sub(z, m.mean), m.invStd), o.err
}

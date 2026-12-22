package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// MMAudio's audio decoder and vocoder (diffusers' MMAudioVAE and
// MMAudioVocoder, MIT), used by Kandinsky 6: 40-channel latents (one per
// 1024 samples at 44.1 kHz) → a 128-bin log-mel spectrogram (a
// magnitude-preserving 1D autoencoder: weights applied as stored, no
// biases, unit-RMS channel normalisation, SiLU / 0.596, residuals mixed by
// mp_sum, activations clipped to ±256) → a waveform (BigVGAN-v2,
// 512 samples per mel frame).

type mmConv struct {
	W *tensor.Tensor // (out, in, k)
}

func (c *mmConv) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	return ops.Conv1d(x, c.W, nil, 1, c.W.Dim(2)/2)
}

type mmRes struct{ C1, C2, Short *mmConv }

type mmMid struct {
	B1, B2    *mmRes
	QKV, Proj *mmConv
}

type mmLevel struct {
	Blocks []*mmRes
	Up     *mmConv // upsample conv, nil without
}

// MMAudioDecoder is MMAudioVAE's decoder half.
type MMAudioDecoder struct {
	In, Out    *mmConv
	Mid        mmMid
	Levels     []*mmLevel // run from last to first
	Mean, Std  *tensor.Tensor
	Scaling    float64 // latents are divided by this before decoding
	HopLength  int     // mel hop; a latent frame is 2 mel frames
	SampleRate int
}

// LoadMMAudioDecoder reads the decoder of an audio_vae folder (F32).
func LoadMMAudioDecoder(dir string, dev device.Device) (*MMAudioDecoder, error) {
	var cfg struct {
		Scaling    float64 `json:"scaling_factor"`
		SampleRate int     `json:"sample_rate"`
		Hop        int     `json:"hop_length"`
		Down       int     `json:"downsample_factor"`
	}
	cfg.Scaling, cfg.SampleRate = 0.417, 44100
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("mmaudio vae config: %w", err)
	}
	if cfg.Hop == 0 {
		cfg.Hop = 512
		if cfg.Down > 0 {
			cfg.Hop = cfg.Down / 2
		}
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
			ferr = fmt.Errorf("mmaudio vae: missing %s", name)
			return nil
		}
		var t *tensor.Tensor
		if t, ferr = tensor.Empty(dtype.F32, w.Shape().Dims(), dev); ferr == nil {
			ferr = copyExactCast(t, hf, name)
		}
		return t
	}
	has := func(name string) bool { _, ok := hf[name]; return ok }
	conv := func(name string) *mmConv { return &mmConv{W: get(name + ".weight")} }
	res := func(p string) *mmRes {
		r := &mmRes{C1: conv(p + ".conv1"), C2: conv(p + ".conv2")}
		if has(p + ".nin_shortcut.weight") {
			r.Short = conv(p + ".nin_shortcut")
		}
		return r
	}
	const p = "vae.decoder."
	d := &MMAudioDecoder{Scaling: cfg.Scaling, HopLength: cfg.Hop, SampleRate: cfg.SampleRate}
	d.In = conv(p + "conv_in")
	d.Mid = mmMid{B1: res(p + "mid.block_1"), B2: res(p + "mid.block_2"),
		QKV: conv(p + "mid.attn_1.qkv"), Proj: conv(p + "mid.attn_1.proj_out")}
	for l := 0; has(fmt.Sprintf("%sup.%d.block.0.conv1.weight", p, l)); l++ {
		lv := &mmLevel{}
		for j := 0; has(fmt.Sprintf("%sup.%d.block.%d.conv1.weight", p, l, j)); j++ {
			lv.Blocks = append(lv.Blocks, res(fmt.Sprintf("%sup.%d.block.%d", p, l, j)))
		}
		if up := fmt.Sprintf("%sup.%d.upsample.conv", p, l); has(up + ".weight") {
			lv.Up = conv(up)
		}
		d.Levels = append(d.Levels, lv)
	}
	d.Out = conv(p + "conv_out")
	gain := get(p + "learnable_gain")
	d.Mean, d.Std = get("vae.data_mean"), get("vae.data_std")
	if ferr != nil {
		return nil, ferr
	}
	// conv_out applies weight·(gain + 1): fold it in.
	g, err := gain.To(device.CPU())
	if err != nil {
		return nil, err
	}
	gv := float64(tensor.MustSlice[float32](g)[0])
	if d.Out.W, err = ops.Affine(d.Out.W, gv+1, 0); err != nil {
		return nil, err
	}
	for k := range hf {
		if strings.HasPrefix(k, p) || strings.HasPrefix(k, "vae.data_") {
			continue
		}
		// The encoder, mel front end and (older layout) vocoder copy are
		// not used for decoding.
		if !strings.HasPrefix(k, "vae.encoder.") && !strings.HasPrefix(k, "mel_converter.") && !strings.HasPrefix(k, "vocoder.") {
			return nil, fmt.Errorf("mmaudio vae: unexpected tensor %s", k)
		}
	}
	return d, nil
}

// mmNormalize is x / (1e-4 + ‖x‖ / sqrt(n)) over axis (n its size).
func mmNormalize(x *tensor.Tensor, axis int) (*tensor.Tensor, error) {
	n, err := ops.Norm(x, 2, ops.ReduceOptions{Axes: []int{axis}, KeepDims: true})
	if err != nil {
		return nil, err
	}
	if n, err = ops.Affine(n, 1/math.Sqrt(float64(x.Dim(axis))), 1e-4); err != nil {
		return nil, err
	}
	return ops.Div(x, n)
}

func mmSiLU(x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := ops.SiLU(x)
	if err != nil {
		return nil, err
	}
	return ops.Affine(y, 1/0.596, 0)
}

// mmSum is a.lerp(b, t) / sqrt((1−t)² + t²).
func mmSum(a, b *tensor.Tensor, t float64) (*tensor.Tensor, error) {
	d, err := ops.Sub(b, a)
	if err != nil {
		return nil, err
	}
	if d, err = ops.Affine(d, t, 0); err != nil {
		return nil, err
	}
	y, err := ops.Add(a, d)
	if err != nil {
		return nil, err
	}
	return ops.Affine(y, 1/math.Sqrt((1-t)*(1-t)+t*t), 0)
}

func (r *mmRes) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := mmNormalize(x, 1)
	if err != nil {
		return nil, err
	}
	h, err := mmSiLU(x)
	if err != nil {
		return nil, err
	}
	if h, err = r.C1.forward(h); err != nil {
		return nil, err
	}
	if h, err = mmSiLU(h); err != nil {
		return nil, err
	}
	if h, err = r.C2.forward(h); err != nil {
		return nil, err
	}
	if r.Short != nil {
		if x, err = r.Short.forward(x); err != nil {
			return nil, err
		}
	}
	return mmSum(x, h, 0.3)
}

// attn is one head over all channels; q / k / v interleaved in the qkv
// output (channel 3c + j) and each normalised over the channels.
func (m *mmMid) attn(x *tensor.Tensor) (*tensor.Tensor, error) {
	C, L := x.Dim(1), x.Dim(2)
	qkv, err := m.QKV.forward(x) // (1, 3C, L)
	if err != nil {
		return nil, err
	}
	if qkv, err = qkv.Reshape(1, C, 3, L); err != nil {
		return nil, err
	}
	if qkv, err = mmNormalize(qkv, 1); err != nil {
		return nil, err
	}
	var parts [3]*tensor.Tensor
	for j := range parts {
		pj, err := narrowContig(qkv, 2, j, 1)
		if err != nil {
			return nil, err
		}
		if pj, err = pj.Reshape(1, C, L); err != nil {
			return nil, err
		}
		if pj, err = permuteContig(pj, 0, 2, 1); err != nil { // (1, L, C)
			return nil, err
		}
		if parts[j], err = pj.Reshape(1, 1, L, C); err != nil {
			return nil, err
		}
	}
	o, err := nn.SDPA(parts[0], parts[1], parts[2], nil) // (1, 1, L, C)
	if err != nil {
		return nil, err
	}
	if o, err = o.Reshape(1, L, C); err != nil {
		return nil, err
	}
	if o, err = permuteContig(o, 0, 2, 1); err != nil {
		return nil, err
	}
	if o, err = m.Proj.forward(o); err != nil {
		return nil, err
	}
	return mmSum(x, o, 0.3)
}

func mmClip(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.Clamp(x, -256, 256) }

// Decode turns latents (1, 40, n), already divided by Scaling, into a
// log-mel spectrogram (1, 128, 2n).
func (d *MMAudioDecoder) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := d.In.forward(z)
	if err != nil {
		return nil, err
	}
	if h, err = d.Mid.B1.forward(h); err != nil {
		return nil, err
	}
	if h, err = d.Mid.attn(h); err != nil {
		return nil, err
	}
	if h, err = d.Mid.B2.forward(h); err != nil {
		return nil, err
	}
	if h, err = mmClip(h); err != nil {
		return nil, err
	}
	for l := len(d.Levels) - 1; l >= 0; l-- {
		lv := d.Levels[l]
		for _, b := range lv.Blocks {
			if h, err = b.forward(h); err != nil {
				return nil, err
			}
			if h, err = mmClip(h); err != nil {
				return nil, err
			}
		}
		if lv.Up != nil {
			C, L := h.Dim(1), h.Dim(2)
			r, err := h.Reshape(1, C, L, 1)
			if err != nil {
				return nil, err
			}
			if r, err = ops.Concat([]*tensor.Tensor{r, r}, 3); err != nil {
				return nil, err
			}
			if h, err = r.Reshape(1, C, 2*L); err != nil {
				return nil, err
			}
			if h, err = lv.Up.forward(h); err != nil {
				return nil, err
			}
		}
	}
	if h, err = mmSiLU(h); err != nil {
		return nil, err
	}
	if h, err = d.Out.forward(h); err != nil {
		return nil, err
	}
	if h, err = ops.Mul(h, d.Std); err != nil {
		return nil, err
	}
	return ops.Add(h, d.Mean)
}

// MMAudioVocoder is the BigVGAN-v2 vocoder (mel → waveform).
type MMAudioVocoder = MiniMaxH3AudioVAE

// LoadMMAudioVocoder reads a vocoder folder (F32).
func LoadMMAudioVocoder(dir string, dev device.Device) (*MMAudioVocoder, error) {
	var c struct {
		NumMels   int     `json:"num_mels"`
		Rates     []int   `json:"upsample_rates"`
		Kernels   []int   `json:"upsample_kernel_sizes"`
		ResK      []int   `json:"resblock_kernel_sizes"`
		ResD      [][]int `json:"resblock_dilation_sizes"`
		InitialCh int     `json:"upsample_initial_channel"`
	}
	c.NumMels, c.Rates, c.Kernels = 128, []int{8, 4, 2, 2, 2, 2}, []int{16, 8, 4, 4, 4, 4}
	c.ResK, c.ResD = []int{3, 7, 11}, [][]int{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("mmaudio vocoder config: %w", err)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	cfg := MiniMaxH3AudioConfig{LatentChannels: c.NumMels, DecoderRates: c.Rates, DecoderKernels: c.Kernels,
		ResKernels: c.ResK, ResDilations: c.ResD, SamplingRate: 44100}
	return loadBigVGANDecoder(cfg, hf, "", "", dev)
}

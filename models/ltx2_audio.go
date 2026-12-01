package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"light/device"
	"light/dtype"
	"light/ops"
	"light/tensor"
)

// LTX-2's audio decoding: AutoencoderKLLTX2Audio's decoder (a causal 2-D
// conv VAE over (time, mel bins)) and LTX2Vocoder (HiFi-GAN: mel
// spectrogram to a stereo waveform).

// LTX2AudioVAEConfig is AutoencoderKLLTX2Audio's config.
type LTX2AudioVAEConfig struct {
	BaseChannels   int     `json:"base_channels"`
	OutputChannels int     `json:"output_channels"`
	ChMult         []int   `json:"ch_mult"`
	NumResBlocks   int     `json:"num_res_blocks"`
	AttnRes        []int   `json:"attn_resolutions"`
	LatentChannels int     `json:"latent_channels"`
	NormType       string  `json:"norm_type"`
	CausalityAxis  *string `json:"causality_axis"`
	MidAttention   bool    `json:"mid_block_add_attention"`
	SampleRate     int     `json:"sample_rate"`
	MelHopLength   int     `json:"mel_hop_length"`
	MelBins        int     `json:"mel_bins"`
}

// ltx2AudioDownFactor is diffusers' LATENT_DOWNSAMPLE_FACTOR (time and mel).
const ltx2AudioDownFactor = 4

// ltx2CConv2 is LTX2AudioCausalConv2d with causality along the height
// (time): the input padded (k−1)·d rows on top, the width centred.
type ltx2CConv2 struct {
	W, B *tensor.Tensor
}

func (c *ltx2CConv2) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	kh, kw := c.W.Dim(2), c.W.Dim(3)
	var err error
	if kh > 1 {
		if x, err = ops.Pad(x, 2, kh-1, 0); err != nil {
			return nil, err
		}
	}
	if pw := kw - 1; pw > 0 {
		if x, err = ops.Pad(x, 3, pw/2, pw-pw/2); err != nil {
			return nil, err
		}
	}
	return ops.Conv2d(x, c.W, c.B, [2]int{1, 1}, [2]int{0, 0})
}

type ltx2ARes struct {
	Conv1, Conv2, Nin *ltx2CConv2
	inOnes, outOnes   *tensor.Tensor
}

// pixelNorm is LTX2AudioPixelNorm (eps 1e-6) over dim 1, then SiLU.
func pixelNormSiLU(x, ones *tensor.Tensor) (*tensor.Tensor, error) {
	if ops.WanChanRMSOK(x) && x.DType() == dtype.F32 {
		return ops.WanChanRMS(x, ones, 1e-6, true, dtype.F32)
	}
	p, err := permuteContig(x, 0, 2, 3, 1)
	if err != nil {
		return nil, err
	}
	if p, err = ops.RMSNorm(p, ones, 1e-6); err != nil {
		return nil, err
	}
	if p, err = ops.SiLU(p); err != nil {
		return nil, err
	}
	return permuteContig(p, 0, 3, 1, 2)
}

func (r *ltx2ARes) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := pixelNormSiLU(x, r.inOnes)
	if err != nil {
		return nil, err
	}
	if h, err = r.Conv1.forward(h); err != nil {
		return nil, err
	}
	if h, err = pixelNormSiLU(h, r.outOnes); err != nil {
		return nil, err
	}
	if h, err = r.Conv2.forward(h); err != nil {
		return nil, err
	}
	if r.Nin != nil {
		if x, err = r.Nin.forward(x); err != nil {
			return nil, err
		}
	}
	return ops.Add(x, h)
}

type ltx2AStage struct {
	Res []*ltx2ARes
	Up  *ltx2CConv2 // nearest x2, conv, first row dropped
}

// LTX2AudioVAE is the audio VAE's decoder.
type LTX2AudioVAE struct {
	Cfg       LTX2AudioVAEConfig
	Mean, Std []float32 // per packed feature (channel · mel)
	ConvIn    *ltx2CConv2
	Mid       []*ltx2ARes
	Up        []*ltx2AStage // by level (0: full resolution)
	ConvOut   *ltx2CConv2
	outOnes   *tensor.Tensor
}

// LoadLTX2AudioVAE loads an audio_vae folder's decoder at F32 on dev.
func LoadLTX2AudioVAE(dir string, dev device.Device) (*LTX2AudioVAE, error) {
	cfg := LTX2AudioVAEConfig{BaseChannels: 128, OutputChannels: 2, ChMult: []int{1, 2, 4}, NumResBlocks: 2,
		LatentChannels: 8, NormType: "pixel", SampleRate: 16000, MelHopLength: 160, MelBins: 64}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("ltx2 audio vae config: %w", err)
	}
	if cfg.NormType != "pixel" || cfg.CausalityAxis == nil || *cfg.CausalityAxis != "height" || cfg.MidAttention || len(cfg.AttnRes) > 0 {
		return nil, fmt.Errorf("ltx2 audio vae: only pixel norm, height causality and no attention are supported")
	}
	if len(cfg.ChMult) != 3 {
		return nil, fmt.Errorf("ltx2 audio vae: ch_mult %v (the 4x latent factor needs 3 levels)", cfg.ChMult)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	var lerr error
	get := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, ok := hf[name]
		if !ok {
			lerr = fmt.Errorf("ltx2 audio vae: missing tensor %q", name)
			return nil
		}
		c, err := ops.Cast(t, dtype.F32)
		if err == nil {
			c, err = c.To(dev)
		}
		if err == nil {
			c, err = c.Contiguous()
		}
		lerr = err
		return c
	}
	conv := func(name string) *ltx2CConv2 {
		return &ltx2CConv2{W: get(name + ".conv.weight"), B: get(name + ".conv.bias")}
	}
	ones := func(n int) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, err := tensor.Ones(dtype.F32, []int{n}, dev)
		lerr = err
		return t
	}
	res := func(name string) *ltx2ARes {
		r := &ltx2ARes{Conv1: conv(name + ".conv1"), Conv2: conv(name + ".conv2")}
		if _, ok := hf[name+".nin_shortcut.conv.weight"]; ok {
			r.Nin = conv(name + ".nin_shortcut")
		}
		if lerr == nil {
			r.inOnes, r.outOnes = ones(r.Conv1.W.Dim(1)), ones(r.Conv1.W.Dim(0))
		}
		return r
	}
	v := &LTX2AudioVAE{Cfg: cfg}
	v.ConvIn = conv("decoder.conv_in")
	v.Mid = []*ltx2ARes{res("decoder.mid.block_1"), res("decoder.mid.block_2")}
	for level := range cfg.ChMult {
		st := &ltx2AStage{}
		for j := range cfg.NumResBlocks + 1 {
			st.Res = append(st.Res, res(fmt.Sprintf("decoder.up.%d.block.%d", level, j)))
		}
		if level != 0 {
			st.Up = conv(fmt.Sprintf("decoder.up.%d.upsample.conv", level))
		}
		v.Up = append(v.Up, st)
	}
	v.ConvOut = conv("decoder.conv_out")
	for _, n := range []string{"latents_mean", "latents_std"} {
		t := get(n)
		if t == nil {
			break
		}
		c, err := t.To(device.CPU())
		if err != nil {
			return nil, err
		}
		if n == "latents_mean" {
			v.Mean = tensor.MustSlice[float32](c)
		} else {
			v.Std = tensor.MustSlice[float32](c)
		}
	}
	if lerr == nil {
		v.outOnes = ones(v.ConvOut.W.Dim(1))
	}
	if lerr != nil {
		return nil, lerr
	}
	return v, nil
}

// LatentMelBins is the packed audio latent's mel width (mel_bins / 4).
func (v *LTX2AudioVAE) LatentMelBins() int { return v.Cfg.MelBins / ltx2AudioDownFactor }

// PackedFeatures is the transformer's audio token width (channels · mel).
func (v *LTX2AudioVAE) PackedFeatures() int { return v.Cfg.LatentChannels * v.LatentMelBins() }

// LatentsPerSecond is the audio latent frame rate (sample rate / hop / 4).
func (v *LTX2AudioVAE) LatentsPerSecond() float64 {
	return float64(v.Cfg.SampleRate) / float64(v.Cfg.MelHopLength) / ltx2AudioDownFactor
}

// Denormalize is packed · std + mean over (1, L, features).
func (v *LTX2AudioVAE) Denormalize(packed *tensor.Tensor) (*tensor.Tensor, error) {
	n := len(v.Std)
	if packed.Dim(2) != n {
		return nil, fmt.Errorf("ltx2 audio: %d features, statistics for %d", packed.Dim(2), n)
	}
	s, err := tensor.New(v.Std, []int{1, 1, n}, packed.Device())
	if err != nil {
		return nil, err
	}
	m, err := tensor.New(v.Mean, []int{1, 1, n}, packed.Device())
	if err != nil {
		return nil, err
	}
	y, err := ops.Mul(packed, s)
	if err != nil {
		return nil, err
	}
	return ops.Add(y, m)
}

// Unpack turns packed latents (1, L, C·M) into (1, C, L, M).
func (v *LTX2AudioVAE) Unpack(packed *tensor.Tensor) (*tensor.Tensor, error) {
	L, M := packed.Dim(1), v.LatentMelBins()
	r, err := packed.Reshape(1, L, packed.Dim(2)/M, M)
	if err != nil {
		return nil, err
	}
	return permuteContig(r, 0, 2, 1, 3)
}

// upNearest2 is nearest-neighbour x2 over the last two axes of (B, C, H, W).
func upNearest2(x *tensor.Tensor) (*tensor.Tensor, error) {
	B, C, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	r, err := xc.Reshape(B, C, H, 1, W, 1)
	if err != nil {
		return nil, err
	}
	if r, err = r.Expand(B, C, H, 2, W, 2); err != nil {
		return nil, err
	}
	if r, err = r.Contiguous(); err != nil {
		return nil, err
	}
	return r.Reshape(B, C, 2*H, 2*W)
}

// Decode maps latents (1, C, L, M) to a mel spectrogram (1, 2, 4·L − 3,
// mel_bins).
func (v *LTX2AudioVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	frames := z.Dim(2)
	h, err := v.ConvIn.forward(z)
	if err != nil {
		return nil, err
	}
	for _, r := range v.Mid {
		if h, err = r.forward(h); err != nil {
			return nil, err
		}
	}
	for level := len(v.Up) - 1; level >= 0; level-- {
		st := v.Up[level]
		for _, r := range st.Res {
			if h, err = r.forward(h); err != nil {
				return nil, err
			}
		}
		if st.Up != nil {
			if h, err = upNearest2(h); err != nil {
				return nil, err
			}
			if h, err = st.Up.forward(h); err != nil {
				return nil, err
			}
			if h, err = narrowContig(h, 2, 1, h.Dim(2)-1); err != nil {
				return nil, err
			}
		}
	}
	if h, err = pixelNormSiLU(h, v.outOnes); err != nil {
		return nil, err
	}
	if h, err = v.ConvOut.forward(h); err != nil {
		return nil, err
	}
	T := max(frames*ltx2AudioDownFactor-(ltx2AudioDownFactor-1), 1)
	Mb := v.Cfg.MelBins
	C := min(h.Dim(1), v.Cfg.OutputChannels)
	if h, err = narrowContig(h, 1, 0, C); err != nil {
		return nil, err
	}
	if h, err = narrowContig(h, 2, 0, min(T, h.Dim(2))); err != nil {
		return nil, err
	}
	if h, err = narrowContig(h, 3, 0, min(Mb, h.Dim(3))); err != nil {
		return nil, err
	}
	if d := T - h.Dim(2); d > 0 {
		if h, err = ops.Pad(h, 2, 0, d); err != nil {
			return nil, err
		}
	}
	if d := Mb - h.Dim(3); d > 0 {
		if h, err = ops.Pad(h, 3, 0, d); err != nil {
			return nil, err
		}
	}
	return h, nil
}

// LTX2VocoderConfig is LTX2Vocoder's config.
type LTX2VocoderConfig struct {
	InChannels       int     `json:"in_channels"`
	HiddenChannels   int     `json:"hidden_channels"`
	OutChannels      int     `json:"out_channels"`
	UpsampleKernels  []int   `json:"upsample_kernel_sizes"`
	UpsampleFactors  []int   `json:"upsample_factors"`
	ResnetKernels    []int   `json:"resnet_kernel_sizes"`
	ResnetDilations  [][]int `json:"resnet_dilations"`
	ActFn            string  `json:"act_fn"`
	Slope            float64 `json:"leaky_relu_negative_slope"`
	Antialias        bool    `json:"antialias"`
	FinalActFn       *string `json:"final_act_fn"`
	FinalBias        *bool   `json:"final_bias"`
	OutputSampleRate int     `json:"output_sampling_rate"`
}

type ltx2VRes struct {
	Convs1, Convs2 [][2]*tensor.Tensor // weight, bias
	dil            []int
}

// LTX2Vocoder is LTX2Vocoder (leaky-ReLU HiFi-GAN).
type LTX2Vocoder struct {
	Cfg            LTX2VocoderConfig
	ConvIn         [2]*tensor.Tensor
	Ups            [][2]*tensor.Tensor // ConvTranspose1d (in, out, k)
	Res            []*ltx2VRes
	ConvOut        [2]*tensor.Tensor
	finalTanh      bool
	finalClamp     bool
	resnetsPerStep int
}

// LoadLTX2Vocoder loads a vocoder folder at F32 on dev.
func LoadLTX2Vocoder(dir string, dev device.Device) (*LTX2Vocoder, error) {
	cfg := LTX2VocoderConfig{InChannels: 128, HiddenChannels: 1024, OutChannels: 2, ActFn: "leaky_relu", Slope: 0.1,
		OutputSampleRate: 24000}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var probe struct {
		Class string `json:"_class_name"`
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return nil, err
	}
	if probe.Class != "" && probe.Class != "LTX2Vocoder" {
		return nil, fmt.Errorf("ltx2 vocoder: %s is not supported (LTX2Vocoder)", probe.Class)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("ltx2 vocoder config: %w", err)
	}
	if cfg.ActFn != "leaky_relu" || cfg.Antialias {
		return nil, fmt.Errorf("ltx2 vocoder: act_fn %q / antialias not supported (leaky_relu)", cfg.ActFn)
	}
	if len(cfg.UpsampleKernels) == 0 {
		cfg.UpsampleKernels, cfg.UpsampleFactors = []int{16, 15, 8, 4, 4}, []int{6, 5, 2, 2, 2}
	}
	if len(cfg.ResnetKernels) == 0 {
		cfg.ResnetKernels, cfg.ResnetDilations = []int{3, 7, 11}, [][]int{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}}
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	var lerr error
	get := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, ok := hf[name]
		if !ok {
			lerr = fmt.Errorf("ltx2 vocoder: missing tensor %q", name)
			return nil
		}
		c, err := ops.Cast(t, dtype.F32)
		if err == nil {
			c, err = c.To(dev)
		}
		if err == nil {
			c, err = c.Contiguous()
		}
		lerr = err
		return c
	}
	pair := func(name string, bias bool) [2]*tensor.Tensor {
		p := [2]*tensor.Tensor{get(name + ".weight"), nil}
		if bias {
			p[1] = get(name + ".bias")
		}
		return p
	}
	v := &LTX2Vocoder{Cfg: cfg, resnetsPerStep: len(cfg.ResnetKernels)}
	v.ConvIn = pair("conv_in", true)
	for i := range cfg.UpsampleFactors {
		v.Ups = append(v.Ups, pair(fmt.Sprintf("upsamplers.%d", i), true))
		for j := range cfg.ResnetKernels {
			idx := i*len(cfg.ResnetKernels) + j
			r := &ltx2VRes{dil: cfg.ResnetDilations[j]}
			for d := range r.dil {
				r.Convs1 = append(r.Convs1, pair(fmt.Sprintf("resnets.%d.convs1.%d", idx, d), true))
				r.Convs2 = append(r.Convs2, pair(fmt.Sprintf("resnets.%d.convs2.%d", idx, d), true))
			}
			v.Res = append(v.Res, r)
		}
	}
	v.ConvOut = pair("conv_out", cfg.FinalBias == nil || *cfg.FinalBias)
	if lerr != nil {
		return nil, lerr
	}
	act := "tanh" // the class default when the config omits it
	var keys map[string]any
	if json.Unmarshal(raw, &keys) == nil {
		if _, ok := keys["final_act_fn"]; ok {
			act = ""
			if cfg.FinalActFn != nil {
				act = *cfg.FinalActFn
			}
		}
	}
	v.finalTanh, v.finalClamp = act == "tanh", act == "clamp"
	return v, nil
}

// SampleRate is the waveform's rate.
func (v *LTX2Vocoder) SampleRate() int { return v.Cfg.OutputSampleRate }

// conv1dSame is a stride-1 Conv1d with dilation d and PyTorch's "same"
// padding (d·(k−1) in all, ⌊·/2⌋ on the left) on (1, C, T): the dilated
// taps run as d interleaved undilated convolutions.
func conv1dSame(x, w, b *tensor.Tensor, d int) (*tensor.Tensor, error) {
	k := w.Dim(2)
	total := d * (k - 1)
	left := total / 2
	if d == 1 {
		var err error
		if total-left != left { // asymmetric
			if x, err = ops.Pad(x, 2, left, total-left); err != nil {
				return nil, err
			}
			return ops.Conv1d(x, w, b, 1, 0)
		}
		return ops.Conv1d(x, w, b, 1, left)
	}
	C, T := x.Dim(1), x.Dim(2)
	Tp := T + total
	extra := (d - Tp%d) % d
	xp, err := ops.Pad(x, 2, left, total-left+extra)
	if err != nil {
		return nil, err
	}
	n := (Tp + extra) / d
	r, err := xp.Reshape(C, n, d)
	if err != nil {
		return nil, err
	}
	if r, err = permuteContig(r, 2, 0, 1); err != nil { // (d phases, C, n)
		return nil, err
	}
	y, err := ops.Conv1d(r, w, b, 1, 0) // (d, Co, n − k + 1)
	if err != nil {
		return nil, err
	}
	Co, m := y.Dim(1), y.Dim(2)
	if y, err = permuteContig(y, 1, 2, 0); err != nil { // (Co, m, d)
		return nil, err
	}
	if y, err = y.Reshape(1, Co, m*d); err != nil {
		return nil, err
	}
	return narrowContig(y, 2, 0, T)
}

// Forward maps a mel spectrogram (1, C, T, M) (the audio VAE's output) to
// a waveform (1, out_channels, T · ∏ factors).
func (v *LTX2Vocoder) Forward(mel *tensor.Tensor) (*tensor.Tensor, error) {
	C, T, M := mel.Dim(1), mel.Dim(2), mel.Dim(3)
	x, err := permuteContig(mel, 0, 1, 3, 2) // (1, C, M, T)
	if err != nil {
		return nil, err
	}
	if x, err = x.Reshape(1, C*M, T); err != nil {
		return nil, err
	}
	if x, err = ops.Conv1d(x, v.ConvIn[0], v.ConvIn[1], 1, v.ConvIn[0].Dim(2)/2); err != nil {
		return nil, err
	}
	slope := v.Cfg.Slope
	for i, up := range v.Ups {
		if x, err = ops.LeakyReLU(x, slope); err != nil {
			return nil, err
		}
		k, s := v.Cfg.UpsampleKernels[i], v.Cfg.UpsampleFactors[i]
		if x, err = ops.ConvTranspose1d(x, up[0], up[1], s, (k-s)/2, 0, 1, 1); err != nil {
			return nil, err
		}
		var sum *tensor.Tensor
		for j := range v.resnetsPerStep {
			r := v.Res[i*v.resnetsPerStep+j]
			y := x
			for d := range r.dil {
				t, err := ops.LeakyReLU(y, slope)
				if err != nil {
					return nil, err
				}
				if t, err = conv1dSame(t, r.Convs1[d][0], r.Convs1[d][1], r.dil[d]); err != nil {
					return nil, err
				}
				if t, err = ops.LeakyReLU(t, slope); err != nil {
					return nil, err
				}
				if t, err = conv1dSame(t, r.Convs2[d][0], r.Convs2[d][1], 1); err != nil {
					return nil, err
				}
				if y, err = ops.Add(y, t); err != nil {
					return nil, err
				}
			}
			if sum == nil {
				sum = y
			} else if sum, err = ops.Add(sum, y); err != nil {
				return nil, err
			}
		}
		if x, err = ops.Affine(sum, 1/float64(v.resnetsPerStep), 0); err != nil {
			return nil, err
		}
	}
	if x, err = ops.LeakyReLU(x, 0.01); err != nil { // act_out: nn.LeakyReLU() (slope 0.01)
		return nil, err
	}
	if x, err = ops.Conv1d(x, v.ConvOut[0], v.ConvOut[1], 1, v.ConvOut[0].Dim(2)/2); err != nil {
		return nil, err
	}
	switch {
	case v.finalTanh:
		return ops.Tanh(x)
	case v.finalClamp:
		return ops.Clamp(x, -1, 1)
	}
	return x, nil
}

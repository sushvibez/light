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
	"github.com/sushvibez/light/tensor"
)

// LTX-2's audio decoding: AutoencoderKLLTX2Audio's decoder (a causal 2-D
// conv VAE over (time, mel bins)) and LTX2Vocoder (HiFi-GAN: mel
// spectrogram to a stereo waveform), or LTX-2.3's LTX2VocoderWithBWE.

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
	AntialiasRatio   int     `json:"antialias_ratio"`
	AntialiasKernel  int     `json:"antialias_kernel_size"`
	FinalActFn       *string `json:"final_act_fn"`
	FinalBias        *bool   `json:"final_bias"`
	OutputSampleRate int     `json:"output_sampling_rate"`
}

// ltx2BWEConfig is LTX2VocoderWithBWE's config (LTX-2.3): the stage-1
// vocoder's fields as LTX2VocoderConfig, the bandwidth extender's with a
// bwe_ prefix, the log-mel STFT and the two rates.
type ltx2BWEConfig struct {
	BWEInChannels      int     `json:"bwe_in_channels"`
	BWEHiddenChannels  int     `json:"bwe_hidden_channels"`
	BWEOutChannels     int     `json:"bwe_out_channels"`
	BWEUpsampleKernels []int   `json:"bwe_upsample_kernel_sizes"`
	BWEUpsampleFactors []int   `json:"bwe_upsample_factors"`
	BWEResnetKernels   []int   `json:"bwe_resnet_kernel_sizes"`
	BWEResnetDilations [][]int `json:"bwe_resnet_dilations"`
	BWEActFn           string  `json:"bwe_act_fn"`
	BWESlope           float64 `json:"bwe_leaky_relu_negative_slope"`
	BWEAntialias       *bool   `json:"bwe_antialias"`
	BWEAntialiasRatio  int     `json:"bwe_antialias_ratio"`
	BWEAntialiasKernel int     `json:"bwe_antialias_kernel_size"`
	BWEFinalActFn      *string `json:"bwe_final_act_fn"`
	BWEFinalBias       *bool   `json:"bwe_final_bias"`
	FilterLength       int     `json:"filter_length"`
	HopLength          int     `json:"hop_length"`
	WindowLength       int     `json:"window_length"`
	NumMelChannels     int     `json:"num_mel_channels"`
	InputSampleRate    int     `json:"input_sampling_rate"`
	OutputSampleRate   int     `json:"output_sampling_rate"`
}

// ltx2Snake is SnakeBeta (log-scale α, β): x + sin²(x·e^α) / (e^β + 1e-9),
// optionally inside AntiAliasAct1d (2x Kaiser-sinc upsampling before,
// low-pass downsampling after).
type ltx2Snake struct {
	alpha, invBeta *tensor.Tensor // (1, C, 1)
	up, down       *tensor.Tensor // (1, 1, K) filters (anti-aliased)
	ratio          int
}

func (s *ltx2Snake) snake(x *tensor.Tensor) (*tensor.Tensor, error) {
	a, err := ops.Mul(x, s.alpha)
	if err != nil {
		return nil, err
	}
	if a, err = ops.Sin(a); err != nil {
		return nil, err
	}
	if a, err = ops.Mul(a, a); err != nil {
		return nil, err
	}
	if a, err = ops.Mul(a, s.invBeta); err != nil {
		return nil, err
	}
	return ops.Add(x, a)
}

// ltx2PadReplicate pads the last axis of (N, C, T) by repeating its edges.
func ltx2PadReplicate(x *tensor.Tensor, left, right int) (*tensor.Tensor, error) {
	N, C, T := x.Dim(0), x.Dim(1), x.Dim(2)
	parts := make([]*tensor.Tensor, 0, 3)
	edge := func(at, n int) error {
		if n == 0 {
			return nil
		}
		e, err := narrowContig(x, 2, at, 1)
		if err != nil {
			return err
		}
		z, err := tensor.Zeros(e.DType(), []int{1, 1, n}, x.Device())
		if err != nil {
			return err
		}
		if e, err = ops.Add(e, z); err != nil {
			return err
		}
		parts = append(parts, e)
		return nil
	}
	if err := edge(0, left); err != nil {
		return nil, err
	}
	parts = append(parts, x)
	if err := edge(T-1, right); err != nil {
		return nil, err
	}
	out, err := ops.Concat(parts, 2)
	if err != nil {
		return nil, err
	}
	return out.Reshape(N, C, T+left+right)
}

// ltx2Depthwise runs one (1, 1, K) filter over every channel of (1, C, T)
// as a batch of C single-channel signals: a strided Conv1d, or (transpose)
// a ConvTranspose1d.
func ltx2Depthwise(x, filter *tensor.Tensor, stride int, transpose bool) (*tensor.Tensor, error) {
	C, T := x.Dim(1), x.Dim(2)
	b, err := x.Reshape(C, 1, T)
	if err != nil {
		return nil, err
	}
	var y *tensor.Tensor
	if transpose {
		y, err = ops.ConvTranspose1d(b, filter, nil, stride, 0, 0, 1, 1)
	} else {
		y, err = ops.Conv1d(b, filter, nil, stride, 0)
	}
	if err != nil {
		return nil, err
	}
	return y.Reshape(1, C, y.Dim(2))
}

// ltx2Upsample1d is UpSample1d's forward: replicate pad by pad, a
// transposed depthwise convolution at stride ratio times ratio, cropped by
// padL / padR.
func ltx2Upsample1d(x, filter *tensor.Tensor, ratio, pad, padL, padR int) (*tensor.Tensor, error) {
	p, err := ltx2PadReplicate(x, pad, pad)
	if err != nil {
		return nil, err
	}
	y, err := ltx2Depthwise(p, filter, ratio, true)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Affine(y, float64(ratio), 0); err != nil {
		return nil, err
	}
	return narrowContig(y, 2, padL, y.Dim(2)-padL-padR)
}

func (s *ltx2Snake) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if s.up == nil {
		return s.snake(x)
	}
	K, r := s.up.Dim(2), s.ratio
	pad := K/r - 1
	h, err := ltx2Upsample1d(x, s.up, r, pad, pad*r+(K-r)/2, pad*r+(K-r+1)/2)
	if err != nil {
		return nil, err
	}
	if h, err = s.snake(h); err != nil {
		return nil, err
	}
	Kd := s.down.Dim(2)
	if h, err = ltx2PadReplicate(h, Kd/2+Kd%2-1, Kd/2); err != nil {
		return nil, err
	}
	return ltx2Depthwise(h, s.down, r, false)
}

// ltx2KaiserSinc is kaiser_sinc_filter1d(0.5 / ratio, 0.6 / ratio, K), the
// anti-aliasing filters when a checkpoint does not store them.
func ltx2KaiserSinc(ratio, K int) []float32 {
	cutoff, halfWidth := 0.5/float64(ratio), 0.6/float64(ratio)
	half := K / 2
	amp := 2.285*float64(half-1)*math.Pi*4*halfWidth + 7.95
	beta := 0.0
	if amp > 50 {
		beta = 0.1102 * (amp - 8.7)
	} else if amp >= 21 {
		beta = 0.5842*math.Pow(amp-21, 0.4) + 0.07886*(amp-21)
	}
	i0 := func(x float64) float64 { // modified Bessel function of order 0
		s, t := 1.0, 1.0
		for k := 1; k < 50; k++ {
			t *= (x / 2) / float64(k)
			s += t * t
		}
		return s
	}
	f := make([]float64, K)
	var sum float64
	for n := range K {
		r := 2*float64(n)/float64(K-1) - 1
		w := i0(beta*math.Sqrt(max(0, 1-r*r))) / i0(beta)
		t := float64(n - half)
		if K%2 == 0 {
			t += 0.5
		}
		t *= 2 * cutoff
		sinc := 1.0
		if t != 0 {
			sinc = math.Sin(math.Pi*t) / math.Pi / t
		}
		f[n] = 2 * cutoff * w * sinc
		sum += f[n]
	}
	out := make([]float32, K)
	for n := range f {
		out[n] = float32(f[n] / sum)
	}
	return out
}

type ltx2VRes struct {
	Convs1, Convs2 [][2]*tensor.Tensor // weight, bias
	Acts1, Acts2   []*ltx2Snake        // snake-beta activations (nil: leaky ReLU)
	dil            []int
}

// LTX2Vocoder is LTX2Vocoder (HiFi-GAN: leaky ReLU, or LTX-2.3's
// anti-aliased snake-beta), or LTX2VocoderWithBWE when bwe is set.
type LTX2Vocoder struct {
	Cfg            LTX2VocoderConfig
	ConvIn         [2]*tensor.Tensor
	Ups            [][2]*tensor.Tensor // ConvTranspose1d (in, out, k)
	Res            []*ltx2VRes
	ActOut         *ltx2Snake
	ConvOut        [2]*tensor.Tensor
	finalTanh      bool
	finalClamp     bool
	resnetsPerStep int
	bwe            *ltx2BWE
}

// ltx2BWE is LTX2VocoderWithBWE around a stage-1 vocoder: the causal
// STFT log-mel of its waveform, the bandwidth extender's residual, and a
// Hann-sinc resampled skip.
type ltx2BWE struct {
	cfg         ltx2BWEConfig
	Gen         *LTX2Vocoder
	ForwardB    *tensor.Tensor // (2·nf, 1, filter_length)
	MelBasisT   *tensor.Tensor // (nf, mels)
	resample    *tensor.Tensor // (1, 1, K) Hann-windowed sinc
	ratio       int
	pad, pl, pr int
}

// LoadLTX2Vocoder loads a vocoder folder (LTX2Vocoder or
// LTX2VocoderWithBWE) at F32 on dev.
func LoadLTX2Vocoder(dir string, dev device.Device) (*LTX2Vocoder, error) {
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
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	var keys map[string]any
	if err := json.Unmarshal(raw, &keys); err != nil {
		return nil, err
	}
	switch probe.Class {
	case "", "LTX2Vocoder":
		cfg := LTX2VocoderConfig{InChannels: 128, HiddenChannels: 1024, OutChannels: 2, ActFn: "leaky_relu", Slope: 0.1,
			AntialiasRatio: 2, AntialiasKernel: 12, OutputSampleRate: 24000}
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return nil, fmt.Errorf("ltx2 vocoder config: %w", err)
		}
		act := "tanh" // the class default when the config omits it
		if _, ok := keys["final_act_fn"]; ok {
			act = ""
			if cfg.FinalActFn != nil {
				act = *cfg.FinalActFn
			}
		}
		return loadLTX2VocoderNet(hf, "", cfg, act, dev)
	case "LTX2VocoderWithBWE":
	default:
		return nil, fmt.Errorf("ltx2 vocoder: %s is not supported (LTX2Vocoder, LTX2VocoderWithBWE)", probe.Class)
	}
	// LTX2VocoderWithBWE: the class defaults, then the config.
	f, t := false, true
	cfg := LTX2VocoderConfig{InChannels: 128, HiddenChannels: 1536, OutChannels: 2,
		UpsampleKernels: []int{11, 4, 4, 4, 4, 4}, UpsampleFactors: []int{5, 2, 2, 2, 2, 2}, ActFn: "snakebeta",
		Slope: 0.1, Antialias: true, AntialiasRatio: 2, AntialiasKernel: 12, FinalBias: &f}
	bc := ltx2BWEConfig{BWEInChannels: 128, BWEHiddenChannels: 512, BWEOutChannels: 2,
		BWEUpsampleKernels: []int{12, 11, 4, 4, 4}, BWEUpsampleFactors: []int{6, 5, 2, 2, 2}, BWEActFn: "snakebeta",
		BWESlope: 0.1, BWEAntialias: &t, BWEAntialiasRatio: 2, BWEAntialiasKernel: 12, BWEFinalBias: &f,
		FilterLength: 512, HopLength: 80, WindowLength: 512, NumMelChannels: 64, InputSampleRate: 16000,
		OutputSampleRate: 48000}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("ltx2 vocoder config: %w", err)
	}
	if err := json.Unmarshal(raw, &bc); err != nil {
		return nil, fmt.Errorf("ltx2 vocoder config: %w", err)
	}
	cfg.OutputSampleRate = bc.InputSampleRate
	finalAct := func(key string, v *string) string {
		if _, ok := keys[key]; !ok || v == nil {
			return "" // the BWE class default is None
		}
		return *v
	}
	v, err := loadLTX2VocoderNet(hf, "vocoder.", cfg, finalAct("final_act_fn", cfg.FinalActFn), dev)
	if err != nil {
		return nil, err
	}
	gcfg := LTX2VocoderConfig{InChannels: bc.BWEInChannels, HiddenChannels: bc.BWEHiddenChannels,
		OutChannels: bc.BWEOutChannels, UpsampleKernels: bc.BWEUpsampleKernels, UpsampleFactors: bc.BWEUpsampleFactors,
		ResnetKernels: bc.BWEResnetKernels, ResnetDilations: bc.BWEResnetDilations, ActFn: bc.BWEActFn,
		Slope: bc.BWESlope, Antialias: bc.BWEAntialias == nil || *bc.BWEAntialias, AntialiasRatio: bc.BWEAntialiasRatio,
		AntialiasKernel: bc.BWEAntialiasKernel, FinalBias: bc.BWEFinalBias, OutputSampleRate: bc.OutputSampleRate}
	g, err := loadLTX2VocoderNet(hf, "bwe_generator.", gcfg, finalAct("bwe_final_act_fn", bc.BWEFinalActFn), dev)
	if err != nil {
		return nil, err
	}
	if bc.OutputSampleRate%bc.InputSampleRate != 0 || bc.FilterLength != bc.WindowLength {
		return nil, fmt.Errorf("ltx2 vocoder: rates %d -> %d / filter %d, window %d not supported", bc.InputSampleRate,
			bc.OutputSampleRate, bc.FilterLength, bc.WindowLength)
	}
	w := &ltx2BWE{cfg: bc, Gen: g, ratio: bc.OutputSampleRate / bc.InputSampleRate}
	get := func(name string) (*tensor.Tensor, error) {
		t, ok := hf[name]
		if !ok {
			return nil, fmt.Errorf("ltx2 vocoder: missing tensor %q", name)
		}
		c, err := ops.Cast(t, dtype.F32)
		if err == nil {
			c, err = c.To(dev)
		}
		if err == nil {
			c, err = c.Contiguous()
		}
		return c, err
	}
	if w.ForwardB, err = get("mel_stft.stft_fn.forward_basis"); err != nil {
		return nil, err
	}
	mb, err := get("mel_stft.mel_basis")
	if err != nil {
		return nil, err
	}
	if w.MelBasisT, err = permuteContig(mb, 1, 0); err != nil {
		return nil, err
	}
	// UpSample1d(ratio, window_type="hann"): a Hann-windowed sinc of width 6
	// (rolloff 0.99), computed (not a checkpoint buffer).
	r := w.ratio
	width := int(math.Ceil(6 / 0.99))
	K := 2*width*r + 1
	filt := make([]float32, K)
	for i := range K {
		tt := float64(float32(float32(i)/float32(r)-float32(width)) * 0.99)
		tc := math.Max(-6, math.Min(6, tt))
		win := math.Pow(math.Cos(tc*math.Pi/6/2), 2)
		sinc := 1.0
		if tt != 0 {
			sinc = math.Sin(math.Pi*tt) / (math.Pi * tt)
		}
		filt[i] = float32(sinc * win * 0.99 / float64(r))
	}
	if w.resample, err = tensor.New(filt, []int{1, 1, K}, dev); err != nil {
		return nil, err
	}
	w.pad, w.pl, w.pr = width, 2*width*r, K-r
	v.bwe = w
	return v, nil
}

// loadLTX2VocoderNet loads one HiFi-GAN generator (weights under prefix).
func loadLTX2VocoderNet(hf map[string]*tensor.Tensor, prefix string, cfg LTX2VocoderConfig, finalAct string,
	dev device.Device) (*LTX2Vocoder, error) {
	snake := cfg.ActFn == "snakebeta" || cfg.ActFn == "snake"
	if !snake && (cfg.ActFn != "leaky_relu" || cfg.Antialias) {
		return nil, fmt.Errorf("ltx2 vocoder: act_fn %q (antialias %v) not supported", cfg.ActFn, cfg.Antialias)
	}
	if len(cfg.UpsampleKernels) == 0 {
		cfg.UpsampleKernels, cfg.UpsampleFactors = []int{16, 15, 8, 4, 4}, []int{6, 5, 2, 2, 2}
	}
	if len(cfg.ResnetKernels) == 0 {
		cfg.ResnetKernels, cfg.ResnetDilations = []int{3, 7, 11}, [][]int{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}}
	}
	if cfg.AntialiasRatio == 0 {
		cfg.AntialiasRatio = 2
	}
	if cfg.AntialiasKernel == 0 {
		cfg.AntialiasKernel = 12
	}
	var lerr error
	get := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, ok := hf[prefix+name]
		if !ok {
			lerr = fmt.Errorf("ltx2 vocoder: missing tensor %q", prefix+name)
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
	kaiser := func() *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, err := tensor.New(ltx2KaiserSinc(cfg.AntialiasRatio, cfg.AntialiasKernel), []int{1, 1, cfg.AntialiasKernel}, dev)
		lerr = err
		return t
	}
	// act loads a SnakeBeta at name (name.act inside AntiAliasAct1d).
	act := func(name string, antialias bool) *ltx2Snake {
		s := &ltx2Snake{ratio: cfg.AntialiasRatio}
		p := name
		if antialias {
			p = name + ".act"
			for _, f := range []struct {
				dst  **tensor.Tensor
				name string
			}{{&s.up, name + ".upsample.filter"}, {&s.down, name + ".downsample.filter"}} {
				if _, ok := hf[prefix+f.name]; ok {
					*f.dst = get(f.name)
				} else {
					*f.dst = kaiser()
				}
			}
		}
		a, b := get(p+".alpha"), get(p+".beta")
		if lerr != nil {
			return nil
		}
		host := func(t *tensor.Tensor, f func(float64) float64) *tensor.Tensor {
			c, err := t.To(device.CPU())
			if err != nil {
				lerr = err
				return nil
			}
			v := tensor.MustSlice[float32](c)
			out := make([]float32, len(v))
			for i, x := range v {
				out[i] = float32(f(float64(x)))
			}
			r, err := tensor.New(out, []int{1, len(out), 1}, dev)
			lerr = err
			return r
		}
		s.alpha = host(a, math.Exp)
		s.invBeta = host(b, func(x float64) float64 { return float64(1 / (float32(math.Exp(x)) + 1e-9)) })
		return s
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
				if snake {
					r.Acts1 = append(r.Acts1, act(fmt.Sprintf("resnets.%d.acts1.%d", idx, d), cfg.Antialias))
					r.Acts2 = append(r.Acts2, act(fmt.Sprintf("resnets.%d.acts2.%d", idx, d), cfg.Antialias))
				}
			}
			v.Res = append(v.Res, r)
		}
	}
	if snake { // always anti-aliased
		v.ActOut = act("act_out", true)
	}
	v.ConvOut = pair("conv_out", cfg.FinalBias == nil || *cfg.FinalBias)
	if lerr != nil {
		return nil, lerr
	}
	v.finalTanh, v.finalClamp = finalAct == "tanh", finalAct == "clamp"
	return v, nil
}

// SampleRate is the waveform's rate.
func (v *LTX2Vocoder) SampleRate() int {
	if v.bwe != nil {
		return v.bwe.cfg.OutputSampleRate
	}
	return v.Cfg.OutputSampleRate
}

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
// a waveform (1, out_channels, T · ∏ factors), times the BWE's rate ratio
// for LTX2VocoderWithBWE.
func (v *LTX2Vocoder) Forward(mel *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := v.generate(mel)
	if err != nil || v.bwe == nil {
		return x, err
	}
	return v.bwe.forward(x)
}

func (v *LTX2Vocoder) generate(mel *tensor.Tensor) (*tensor.Tensor, error) {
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
	snake := v.ActOut != nil
	actf := func(s *ltx2Snake, x *tensor.Tensor) (*tensor.Tensor, error) {
		if s != nil {
			return s.forward(x)
		}
		return ops.LeakyReLU(x, slope)
	}
	for i, up := range v.Ups {
		if !snake {
			if x, err = ops.LeakyReLU(x, slope); err != nil {
				return nil, err
			}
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
				var a1, a2 *ltx2Snake
				if snake {
					a1, a2 = r.Acts1[d], r.Acts2[d]
				}
				t, err := actf(a1, y)
				if err != nil {
					return nil, err
				}
				if t, err = conv1dSame(t, r.Convs1[d][0], r.Convs1[d][1], r.dil[d]); err != nil {
					return nil, err
				}
				if t, err = actf(a2, t); err != nil {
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
	if snake {
		x, err = v.ActOut.forward(x)
	} else {
		x, err = ops.LeakyReLU(x, 0.01) // act_out: nn.LeakyReLU() (slope 0.01)
	}
	if err != nil {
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

// forward is LTX2VocoderWithBWE after the stage-1 vocoder: x (1, C, N) at
// the input rate → (1, C, N · ratio).
func (w *ltx2BWE) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	C, N := x.Dim(1), x.Dim(2)
	hop := w.cfg.HopLength
	var err error
	if rem := N % hop; rem != 0 { // whole STFT frames
		if x, err = ops.Pad(x, 2, 0, hop-rem); err != nil {
			return nil, err
		}
	}
	Np := x.Dim(2)
	// Causal STFT magnitude per channel: left zero padding, the stored
	// windowed DFT basis at stride hop.
	b, err := x.Reshape(C, 1, Np)
	if err != nil {
		return nil, err
	}
	if b, err = ops.Pad(b, 2, max(0, w.cfg.WindowLength-hop), 0); err != nil {
		return nil, err
	}
	spec, err := ops.Conv1d(b, w.ForwardB, nil, hop, 0) // (C, 2·nf, frames)
	if err != nil {
		return nil, err
	}
	nf := spec.Dim(1) / 2
	re, err := narrowContig(spec, 1, 0, nf)
	if err != nil {
		return nil, err
	}
	im, err := narrowContig(spec, 1, nf, nf)
	if err != nil {
		return nil, err
	}
	if re, err = ops.Mul(re, re); err != nil {
		return nil, err
	}
	if im, err = ops.Mul(im, im); err != nil {
		return nil, err
	}
	mag, err := ops.Add(re, im)
	if err != nil {
		return nil, err
	}
	if mag, err = ops.Sqrt(mag); err != nil {
		return nil, err
	}
	frames := mag.Dim(2)
	if mag, err = permuteContig(mag, 0, 2, 1); err != nil { // (C, frames, nf)
		return nil, err
	}
	if mag, err = mag.Reshape(C*frames, nf); err != nil {
		return nil, err
	}
	mel, err := ops.MatMul(mag, w.MelBasisT) // (C·frames, mels)
	if err != nil {
		return nil, err
	}
	if mel, err = ops.Clamp(mel, 1e-5, math.Inf(1)); err != nil {
		return nil, err
	}
	if mel, err = ops.Log(mel); err != nil {
		return nil, err
	}
	if mel, err = mel.Reshape(1, C, frames, mel.Dim(1)); err != nil {
		return nil, err
	}
	res, err := w.Gen.generate(mel)
	if err != nil {
		return nil, err
	}
	skip, err := ltx2Upsample1d(x, w.resample, w.ratio, w.pad, w.pl, w.pr)
	if err != nil {
		return nil, err
	}
	y, err := ops.Add(res, skip)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Clamp(y, -1, 1); err != nil {
		return nil, err
	}
	return narrowContig(y, 2, 0, N*w.ratio)
}

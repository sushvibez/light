package models

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// GLM-4-Voice's speech decoder (zai-org/glm-4-voice-decoder, CosyVoice's
// MaskedDiffWithXvec + HiFTGenerator retrained for 12.5 Hz tokens):
// speech tokens are embedded and encoded by a conformer with block-causal
// relative-position attention, stretched to 22050 / 256 mel frames per
// second, and turned into an 80-bin mel by conditional flow matching (a 1-D
// U-Net estimator, 10 Euler steps on a cosine schedule with classifier-free
// guidance 0.7); the HiFT vocoder (F0 predictor, harmonic source, iSTFT
// HiFi-GAN) makes 22.05 kHz audio. The checkpoint is config.yaml, flow.pt
// and hift.pt; the architecture constants below are config.yaml's.

// GLM4VoiceDecoderRepo is the released decoder.
const GLM4VoiceDecoderRepo = "zai-org/glm-4-voice-decoder"

// GLM4VoiceSampleRate is the decoder's output rate.
const GLM4VoiceSampleRate = 22050

// GLM4VoiceDecoderConfig holds the decoder's sizes (config.yaml of
// glm-4-voice-decoder by default; a config.json next to the weights
// overrides it, as the tiny test model does).
type GLM4VoiceDecoderConfig struct {
	InputSize      int     `json:"input_size"`
	OutputSize     int     `json:"output_size"` // mel bins
	SpkEmbedDim    int     `json:"spk_embed_dim"`
	VocabSize      int     `json:"vocab_size"`
	InputFrameRate float64 `json:"input_frame_rate"`
	Encoder        struct {
		OutputSize     int `json:"output_size"`
		AttentionHeads int `json:"attention_heads"`
		LinearUnits    int `json:"linear_units"`
		NumBlocks      int `json:"num_blocks"`
		BlockSize      int `json:"block_size"`
	} `json:"encoder"`
	LengthRegulator struct {
		SamplingRatios []int `json:"sampling_ratios"`
	} `json:"length_regulator"`
	CFM struct {
		SigmaMin         float64 `json:"sigma_min"`
		TScheduler       string  `json:"t_scheduler"`
		InferenceCFGRate float64 `json:"inference_cfg_rate"`
		NTimesteps       int     `json:"n_timesteps"`
	} `json:"cfm"`
	Estimator struct {
		InChannels       int    `json:"in_channels"`
		OutChannels      int    `json:"out_channels"`
		Channels         []int  `json:"channels"`
		AttentionHeadDim int    `json:"attention_head_dim"`
		NBlocks          int    `json:"n_blocks"`
		NumMidBlocks     int    `json:"num_mid_blocks"`
		NumHeads         int    `json:"num_heads"`
		ActFn            string `json:"act_fn"`
	} `json:"estimator"`
	HiFT GLM4VoiceHiFTConfig `json:"hift"`
}

// GLM4VoiceHiFTConfig is the HiFTGenerator part.
type GLM4VoiceHiFTConfig struct {
	InChannels          int     `json:"in_channels"`
	BaseChannels        int     `json:"base_channels"`
	NbHarmonics         int     `json:"nb_harmonics"`
	SamplingRate        int     `json:"sampling_rate"`
	NSFAlpha            float64 `json:"nsf_alpha"`
	NSFSigma            float64 `json:"nsf_sigma"`
	NSFVoicedThreshold  float64 `json:"nsf_voiced_threshold"`
	UpsampleRates       []int   `json:"upsample_rates"`
	UpsampleKernelSizes []int   `json:"upsample_kernel_sizes"`
	ISTFT               struct {
		NFFT   int `json:"n_fft"`
		HopLen int `json:"hop_len"`
	} `json:"istft_params"`
	ResblockKernelSizes       []int   `json:"resblock_kernel_sizes"`
	ResblockDilationSizes     [][]int `json:"resblock_dilation_sizes"`
	SourceResblockKernelSizes []int   `json:"source_resblock_kernel_sizes"`
	SourceResblockDilations   [][]int `json:"source_resblock_dilation_sizes"`
	LReLUSlope                float64 `json:"lrelu_slope"`
	AudioLimit                float64 `json:"audio_limit"`
	F0CondChannels            int     `json:"f0_cond_channels"`
}

// DefaultGLM4VoiceDecoderConfig is glm-4-voice-decoder's config.yaml.
func DefaultGLM4VoiceDecoderConfig() GLM4VoiceDecoderConfig {
	var c GLM4VoiceDecoderConfig
	c.InputSize, c.OutputSize, c.SpkEmbedDim, c.VocabSize, c.InputFrameRate = 512, 80, 192, 16384, 12.5
	c.Encoder.OutputSize, c.Encoder.AttentionHeads, c.Encoder.LinearUnits, c.Encoder.NumBlocks, c.Encoder.BlockSize = 512, 8, 2048, 6, 10
	c.LengthRegulator.SamplingRatios = []int{1, 1, 1, 1}
	c.CFM.SigmaMin, c.CFM.TScheduler, c.CFM.InferenceCFGRate, c.CFM.NTimesteps = 1e-6, "cosine", 0.7, 10
	e := &c.Estimator
	e.InChannels, e.OutChannels, e.Channels, e.AttentionHeadDim = 320, 80, []int{256, 256}, 64
	e.NBlocks, e.NumMidBlocks, e.NumHeads, e.ActFn = 4, 12, 8, "gelu"
	h := &c.HiFT
	h.InChannels, h.BaseChannels, h.NbHarmonics, h.SamplingRate = 80, 512, 8, 22050
	h.NSFAlpha, h.NSFSigma, h.NSFVoicedThreshold = 0.1, 0.003, 10
	h.UpsampleRates, h.UpsampleKernelSizes = []int{8, 8}, []int{16, 16}
	h.ISTFT.NFFT, h.ISTFT.HopLen = 16, 4
	h.ResblockKernelSizes = []int{3, 7, 11}
	h.ResblockDilationSizes = [][]int{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}}
	h.SourceResblockKernelSizes = []int{7, 11}
	h.SourceResblockDilations = [][]int{{1, 3, 5}, {1, 3, 5}}
	h.LReLUSlope, h.AudioLimit, h.F0CondChannels = 0.1, 0.99, 512
	return c
}

// GLM4VoiceDecoder turns speech tokens into 22.05 kHz audio.
type GLM4VoiceDecoder struct {
	Cfg  GLM4VoiceDecoderConfig
	Flow *GLM4VoiceFlow
	HiFT *GLM4VoiceHiFT
}

// LoadGLM4VoiceDecoder loads a glm-4-voice-decoder repo or folder
// (flow.pt, hift.pt; config.json optional) at F32.
func LoadGLM4VoiceDecoder(repo string, dev device.Device) (*GLM4VoiceDecoder, error) {
	cfg := DefaultGLM4VoiceDecoderConfig()
	if p, err := hub.Download(repo, "main", "config.json"); err == nil {
		raw, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return nil, fmt.Errorf("glm4-voice decoder config: %w", err)
		}
	}
	open := func(name string) (*pth.File, error) {
		p, err := hub.Download(repo, "main", name)
		if err != nil {
			return nil, err
		}
		return pth.Open(p, "")
	}
	ff, err := open("flow.pt")
	if err != nil {
		return nil, err
	}
	defer ff.Close()
	flow, err := loadGLM4VoiceFlow(cfg, &kokoroLoader{pf: ff, dev: dev})
	if err != nil {
		return nil, fmt.Errorf("flow.pt: %w", err)
	}
	hf, err := open("hift.pt")
	if err != nil {
		return nil, err
	}
	defer hf.Close()
	hift, err := loadGLM4VoiceHiFT(cfg.HiFT, &kokoroLoader{pf: hf, dev: dev})
	if err != nil {
		return nil, fmt.Errorf("hift.pt: %w", err)
	}
	return &GLM4VoiceDecoder{Cfg: cfg, Flow: flow, HiFT: hift}, nil
}

// ---------------------------------------------------------------------------
// Flow: token encoder, length regulator, conditional flow matching

// GLM4VoiceFlow is MaskedDiffWithXvec at inference (batch 1, no padding).
type GLM4VoiceFlow struct {
	Cfg GLM4VoiceDecoderConfig
	dev device.Device

	embed      []float32 // (vocab, input_size), rows gathered on the host
	spkW, spkB []float32 // spk_embed_affine_layer (out, spk), (out)

	inLin     *kLinear
	inLN      *kLN
	layers    []*glm4vRelBlock
	afterNorm *kLN
	encProj   *kLinear
	lrConvs   []*kConv
	lrNorms   [][2]*tensor.Tensor
	lrOut     *kLinear // the 1x1 convolution
	est       *glm4vEstimator
	pePos     map[int]*tensor.Tensor // (2T-1, D) relative encodings per length
}

type glm4vRelBlock struct {
	normMHA, normFF *kLN
	q, k, v, out    *kLinear
	pos             *kLinear
	biasU, biasV    *tensor.Tensor // (H, 1, dk)
	w1, w2          *kLinear
}

func loadGLM4VoiceFlow(cfg GLM4VoiceDecoderConfig, l *kokoroLoader) (*GLM4VoiceFlow, error) {
	f := &GLM4VoiceFlow{Cfg: cfg, dev: l.dev, pePos: map[int]*tensor.Tensor{}}
	var err error
	var d []int
	if f.embed, d, err = l.host("input_embedding.weight"); err != nil {
		return nil, err
	}
	if len(d) != 2 || d[0] != cfg.VocabSize || d[1] != cfg.InputSize {
		return nil, fmt.Errorf("input_embedding %v, want (%d, %d)", d, cfg.VocabSize, cfg.InputSize)
	}
	if f.spkW, _, err = l.host("spk_embed_affine_layer.weight"); err != nil {
		return nil, err
	}
	if f.spkB, _, err = l.host("spk_embed_affine_layer.bias"); err != nil {
		return nil, err
	}
	if f.inLin, err = l.linear("encoder.embed.out.0."); err != nil {
		return nil, err
	}
	if f.inLN, err = l.ln("encoder.embed.out.1.", "weight", "bias", 1e-5); err != nil {
		return nil, err
	}
	H := cfg.Encoder.AttentionHeads
	D := cfg.Encoder.OutputSize
	for i := range cfg.Encoder.NumBlocks {
		p := "encoder.encoders." + strconv.Itoa(i) + "."
		b := &glm4vRelBlock{}
		for _, e := range []struct {
			dst  **kLinear
			name string
		}{{&b.q, "self_attn.linear_q."}, {&b.k, "self_attn.linear_k."}, {&b.v, "self_attn.linear_v."},
			{&b.out, "self_attn.linear_out."}, {&b.pos, "self_attn.linear_pos."},
			{&b.w1, "feed_forward.w_1."}, {&b.w2, "feed_forward.w_2."}} {
			if *e.dst, err = l.linear(p + e.name); err != nil {
				return nil, err
			}
		}
		if b.normMHA, err = l.ln(p+"norm_mha.", "weight", "bias", 1e-5); err != nil {
			return nil, err
		}
		if b.normFF, err = l.ln(p+"norm_ff.", "weight", "bias", 1e-5); err != nil {
			return nil, err
		}
		for _, e := range []struct {
			dst  **tensor.Tensor
			name string
		}{{&b.biasU, "self_attn.pos_bias_u"}, {&b.biasV, "self_attn.pos_bias_v"}} {
			v, _, err := l.host(p + e.name)
			if err != nil {
				return nil, err
			}
			if *e.dst, err = l.up(v, H, 1, D/H); err != nil {
				return nil, err
			}
		}
		f.layers = append(f.layers, b)
	}
	if f.afterNorm, err = l.ln("encoder.after_norm.", "weight", "bias", 1e-5); err != nil {
		return nil, err
	}
	if f.encProj, err = l.linear("encoder_proj."); err != nil {
		return nil, err
	}
	for i := range cfg.LengthRegulator.SamplingRatios {
		p := "length_regulator.model." + strconv.Itoa(3*i) + "."
		c, err := l.conv(p, 1, 1, 1)
		if err != nil {
			return nil, err
		}
		g, err := l.tensor("length_regulator.model." + strconv.Itoa(3*i+1) + ".weight")
		if err != nil {
			return nil, err
		}
		b, err := l.tensor("length_regulator.model." + strconv.Itoa(3*i+1) + ".bias")
		if err != nil {
			return nil, err
		}
		f.lrConvs = append(f.lrConvs, c)
		f.lrNorms = append(f.lrNorms, [2]*tensor.Tensor{g, b})
	}
	if f.lrOut, err = l.glm4vConv1x1("length_regulator.model." + strconv.Itoa(3*len(cfg.LengthRegulator.SamplingRatios)) + "."); err != nil {
		return nil, err
	}
	if f.est, err = loadGLM4VoiceEstimator(cfg, l); err != nil {
		return nil, err
	}
	return f, nil
}

// glm4vConv1x1 loads a kernel-1 Conv1d as a linear map over channels.
func (l *kokoroLoader) glm4vConv1x1(p string) (*kLinear, error) {
	w, d, err := l.weight(p)
	if err != nil {
		return nil, err
	}
	if len(d) != 3 || d[2] != 1 {
		return nil, fmt.Errorf("%sweight: %v is not a 1x1 convolution", p, d)
	}
	out, in := d[0], d[1]
	wt := make([]float32, len(w))
	for o := range out {
		for i := range in {
			wt[i*out+o] = w[o*in+i]
		}
	}
	lin := &kLinear{}
	if lin.wt, err = l.up(wt, in, out); err != nil {
		return nil, err
	}
	if l.has(p + "bias") {
		if lin.b, err = l.tensor(p + "bias"); err != nil {
			return nil, err
		}
	}
	return lin, nil
}

// glm4vChannelsLinear applies a channel map to (1, C, L): (L, C) rows through
// the linear, back to (1, C', L).
func glm4vChannelsLinear(lin *kLinear, x *tensor.Tensor) (*tensor.Tensor, error) {
	t, err := transposeC(x) // (1, L, C)
	if err != nil {
		return nil, err
	}
	if t, err = lin.forward(t); err != nil {
		return nil, err
	}
	return transposeC(t)
}

// glm4vGroupNorm1d is GroupNorm over (1, C, L).
func glm4vGroupNorm1d(x, g, b *tensor.Tensor, groups int) (*tensor.Tensor, error) {
	x, err := contig(x)
	if err != nil {
		return nil, err
	}
	C, L := x.Dim(1), x.Dim(2)
	x4, err := x.Reshape(1, C, 1, L)
	if err != nil {
		return nil, err
	}
	y, err := ops.GroupNorm(x4, g, b, groups, 1e-5)
	if err != nil {
		return nil, err
	}
	return y.Reshape(1, C, L)
}

// FeatLen is the number of mel frames for n tokens:
// int(n / input_frame_rate * 22050 / 256) in float32 as flow.inference.
func (f *GLM4VoiceFlow) FeatLen(n int) int {
	v := float32(n) / float32(f.Cfg.InputFrameRate)
	v *= 22050
	v /= 256
	return int(v)
}

// relPosEncoding is EspnetRelPositionalEncoding's (2T-1, D) slice for
// length T: relative positions T-1 … -(T-1), sin / cos interleaved.
func (f *GLM4VoiceFlow) relPosEncoding(T int) (*tensor.Tensor, error) {
	if pe, ok := f.pePos[T]; ok {
		return pe, nil
	}
	D := f.Cfg.Encoder.OutputSize
	div := make([]float32, D/2)
	c := float32(-(math.Log(10000.0) / float64(D)))
	for i := range div {
		div[i] = float32(math.Exp(float64(float32(2*i) * c)))
	}
	pe := make([]float32, (2*T-1)*D)
	for r := 0; r < 2*T-1; r++ {
		rel := T - 1 - r // positive (keys to the left) first
		a := float32(rel)
		sign := float32(1)
		if rel < 0 {
			a, sign = -a, -1
		}
		for i, dv := range div {
			arg := a * dv
			pe[r*D+2*i] = sign * float32(math.Sin(float64(arg)))
			pe[r*D+2*i+1] = float32(math.Cos(float64(arg)))
		}
	}
	t, err := tensor.New(pe, []int{2*T - 1, D}, f.dev)
	if err != nil {
		return nil, err
	}
	f.pePos[T] = t
	return t, nil
}

// glm4vHeads reshapes (T, H·dk) to contiguous (H, T, dk).
func glm4vHeads(x *tensor.Tensor, H int) (*tensor.Tensor, error) {
	T, HD := x.Dim(0), x.Dim(1)
	x, err := x.Reshape(T, H, HD/H)
	if err != nil {
		return nil, err
	}
	if x, err = x.Permute(1, 0, 2); err != nil {
		return nil, err
	}
	return x.Contiguous()
}

// glm4vUnheads is heads' inverse: (H, T, dk) to (T, H·dk).
func glm4vUnheads(x *tensor.Tensor) (*tensor.Tensor, error) {
	H, T, dk := x.Dim(0), x.Dim(1), x.Dim(2)
	x, err := x.Permute(1, 0, 2)
	if err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return x.Reshape(T, H*dk)
}

// glm4vRelShift is RelPositionMultiHeadedAttention.rel_shift: (H, T, 2T-1)
// scores against relative positions T-1 … -(T-1) to (H, T, T) with
// out[i, j] = x[i, T-1-i+j].
func glm4vRelShift(x *tensor.Tensor) (*tensor.Tensor, error) {
	H, T := x.Dim(0), x.Dim(1)
	x, err := ops.Pad(x, 2, 1, 0) // (H, T, 2T)
	if err != nil {
		return nil, err
	}
	if x, err = x.Reshape(H, 2*T, T); err != nil {
		return nil, err
	}
	if x, err = x.Narrow(1, 1, 2*T-1); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	if x, err = x.Reshape(H, T, 2*T-1); err != nil {
		return nil, err
	}
	if x, err = x.Narrow(2, 0, T); err != nil {
		return nil, err
	}
	return x.Contiguous()
}

// glm4vBlockMask is create_grid_mask(T, bs, fill_triangle=True) as an additive
// (T, T) mask: query i sees keys j ≤ i and its own block of bs.
func glm4vBlockMask(T, bs int, dev device.Device) (*tensor.Tensor, error) {
	negInf := float32(math.Inf(-1))
	data := make([]float32, T*T)
	for i := range T {
		for j := i + 1; j < T; j++ {
			if j/bs != i/bs {
				data[i*T+j] = negInf
			}
		}
	}
	return tensor.New(data, []int{T, T}, dev)
}

func (b *glm4vRelBlock) forward(x, pe, mask *tensor.Tensor, H int) (*tensor.Tensor, error) {
	T, D := x.Dim(0), x.Dim(1)
	dk := D / H
	h, err := b.normMHA.forward(x)
	if err != nil {
		return nil, err
	}
	q, err := b.q.forward(h)
	if err != nil {
		return nil, err
	}
	k, err := b.k.forward(h)
	if err != nil {
		return nil, err
	}
	v, err := b.v.forward(h)
	if err != nil {
		return nil, err
	}
	p, err := b.pos.forward(pe) // (2T-1, D)
	if err != nil {
		return nil, err
	}
	if q, err = glm4vHeads(q, H); err != nil {
		return nil, err
	}
	if k, err = glm4vHeads(k, H); err != nil {
		return nil, err
	}
	if v, err = glm4vHeads(v, H); err != nil {
		return nil, err
	}
	if p, err = glm4vHeads(p, H); err != nil {
		return nil, err
	}
	qu, err := ops.Add(q, b.biasU)
	if err != nil {
		return nil, err
	}
	qv, err := ops.Add(q, b.biasV)
	if err != nil {
		return nil, err
	}
	kT, err := transposeC(k)
	if err != nil {
		return nil, err
	}
	ac, err := ops.MatMul(qu, kT) // (H, T, T)
	if err != nil {
		return nil, err
	}
	pT, err := transposeC(p)
	if err != nil {
		return nil, err
	}
	bd, err := ops.MatMul(qv, pT) // (H, T, 2T-1)
	if err != nil {
		return nil, err
	}
	if bd, err = glm4vRelShift(bd); err != nil {
		return nil, err
	}
	s, err := ops.Add(ac, bd)
	if err != nil {
		return nil, err
	}
	if s, err = ops.Affine(s, 1/math.Sqrt(float64(dk)), 0); err != nil {
		return nil, err
	}
	if s, err = ops.Add(s, mask); err != nil {
		return nil, err
	}
	if s, err = ops.Softmax(s, -1); err != nil {
		return nil, err
	}
	o, err := ops.MatMul(s, v)
	if err != nil {
		return nil, err
	}
	if o, err = glm4vUnheads(o); err != nil {
		return nil, err
	}
	if o, err = b.out.forward(o); err != nil {
		return nil, err
	}
	_ = T
	if x, err = ops.Add(x, o); err != nil {
		return nil, err
	}
	if h, err = b.normFF.forward(x); err != nil {
		return nil, err
	}
	if h, err = b.w1.forward(h); err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	if h, err = b.w2.forward(h); err != nil {
		return nil, err
	}
	return ops.Add(x, h)
}

// encode embeds and encodes the tokens and maps them to mel frames:
// mu, (1, mels, frames).
func (f *GLM4VoiceFlow) encode(tokens []int, frames int) (*tensor.Tensor, error) {
	cfg := f.Cfg
	T := len(tokens)
	In := cfg.InputSize
	emb := make([]float32, T*In)
	for i, t := range tokens {
		if t < 0 {
			t = 0
		}
		if t >= cfg.VocabSize {
			return nil, fmt.Errorf("glm4-voice flow: token %d outside the %d codes", t, cfg.VocabSize)
		}
		copy(emb[i*In:(i+1)*In], f.embed[t*In:(t+1)*In])
	}
	x, err := tensor.New(emb, []int{T, In}, f.dev)
	if err != nil {
		return nil, err
	}
	if x, err = f.inLin.forward(x); err != nil {
		return nil, err
	}
	if x, err = f.inLN.forward(x); err != nil {
		return nil, err
	}
	D := cfg.Encoder.OutputSize
	if x, err = ops.Affine(x, float64(float32(math.Sqrt(float64(D)))), 0); err != nil {
		return nil, err
	}
	pe, err := f.relPosEncoding(T)
	if err != nil {
		return nil, err
	}
	mask, err := glm4vBlockMask(T, cfg.Encoder.BlockSize, f.dev)
	if err != nil {
		return nil, err
	}
	for _, b := range f.layers {
		if x, err = b.forward(x, pe, mask, cfg.Encoder.AttentionHeads); err != nil {
			return nil, err
		}
	}
	if x, err = f.afterNorm.forward(x); err != nil {
		return nil, err
	}
	if x, err = f.encProj.forward(x); err != nil { // (T, mels)
		return nil, err
	}
	// Nearest interpolation from T tokens to the frames (float32 scale, as
	// torch's upsample_nearest1d).
	hv, err := kHost(x)
	if err != nil {
		return nil, err
	}
	M := cfg.OutputSize
	up := make([]float32, M*frames)
	scale := float32(T) / float32(frames)
	for j := range frames {
		src := min(int(math.Floor(float64(float32(j)*scale))), T-1)
		if frames == T {
			src = j
		}
		for c := range M {
			up[c*frames+j] = hv[src*M+c]
		}
	}
	y, err := tensor.New(up, []int{1, M, frames}, f.dev)
	if err != nil {
		return nil, err
	}
	for i, c := range f.lrConvs {
		if y, err = c.forward(y); err != nil {
			return nil, err
		}
		if y, err = glm4vGroupNorm1d(y, f.lrNorms[i][0], f.lrNorms[i][1], 1); err != nil {
			return nil, err
		}
		if y, err = ops.Mish(y); err != nil {
			return nil, err
		}
	}
	return glm4vChannelsLinear(f.lrOut, y)
}

// GLM4VoiceFlowInput is one flow.inference call.
type GLM4VoiceFlowInput struct {
	Tokens       []int
	PromptTokens []int     // earlier tokens of the same reply (streaming), or nil
	PromptMel    []float32 // their mel, (mels × len(PromptMel)/mels) row-major, or nil
	Embedding    []float32 // speaker x-vector (spk_embed_dim), nil = zeros as GLM-4-Voice uses
	// Noise is the initial sample, (mels × frames) for all frames
	// (prompt included); nil draws it from Seed.
	Noise []float32
	Seed  uint64
}

// Mel runs flow.inference and returns the (mels × frames) mel of Tokens
// (the prompt's frames cropped) and its frame count.
func (f *GLM4VoiceFlow) Mel(in GLM4VoiceFlowInput) ([]float32, int, error) {
	cfg := f.Cfg
	M := cfg.OutputSize
	tokens := append(append([]int{}, in.PromptTokens...), in.Tokens...)
	if len(tokens) == 0 {
		return nil, 0, errors.New("glm4-voice flow: no tokens")
	}
	N := f.FeatLen(len(tokens))
	if N < 1 {
		return nil, 0, fmt.Errorf("glm4-voice flow: %d tokens make no mel frame", len(tokens))
	}
	pf := len(in.PromptMel) / M
	if pf > N {
		return nil, 0, fmt.Errorf("glm4-voice flow: prompt mel has %d frames, the tokens only %d", pf, N)
	}
	mu, err := f.encode(tokens, N)
	if err != nil {
		return nil, 0, err
	}
	// spks = spk_embed_affine_layer(F.normalize(embedding)).
	S := cfg.SpkEmbedDim
	emb := make([]float32, S)
	copy(emb, in.Embedding)
	var nrm float64
	for _, v := range emb {
		nrm += float64(v) * float64(v)
	}
	nrm = math.Max(math.Sqrt(nrm), 1e-12)
	spk := make([]float32, M)
	for o := range M {
		acc := f.spkB[o]
		for i := range S {
			acc += f.spkW[o*S+i] * float32(float64(emb[i])/nrm)
		}
		spk[o] = acc
	}
	spkT := make([]float32, M*N)
	cond := make([]float32, M*N)
	for c := range M {
		for t := range N {
			spkT[c*N+t] = spk[c]
		}
		for t := range pf {
			cond[c*N+t] = in.PromptMel[c*pf+t]
		}
	}
	spks, err := tensor.New(spkT, []int{1, M, N}, f.dev)
	if err != nil {
		return nil, 0, err
	}
	cnd, err := tensor.New(cond, []int{1, M, N}, f.dev)
	if err != nil {
		return nil, 0, err
	}
	noise := in.Noise
	if noise == nil {
		noise = glm4vNoise(M*N, in.Seed)
	}
	if len(noise) != M*N {
		return nil, 0, fmt.Errorf("glm4-voice flow: noise has %d values, want %d × %d", len(noise), M, N)
	}
	x, err := tensor.New(noise, []int{1, M, N}, f.dev)
	if err != nil {
		return nil, 0, err
	}
	out, err := f.solve(x, mu, spks, cnd)
	if err != nil {
		return nil, 0, err
	}
	mel, err := kHost(out)
	if err != nil {
		return nil, 0, err
	}
	if pf == 0 {
		return mel, N, nil
	}
	n := N - pf
	crop := make([]float32, M*n)
	for c := range M {
		copy(crop[c*n:(c+1)*n], mel[c*N+pf:(c+1)*N])
	}
	return crop, n, nil
}

// solve is ConditionalCFM.forward's Euler loop over the cosine schedule
// with classifier-free guidance, in float32 as the reference steps t.
func (f *GLM4VoiceFlow) solve(x, mu, spks, cond *tensor.Tensor) (*tensor.Tensor, error) {
	c := f.Cfg.CFM
	n := c.NTimesteps
	// torch.linspace(0, 1, n+1) in float32 (from both ends), then
	// 1 - cos(t · 0.5 · π).
	span := make([]float32, n+1)
	step := float32(1) / float32(n)
	for i := range span {
		v := step * float32(i)
		if i >= (n+1)/2 {
			v = 1 - step*float32(n-i)
		}
		if c.TScheduler == "cosine" {
			v = 1 - float32(math.Cos(float64(v*0.5*float32(math.Pi))))
		}
		span[i] = v
	}
	zeros, err := tensor.Zeros(mu.DType(), mu.Shape().Dims(), f.dev)
	if err != nil {
		return nil, err
	}
	r := c.InferenceCFGRate
	t, dt := span[0], span[1]-span[0]
	for step := 1; step <= n; step++ {
		v, err := f.est.forward(x, mu, t, spks, cond)
		if err != nil {
			return nil, err
		}
		if r > 0 {
			vu, err := f.est.forward(x, zeros, t, zeros, zeros)
			if err != nil {
				return nil, err
			}
			if v, err = ops.Affine(v, float64(float32(1+r)), 0); err != nil {
				return nil, err
			}
			if vu, err = ops.Affine(vu, float64(float32(r)), 0); err != nil {
				return nil, err
			}
			if v, err = ops.Sub(v, vu); err != nil {
				return nil, err
			}
		}
		if v, err = ops.Affine(v, float64(dt), 0); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, v); err != nil {
			return nil, err
		}
		t += dt
		if step < n {
			dt = span[step+1] - t
		}
	}
	return x, nil
}

// ---------------------------------------------------------------------------
// The CFM estimator: Matcha's 1-D U-Net with transformer blocks

type glm4vResnet struct {
	mlp    *kLinear // Mish then Linear(time, out)
	c1, c2 *kConv
	n1, n2 [2]*tensor.Tensor
	res    *kLinear
}

type glm4vTransformer struct {
	norm1, norm3 *kLN
	q, k, v, o   *kLinear
	ff1, ff2     *kLinear
	heads        int
}

type glm4vLevel struct {
	res    *glm4vResnet
	blocks []*glm4vTransformer
	conv   *kConv  // downsample (stride 2) / last conv
	convT  *kConvT // upsample (transposed)
}

type glm4vEstimator struct {
	inCh      int
	t1, t2    *kLinear
	down, mid []*glm4vLevel
	up        []*glm4vLevel
	final     *kConv
	finalNorm [2]*tensor.Tensor
	finalProj *kLinear
	dev       device.Device
}

func loadGLM4VoiceEstimator(cfg GLM4VoiceDecoderConfig, l *kokoroLoader) (*glm4vEstimator, error) {
	ec := cfg.Estimator
	if ec.ActFn != "gelu" {
		return nil, fmt.Errorf("estimator act_fn %q not supported", ec.ActFn)
	}
	const p = "decoder.estimator."
	e := &glm4vEstimator{inCh: ec.InChannels, dev: l.dev}
	var err error
	if e.t1, err = l.linear(p + "time_mlp.linear_1."); err != nil {
		return nil, err
	}
	if e.t2, err = l.linear(p + "time_mlp.linear_2."); err != nil {
		return nil, err
	}
	gn := func(name string) ([2]*tensor.Tensor, error) {
		g, err := l.tensor(name + "weight")
		if err != nil {
			return [2]*tensor.Tensor{}, err
		}
		b, err := l.tensor(name + "bias")
		return [2]*tensor.Tensor{g, b}, err
	}
	resnet := func(q string) (*glm4vResnet, error) {
		r := &glm4vResnet{}
		var err error
		if r.mlp, err = l.linear(q + "mlp.1."); err != nil {
			return nil, err
		}
		if r.c1, err = l.conv(q+"block1.block.0.", 1, 1, 1); err != nil {
			return nil, err
		}
		if r.n1, err = gn(q + "block1.block.1."); err != nil {
			return nil, err
		}
		if r.c2, err = l.conv(q+"block2.block.0.", 1, 1, 1); err != nil {
			return nil, err
		}
		if r.n2, err = gn(q + "block2.block.1."); err != nil {
			return nil, err
		}
		if r.res, err = l.glm4vConv1x1(q + "res_conv."); err != nil {
			return nil, err
		}
		return r, nil
	}
	blocks := func(q string) ([]*glm4vTransformer, error) {
		var out []*glm4vTransformer
		for i := range ec.NBlocks {
			b := &glm4vTransformer{heads: ec.NumHeads}
			s := q + strconv.Itoa(i) + "."
			var err error
			if b.norm1, err = l.ln(s+"norm1.", "weight", "bias", 1e-5); err != nil {
				return nil, err
			}
			if b.norm3, err = l.ln(s+"norm3.", "weight", "bias", 1e-5); err != nil {
				return nil, err
			}
			for _, e := range []struct {
				dst  **kLinear
				name string
			}{{&b.q, "attn1.to_q."}, {&b.k, "attn1.to_k."}, {&b.v, "attn1.to_v."}, {&b.o, "attn1.to_out.0."},
				{&b.ff1, "ff.net.0.proj."}, {&b.ff2, "ff.net.2."}} {
				if *e.dst, err = l.linear(s + e.name); err != nil {
					return nil, err
				}
			}
			out = append(out, b)
		}
		return out, nil
	}
	nCh := len(ec.Channels)
	for i := range nCh {
		q := p + "down_blocks." + strconv.Itoa(i) + "."
		lv := &glm4vLevel{}
		if lv.res, err = resnet(q + "0."); err != nil {
			return nil, err
		}
		if lv.blocks, err = blocks(q + "1."); err != nil {
			return nil, err
		}
		if i < nCh-1 {
			lv.conv, err = l.conv(q+"2.conv.", 2, 1, 1)
		} else {
			lv.conv, err = l.conv(q+"2.", 1, 1, 1)
		}
		if err != nil {
			return nil, err
		}
		e.down = append(e.down, lv)
	}
	for i := range ec.NumMidBlocks {
		q := p + "mid_blocks." + strconv.Itoa(i) + "."
		lv := &glm4vLevel{}
		if lv.res, err = resnet(q + "0."); err != nil {
			return nil, err
		}
		if lv.blocks, err = blocks(q + "1."); err != nil {
			return nil, err
		}
		e.mid = append(e.mid, lv)
	}
	for i := range nCh {
		q := p + "up_blocks." + strconv.Itoa(i) + "."
		lv := &glm4vLevel{}
		if lv.res, err = resnet(q + "0."); err != nil {
			return nil, err
		}
		if lv.blocks, err = blocks(q + "1."); err != nil {
			return nil, err
		}
		if i < nCh-1 {
			lv.convT, err = l.convT(q+"2.conv.", 2, 1, 0)
		} else {
			lv.conv, err = l.conv(q+"2.", 1, 1, 1)
		}
		if err != nil {
			return nil, err
		}
		e.up = append(e.up, lv)
	}
	if e.final, err = l.conv(p+"final_block.block.0.", 1, 1, 1); err != nil {
		return nil, err
	}
	if e.finalNorm, err = gn(p + "final_block.block.1."); err != nil {
		return nil, err
	}
	if e.finalProj, err = l.glm4vConv1x1(p + "final_proj."); err != nil {
		return nil, err
	}
	return e, nil
}

// timeEmbedding is SinusoidalPosEmb(in_channels)(t) in float32.
func (e *glm4vEstimator) timeEmbedding(t float32) []float32 {
	half := e.inCh / 2
	c := float32(math.Log(10000) / float64(half-1))
	out := make([]float32, e.inCh)
	st := 1000 * t
	for i := range half {
		w := float32(math.Exp(float64(float32(i) * -c)))
		a := float64(st * w)
		out[i] = float32(math.Sin(a))
		out[half+i] = float32(math.Cos(a))
	}
	return out
}

// glm4vBlock1d is Block1D without the mask: Mish(GroupNorm(conv(x))).
func glm4vBlock1d(c *kConv, n [2]*tensor.Tensor, x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := c.forward(x)
	if err != nil {
		return nil, err
	}
	if y, err = glm4vGroupNorm1d(y, n[0], n[1], 8); err != nil {
		return nil, err
	}
	return ops.Mish(y)
}

func (r *glm4vResnet) forward(x, temb *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := glm4vBlock1d(r.c1, r.n1, x)
	if err != nil {
		return nil, err
	}
	tm, err := ops.Mish(temb)
	if err != nil {
		return nil, err
	}
	if tm, err = r.mlp.forward(tm); err != nil { // (1, out)
		return nil, err
	}
	if tm, err = tm.Reshape(1, tm.Dim(1), 1); err != nil {
		return nil, err
	}
	if h, err = ops.Add(h, tm); err != nil {
		return nil, err
	}
	if h, err = glm4vBlock1d(r.c2, r.n2, h); err != nil {
		return nil, err
	}
	res, err := glm4vChannelsLinear(r.res, x)
	if err != nil {
		return nil, err
	}
	return ops.Add(h, res)
}

func (b *glm4vTransformer) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := b.norm1.forward(x)
	if err != nil {
		return nil, err
	}
	q, err := b.q.forward(h)
	if err != nil {
		return nil, err
	}
	k, err := b.k.forward(h)
	if err != nil {
		return nil, err
	}
	v, err := b.v.forward(h)
	if err != nil {
		return nil, err
	}
	dk := q.Dim(1) / b.heads
	if q, err = glm4vHeads(q, b.heads); err != nil {
		return nil, err
	}
	if k, err = glm4vHeads(k, b.heads); err != nil {
		return nil, err
	}
	if v, err = glm4vHeads(v, b.heads); err != nil {
		return nil, err
	}
	kT, err := transposeC(k)
	if err != nil {
		return nil, err
	}
	s, err := ops.MatMul(q, kT)
	if err != nil {
		return nil, err
	}
	if s, err = ops.Affine(s, 1/math.Sqrt(float64(dk)), 0); err != nil {
		return nil, err
	}
	if s, err = ops.Softmax(s, -1); err != nil {
		return nil, err
	}
	o, err := ops.MatMul(s, v)
	if err != nil {
		return nil, err
	}
	if o, err = glm4vUnheads(o); err != nil {
		return nil, err
	}
	if o, err = b.o.forward(o); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, o); err != nil {
		return nil, err
	}
	if h, err = b.norm3.forward(x); err != nil {
		return nil, err
	}
	if h, err = b.ff1.forward(h); err != nil {
		return nil, err
	}
	if h, err = ops.GeluErf(h); err != nil {
		return nil, err
	}
	if h, err = b.ff2.forward(h); err != nil {
		return nil, err
	}
	return ops.Add(x, h)
}

// level runs a resnet and the transformer blocks over (1, C, L).
func (lv *glm4vLevel) run(x, temb *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := lv.res.forward(x, temb)
	if err != nil {
		return nil, err
	}
	if len(lv.blocks) == 0 {
		return x, nil
	}
	C, L := x.Dim(1), x.Dim(2)
	h, err := transposeC(x) // (1, L, C)
	if err != nil {
		return nil, err
	}
	if h, err = h.Reshape(L, C); err != nil {
		return nil, err
	}
	for _, b := range lv.blocks {
		if h, err = b.forward(h); err != nil {
			return nil, err
		}
	}
	if h, err = h.Reshape(1, L, C); err != nil {
		return nil, err
	}
	return transposeC(h)
}

// forward is ConditionalDecoder.forward without padding (every mask 1;
// the attention masks the reference adds are all ones, a constant shift
// of the scores).
func (e *glm4vEstimator) forward(x, mu *tensor.Tensor, t float32, spks, cond *tensor.Tensor) (*tensor.Tensor, error) {
	te, err := tensor.New(e.timeEmbedding(t), []int{1, e.inCh}, e.dev)
	if err != nil {
		return nil, err
	}
	if te, err = e.t1.forward(te); err != nil {
		return nil, err
	}
	if te, err = ops.SiLU(te); err != nil {
		return nil, err
	}
	if te, err = e.t2.forward(te); err != nil {
		return nil, err
	}
	h, err := ops.Concat([]*tensor.Tensor{x, mu, spks, cond}, 1)
	if err != nil {
		return nil, err
	}
	var skips []*tensor.Tensor
	for _, lv := range e.down {
		if h, err = lv.run(h, te); err != nil {
			return nil, err
		}
		skips = append(skips, h)
		if h, err = lv.conv.forward(h); err != nil {
			return nil, err
		}
	}
	for _, lv := range e.mid {
		if h, err = lv.run(h, te); err != nil {
			return nil, err
		}
	}
	for _, lv := range e.up {
		skip := skips[len(skips)-1]
		skips = skips[:len(skips)-1]
		if h.Dim(2) != skip.Dim(2) {
			if h, err = h.Narrow(2, 0, skip.Dim(2)); err != nil {
				return nil, err
			}
			if h, err = h.Contiguous(); err != nil {
				return nil, err
			}
		}
		if h, err = ops.Concat([]*tensor.Tensor{h, skip}, 1); err != nil {
			return nil, err
		}
		if h, err = lv.run(h, te); err != nil {
			return nil, err
		}
		if lv.convT != nil {
			h, err = lv.convT.forward(h)
		} else {
			h, err = lv.conv.forward(h)
		}
		if err != nil {
			return nil, err
		}
	}
	if h, err = glm4vBlock1d(e.final, e.finalNorm, h); err != nil {
		return nil, err
	}
	return glm4vChannelsLinear(e.finalProj, h)
}

// glm4vNoise draws n standard normal values from seed (Box-Muller over
// a PCG stream); the reference seeds torch with 42, which Go cannot
// replay, so this is only the same distribution.
func glm4vNoise(n int, seed uint64) []float32 {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	out := make([]float32, n)
	for i := 0; i < n; i += 2 {
		u1 := math.Max(rng.Float64(), 1e-300)
		u2 := rng.Float64()
		r := math.Sqrt(-2 * math.Log(u1))
		out[i] = float32(r * math.Cos(2*math.Pi*u2))
		if i+1 < n {
			out[i+1] = float32(r * math.Sin(2*math.Pi*u2))
		}
	}
	return out
}

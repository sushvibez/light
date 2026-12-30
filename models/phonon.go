package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Phonon is Gradium's Phonon text-to-speech family (gradium/phonon-31m-en,
// Apache 2.0), a Pocket TTS model: a 6-layer causal transformer reads a voice
// prompt (125 frames of speaker-codec latents), the text tokens and then one
// continuous 32-dim audio latent per 80 ms frame; from each hidden state a
// small flow-matching MLP (LSD, one Euler step) turns Gaussian noise into the
// next latent, and a linear head gives the end-of-speech logit. The latents
// are decoded to 24 kHz by a Mimi decoder with a continuous bottleneck.
// It follows transformers' GradiumPhononTTSForConditionalGeneration and the
// PocketTTS processor, on the release's runtime checkpoint (model.safetensors:
// flow_lm.* and the codec, mimi.*).
type Phonon struct {
	Cfg PhononConfig

	Embed      *tensor.Tensor // (vocab, D) text embeddings
	VoiceProj  *nn.Linear     // voice-prompt latents → D
	LatentProj *nn.Linear     // audio latents → D
	BOS        []float32      // learnt BOS latent (latent_dim)
	Mean, Std  []float32      // latent normalisation
	condVec    *tensor.Tensor // (1, 1, D) the sum of the conditions, added to every audio position
	LM         *mimiTransformer
	lm         *Mimi // shell holding the transformer settings for Mimi.transformer
	OutNorm    *nn.LayerNorm
	EOS        *nn.Linear

	Flow  phononFlow
	Codec *Mimi
	Tok   tokenizer.Tokenizer
}

// PhononConfig holds the sizes and runtime settings (config.json,
// generation_config.json, processor_config.json).
type PhononConfig struct {
	Hidden, Heads, Layers, FF int
	Vocab                     int
	LatentDim, VoiceDim       int
	FlowDim, FlowDepth        int
	FreqSize                  int // sinusoidal time embedding size
	RopeBase                  float64
	NumSpeakers               int
	DurationDelta             float64
	DurationScale             float64
	DurationPeriod            float64
	DurationDim               int

	FrameRate           float64
	Temperature         float64
	EOSThreshold        float64
	FlowSteps           int
	MinFramesBeforeEOS  int
	FramesAfterEOS      int
	FramesAfterEOSShort int
	ShortTextMaxWords   int

	Mimi MimiConfig
}

type phononTimeEmbed struct {
	Freqs    []float32
	FC1, FC2 *nn.Linear
	Alpha    []float32
}

type phononResBlock struct {
	Norm     *nn.LayerNorm
	FC1, FC2 *nn.Linear
	AdaLN    *nn.Linear // → shift, scale, gate
}

type phononFlow struct {
	InputProj, CondProj *nn.Linear
	Time                []phononTimeEmbed
	Res                 []phononResBlock
	FinalAdaLN          *nn.Linear    // → shift, scale
	FinalNorm           *nn.LayerNorm // no affine (ones, zeros)
	FinalProj           *nn.Linear
	tembs               map[[2]int]*tensor.Tensor
}

// PhononRepo is the default checkpoint.
const PhononRepo = "gradium/phonon-31m-en"

// PhononVoicesRepo holds the voice catalogue (voices.jsonl, voices/*.safetensors).
const PhononVoicesRepo = "gradium/phonon-voices"

// IsPhononRepo reports whether repo's config.json is a Phonon (Pocket TTS) checkpoint.
func IsPhononRepo(repo string) bool {
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return false
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return false
	}
	var c struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &c) == nil && c.ModelType == "gradium_phonon_tts"
}

type phononConfigJSON struct {
	ModelType string `json:"model_type"`
	FlowLM    struct {
		DModel    int     `json:"d_model"`
		NumHeads  int     `json:"num_heads"`
		NumLayers int     `json:"num_layers"`
		FF        int     `json:"dim_feedforward"`
		MaxPeriod float64 `json:"max_period"`
		NBins     int     `json:"n_bins"`
		FlowDim   int     `json:"flow_dim"`
		FlowDepth int     `json:"flow_depth"`
		LDim      int     `json:"ldim"`
		Gelu      string  `json:"gelu"`
	} `json:"flow_lm"`
	Mimi struct {
		Channels           int     `json:"channels"`
		SampleRate         int     `json:"sample_rate"`
		FrameRate          float64 `json:"frame_rate"`
		Dimension          int     `json:"dimension"`
		QuantizerDimension int     `json:"quantizer_dimension"`
		NFilters           int     `json:"n_filters"`
		NResidualLayers    int     `json:"n_residual_layers"`
		Ratios             []int   `json:"ratios"`
		KernelSize         int     `json:"kernel_size"`
		LastKernelSize     int     `json:"last_kernel_size"`
		ResidualKernelSize int     `json:"residual_kernel_size"`
		DilationBase       int     `json:"dilation_base"`
		Compress           int     `json:"compress"`
		TDModel            int     `json:"transformer_d_model"`
		THeads             int     `json:"transformer_num_heads"`
		TLayers            int     `json:"transformer_num_layers"`
		TLayerScale        float64 `json:"transformer_layer_scale"`
		TContext           int     `json:"transformer_context"`
		TMaxPeriod         float64 `json:"transformer_max_period"`
		TFF                int     `json:"transformer_dim_feedforward"`
		Gelu               string  `json:"gelu"`
	} `json:"mimi"`
	AudioPromptDim int     `json:"audio_prompt_dim"`
	NumSpeakers    int     `json:"num_speakers"`
	DurationDelta  float64 `json:"duration_delta"`
	DurationDim    int     `json:"duration_delta_embedding_dim"`
	DurationScale  float64 `json:"duration_delta_scale"`
	DurationPeriod float64 `json:"duration_delta_max_period"`
	FrameRate      float64 `json:"frame_rate"`
	VocabSize      int     `json:"vocab_size"`
	FlowHeadConfig struct {
		FlowType string  `json:"flow_type"`
		FreqSize int     `json:"frequency_embedding_size"`
		Act      string  `json:"hidden_act"`
		MaxP     float64 `json:"max_period"`
	} `json:"flow_head_config"`
	RopeParameters struct {
		Theta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`
}

func readPhononConfig(repo string) (PhononConfig, error) {
	var c PhononConfig
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return c, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return c, err
	}
	var j phononConfigJSON
	if err := json.Unmarshal(raw, &j); err != nil {
		return c, fmt.Errorf("phonon config: %w", err)
	}
	if j.ModelType != "gradium_phonon_tts" {
		return c, fmt.Errorf("phonon: model_type %q is not gradium_phonon_tts", j.ModelType)
	}
	if j.FlowHeadConfig.FlowType != "" && j.FlowHeadConfig.FlowType != "lsd" {
		return c, fmt.Errorf("phonon: flow head %q not supported (lsd)", j.FlowHeadConfig.FlowType)
	}
	if (j.FlowLM.Gelu != "" && j.FlowLM.Gelu != "erf") || (j.Mimi.Gelu != "" && j.Mimi.Gelu != "erf") {
		return c, fmt.Errorf("phonon: only erf GELU supported")
	}
	f := j.FlowLM
	c = PhononConfig{
		Hidden: f.DModel, Heads: f.NumHeads, Layers: f.NumLayers, FF: f.FF, Vocab: j.VocabSize,
		LatentDim: f.LDim, VoiceDim: j.AudioPromptDim, FlowDim: f.FlowDim, FlowDepth: f.FlowDepth,
		FreqSize: j.FlowHeadConfig.FreqSize, RopeBase: j.RopeParameters.Theta,
		NumSpeakers: j.NumSpeakers, DurationDelta: j.DurationDelta, DurationScale: j.DurationScale,
		DurationPeriod: j.DurationPeriod, DurationDim: j.DurationDim, FrameRate: j.FrameRate,
		Temperature: 0.3, EOSThreshold: 4, FlowSteps: 1, FramesAfterEOS: 1, FramesAfterEOSShort: 3, ShortTextMaxWords: 4,
	}
	if c.FreqSize == 0 {
		c.FreqSize = 256
	}
	if c.RopeBase == 0 {
		c.RopeBase = f.MaxPeriod
	}
	if c.VoiceDim == 0 {
		c.VoiceDim = 512
	}
	if c.Vocab == 0 {
		c.Vocab = f.NBins + 1
	}
	if c.FrameRate == 0 {
		c.FrameRate = 12.5
	}
	if c.DurationDim == 0 {
		c.DurationDim, c.DurationScale, c.DurationPeriod = 128, 1000, 1e4
	}
	m := j.Mimi
	mc := DefaultMimiConfig()
	mc.Channels, mc.NumFilters, mc.HiddenSize = m.Channels, m.NFilters, m.Dimension
	mc.KernelSize, mc.LastKernelSize, mc.ResidualKernelSize = m.KernelSize, m.LastKernelSize, m.ResidualKernelSize
	mc.Compress, mc.DilationGrowth, mc.NumResidualLayers = m.Compress, m.DilationBase, m.NResidualLayers
	mc.UpsamplingRatios = m.Ratios
	mc.NumLayers, mc.NumHeads, mc.IntermediateSize = m.TLayers, m.THeads, m.TFF
	mc.HeadDim = m.TDModel / m.THeads
	mc.RopeBase = m.TMaxPeriod
	// transformers' codec config (gradium/phonon-mimi) keeps context+1 keys.
	mc.SlidingWindow = m.TContext + 1
	mc.CodebookDim, mc.NumQuantizers, mc.NumSemantic = m.QuantizerDimension, 0, 0
	mc.SampleRate, mc.FrameRate, mc.LayerScaleInit = m.SampleRate, m.FrameRate, m.TLayerScale
	mc.UpsampleGroups = m.Dimension // depthwise, as moshi's ConvTrUpsample1d
	hop := 1
	for _, r := range m.Ratios {
		hop *= r
	}
	mc.LatentStride = int(float64(m.SampleRate)/float64(hop)/m.FrameRate + 0.5)
	c.Mimi = mc
	// Runtime settings.
	if p, err := repoFile(repo, "generation_config.json"); err == nil {
		if raw, err := os.ReadFile(p); err == nil {
			var g struct {
				Temperature *float64 `json:"temperature"`
				EOS         *float64 `json:"eos_threshold"`
				Steps       *int     `json:"num_flow_steps"`
				MinFrames   *int     `json:"min_frames_before_eos"`
			}
			if json.Unmarshal(raw, &g) == nil {
				if g.Temperature != nil {
					c.Temperature = *g.Temperature
				}
				if g.EOS != nil {
					c.EOSThreshold = *g.EOS
				}
				if g.Steps != nil {
					c.FlowSteps = *g.Steps
				}
				if g.MinFrames != nil {
					c.MinFramesBeforeEOS = *g.MinFrames
				}
			}
		}
	}
	if p, err := repoFile(repo, "processor_config.json"); err == nil {
		if raw, err := os.ReadFile(p); err == nil {
			var g struct {
				After      *int `json:"frames_after_eos"`
				AfterShort *int `json:"frames_after_eos_short_text"`
				ShortWords *int `json:"short_text_max_words"`
			}
			if json.Unmarshal(raw, &g) == nil {
				if g.After != nil {
					c.FramesAfterEOS = *g.After
				}
				if g.AfterShort != nil {
					c.FramesAfterEOSShort = *g.AfterShort
				}
				if g.ShortWords != nil {
					c.ShortTextMaxWords = *g.ShortWords
				}
			}
		}
	}
	return c, nil
}

// LoadPhonon loads a Phonon checkpoint (a Hub repo or a folder with
// config.json, model.safetensors and the tokenizer) at F32.
func LoadPhonon(repo string, dev device.Device) (*Phonon, error) {
	cfg, err := readPhononConfig(repo)
	if err != nil {
		return nil, err
	}
	wp, err := repoFile(repo, "model.safetensors")
	if err != nil {
		return nil, err
	}
	tp, err := repoFile(repo, "tokenizer.5.0.0.json")
	if err != nil {
		if tp, err = repoFile(repo, "tokenizer.json"); err != nil {
			return nil, err
		}
	}
	tok, err := tokenizer.Load(tp)
	if err != nil {
		return nil, fmt.Errorf("phonon tokenizer: %w", err)
	}
	m, err := loadPhononWeights(wp, cfg, dev)
	if err != nil {
		return nil, err
	}
	m.Tok = tok
	return m, nil
}

func loadPhononWeights(path string, cfg PhononConfig, dev device.Device) (*Phonon, error) {
	idx, err := openSafetensorsIndex([]string{path})
	if err != nil {
		return nil, err
	}
	defer idx.Close()
	D, L := cfg.Hidden, cfg.LatentDim
	m := &Phonon{Cfg: cfg}
	var errs []error
	push := func(e error) {
		if e != nil {
			errs = append(errs, e)
		}
	}
	lin := func(in, out int, bias bool, name string) *nn.Linear {
		l, err := nn.NewLinearUninit(in, out, bias, dtype.F32, dev)
		if err != nil {
			push(err)
			return nil
		}
		push(idx.copyInto(l.W, name+".weight"))
		if bias {
			push(idx.copyInto(l.B, name+".bias"))
		}
		return l
	}
	vec := func(name string) []float32 {
		t, err := idx.load(name, dtype.F32, device.CPU())
		if err != nil {
			push(err)
			return nil
		}
		if t, err = t.Contiguous(); err != nil {
			push(err)
			return nil
		}
		return append([]float32(nil), tensor.MustSlice[float32](t)...)
	}
	ln := func(name string, eps float64) *nn.LayerNorm {
		l, err := nn.NewLayerNorm(D, eps, dev)
		if err != nil {
			push(err)
			return nil
		}
		push(idx.copyInto(l.Gamma, name+".weight"))
		push(idx.copyInto(l.Beta, name+".bias"))
		return l
	}
	const cond = "flow_lm.condition_provider.conditioners."
	if m.Embed, err = idx.load(cond+"transcript_in_segment.embed.weight", dtype.F32, dev); err != nil {
		return nil, err
	}
	m.VoiceProj = lin(cfg.VoiceDim, D, false, cond+"speaker_wavs.output_proj")
	m.LatentProj = lin(L, D, false, "flow_lm.input_linear")
	m.BOS, m.Mean, m.Std = vec("flow_lm.bos_emb"), vec("flow_lm.emb_mean"), vec("flow_lm.emb_std")
	m.OutNorm = ln("flow_lm.out_norm", 1e-5)
	m.EOS = lin(D, 1, true, "flow_lm.out_eos")
	// Conditions: num_speakers lookup and the sinusoidal duration_delta.
	spk := vec(cond + "num_speakers.embed.weight")
	spkW := vec(cond + "num_speakers.output_proj.weight")
	durW := vec(cond + "duration_delta.output_proj.weight")
	if len(errs) > 0 {
		return nil, errs[0]
	}
	sd := len(spk) / 32
	if len(spkW) != D*sd || cfg.NumSpeakers < 0 || (cfg.NumSpeakers+1)*sd > len(spk) || len(durW) != D*cfg.DurationDim {
		return nil, fmt.Errorf("phonon: condition table shapes do not match the config")
	}
	half := cfg.DurationDim / 2
	dur := make([]float64, cfg.DurationDim)
	for i := range half {
		ph := cfg.DurationScale * cfg.DurationDelta / math.Pow(cfg.DurationPeriod, float64(i)/float64(half-1))
		dur[i], dur[half+i] = math.Cos(ph), math.Sin(ph)
	}
	cv := make([]float32, D)
	e := spk[cfg.NumSpeakers*sd : (cfg.NumSpeakers+1)*sd]
	for o := range D {
		var s, t float64
		for i := range sd {
			s += float64(spkW[o*sd+i]) * float64(e[i])
		}
		for i := range cfg.DurationDim {
			t += float64(durW[o*cfg.DurationDim+i]) * float64(float32(dur[i]))
		}
		// two separate projections, added in F32 as the reference does
		cv[o] = float32(s) + float32(t)
	}
	if m.condVec, err = tensor.New(cv, []int{1, 1, D}, dev); err != nil {
		return nil, err
	}
	// Backbone: moshi-style layers (fused in_proj with interleaved RoPE rows).
	lmCfg := MimiConfig{HiddenSize: D, NumHeads: cfg.Heads, HeadDim: D / cfg.Heads, RopeBase: cfg.RopeBase, SlidingWindow: 1 << 30}
	m.lm = &Mimi{Cfg: lmCfg}
	if m.lm.scale, err = tensor.New([]float32{float32(1 / math.Sqrt(float64(lmCfg.HeadDim)))}, []int{1}, dev); err != nil {
		return nil, err
	}
	if m.LM, err = loadMoshiTransformer(idx, "flow_lm.transformer.layers.", cfg.Layers, lmCfg, cfg.FF, false, dev); err != nil {
		return nil, err
	}
	// Flow head.
	fl := &m.Flow
	const fn = "flow_lm.flow_net."
	F := cfg.FlowDim
	fl.InputProj = lin(L, F, true, fn+"input_proj")
	fl.CondProj = lin(D, F, true, fn+"cond_embed")
	for i := 0; idx.has(fn + "time_embed." + strconv.Itoa(i) + ".freqs"); i++ {
		p := fn + "time_embed." + strconv.Itoa(i) + "."
		fl.Time = append(fl.Time, phononTimeEmbed{Freqs: vec(p + "freqs"), FC1: lin(cfg.FreqSize, F, true, p+"mlp.0"), FC2: lin(F, F, true, p+"mlp.2"), Alpha: vec(p + "mlp.3.alpha")})
	}
	if len(fl.Time) != 2 {
		return nil, fmt.Errorf("phonon: %d time embeddings, want 2 (LSD)", len(fl.Time))
	}
	for i := range cfg.FlowDepth {
		p := fn + "res_blocks." + strconv.Itoa(i) + "."
		n, err := nn.NewLayerNorm(F, 1e-6, dev)
		push(err)
		if err == nil {
			push(idx.copyInto(n.Gamma, p+"in_ln.weight"))
			push(idx.copyInto(n.Beta, p+"in_ln.bias"))
		}
		fl.Res = append(fl.Res, phononResBlock{Norm: n, FC1: lin(F, F, true, p+"mlp.0"), FC2: lin(F, F, true, p+"mlp.2"), AdaLN: lin(F, 3*F, true, p+"adaLN_modulation.1")})
	}
	fl.FinalAdaLN = lin(F, 2*F, true, fn+"final_layer.adaLN_modulation.1")
	fl.FinalProj = lin(F, L, true, fn+"final_layer.linear")
	if fl.FinalNorm, err = nn.NewLayerNorm(F, 1e-6, dev); err != nil {
		return nil, err
	}
	if len(errs) > 0 {
		return nil, errs[0]
	}
	if m.Codec, err = loadPhononCodec(idx, cfg.Mimi, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// loadPhononCodec loads the decoder half of the codec from the runtime
// checkpoint's mimi.* tensors (the same weights as gradium/phonon-mimi).
func loadPhononCodec(idx *safetensorsIndex, cfg MimiConfig, dev device.Device) (*Mimi, error) {
	c, err := NewMimi(cfg, dev)
	if err != nil {
		return nil, err
	}
	c.Encoder, c.EncoderTF, c.Downsample = nil, nil, nil
	cp := func(dst *tensor.Tensor, name string) error { return idx.copyInto(dst, "mimi."+name) }
	conv := func(cv *mimiConv, name string) error {
		if err := cp(cv.W, name+".conv.weight"); err != nil {
			return err
		}
		return cp(cv.B, name+".conv.bias")
	}
	for i, l := range c.Decoder {
		p := "decoder.model." + strconv.Itoa(i)
		switch {
		case l.conv != nil:
			err = conv(l.conv, p)
		case l.convT != nil:
			if err = cp(l.convT.W, p+".convtr.weight"); err == nil {
				err = cp(l.convT.B, p+".convtr.bias")
			}
		case l.resnet != nil:
			if err = conv(l.resnet.Conv1, p+".block.1"); err == nil {
				err = conv(l.resnet.Conv2, p+".block.3")
			}
		}
		if err != nil {
			return nil, err
		}
	}
	if err := cp(c.Upsample.W, "upsample.convtr.convtr.weight"); err != nil {
		return nil, err
	}
	if c.Semantic.OutProj == nil { // NewMimi leaves it out when the widths match; the checkpoint has one
		if c.Semantic.OutProj, err = tensor.Zeros(dtype.F32, []int{cfg.HiddenSize, cfg.CodebookDim, 1}, dev); err != nil {
			return nil, err
		}
	}
	if err := cp(c.Semantic.OutProj, "quantizer.output_proj.weight"); err != nil {
		return nil, err
	}
	if c.DecoderTF, err = loadMoshiTransformer(idx, "mimi.decoder_transformer.transformer.layers.", cfg.NumLayers, cfg, cfg.IntermediateSize, true, dev); err != nil {
		return nil, err
	}
	return c, nil
}

// loadMoshiTransformer reads moshi StreamingTransformer layers (norm1/norm2,
// self_attn.in_proj (fused, interleaved RoPE) / out_proj, linear1/linear2,
// optional layer_scale_1/2); without layer scales they are ones.
func loadMoshiTransformer(idx *safetensorsIndex, prefix string, n int, cfg MimiConfig, ff int, layerScale bool, dev device.Device) (*mimiTransformer, error) {
	D := cfg.HiddenSize
	t := &mimiTransformer{}
	for i := range n {
		p := prefix + strconv.Itoa(i) + "."
		l := &mimiTransformerLayer{}
		var err error
		mk := func(in, out int) *nn.Linear {
			if err != nil {
				return nil
			}
			var lin *nn.Linear
			lin, err = nn.NewLinearUninit(in, out, false, dtype.F32, dev)
			return lin
		}
		l.QProj, l.KProj, l.VProj = mk(D, D), mk(D, D), mk(D, D)
		l.OProj, l.FC1, l.FC2 = mk(D, D), mk(D, ff), mk(ff, D)
		if err != nil {
			return nil, err
		}
		if l.InNorm, err = nn.NewLayerNorm(D, cfg.NormEpsOr(1e-5), dev); err != nil {
			return nil, err
		}
		if l.PostAttnNorm, err = nn.NewLayerNorm(D, cfg.NormEpsOr(1e-5), dev); err != nil {
			return nil, err
		}
		if l.AttnScale, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
			return nil, err
		}
		if l.MLPScale, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
			return nil, err
		}
		pairs := []struct {
			dst  *tensor.Tensor
			name string
		}{
			{l.InNorm.Gamma, "norm1.weight"}, {l.InNorm.Beta, "norm1.bias"},
			{l.PostAttnNorm.Gamma, "norm2.weight"}, {l.PostAttnNorm.Beta, "norm2.bias"},
			{l.OProj.W, "self_attn.out_proj.weight"}, {l.FC1.W, "linear1.weight"}, {l.FC2.W, "linear2.weight"},
		}
		if layerScale {
			pairs = append(pairs, struct {
				dst  *tensor.Tensor
				name string
			}{l.AttnScale, "layer_scale_1.scale"}, struct {
				dst  *tensor.Tensor
				name string
			}{l.MLPScale, "layer_scale_2.scale"})
		}
		for _, pr := range pairs {
			if err := idx.copyInto(pr.dst, p+pr.name); err != nil {
				return nil, err
			}
		}
		name := p + "self_attn.in_proj.weight"
		if !idx.has(name) {
			name = p + "self_attn.in_proj_weight"
		}
		if err := loadMoshiQKV(idx, name, cfg, [3]*tensor.Tensor{l.QProj.W, l.KProj.W, l.VProj.W}, dev); err != nil {
			return nil, err
		}
		t.Layers = append(t.Layers, l)
	}
	return t, nil
}

// NormEpsOr is NormEps, or def when unset.
func (cfg MimiConfig) NormEpsOr(def float64) float64 {
	if cfg.NormEps == 0 {
		return def
	}
	return cfg.NormEps
}

// PhononVoice is a voice prompt: speaker-codec latents (frames × 512).
type PhononVoice struct {
	Frames int
	Data   []float32 // (Frames, VoiceDim) row-major
}

// ReadPhononVoice reads a voice file (a speaker_wavs tensor of 1×512×N).
func ReadPhononVoice(path string) (*PhononVoice, error) {
	idx, err := openSafetensorsIndex([]string{path})
	if err != nil {
		return nil, err
	}
	defer idx.Close()
	t, err := idx.load("speaker_wavs", dtype.F32, device.CPU())
	if err != nil {
		return nil, err
	}
	if t.Rank() != 3 || t.Dim(0) != 1 {
		return nil, fmt.Errorf("%s: speaker_wavs shape %v, want (1, dim, frames)", path, t.Shape())
	}
	if t, err = t.Contiguous(); err != nil {
		return nil, err
	}
	C, N := t.Dim(1), t.Dim(2)
	src := tensor.MustSlice[float32](t)
	v := &PhononVoice{Frames: N, Data: make([]float32, N*C)}
	for c := range C {
		for n := range N {
			v.Data[n*C+c] = src[c*N+n]
		}
	}
	return v, nil
}

// PhononVoiceInfo is one entry of the voice catalogue (voices.jsonl).
type PhononVoiceInfo struct {
	Filename    string `json:"filename"`
	Name        string `json:"name"`
	VoiceID     string `json:"voice_id"`
	Language    string `json:"language"`
	Locale      string `json:"locale"`
	Gender      string `json:"gender"`
	Description string `json:"description"`
}

// PhononVoices lists the catalogue of gradium/phonon-voices.
func PhononVoices() ([]PhononVoiceInfo, error) {
	p, err := repoFile(PhononVoicesRepo, "voices.jsonl")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	var out []PhononVoiceInfo
	for _, line := range strings.Split(string(raw), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var v PhononVoiceInfo
		if err := json.Unmarshal([]byte(line), &v); err != nil {
			return nil, fmt.Errorf("voices.jsonl: %w", err)
		}
		out = append(out, v)
	}
	return out, nil
}

// LoadPhononVoice resolves a voice: "" is the checkpoint's default voice, a
// .safetensors path is read as is, and a name or voice id is looked up in
// the gradium/phonon-voices catalogue.
func LoadPhononVoice(repo, voice string) (*PhononVoice, error) {
	if voice == "" || voice == "default" {
		p, err := repoFile(repo, "default-voice.safetensors")
		if err != nil {
			return nil, err
		}
		return ReadPhononVoice(p)
	}
	if strings.HasSuffix(strings.ToLower(voice), ".safetensors") {
		return ReadPhononVoice(voice)
	}
	vs, err := PhononVoices()
	if err != nil {
		return nil, err
	}
	for _, v := range vs {
		if strings.EqualFold(v.Name, voice) || v.VoiceID == voice {
			p, err := repoFile(PhononVoicesRepo, v.Filename)
			if err != nil {
				return nil, err
			}
			return ReadPhononVoice(p)
		}
	}
	return nil, fmt.Errorf("phonon: no voice %q (light tts -model %s -voices lists them)", voice, PhononRepo)
}

// PhononPrompt is a tokenised utterance.
type PhononPrompt struct {
	Voice          *PhononVoice
	TextIDs        []int32
	FramesAfterEOS int
	MaxFrames      int
}

// Prompt tokenises text as the processor's chat template does
// (voice placeholders, the text trimmed, <|audio_bos|>) and sets the frame
// budget and the frames generated after end of speech.
func (m *Phonon) Prompt(text string, voice *PhononVoice) (*PhononPrompt, error) {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil, fmt.Errorf("phonon: empty text")
	}
	ids := m.Tok.Encode(text)
	p := &PhononPrompt{Voice: voice, TextIDs: ids, FramesAfterEOS: m.Cfg.FramesAfterEOS}
	if len(strings.Fields(m.Tok.Decode(ids))) <= m.Cfg.ShortTextMaxWords {
		p.FramesAfterEOS = m.Cfg.FramesAfterEOSShort
	}
	p.MaxFrames = int(math.Ceil((float64(len(ids))/3 + 2) * m.Cfg.FrameRate))
	return p, nil
}

// PhononOptions controls sampling.
type PhononOptions struct {
	Greedy bool
	Seed   uint64
	// Noise, when set, gives frame i's noise (already scaled by
	// sqrt(temperature)); otherwise it is drawn from Seed.
	Noise func(i int) []float32
	// Teacher, when set, gives the normalised latent fed back after frame i
	// in place of the sampled one (teacher forcing).
	Teacher func(i int) []float32
}

// PhononResult is one generation.
type PhononResult struct {
	Cond    [][]float32 // backbone hidden state per frame
	EOS     []float32   // end-of-speech logit per frame
	Latents [][]float32 // sampled latents (normalised)
}

func (m *Phonon) embedAudio(lat []float32) (*tensor.Tensor, error) {
	x, err := tensor.New(append([]float32(nil), lat...), []int{1, 1, len(lat)}, m.Embed.Device())
	if err != nil {
		return nil, err
	}
	if x, err = m.LatentProj.Forward(x); err != nil {
		return nil, err
	}
	return ops.Add(x, m.condVec)
}

func (m *Phonon) promptEmbeds(p *PhononPrompt) (*tensor.Tensor, error) {
	dev := m.Embed.Device()
	D := m.Cfg.Hidden
	var parts []*tensor.Tensor
	if p.Voice != nil && p.Voice.Frames > 0 {
		v, err := tensor.New(p.Voice.Data, []int{1, p.Voice.Frames, len(p.Voice.Data) / p.Voice.Frames}, dev)
		if err != nil {
			return nil, err
		}
		if v, err = m.VoiceProj.Forward(v); err != nil {
			return nil, err
		}
		parts = append(parts, v)
	}
	if len(p.TextIDs) > 0 {
		ids := make([]int64, len(p.TextIDs))
		for i, id := range p.TextIDs {
			if id < 0 || int(id) >= m.Embed.Dim(0) {
				return nil, fmt.Errorf("phonon: token id %d out of range", id)
			}
			ids[i] = int64(id)
		}
		it, err := tensor.New(ids, []int{len(ids)}, dev)
		if err != nil {
			return nil, err
		}
		e, err := ops.IndexSelect(m.Embed, it)
		if err != nil {
			return nil, err
		}
		if e, err = e.Reshape(1, len(ids), D); err != nil {
			return nil, err
		}
		parts = append(parts, e)
	}
	bos, err := m.embedAudio(m.BOS)
	if err != nil {
		return nil, err
	}
	parts = append(parts, bos)
	return ops.Concat(parts, 1)
}

// step runs x (1, T, D) through the backbone and returns the normalised
// hidden state of the last position and its end-of-speech logit.
func (m *Phonon) step(x *tensor.Tensor, cache *KVCache) ([]float32, float32, error) {
	h, err := m.lm.transformer(m.LM, x, cache, false)
	if err != nil {
		return nil, 0, err
	}
	if T := h.Dim(1); T > 1 {
		if h, err = h.Narrow(1, T-1, 1); err != nil {
			return nil, 0, err
		}
	}
	if h, err = m.OutNorm.Forward(h); err != nil {
		return nil, 0, err
	}
	e, err := m.EOS.Forward(h)
	if err != nil {
		return nil, 0, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, 0, err
	}
	if e, err = e.Contiguous(); err != nil {
		return nil, 0, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](h)...), tensor.MustSlice[float32](e)[0], nil
}

// Generate samples latents frame by frame until the end-of-speech rule or
// the frame budget stops it.
func (m *Phonon) Generate(p *PhononPrompt, o PhononOptions) (*PhononResult, error) {
	x, err := m.promptEmbeds(p)
	if err != nil {
		return nil, err
	}
	cache := NewKVCache(m.Cfg.Layers)
	cache.MinCapacity = x.Dim(1) + p.MaxFrames
	rng := rand.New(rand.NewPCG(o.Seed, 0x70686f6e6f6e))
	scale := float32(math.Sqrt(m.Cfg.Temperature))
	res := &PhononResult{}
	remaining := -1
	for i := 0; i < p.MaxFrames; i++ {
		h, e, err := m.step(x, cache)
		if err != nil {
			return nil, fmt.Errorf("phonon frame %d: %w", i, err)
		}
		noise := make([]float32, m.Cfg.LatentDim)
		switch {
		case o.Noise != nil:
			copy(noise, o.Noise(i))
		case !o.Greedy:
			for j := range noise {
				noise[j] = float32(rng.NormFloat64()) * scale
			}
		}
		lat, err := m.SampleLatent(h, noise)
		if err != nil {
			return nil, err
		}
		res.Cond = append(res.Cond, h)
		res.EOS = append(res.EOS, e)
		res.Latents = append(res.Latents, lat)
		if remaining < 0 && float64(e) > m.Cfg.EOSThreshold && i >= m.Cfg.MinFramesBeforeEOS {
			remaining = p.FramesAfterEOS
		}
		if remaining == 0 {
			break
		}
		if remaining > 0 {
			remaining--
		}
		feed := lat
		if o.Teacher != nil {
			feed = o.Teacher(i)
		}
		if x, err = m.embedAudio(feed); err != nil {
			return nil, err
		}
	}
	return res, nil
}

func (fl *phononFlow) timeEmbed(dev device.Device, s, t float32, key [2]int) (*tensor.Tensor, error) {
	if e, ok := fl.tembs[key]; ok {
		return e, nil
	}
	var sum []float32
	for k, te := range fl.Time {
		tm := s
		if k == 1 {
			tm = t
		}
		half := len(te.Freqs)
		emb := make([]float32, 2*half)
		for i, f := range te.Freqs {
			a := tm * f
			emb[i], emb[half+i] = float32(math.Cos(float64(a))), float32(math.Sin(float64(a)))
		}
		x, err := tensor.New(emb, []int{1, 2 * half}, dev)
		if err != nil {
			return nil, err
		}
		if x, err = te.FC1.Forward(x); err != nil {
			return nil, err
		}
		if x, err = ops.SiLU(x); err != nil {
			return nil, err
		}
		if x, err = te.FC2.Forward(x); err != nil {
			return nil, err
		}
		if x, err = x.Contiguous(); err != nil {
			return nil, err
		}
		v := tensor.MustSlice[float32](x)
		var ms float64
		for _, a := range v {
			ms += float64(a) * float64(a)
		}
		r := float32(1 / math.Sqrt(ms/float64(len(v))+1e-5))
		if sum == nil {
			sum = make([]float32, len(v))
		}
		for i, a := range v {
			sum[i] += te.Alpha[i] * a * r
		}
	}
	for i := range sum {
		sum[i] /= float32(len(fl.Time))
	}
	e, err := tensor.New(sum, []int{1, len(sum)}, dev)
	if err != nil {
		return nil, err
	}
	if fl.tembs == nil {
		fl.tembs = map[[2]int]*tensor.Tensor{}
	}
	fl.tembs[key] = e
	return e, nil
}

// SampleLatent integrates the flow head from noise to a latent (normalised
// space) conditioned on the backbone hidden state cond, in Cfg.FlowSteps
// Euler steps.
func (m *Phonon) SampleLatent(cond, noise []float32) ([]float32, error) {
	dev := m.Embed.Device()
	fl := &m.Flow
	n := m.Cfg.FlowSteps
	c, err := tensor.New(append([]float32(nil), cond...), []int{1, len(cond)}, dev)
	if err != nil {
		return nil, err
	}
	if c, err = fl.CondProj.Forward(c); err != nil {
		return nil, err
	}
	lat := append([]float32(nil), noise...)
	for s := range n {
		te, err := fl.timeEmbed(dev, float32(s)/float32(n), float32(s+1)/float32(n), [2]int{s, n})
		if err != nil {
			return nil, err
		}
		cs, err := ops.Add(c, te)
		if err != nil {
			return nil, err
		}
		if cs, err = ops.SiLU(cs); err != nil {
			return nil, err
		}
		x, err := tensor.New(append([]float32(nil), lat...), []int{1, len(lat)}, dev)
		if err != nil {
			return nil, err
		}
		if x, err = fl.InputProj.Forward(x); err != nil {
			return nil, err
		}
		for _, r := range fl.Res {
			mod, err := r.AdaLN.Forward(cs)
			if err != nil {
				return nil, err
			}
			ch, err := phononChunks(mod, 3)
			if err != nil {
				return nil, err
			}
			h, err := r.Norm.Forward(x)
			if err != nil {
				return nil, err
			}
			if h, err = phononModulate(h, ch[0], ch[1]); err != nil {
				return nil, err
			}
			if h, err = r.FC1.Forward(h); err != nil {
				return nil, err
			}
			if h, err = ops.SiLU(h); err != nil {
				return nil, err
			}
			if h, err = r.FC2.Forward(h); err != nil {
				return nil, err
			}
			if h, err = ops.Mul(h, ch[2]); err != nil {
				return nil, err
			}
			if x, err = ops.Add(x, h); err != nil {
				return nil, err
			}
		}
		mod, err := fl.FinalAdaLN.Forward(cs)
		if err != nil {
			return nil, err
		}
		ch, err := phononChunks(mod, 2)
		if err != nil {
			return nil, err
		}
		if x, err = fl.FinalNorm.Forward(x); err != nil {
			return nil, err
		}
		if x, err = phononModulate(x, ch[0], ch[1]); err != nil {
			return nil, err
		}
		if x, err = fl.FinalProj.Forward(x); err != nil {
			return nil, err
		}
		if x, err = x.Contiguous(); err != nil {
			return nil, err
		}
		v := tensor.MustSlice[float32](x)
		for i := range lat {
			lat[i] += v[i] / float32(n)
		}
	}
	return lat, nil
}

func phononChunks(x *tensor.Tensor, n int) ([]*tensor.Tensor, error) {
	ch, err := ops.Chunk(x, n, -1)
	if err != nil {
		return nil, err
	}
	for i := range ch {
		if ch[i], err = ch[i].Contiguous(); err != nil {
			return nil, err
		}
	}
	return ch, nil
}

// phononModulate is x·(1+scale)+shift.
func phononModulate(x, shift, scale *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := ops.Mul(x, scale)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Add(y, x); err != nil {
		return nil, err
	}
	return ops.Add(y, shift)
}

// Denormalize maps sampled latents to the codec's latent space.
func (m *Phonon) Denormalize(lat [][]float32) [][]float32 {
	out := make([][]float32, len(lat))
	for i, l := range lat {
		o := make([]float32, len(l))
		for j, v := range l {
			o[j] = v*m.Std[j] + m.Mean[j]
		}
		out[i] = o
	}
	return out
}

// Decode turns codec latents (frames × latent_dim) into 24 kHz audio.
func (m *Phonon) Decode(lat [][]float32) ([]float32, error) {
	T, L := len(lat), m.Cfg.LatentDim
	if T == 0 {
		return nil, nil
	}
	data := make([]float32, L*T)
	for t, l := range lat {
		for j := range L {
			data[j*T+t] = l[j]
		}
	}
	x, err := tensor.New(data, []int{1, L, T}, m.Embed.Device())
	if err != nil {
		return nil, err
	}
	if x, err = ops.Conv1d(x, m.Codec.Semantic.OutProj, nil, 1, 0); err != nil {
		return nil, err
	}
	y, err := m.Codec.DecodeLatents(x)
	if err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	a := tensor.MustSlice[float32](y)
	n := min(len(a), T*m.Cfg.Mimi.HopLength())
	return append([]float32(nil), a[:n]...), nil
}

// SampleRate is the output rate (24 kHz).
func (m *Phonon) SampleRate() int { return m.Cfg.Mimi.SampleRate }

// Speak synthesizes text in voice; long text is split into sentence chunks
// of at most 50 tokens, spoken one after the other.
func (m *Phonon) Speak(text string, voice *PhononVoice, o PhononOptions) ([]float32, error) {
	var out []float32
	for k, chunk := range m.SplitText(text, 50) {
		p, err := m.Prompt(chunk, voice)
		if err != nil {
			return nil, err
		}
		oc := o
		oc.Seed = o.Seed + uint64(k)
		r, err := m.Generate(p, oc)
		if err != nil {
			return nil, err
		}
		a, err := m.Decode(m.Denormalize(r.Latents))
		if err != nil {
			return nil, err
		}
		out = append(out, a...)
	}
	return out, nil
}

// SplitText cuts text into sentence-aligned chunks of at most maxTokens
// tokens, as PocketTTSProcessor.split_text: after sentence ends (not decimal
// points), long sentences after clause ends, pieces grouped greedily.
func (m *Phonon) SplitText(text string, maxTokens int) []string {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}
	ids := m.Tok.Encode(text)
	tokID := func(s string) (int32, bool) {
		e := m.Tok.Encode(s)
		// the normaliser prepends "▁" (its own piece): take the last piece
		if len(e) == 0 {
			return 0, false
		}
		id := e[len(e)-1]
		return id, m.Tok.Decode([]int32{id}) == s
	}
	set := func(toks ...string) map[int32]bool {
		s := map[int32]bool{}
		for _, t := range toks {
			if id, ok := tokID(t); ok {
				s[id] = true
			}
		}
		return s
	}
	sentenceEnd, clauseEnd := set(".", "!", "...", "?"), set(",", ";", ":")
	isDecimal := func(seg []int32, i int) bool {
		pre, suf := m.Tok.Decode(seg[:i]), m.Tok.Decode(seg[i:])
		return len(pre) >= 2 && pre[len(pre)-1] == '.' && pre[len(pre)-2] >= '0' && pre[len(pre)-2] <= '9' && len(suf) > 0 && suf[0] >= '0' && suf[0] <= '9'
	}
	splitAfter := func(seg []int32, b map[int32]bool, skipDecimal bool) [][]int32 {
		starts := []int{0}
		for i := 1; i < len(seg); i++ {
			if b[seg[i-1]] && !b[seg[i]] && !(skipDecimal && isDecimal(seg, i)) {
				starts = append(starts, i)
			}
		}
		var out [][]int32
		for k, s := range starts {
			e := len(seg)
			if k+1 < len(starts) {
				e = starts[k+1]
			}
			out = append(out, seg[s:e])
		}
		return out
	}
	var segs [][]int32
	for _, s := range splitAfter(ids, sentenceEnd, true) {
		if len(s) > maxTokens {
			segs = append(segs, splitAfter(s, clauseEnd, false)...)
		} else {
			segs = append(segs, s)
		}
	}
	var chunks []string
	chunk, n := "", 0
	for _, s := range segs {
		t := strings.TrimSpace(m.Tok.Decode(s))
		if chunk != "" && n+len(s) > maxTokens {
			chunks = append(chunks, strings.TrimSpace(chunk))
			chunk, n = "", 0
		}
		if chunk != "" {
			chunk += " " + t
		} else {
			chunk = t
		}
		n += len(s)
	}
	if chunk != "" {
		chunks = append(chunks, strings.TrimSpace(chunk))
	}
	return chunks
}

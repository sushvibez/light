package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// qwen25OmniDecHF is a thinker text_config or talker_config.
type qwen25OmniDecHF struct {
	VocabSize        int     `json:"vocab_size"`
	HiddenSize       int     `json:"hidden_size"`
	IntermediateSize int     `json:"intermediate_size"`
	NumHiddenLayers  int     `json:"num_hidden_layers"`
	NumHeads         int     `json:"num_attention_heads"`
	NumKVHeads       int     `json:"num_key_value_heads"`
	HeadDim          int     `json:"head_dim"`
	MaxPositions     int     `json:"max_position_embeddings"`
	RmsNormEps       float64 `json:"rms_norm_eps"`
	RopeTheta        float64 `json:"rope_theta"`
	RopeParameters   *struct {
		RopeTheta    float64 `json:"rope_theta"`
		MRoPESection []int   `json:"mrope_section"`
	} `json:"rope_parameters"`
	RopeScaling *struct {
		MRoPESection []int `json:"mrope_section"`
	} `json:"rope_scaling"`
	EmbeddingSize int   `json:"embedding_size"`
	CodecStart    int64 `json:"tts_codec_start_token_id"`
	CodecEnd      int64 `json:"tts_codec_end_token_id"`
	CodecPad      int64 `json:"tts_codec_pad_token_id"`
	CodecMask     int64 `json:"tts_codec_mask_token_id"`
	TextStart     int64 `json:"tts_text_start_token_id"`
	TextEnd       int64 `json:"tts_text_end_token_id"`
	TextPad       int64 `json:"tts_text_pad_token_id"`
}

func (h qwen25OmniDecHF) llama(wdt dtype.DType) (LlamaConfig, error) {
	if h.HiddenSize == 0 || h.NumHeads == 0 || h.NumHiddenLayers == 0 || h.VocabSize == 0 {
		return LlamaConfig{}, fmt.Errorf("qwen2.5-omni: incomplete decoder config %+v", h)
	}
	c := LlamaConfig{
		VocabSize: h.VocabSize, HiddenSize: h.HiddenSize, IntermediateSize: h.IntermediateSize,
		NumLayers: h.NumHiddenLayers, NumHeads: h.NumHeads, NumKVHeads: h.NumKVHeads, HeadDim: h.HeadDim,
		MaxPosition: h.MaxPositions, RopeBase: h.RopeTheta, RmsEps: h.RmsNormEps, QKVBias: true,
		WeightDType: wdt, SkipInit: true, MRoPESection: []int{16, 24, 24}, MRoPEContiguous: true,
	}
	if c.NumKVHeads == 0 {
		c.NumKVHeads = c.NumHeads
	}
	if c.HeadDim == 0 {
		c.HeadDim = h.HiddenSize / h.NumHeads
	}
	if c.MaxPosition == 0 {
		c.MaxPosition = 32768
	}
	if c.RmsEps == 0 {
		c.RmsEps = 1e-6
	}
	if p := h.RopeParameters; p != nil {
		if p.RopeTheta > 0 {
			c.RopeBase = p.RopeTheta
		}
		if len(p.MRoPESection) == 3 {
			c.MRoPESection = p.MRoPESection
		}
	}
	if s := h.RopeScaling; s != nil && len(s.MRoPESection) == 3 {
		c.MRoPESection = s.MRoPESection
	}
	if c.RopeBase == 0 {
		c.RopeBase = 1e6
	}
	if sec := c.MRoPESection; sec[0]+sec[1]+sec[2] != c.HeadDim/2 {
		return LlamaConfig{}, fmt.Errorf("qwen2.5-omni: mrope_section %v does not cover head_dim %d", sec, c.HeadDim)
	}
	return c, nil
}

type qwen25OmniHF struct {
	ModelType         string `json:"model_type"`
	EnableAudioOutput *bool  `json:"enable_audio_output"`
	Thinker           struct {
		Audio struct {
			NumMelBins    int `json:"num_mel_bins"`
			EncoderLayers int `json:"encoder_layers"`
			EncoderHeads  int `json:"encoder_attention_heads"`
			EncoderFFN    int `json:"encoder_ffn_dim"`
			DModel        int `json:"d_model"`
			MaxSource     int `json:"max_source_positions"`
			NWindow       int `json:"n_window"`
			OutputDim     int `json:"output_dim"`
		} `json:"audio_config"`
		Vision        Qwen25VisionConfig `json:"vision_config"`
		Text          qwen25OmniDecHF    `json:"text_config"`
		AudioToken    *int64             `json:"audio_token_index"`
		ImageToken    *int64             `json:"image_token_index"`
		VideoToken    *int64             `json:"video_token_index"`
		AudioStart    *int64             `json:"audio_start_token_id"`
		AudioEnd      *int64             `json:"audio_end_token_id"`
		VisionStart   *int64             `json:"vision_start_token_id"`
		VisionEnd     *int64             `json:"vision_end_token_id"`
		PosPerSecond  float64            `json:"position_id_per_seconds"`
		SecondsPerChk float64            `json:"seconds_per_chunk"`
		EOS           json.RawMessage    `json:"eos_token_id"`
	} `json:"thinker_config"`
	Talker    *qwen25OmniDecHF `json:"talker_config"`
	Token2Wav *struct {
		DiT *struct {
			Hidden          int     `json:"hidden_size"`
			Dim             int     `json:"dim"`
			Layers          int     `json:"num_hidden_layers"`
			Depth           int     `json:"depth"`
			Heads           int     `json:"num_attention_heads"`
			HeadsOld        int     `json:"heads"`
			HeadDim         int     `json:"head_dim"`
			FFMult          int     `json:"ff_mult"`
			EmbDim          int     `json:"emb_dim"`
			BlockSize       int     `json:"block_size"`
			LookAhead       []int   `json:"look_ahead_layers"`
			LookBackward    []int   `json:"look_backward_layers"`
			Repeats         int     `json:"repeats"`
			NumEmbeds       int     `json:"num_embeds"`
			MelDim          int     `json:"mel_dim"`
			EncEmbDim       int     `json:"enc_emb_dim"`
			EncDim          int     `json:"enc_dim"`
			EncChannels     []int   `json:"enc_channels"`
			EncKernels      []int   `json:"enc_kernel_sizes"`
			EncDilations    []int   `json:"enc_dilations"`
			EncAttnChannels int     `json:"enc_attention_channels"`
			EncRes2NetScale int     `json:"enc_res2net_scale"`
			EncSEChannels   int     `json:"enc_se_channels"`
			RopeTheta       float64 `json:"rope_theta"`
			RopeParameters  *struct {
				RopeTheta float64 `json:"rope_theta"`
			} `json:"rope_parameters"`
		} `json:"dit_config"`
		BigVGAN *struct {
			MelDim       int     `json:"mel_dim"`
			InitialCh    int     `json:"upsample_initial_channel"`
			ResKernels   []int   `json:"resblock_kernel_sizes"`
			ResDilations [][]int `json:"resblock_dilation_sizes"`
			Rates        []int   `json:"upsample_rates"`
			Kernels      []int   `json:"upsample_kernel_sizes"`
		} `json:"bigvgan_config"`
	} `json:"token2wav_config"`
}

func orDefault[T comparable](v, d T) T {
	var zero T
	if v == zero {
		return d
	}
	return v
}

func orDefaultSlice(v, d []int) []int {
	if v == nil {
		return d
	}
	return v
}

// ParseQwen25OmniConfig reads a qwen2_5_omni config.json (the hub layout or
// transformers 5's) into Qwen25OmniConfig; weightDT is the decoders' dtype.
func ParseQwen25OmniConfig(raw []byte, weightDT dtype.DType) (Qwen25OmniConfig, error) {
	var hf qwen25OmniHF
	if err := json.Unmarshal(raw, &hf); err != nil {
		return Qwen25OmniConfig{}, fmt.Errorf("qwen2.5-omni config: %w", err)
	}
	if hf.ModelType != "qwen2_5_omni" {
		return Qwen25OmniConfig{}, fmt.Errorf("qwen2.5-omni: model_type %q", hf.ModelType)
	}
	th := hf.Thinker
	a := th.Audio
	cfg := Qwen25OmniConfig{
		Audio: Qwen25OmniAudioConfig{NumMelBins: orDefault(a.NumMelBins, 128), DModel: orDefault(a.DModel, 1280),
			Layers: orDefault(a.EncoderLayers, 32), Heads: orDefault(a.EncoderHeads, 20), FFN: orDefault(a.EncoderFFN, 5120),
			NWindow: orDefault(a.NWindow, 100), MaxSourcePositions: orDefault(a.MaxSource, 1500), OutputDim: orDefault(a.OutputDim, 3584)},
		Vision:               th.Vision,
		PositionIDPerSeconds: orDefault(th.PosPerSecond, 25),
		SecondsPerChunk:      orDefault(th.SecondsPerChk, 2),
		HasTalker:            hf.EnableAudioOutput == nil || *hf.EnableAudioOutput,
	}
	id := func(p *int64, d int64) int64 {
		if p == nil {
			return d
		}
		return *p
	}
	cfg.AudioTokenID, cfg.ImageTokenID, cfg.VideoTokenID = id(th.AudioToken, 151646), id(th.ImageToken, 151655), id(th.VideoToken, 151656)
	cfg.AudioStartID, cfg.AudioEndID = id(th.AudioStart, 151647), id(th.AudioEnd, 151648)
	cfg.VisionStartID, cfg.VisionEndID = id(th.VisionStart, 151652), id(th.VisionEnd, 151653)
	if len(th.EOS) > 0 && string(th.EOS) != "null" {
		var one int64
		if json.Unmarshal(th.EOS, &one) == nil {
			cfg.EOS = []int64{one}
		} else if err := json.Unmarshal(th.EOS, &cfg.EOS); err != nil {
			return cfg, fmt.Errorf("qwen2.5-omni eos_token_id: %w", err)
		}
	}
	if cfg.Vision.InChannels == 0 {
		cfg.Vision.InChannels = 3
	}
	if cfg.Vision.HiddenAct == "" {
		cfg.Vision.HiddenAct = "silu"
	}
	var err error
	if cfg.Text, err = th.Text.llama(weightDT); err != nil {
		return cfg, err
	}
	if cfg.Audio.OutputDim != cfg.Text.HiddenSize {
		return cfg, fmt.Errorf("qwen2.5-omni: audio output %d != thinker width %d", cfg.Audio.OutputDim, cfg.Text.HiddenSize)
	}
	if t := hf.Talker; t != nil {
		lm, err := t.llama(weightDT)
		if err != nil {
			return cfg, fmt.Errorf("talker: %w", err)
		}
		cfg.Talker = &Qwen25OmniTalkerConfig{LM: lm, EmbeddingSize: orDefault(t.EmbeddingSize, cfg.Text.HiddenSize),
			CodecStart: orDefault(t.CodecStart, 8293), CodecEnd: orDefault(t.CodecEnd, 8294), CodecPad: orDefault(t.CodecPad, 8292),
			CodecMask: orDefault(t.CodecMask, 8296), TextStart: orDefault(t.TextStart, 151860), TextEnd: orDefault(t.TextEnd, 151861),
			TextPad: orDefault(t.TextPad, 151859)}
	}
	if tw := hf.Token2Wav; tw != nil && tw.DiT != nil && tw.BigVGAN != nil {
		d := tw.DiT
		dc := &Qwen25OmniDiTConfig{
			Hidden: orDefault(d.Hidden, orDefault(d.Dim, 1024)), Layers: orDefault(d.Layers, orDefault(d.Depth, 22)),
			Heads: orDefault(d.Heads, orDefault(d.HeadsOld, 16)), HeadDim: orDefault(d.HeadDim, 64), FFMult: orDefault(d.FFMult, 2),
			EmbDim: orDefault(d.EmbDim, 512), BlockSize: orDefault(d.BlockSize, 24),
			LookAhead: orDefaultSlice(d.LookAhead, []int{10}), LookBackward: orDefaultSlice(d.LookBackward, []int{0, 20}),
			Repeats: orDefault(d.Repeats, 2), NumEmbeds: orDefault(d.NumEmbeds, 8193), MelDim: orDefault(d.MelDim, 80),
			EncEmbDim: orDefault(d.EncEmbDim, 192), EncDim: orDefault(d.EncDim, 128),
			EncChannels:     orDefaultSlice(d.EncChannels, []int{256, 256, 256, 256, 768}),
			EncKernels:      orDefaultSlice(d.EncKernels, []int{5, 3, 3, 3, 1}),
			EncDilations:    orDefaultSlice(d.EncDilations, []int{1, 2, 3, 4, 1}),
			EncAttnChannels: orDefault(d.EncAttnChannels, 64), EncRes2NetScale: orDefault(d.EncRes2NetScale, 2),
			EncSEChannels: orDefault(d.EncSEChannels, 64), RopeTheta: orDefault(d.RopeTheta, 10000),
		}
		if d.RopeParameters != nil && d.RopeParameters.RopeTheta > 0 {
			dc.RopeTheta = d.RopeParameters.RopeTheta
		}
		cfg.DiT = dc
		b := tw.BigVGAN
		cfg.BigVGAN = &MiniMaxH3AudioConfig{LatentChannels: orDefault(b.MelDim, 80), DecoderDim: orDefault(b.InitialCh, 1536),
			DecoderRates: orDefaultSlice(b.Rates, []int{5, 3, 2, 2, 2, 2}), DecoderKernels: orDefaultSlice(b.Kernels, []int{11, 7, 4, 4, 4, 4}),
			ResKernels: orDefaultSlice(b.ResKernels, []int{3, 7, 11}), SamplingRate: 24000}
		cfg.BigVGAN.ResDilations = b.ResDilations
		if cfg.BigVGAN.ResDilations == nil {
			cfg.BigVGAN.ResDilations = [][]int{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}}
		}
	}
	return cfg, nil
}

// Qwen25OmniLoadOpts selects what LoadQwen25Omni builds.
type Qwen25OmniLoadOpts struct {
	Speech   bool // load the talker and token2wav (speech out)
	NoVision bool // skip the vision tower
}

// LoadQwen25Omni loads Qwen/Qwen2.5-Omni-7B / -3B (an HF repo or a local
// folder): the thinker's decoder at weightDT (BF16 recommended), the audio
// encoder and vision tower at F32; with o.Speech the talker (at weightDT)
// and token2wav (F32).
func LoadQwen25Omni(repo string, dev device.Device, weightDT dtype.DType, o Qwen25OmniLoadOpts) (*Qwen25Omni, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	cfg, err := ParseQwen25OmniConfig(raw, weightDT)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadQwen25Omni: %w", err)
	}
	return newQwen25OmniFromTensors(cfg, hf, dev, o)
}

// qwen25OmniPrefixes finds the thinker's tensor prefixes: the hub layout
// (thinker.audio_tower., thinker.visual., thinker.model.) or the
// transformers 5 module names (thinker.model.audio_tower., ...).
func qwen25OmniPrefixes(hf map[string]*tensor.Tensor) (audio, visual, lm string) {
	if _, ok := hf["thinker.model.language_model.embed_tokens.weight"]; ok {
		return "thinker.model.audio_tower.", "thinker.model.visual.", "thinker.model.language_model."
	}
	return "thinker.audio_tower.", "thinker.visual.", "thinker.model."
}

func newQwen25OmniFromTensors(cfg Qwen25OmniConfig, hf map[string]*tensor.Tensor, dev device.Device, o Qwen25OmniLoadOpts) (*Qwen25Omni, error) {
	ap, vp, lp := qwen25OmniPrefixes(hf)
	m := &Qwen25Omni{Cfg: cfg, dev: dev}
	var err error
	if m.LM, err = loadQwen25OmniThinkerLM(cfg.Text, hf, lp, dev); err != nil {
		return nil, err
	}
	if err := m.loadEncoders(hf, ap, vp, o.NoVision); err != nil {
		return nil, err
	}
	if o.Speech {
		if cfg.Talker == nil || cfg.DiT == nil || cfg.BigVGAN == nil {
			return nil, fmt.Errorf("qwen2.5-omni: the config has no talker / token2wav")
		}
		if m.Talker, err = loadQwen25OmniTalker(*cfg.Talker, hf, dev); err != nil {
			return nil, err
		}
		if m.T2W, err = loadQwen25OmniToken2Wav(*cfg.DiT, *cfg.BigVGAN, hf, dev); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// loadEncoders builds the audio encoder and (unless noVision, or the
// checkpoint has none) the vision tower from the thinker's tensors.
func (m *Qwen25Omni) loadEncoders(hf map[string]*tensor.Tensor, ap, vp string, noVision bool) error {
	var err error
	if m.Audio, err = newQwen25OmniAudio(m.Cfg.Audio, m.dev); err != nil {
		return err
	}
	if err := m.Audio.load(hf, ap); err != nil {
		return err
	}
	if _, ok := hf[vp+"patch_embed.proj.weight"]; ok && !noVision {
		if m.Vision, err = loadQwen25OmniVision(m.Cfg.Vision, hf, vp, m.dev); err != nil {
			return err
		}
	}
	return nil
}

// LoadQwen25OmniEncoders loads the audio encoder and vision tower of a
// Qwen2.5-Omni checkpoint around lm, its thinker decoder already loaded
// (LoadQwen25OmniThinkerLM): what a text chat that is given audio or a
// picture needs, without a second copy of the decoder. No talker; no
// vision tower with noVision.
func LoadQwen25OmniEncoders(repo string, lm *Llama, dev device.Device, noVision bool) (*Qwen25Omni, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	cfg, err := ParseQwen25OmniConfig(raw, lm.Cfg.WeightDType)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadQwen25OmniEncoders: %w", err)
	}
	ap, vp, _ := qwen25OmniPrefixes(hf)
	m := &Qwen25Omni{Cfg: cfg, LM: lm, dev: dev}
	if err := m.loadEncoders(hf, ap, vp, noVision); err != nil {
		return nil, err
	}
	return m, nil
}

func loadQwen25OmniThinkerLM(c LlamaConfig, hf map[string]*tensor.Tensor, prefix string, dev device.Device) (*Llama, error) {
	head, ok := hf["thinker.lm_head.weight"]
	if !ok {
		c.TieEmbed = true
	}
	lm, err := NewLlama(c, dev)
	if err != nil {
		return nil, err
	}
	if ok {
		hf["lm_head.weight"] = head
		delete(hf, "thinker.lm_head.weight")
	}
	if err := mapHFToLlamaPrefix(lm, hf, prefix); err != nil {
		return nil, fmt.Errorf("qwen2.5-omni thinker: %w", err)
	}
	return lm, nil
}

// LoadQwen25OmniThinkerLM loads only the thinker's text decoder of a
// Qwen2.5-Omni checkpoint as a Llama (text chat; MRoPE is plain RoPE on
// text positions).
func LoadQwen25OmniThinkerLM(repo string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	cfg, err := ParseQwen25OmniConfig(raw, weightDT)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(repo)
	if err != nil {
		return nil, err
	}
	_, _, lp := qwen25OmniPrefixes(hf)
	return loadQwen25OmniThinkerLM(cfg.Text, hf, lp, dev)
}

func linFrom(l *nn.Linear, hf map[string]*tensor.Tensor, name string) error {
	if err := copyExactCast(l.W, hf, name+".weight"); err != nil {
		return err
	}
	if l.B != nil {
		return copyExactCast(l.B, hf, name+".bias")
	}
	return nil
}

func (m *Qwen25OmniAudio) load(hf map[string]*tensor.Tensor, p string) error {
	conv := func(w, b *tensor.Tensor, name string) error {
		src, ok := hf[name+".weight"]
		if !ok {
			return fmt.Errorf("qwen2.5-omni audio: missing %s.weight", name)
		}
		r, err := src.Reshape(w.Shape().Dims()...) // (D, C, 3) → (D, C, 1, 3)
		if err != nil {
			return err
		}
		hf[name+".weight"] = r
		if err := copyExactCast(w, hf, name+".weight"); err != nil {
			return err
		}
		return copyExactCast(b, hf, name+".bias")
	}
	ln := func(l *nn.LayerNorm, name string) error {
		if err := copyExactCast(l.Gamma, hf, name+".weight"); err != nil {
			return err
		}
		return copyExactCast(l.Beta, hf, name+".bias")
	}
	if err := conv(m.Conv1W, m.Conv1B, p+"conv1"); err != nil {
		return err
	}
	if err := conv(m.Conv2W, m.Conv2B, p+"conv2"); err != nil {
		return err
	}
	for i, l := range m.Layers {
		lp := fmt.Sprintf("%slayers.%d.", p, i)
		for _, x := range []struct {
			l    *nn.Linear
			name string
		}{{l.Q, "self_attn.q_proj"}, {l.K, "self_attn.k_proj"}, {l.V, "self_attn.v_proj"}, {l.O, "self_attn.out_proj"}, {l.FC1, "fc1"}, {l.FC2, "fc2"}} {
			if err := linFrom(x.l, hf, lp+x.name); err != nil {
				return err
			}
		}
		if err := ln(l.LN1, lp+"self_attn_layer_norm"); err != nil {
			return err
		}
		if err := ln(l.LN2, lp+"final_layer_norm"); err != nil {
			return err
		}
	}
	if err := ln(m.LNPost, p+"ln_post"); err != nil {
		return err
	}
	return linFrom(m.Proj, hf, p+"proj")
}

// loadQwen25OmniVision builds the Qwen2.5-VL tower from the thinker's
// visual.* tensors, fusing its separate q / k / v into qkv.
func loadQwen25OmniVision(c Qwen25VisionConfig, hf map[string]*tensor.Tensor, p string, dev device.Device) (*Qwen25Vision, error) {
	v, err := newQwen25Vision(c, dev)
	if err != nil {
		return nil, err
	}
	pw := hf[p+"patch_embed.proj.weight"]
	if pw, err = pw.Reshape(pw.Dim(0), c.patchDim()); err != nil {
		return nil, err
	}
	hf[p+"patch_embed.proj.weight"] = pw
	for i := range v.Blocks {
		bp := fmt.Sprintf("%sblocks.%d.attn.", p, i)
		if _, ok := hf[bp+"qkv.weight"]; ok {
			continue
		}
		for _, s := range []string{"weight", "bias"} {
			var parts []*tensor.Tensor
			for _, n := range []string{"q", "k", "v"} {
				t, ok := hf[bp+n+"."+s]
				if !ok {
					return nil, fmt.Errorf("qwen2.5-omni vision: missing %s%s.%s", bp, n, s)
				}
				if t.DType() != dtype.F32 {
					if t, err = ops.Cast(t, dtype.F32); err != nil {
						return nil, err
					}
				}
				parts = append(parts, t)
				delete(hf, bp+n+"."+s)
			}
			if hf[bp+"qkv."+s], err = ops.Concat(parts, 0); err != nil {
				return nil, err
			}
		}
	}
	var lerr error
	lin := func(l *nn.Linear, name string) {
		if lerr == nil {
			lerr = linFrom(l, hf, p+name)
		}
	}
	rms := func(l *nn.RMSNorm, name string) {
		if lerr == nil {
			lerr = copyExactCast(l.Weight, hf, p+name+".weight")
		}
	}
	lin(v.PatchEmbed, "patch_embed.proj")
	for i, b := range v.Blocks {
		bp := fmt.Sprintf("blocks.%d.", i)
		rms(b.Norm1, bp+"norm1")
		rms(b.Norm2, bp+"norm2")
		lin(b.QKV, bp+"attn.qkv")
		lin(b.Proj, bp+"attn.proj")
		lin(b.Gate, bp+"mlp.gate_proj")
		lin(b.Up, bp+"mlp.up_proj")
		lin(b.Down, bp+"mlp.down_proj")
	}
	rms(v.MergeNorm, "merger.ln_q")
	lin(v.MergeFC1, "merger.mlp.0")
	lin(v.MergeFC2, "merger.mlp.2")
	if lerr != nil {
		return nil, fmt.Errorf("qwen2.5-omni vision: %w", lerr)
	}
	return v, nil
}

func loadQwen25OmniTalker(c Qwen25OmniTalkerConfig, hf map[string]*tensor.Tensor, dev device.Device) (*Qwen25OmniTalker, error) {
	lmc := c.LM
	lm, err := NewLlama(lmc, dev)
	if err != nil {
		return nil, err
	}
	t := &Qwen25OmniTalker{Cfg: c, LM: lm, dev: dev}
	if t.CodecEmb, err = nn.NewEmbeddingUninit(lmc.VocabSize, c.EmbeddingSize, dtype.F32, dev); err != nil {
		return nil, err
	}
	if err := copyExactCast(t.CodecEmb.Weight, hf, "talker.model.embed_tokens.weight"); err != nil {
		return nil, err
	}
	hf["talker.model.embed_tokens.weight"] = lm.TokenEmb.Weight // the decoder's own table is never read
	head, ok := hf["talker.codec_head.weight"]
	if !ok {
		return nil, fmt.Errorf("qwen2.5-omni: missing talker.codec_head.weight")
	}
	hf["lm_head.weight"] = head
	delete(hf, "talker.codec_head.weight")
	if err := mapHFToLlamaPrefix(lm, hf, "talker.model."); err != nil {
		return nil, fmt.Errorf("qwen2.5-omni talker: %w", err)
	}
	if t.Proj, err = nn.NewLinearUninit(c.EmbeddingSize, lmc.HiddenSize, true, dtype.F32, dev); err != nil {
		return nil, err
	}
	if err := linFrom(t.Proj, hf, "talker.thinker_to_talker_proj"); err != nil {
		return nil, err
	}
	return t, nil
}

func loadQwen25OmniToken2Wav(dc Qwen25OmniDiTConfig, bc MiniMaxH3AudioConfig, hf map[string]*tensor.Tensor, dev device.Device) (*Qwen25OmniToken2Wav, error) {
	const dp = "token2wav.code2wav_dit_model."
	const bp = "token2wav.code2wav_bigvgan_model."
	d, err := newQwen25OmniDiT(dc, dev)
	if err != nil {
		return nil, err
	}
	// De-interleave the first head of to_q / to_k (the checkpoint's RoPE
	// layout) so the half-split rotation applies.
	Dh := dc.HeadDim
	for i := range d.Blocks {
		for _, n := range []string{"to_q", "to_k"} {
			for _, s := range []string{"weight", "bias"} {
				name := fmt.Sprintf("%stransformer_blocks.%d.attn.%s.%s", dp, i, n, s)
				src, ok := hf[name]
				if !ok {
					return nil, fmt.Errorf("qwen2.5-omni dit: missing %s", name)
				}
				v, err := kHostF32(src)
				if err != nil {
					return nil, err
				}
				per := len(v) / src.Dim(0)
				out := append([]float32(nil), v...)
				for j := range Dh {
					from := 2 * j
					if j >= Dh/2 {
						from = 2*(j-Dh/2) + 1
					}
					copy(out[j*per:(j+1)*per], v[from*per:(from+1)*per])
				}
				if hf[name], err = tensor.New(out, src.Shape().Dims(), device.CPU()); err != nil {
					return nil, err
				}
			}
		}
	}
	var lerr error
	lin := func(l *nn.Linear, name string) {
		if lerr == nil {
			lerr = linFrom(l, hf, dp+name)
		}
	}
	lin(d.TimeFC1, "time_embed.time_mlp.0")
	lin(d.TimeFC2, "time_embed.time_mlp.2")
	lin(d.InProj, "input_embed.proj")
	lin(d.NormOut, "norm_out.linear")
	lin(d.ProjOut, "proj_out")
	for i, b := range d.Blocks {
		p := fmt.Sprintf("transformer_blocks.%d.", i)
		lin(b.Mod, p+"attn_norm.linear")
		lin(b.Q, p+"attn.to_q")
		lin(b.K, p+"attn.to_k")
		lin(b.V, p+"attn.to_v")
		lin(b.O, p+"attn.to_out.0")
		lin(b.FF1, p+"ff.ff.0")
		lin(b.FF2, p+"ff.ff.3")
	}
	if lerr == nil {
		lerr = copyExactCast(d.CodecEmb.Weight, hf, dp+"text_embed.codec_embed.weight")
	}
	if lerr != nil {
		return nil, fmt.Errorf("qwen2.5-omni dit: %w", lerr)
	}
	if d.Spk, err = loadQwen25OmniECAPA(dc, hf, dp+"input_embed.spk_encoder."); err != nil {
		return nil, err
	}
	// BigVGAN's alias-free filters are buffers the checkpoint does not keep.
	f := kaiserSincFilter(0.25, 0.3, 12)
	for _, n := range []string{"activation_post.upsample.filter", "activation_post.downsample.lowpass.filter"} {
		if hf[bp+n], err = tensor.New(append([]float32(nil), f...), []int{1, 1, 12}, device.CPU()); err != nil {
			return nil, err
		}
	}
	voc, err := loadBigVGANDecoder(bc, hf, bp, "", dev)
	if err != nil {
		return nil, fmt.Errorf("qwen2.5-omni bigvgan: %w", err)
	}
	return &Qwen25OmniToken2Wav{DiT: d, Vocoder: voc, SampleRate: 24000}, nil
}

func kHostF32(t *tensor.Tensor) ([]float32, error) {
	var err error
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
	}
	return kHost(t)
}

func loadQwen25OmniECAPA(c Qwen25OmniDiTConfig, hf map[string]*tensor.Tensor, p string) (*qwen25OmniECAPA, error) {
	conv := func(name string, dil int, relu bool) (*ecapaConv, error) {
		w, ok := hf[name+".weight"]
		if !ok {
			return nil, fmt.Errorf("qwen2.5-omni speaker encoder: missing %s.weight", name)
		}
		wv, err := kHostF32(w)
		if err != nil {
			return nil, err
		}
		bt, ok := hf[name+".bias"]
		if !ok {
			return nil, fmt.Errorf("qwen2.5-omni speaker encoder: missing %s.bias", name)
		}
		bv, err := kHostF32(bt)
		if err != nil {
			return nil, err
		}
		delete(hf, name+".weight")
		delete(hf, name+".bias")
		return &ecapaConv{w: wv, b: bv, out: w.Dim(0), in: w.Dim(1), k: w.Dim(2), dil: dil, relu: relu, pad: true}, nil
	}
	ch, ks, ds := c.EncChannels, c.EncKernels, c.EncDilations
	n := len(ch)
	if n < 3 || len(ks) != n || len(ds) != n {
		return nil, fmt.Errorf("qwen2.5-omni speaker encoder: enc_channels %v, kernels %v, dilations %v", ch, ks, ds)
	}
	e := &qwen25OmniECAPA{melDim: c.MelDim, encDim: c.EncDim}
	var err error
	if e.first, err = conv(p+"blocks.0.conv", ds[0], true); err != nil {
		return nil, err
	}
	for i := 1; i < n-1; i++ {
		bp := fmt.Sprintf("%sblocks.%d.", p, i)
		b := &ecapaSERes{scale: c.EncRes2NetScale}
		if b.tdnn1, err = conv(bp+"tdnn1.conv", 1, true); err != nil {
			return nil, err
		}
		for j := range c.EncRes2NetScale - 1 {
			r, err := conv(fmt.Sprintf("%sres2net_block.blocks.%d.conv", bp, j), ds[i], true)
			if err != nil {
				return nil, err
			}
			b.res = append(b.res, r)
		}
		if b.tdnn2, err = conv(bp+"tdnn2.conv", 1, true); err != nil {
			return nil, err
		}
		if b.se1, err = conv(bp+"se_block.conv1", 1, true); err != nil {
			return nil, err
		}
		if b.se2, err = conv(bp+"se_block.conv2", 1, false); err != nil {
			return nil, err
		}
		e.blocks = append(e.blocks, b)
	}
	if e.mfa, err = conv(p+"mfa.conv", ds[n-1], true); err != nil {
		return nil, err
	}
	if e.aspTDNN, err = conv(p+"asp.tdnn.conv", 1, true); err != nil {
		return nil, err
	}
	if e.asp, err = conv(p+"asp.conv", 1, false); err != nil {
		return nil, err
	}
	if e.fc, err = conv(p+"fc", 1, false); err != nil {
		return nil, err
	}
	return e, nil
}

// qwen25OmniSpeakerBOS are the talker text-start tokens of the released
// voices (spk_dict.pt keeps them as plain ints, which light/pth skips).
var qwen25OmniSpeakerBOS = map[string]int64{"Ethan": 151870, "Chelsie": 151872}

// LoadQwen25OmniSpeakers reads spk_dict.pt from a repo or folder: the
// voices' speaker vectors and reference mels (F32 on the CPU).
func LoadQwen25OmniSpeakers(repo string) (map[string]*Qwen25OmniSpeaker, error) {
	path := filepath.Join(repo, "spk_dict.pt")
	if st, err := os.Stat(repo); err != nil || !st.IsDir() {
		if path, err = hub.Download(repo, "main", "spk_dict.pt"); err != nil {
			return nil, err
		}
	}
	ts, err := pth.Load(path, "", device.CPU())
	if err != nil {
		return nil, fmt.Errorf("spk_dict.pt: %w", err)
	}
	out := map[string]*Qwen25OmniSpeaker{}
	for name, t := range ts {
		voice, field, ok := strings.Cut(name, ".")
		if !ok {
			continue
		}
		s := out[voice]
		if s == nil {
			s = &Qwen25OmniSpeaker{Name: voice, BOS: -1}
			if b, ok := qwen25OmniSpeakerBOS[voice]; ok {
				s.BOS = b
			}
			out[voice] = s
		}
		if t.DType() != dtype.F32 {
			if t, err = ops.Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
		switch field {
		case "cond":
			s.Cond = t
		case "ref_mel":
			s.RefMel = t
		}
	}
	for n, s := range out {
		if s.Cond == nil || s.RefMel == nil || s.BOS < 0 {
			return nil, fmt.Errorf("spk_dict.pt: voice %q is incomplete (cond, ref_mel, known bos token)", n)
		}
	}
	return out, nil
}

package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen3-Omni (model_type qwen3_omni_moe, Qwen/Qwen3-Omni-30B-A3B-Instruct):
// a "thinker" that reads text, audio (the AuT encoder Qwen3-ASR also uses),
// images and video (the Qwen3-VL vision tower with deepstack) into a
// Qwen3-MoE decoder with interleaved MRoPE and writes text; a "talker" (a
// smaller MoE decoder with a gated shared expert) that turns the thinker's
// embeddings and hidden states into the first of NumCodeGroups codec codes
// per 80 ms frame, a dense "code predictor" that fills in the other codes
// of each frame; and "code2wav", a sliding-window transformer plus a
// ConvNeXt upsampler and a SnakeBeta convolutional decoder that turns the
// codes into 24 kHz audio. Mirrors transformers' modeling_qwen3_omni_moe.

// Qwen3OmniTokens are the special token ids the prompt and the talker use.
type Qwen3OmniTokens struct {
	IMStart, IMEnd, System, User, Assistant int64
	AudioStart, AudioEnd, Audio             int64
	Image, Video, VisionStart, VisionEnd    int64
	TTSPad, TTSBos, TTSEos                  int64
}

// Qwen3OmniConfig is what the model needs from config.json besides the
// decoders' own configs.
type Qwen3OmniConfig struct {
	Tokens Qwen3OmniTokens
	// PositionPerSecond is position_id_per_seconds: the temporal MRoPE
	// step of one second of video.
	PositionPerSecond float64
	EOS               []int64 // the thinker's end-of-turn tokens (<|im_end|>)
	Talker            Qwen3OmniTalkerConfig
	Code2Wav          Qwen3OmniCode2WavConfig
}

// Qwen3Omni is the loaded model. Talker and Code2Wav are nil when the
// model was loaded for text output only.
type Qwen3Omni struct {
	Cfg      Qwen3OmniConfig
	Audio    *Qwen3ASR     // AuT encoder + projector (its LM is Thinker)
	Vision   *Qwen35Vision // nil without a vision tower
	Thinker  *Llama
	Talker   *Qwen3OmniTalker
	Code2Wav *Qwen3OmniCode2Wav
	dev      device.Device
}

// Qwen3OmniOptions selects what LoadQwen3Omni builds.
type Qwen3OmniOptions struct {
	Speech bool // also load the talker, code predictor and code2wav
}

type qwen3OmniTextHF struct {
	VocabSize           int     `json:"vocab_size"`
	HiddenSize          int     `json:"hidden_size"`
	IntermediateSize    int     `json:"intermediate_size"`
	NumLayers           int     `json:"num_hidden_layers"`
	NumHeads            int     `json:"num_attention_heads"`
	NumKVHeads          int     `json:"num_key_value_heads"`
	HeadDim             int     `json:"head_dim"`
	MaxPositions        int     `json:"max_position_embeddings"`
	RmsEps              float64 `json:"rms_norm_eps"`
	RopeTheta           float64 `json:"rope_theta"`
	AttentionBias       bool    `json:"attention_bias"`
	NumExperts          int     `json:"num_experts"`
	NumLocalExperts     int     `json:"num_local_experts"` // the talker's num_experts as transformers writes it (attribute_map)
	NumExpertsPerTok    int     `json:"num_experts_per_tok"`
	MoEIntermediateSize int     `json:"moe_intermediate_size"`
	NormTopKProb        bool    `json:"norm_topk_prob"`
	DecoderSparseStep   int     `json:"decoder_sparse_step"`
	MLPOnlyLayers       []int   `json:"mlp_only_layers"`
	SharedExpertSize    int     `json:"shared_expert_intermediate_size"`
	RopeScaling         *struct {
		MRoPESection []int `json:"mrope_section"`
	} `json:"rope_scaling"`
	RopeParameters *struct {
		RopeTheta    float64 `json:"rope_theta"`
		MRoPESection []int   `json:"mrope_section"`
	} `json:"rope_parameters"`
}

// llama is the decoder's LlamaConfig (Qwen3: QK-norm, optional MoE and
// interleaved MRoPE sections).
func (t qwen3OmniTextHF) llama(wdt dtype.DType, moe bool) LlamaConfig {
	c := LlamaConfig{
		VocabSize: t.VocabSize, HiddenSize: t.HiddenSize, IntermediateSize: t.IntermediateSize,
		NumLayers: t.NumLayers, NumHeads: t.NumHeads, NumKVHeads: t.NumKVHeads, HeadDim: t.HeadDim,
		MaxPosition: t.MaxPositions, RopeBase: t.RopeTheta, RmsEps: t.RmsEps, QKVBias: t.AttentionBias,
		QKNorm: true, WeightDType: wdt, SkipInit: true,
	}
	if c.HeadDim == 0 {
		c.HeadDim = t.HiddenSize / t.NumHeads
	}
	if c.NumKVHeads == 0 {
		c.NumKVHeads = c.NumHeads
	}
	if c.RmsEps == 0 {
		c.RmsEps = 1e-6
	}
	if c.MaxPosition == 0 {
		c.MaxPosition = 32768
	}
	if p := t.RopeParameters; p != nil {
		if p.RopeTheta > 0 {
			c.RopeBase = p.RopeTheta
		}
		c.MRoPESection = p.MRoPESection
	}
	if s := t.RopeScaling; s != nil && len(s.MRoPESection) == 3 {
		c.MRoPESection = s.MRoPESection
	}
	if c.RopeBase == 0 {
		c.RopeBase = 1e6
	}
	if t.NumExperts == 0 {
		t.NumExperts = t.NumLocalExperts
	}
	if moe && t.NumExperts > 0 {
		c.NumExperts, c.NumExpertsPerTok, c.MoEIntermediateSize = t.NumExperts, t.NumExpertsPerTok, t.MoEIntermediateSize
		c.NormTopKProb, c.DecoderSparseStep, c.MLPOnlyLayers = t.NormTopKProb, t.DecoderSparseStep, t.MLPOnlyLayers
	}
	return c
}

type qwen3OmniHF struct {
	ModelType     string `json:"model_type"`
	ThinkerConfig struct {
		AudioConfig struct {
			NumMelBins       int `json:"num_mel_bins"`
			DModel           int `json:"d_model"`
			EncoderLayers    int `json:"encoder_layers"`
			EncoderHeads     int `json:"encoder_attention_heads"`
			EncoderFFN       int `json:"encoder_ffn_dim"`
			DownsampleHidden int `json:"downsample_hidden_size"`
			NWindow          int `json:"n_window"`
			NWindowInfer     int `json:"n_window_infer"`
			OutputDim        int `json:"output_dim"`
		} `json:"audio_config"`
		VisionConfig      *Qwen35VisionConfig `json:"vision_config"`
		TextConfig        qwen3OmniTextHF     `json:"text_config"`
		PositionPerSecond float64             `json:"position_id_per_seconds"`
		AudioStart        int64               `json:"audio_start_token_id"`
		AudioEnd          int64               `json:"audio_end_token_id"`
		Audio             int64               `json:"audio_token_id"`
		Image             int64               `json:"image_token_id"`
		Video             int64               `json:"video_token_id"`
		VisionStart       int64               `json:"vision_start_token_id"`
		VisionEnd         int64               `json:"vision_end_token_id"`
	} `json:"thinker_config"`
	TalkerConfig struct {
		TextConfig          qwen3OmniTextHF  `json:"text_config"`
		CodePredictorConfig qwen3OmniTextHF  `json:"code_predictor_config"`
		NumCodeGroups       int              `json:"num_code_groups"`
		AcceptHiddenLayer   int              `json:"accept_hidden_layer"`
		CodecEOS            int64            `json:"codec_eos_token_id"`
		CodecNothink        int64            `json:"codec_nothink_id"`
		CodecThinkBos       int64            `json:"codec_think_bos_id"`
		CodecThinkEos       int64            `json:"codec_think_eos_id"`
		CodecPad            int64            `json:"codec_pad_id"`
		CodecBos            int64            `json:"codec_bos_id"`
		AudioStart          int64            `json:"audio_start_token_id"`
		Audio               int64            `json:"audio_token_id"`
		Image               int64            `json:"image_token_id"`
		Video               int64            `json:"video_token_id"`
		VisionStart         int64            `json:"vision_start_token_id"`
		PositionPerSecond   float64          `json:"position_id_per_seconds"`
		Speakers            map[string]int64 `json:"speaker_id"`
	} `json:"talker_config"`
	Code2WavConfig Qwen3OmniCode2WavConfig `json:"code2wav_config"`
	IMStart        int64                   `json:"im_start_token_id"`
	IMEnd          int64                   `json:"im_end_token_id"`
	System         int64                   `json:"system_token_id"`
	User           int64                   `json:"user_token_id"`
	Assistant      int64                   `json:"assistant_token_id"`
	TTSPad         int64                   `json:"tts_pad_token_id"`
	TTSBos         int64                   `json:"tts_bos_token_id"`
	TTSEos         int64                   `json:"tts_eos_token_id"`
}

// IsQwen3OmniRepo reports whether repo's config.json is a qwen3_omni_moe
// checkpoint.
func IsQwen3OmniRepo(repo string) bool {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return false
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	var c struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &c) == nil && c.ModelType == "qwen3_omni_moe"
}

// LoadQwen3Omni loads a Qwen3-Omni checkpoint (a hub repo or a local
// directory). The decoders are built at weightDT (BF16 for the real 30B
// model); the audio and vision encoders and code2wav stay F32.
func LoadQwen3Omni(repo string, dev device.Device, weightDT dtype.DType, opts Qwen3OmniOptions) (*Qwen3Omni, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var hf qwen3OmniHF
	if err := json.Unmarshal(raw, &hf); err != nil {
		return nil, fmt.Errorf("qwen3_omni config: %w", err)
	}
	if hf.ModelType != "qwen3_omni_moe" {
		return nil, fmt.Errorf("qwen3_omni: model_type %q", hf.ModelType)
	}
	th := hf.ThinkerConfig
	m := &Qwen3Omni{dev: dev}
	m.Cfg.Tokens = Qwen3OmniTokens{
		IMStart: hf.IMStart, IMEnd: hf.IMEnd, System: hf.System, User: hf.User, Assistant: hf.Assistant,
		AudioStart: th.AudioStart, AudioEnd: th.AudioEnd, Audio: th.Audio, Image: th.Image, Video: th.Video,
		VisionStart: th.VisionStart, VisionEnd: th.VisionEnd, TTSPad: hf.TTSPad, TTSBos: hf.TTSBos, TTSEos: hf.TTSEos,
	}
	m.Cfg.PositionPerSecond = th.PositionPerSecond
	if m.Cfg.PositionPerSecond == 0 {
		m.Cfg.PositionPerSecond = 25
	}
	m.Cfg.EOS = []int64{hf.IMEnd}

	tensors, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadQwen3Omni: %w", err)
	}
	if !opts.Speech {
		for k := range tensors {
			if strings.HasPrefix(k, "talker.") || strings.HasPrefix(k, "code2wav.") {
				delete(tensors, k)
			}
		}
	}

	// Thinker decoder.
	lmCfg := th.TextConfig.llama(weightDT, true)
	lmCfg.ImageTokenID = th.Image
	if len(lmCfg.MRoPESection) != 3 {
		return nil, fmt.Errorf("qwen3_omni: thinker text_config has no mrope_section")
	}
	if m.Thinker, err = NewLlama(lmCfg, dev); err != nil {
		return nil, err
	}
	if err := renameTensor(tensors, "thinker.lm_head.weight", "lm_head.weight"); err != nil {
		return nil, err
	}
	if err := mapHFToLlamaPrefix(m.Thinker, tensors, "thinker.model."); err != nil {
		return nil, fmt.Errorf("qwen3_omni thinker: %w", err)
	}

	// Audio encoder.
	a := th.AudioConfig
	acfg := Qwen3ASRConfig{
		NumMelBins: a.NumMelBins, DModel: a.DModel, Layers: a.EncoderLayers, Heads: a.EncoderHeads, FFN: a.EncoderFFN,
		DownsampleHidden: a.DownsampleHidden, NWindow: a.NWindow, NWindowInfer: a.NWindowInfer, OutputDim: a.OutputDim,
		ChunkPositions: postConvLen(2 * a.NWindow), AudioTokenID: th.Audio, AudioStartID: th.AudioStart,
		AudioEndID: th.AudioEnd, EOS: m.Cfg.EOS,
	}
	if m.Audio, err = NewQwen3ASR(acfg, m.Thinker, dev); err != nil {
		return nil, err
	}
	const ap = "thinker.audio_tower."
	if err := m.Audio.loadEncoder(tensors, ap, ap+"proj1", ap+"proj2"); err != nil {
		return nil, fmt.Errorf("qwen3_omni audio: %w", err)
	}

	// Vision tower.
	if vc := th.VisionConfig; vc != nil && vc.Depth > 0 {
		if vc.InChannels == 0 {
			vc.InChannels = 3
		}
		if vc.NumPosEmbeddings == 0 {
			// The released config leaves it out; transformers'
			// Qwen3OmniMoeVisionEncoderConfig defaults to 2304 (48²).
			vc.NumPosEmbeddings = 2304
			if pe, ok := tensors["thinker.visual.pos_embed.weight"]; ok && pe.Rank() == 2 {
				vc.NumPosEmbeddings = pe.Dim(0)
			}
		}
		if m.Vision, err = loadQwen3OmniVision(*vc, tensors, "thinker.visual.", dev); err != nil {
			return nil, err
		}
	}

	if opts.Speech {
		if m.Talker, err = loadQwen3OmniTalker(hf, tensors, dev, weightDT); err != nil {
			return nil, err
		}
		m.Cfg.Talker = m.Talker.Cfg
		cw := hf.Code2WavConfig
		if m.Code2Wav, err = loadQwen3OmniCode2Wav(cw, tensors, "code2wav.", dev); err != nil {
			return nil, err
		}
		m.Cfg.Code2Wav = m.Code2Wav.Cfg
	}
	return m, nil
}

// renameTensor moves hf[from] to hf[to].
func renameTensor(hf map[string]*tensor.Tensor, from, to string) error {
	t, ok := hf[from]
	if !ok {
		return fmt.Errorf("missing tensor %q", from)
	}
	delete(hf, from)
	hf[to] = t
	return nil
}

// loadQwen3OmniVision builds the Qwen3-VL tower from Qwen3-Omni's names
// (merger.ln_q / mlp.0 / mlp.2, merger_list.<i>.* for deepstack).
func loadQwen3OmniVision(cfg Qwen35VisionConfig, hf map[string]*tensor.Tensor, p string, dev device.Device) (*Qwen35Vision, error) {
	m, err := newQwen35Vision(cfg, dev)
	if err != nil {
		return nil, err
	}
	pw, ok := hf[p+"patch_embed.proj.weight"]
	if !ok {
		return nil, fmt.Errorf("qwen3_omni vision: no %spatch_embed.proj.weight", p)
	}
	if pw, err = pw.Reshape(pw.Dim(0), cfg.patchDim()); err != nil { // Conv3d kernel = stride → linear
		return nil, err
	}
	hf[p+"patch_embed.proj.weight"] = pw
	var lerr error
	lin := func(l *nn.Linear, name string) {
		if lerr == nil {
			lerr = copyExactCast(l.W, hf, p+name+".weight")
		}
		if lerr == nil {
			lerr = copyExactCast(l.B, hf, p+name+".bias")
		}
	}
	ln := func(l *nn.LayerNorm, name string) {
		if lerr == nil {
			lerr = copyExactCast(l.Gamma, hf, p+name+".weight")
		}
		if lerr == nil {
			lerr = copyExactCast(l.Beta, hf, p+name+".bias")
		}
	}
	lin(m.PatchEmbed, "patch_embed.proj")
	if lerr == nil {
		lerr = copyExactCast(m.PosEmbed, hf, p+"pos_embed.weight")
	}
	for i, b := range m.Blocks {
		bp := fmt.Sprintf("blocks.%d.", i)
		ln(b.Norm1, bp+"norm1")
		ln(b.Norm2, bp+"norm2")
		lin(b.QKV, bp+"attn.qkv")
		lin(b.Proj, bp+"attn.proj")
		lin(b.FC1, bp+"mlp.linear_fc1")
		lin(b.FC2, bp+"mlp.linear_fc2")
	}
	ln(m.MergeNorm, "merger.ln_q")
	lin(m.MergeFC1, "merger.mlp.0")
	lin(m.MergeFC2, "merger.mlp.2")
	for i, d := range m.Deepstack {
		dp := fmt.Sprintf("merger_list.%d.", i)
		ln(d.Norm, dp+"ln_q")
		lin(d.FC1, dp+"mlp.0")
		lin(d.FC2, dp+"mlp.2")
	}
	if lerr != nil {
		return nil, fmt.Errorf("qwen3_omni vision: %w", lerr)
	}
	return m, nil
}

// Device returns the device the weights live on.
func (m *Qwen3Omni) Device() device.Device { return m.dev }

// EncodeAudio runs the audio encoder and projector on a (NumMelBins ×
// frames) row-major log-mel spectrogram (Whisper's 128-bin features at 16
// kHz) whose first validFrames are real, frames zero-padded to a multiple
// of 2·n_window. Returns (AudioTokens(validFrames), hidden) thinker
// embeddings.
func (m *Qwen3Omni) EncodeAudio(mel []float32, validFrames int) (*tensor.Tensor, error) {
	enc, err := m.Audio.Encode(mel, validFrames)
	if err != nil {
		return nil, err
	}
	return m.Audio.Project(enc)
}

// AudioTokens is the number of <|audio_pad|> tokens validFrames mel
// frames become.
func (m *Qwen3Omni) AudioTokens(validFrames int) int { return m.Audio.Cfg.AudioTokens(validFrames) }

// PadMel zero-pads a (bins × frames) row-major mel to the encoder's chunk
// length and returns it with the frame count to pass as validFrames.
func (m *Qwen3Omni) PadMel(mel []float32) ([]float32, int, error) {
	bins := m.Audio.Cfg.NumMelBins
	if len(mel)%bins != 0 || len(mel) == 0 {
		return nil, 0, fmt.Errorf("qwen3_omni: mel length %d is not a multiple of %d bins", len(mel), bins)
	}
	frames := len(mel) / bins
	ch := m.Audio.Cfg.ChunkFrames()
	padded := (frames + ch - 1) / ch * ch
	if padded == frames {
		return mel, frames, nil
	}
	out := make([]float32, bins*padded)
	for b := range bins {
		copy(out[b*padded:], mel[b*frames:(b+1)*frames])
	}
	return out, frames, nil
}

// Qwen3OmniVisual is one encoded image or video for the thinker.
type Qwen3OmniVisual struct {
	Grid           [3]int  // (t, h, w) in patches
	SecondsPerGrid float64 // video only: seconds per temporal patch (temporal_patch_size / fps)
	Merged         *tensor.Tensor
	Deep           []*tensor.Tensor
}

// EncodeVision runs the vision tower on preprocessed patches (N, C·T·P·P)
// of one image or video with grid (t, h, w).
func (m *Qwen3Omni) EncodeVision(pixels *tensor.Tensor, grid [3]int, secondsPerGrid float64) (*Qwen3OmniVisual, error) {
	if m.Vision == nil {
		return nil, fmt.Errorf("qwen3_omni: no vision tower")
	}
	merged, deep, err := m.Vision.ForwardDeepstack(pixels, [][3]int{grid})
	if err != nil {
		return nil, err
	}
	return &Qwen3OmniVisual{Grid: grid, SecondsPerGrid: secondsPerGrid, Merged: merged, Deep: deep}, nil
}

// Qwen3OmniPrompt is one thinker input: token ids with one placeholder run
// per medium and the encoded media for those runs, in prompt order.
type Qwen3OmniPrompt struct {
	IDs    []int64
	Audio  []*tensor.Tensor // projected audio (S, hidden) per <|audio_pad|> run
	Images []*Qwen3OmniVisual
	Videos []*Qwen3OmniVisual
	// AudioInVideo marks the videos as carrying their own sound: an
	// <|audio_start|> run right after a video's <|vision_start|> holds
	// its audio and video tokens interleaved (Qwen3OmniVideoPlaceholders);
	// transformers' use_audio_in_video.
	AudioInVideo bool
}

// Qwen3OmniRopeTokens are the ids Qwen3OmniRopeIndex looks for (the thinker's
// or the talker's own config).
type Qwen3OmniRopeTokens struct {
	Image, Video, Audio, VisionStart, AudioStart int64
}

// Qwen3OmniRopeIndex returns the three MRoPE position streams of a prompt
// and the decode delta: transformers' get_rope_index, step by step. Text
// advances all streams together; each medium in prompt order (the next
// <|vision_start|> or <|audio_start|>) takes its start token(s) as text,
// then an audio run one position per token (audioLens[i] tokens), an image
// or video run (start + t·step, start + row, start + col) over its merged
// grid (step position_id_per_seconds, times the seconds per temporal
// patch for video), or, for a video with its own sound (<|vision_start|>
// right before <|audio_start|>), both runs merged by temporal position;
// the end token(s) follow the last position written. With audioInVideo
// false, such a video counts as its audio clip (as transformers does).
// Without images and videos the positions are plain 0..T-1.
func Qwen3OmniRopeIndex(ids []int64, tk Qwen3OmniRopeTokens, images, videos []*Qwen3OmniVisual, audioLens []int, merge int, perSecond float64, audioInVideo bool) ([3][]int64, int64, error) {
	var pos [3][]int64
	if len(images) == 0 && len(videos) == 0 {
		for s := range 3 {
			pos[s] = make([]int64, len(ids))
			for i := range ids {
				pos[s][i] = int64(i)
			}
		}
		return pos, 0, nil
	}
	n := len(ids)
	var imageNums, videoNums, audioNums int
	has := map[int64]bool{}
	for i, id := range ids {
		has[id] = true
		if id == tk.AudioStart {
			audioNums++
		}
		if id == tk.VisionStart && i+1 < n {
			switch next := ids[i+1]; {
			case next == tk.Image:
				imageNums++
			case audioInVideo && next == tk.AudioStart, !audioInVideo && next == tk.Video:
				videoNums++
			}
		}
	}
	index := func(tok int64, from int) (int, error) {
		for i := from; i < n; i++ {
			if ids[i] == tok {
				return i, nil
			}
		}
		return 0, fmt.Errorf("qwen3_omni: no token %d after position %d", tok, from)
	}
	// chunks are the [3][]float64 position blocks in order; last is the
	// largest position of the most recent one (transformers' st_idx).
	var t, h, w []float64
	lastMax := -1.0
	push := func(ct, ch, cw []float64) {
		t, h, w = append(t, ct...), append(h, ch...), append(w, cw...)
		lastMax = math.Inf(-1)
		for i := range ct {
			lastMax = max(lastMax, ct[i], ch[i], cw[i])
		}
	}
	line := func(start float64, k int) {
		c := make([]float64, k)
		for i := range c {
			c[i] = start + float64(i)
		}
		push(c, c, c)
	}
	visual := func(start float64, v *Qwen3OmniVisual, step float64) (ct, ch, cw []float64) {
		gh, gw := v.Grid[1]/merge, v.Grid[2]/merge
		for tt := range v.Grid[0] {
			for r := range gh {
				for c := range gw {
					ct = append(ct, start+float64(tt)*step)
					ch = append(ch, start+float64(r))
					cw = append(cw, start+float64(c))
				}
			}
		}
		return
	}
	multimodal := imageNums + videoNums + audioNums
	if audioInVideo {
		multimodal = imageNums + audioNums
	}
	st, imageIdx, videoIdx, audioIdx := 0, 0, 0, 0
	remainImages, remainVideos, remainAudios := imageNums, videoNums, audioNums
	audioLen := func() (int, error) {
		if audioIdx >= len(audioLens) {
			return 0, fmt.Errorf("qwen3_omni: more audio runs than audio clips (%d)", len(audioLens))
		}
		return audioLens[audioIdx], nil
	}
	for range multimodal {
		stIdx := lastMax + 1
		edVision, edAudio := n+1, n+1
		var err error
		if (has[tk.Image] || has[tk.Video]) && (remainVideos > 0 || remainImages > 0) {
			if edVision, err = index(tk.VisionStart, st); err != nil {
				return pos, 0, err
			}
		}
		if has[tk.Audio] && remainAudios > 0 {
			if edAudio, err = index(tk.AudioStart, st); err != nil {
				return pos, 0, err
			}
		}
		minEd := min(edVision, edAudio)
		if minEd > n {
			return pos, 0, fmt.Errorf("qwen3_omni: media count does not match the prompt")
		}
		textLen := minEd - st
		if textLen != 0 {
			line(stIdx, textLen)
			stIdx += float64(textLen)
		}
		bos, eos := 1, 1
		if minEd == edVision && edVision+1 == edAudio {
			bos, eos = 2, 2
		}
		line(stIdx, bos)
		stIdx += float64(bos)
		switch {
		case minEd == edAudio:
			al, err := audioLen()
			if err != nil {
				return pos, 0, err
			}
			line(stIdx, al)
			st += textLen + bos + al + eos
			audioIdx++
			remainAudios--
		case minEd == edVision && edVision+1 < n && ids[edVision+1] == tk.Image:
			if imageIdx >= len(images) {
				return pos, 0, fmt.Errorf("qwen3_omni: more image runs than images (%d)", len(images))
			}
			v := images[imageIdx]
			push(visual(stIdx, v, perSecond))
			st += textLen + bos + v.Grid[0]*v.Grid[1]*v.Grid[2]/(merge*merge) + eos
			imageIdx++
			remainImages--
		case minEd == edVision && edVision+1 < n && ids[edVision+1] == tk.Video:
			if videoIdx >= len(videos) {
				return pos, 0, fmt.Errorf("qwen3_omni: more video runs than videos (%d)", len(videos))
			}
			v := videos[videoIdx]
			push(visual(stIdx, v, v.SecondsPerGrid*perSecond))
			st += textLen + bos + v.Grid[0]*v.Grid[1]*v.Grid[2]/(merge*merge) + eos
			videoIdx++
			remainVideos--
		case minEd == edVision && edVision+1 == edAudio:
			if videoIdx >= len(videos) {
				return pos, 0, fmt.Errorf("qwen3_omni: more video runs than videos (%d)", len(videos))
			}
			al, err := audioLen()
			if err != nil {
				return pos, 0, err
			}
			v := videos[videoIdx]
			vt, vh, vw := visual(stIdx, v, v.SecondsPerGrid*perSecond)
			vi, ai := 0, 0
			for vi < len(vt) && ai < al {
				if vt[vi] <= stIdx+float64(ai) {
					push(vt[vi:vi+1], vh[vi:vi+1], vw[vi:vi+1])
					vi++
				} else {
					line(stIdx+float64(ai), 1)
					ai++
				}
			}
			if vi < len(vt) {
				push(vt[vi:], vh[vi:], vw[vi:])
			}
			if ai < al {
				line(stIdx+float64(ai), al-ai)
			}
			st += textLen + bos + al + len(vt) + eos
			audioIdx++
			videoIdx++
			remainVideos--
			remainAudios--
		default:
			return pos, 0, fmt.Errorf("qwen3_omni: unexpected token %d after <|vision_start|>", ids[min(edVision+1, n-1)])
		}
		line(lastMax+1, eos)
	}
	if st < n {
		line(lastMax+1, n-st)
	}
	if len(t) != n {
		return pos, 0, fmt.Errorf("qwen3_omni: %d positions for %d tokens (media placeholders do not match their grids)", len(t), n)
	}
	top := math.Inf(-1)
	for s, c := range [3][]float64{t, h, w} {
		pos[s] = make([]int64, n)
		for i, v := range c {
			pos[s][i] = int64(math.Round(v))
			top = max(top, v)
		}
	}
	return pos, int64(math.Round(top)) + 1 - int64(n), nil
}

// forwardMRoPEEmbeds runs embeddings h (1, T, D) at the three-stream
// positions pos, adding deep[i] (1, T, D) after decoder layer i.
func (m *Llama) forwardMRoPEEmbeds(h *tensor.Tensor, pos [3][]int64, deep []*tensor.Tensor, cache *KVCache) (*tensor.Tensor, error) {
	if len(m.Cfg.MRoPESection) != 3 {
		return nil, fmt.Errorf("Llama: no mrope_section")
	}
	if len(pos[0]) != h.Dim(1) {
		return nil, fmt.Errorf("Llama: %d positions for %d embeddings", len(pos[0]), h.Dim(1))
	}
	c, s, err := m.qwen3VLMRoPETables(pos, h.Device())
	if err != nil {
		return nil, err
	}
	if act := h.DType(); act != dtype.F32 {
		if c, err = ops.Cast(c, act); err != nil {
			return nil, err
		}
		if s, err = ops.Cast(s, act); err != nil {
			return nil, err
		}
	}
	m.mrope, m.deepstack = &[2]*tensor.Tensor{c, s}, deep
	defer func() { m.mrope, m.deepstack = nil, nil }()
	return m.ForwardEmbeds(h, cache)
}

// Qwen3OmniState is a thinker conversation in progress.
type Qwen3OmniState struct {
	Cache *KVCache
	Delta int64          // MRoPE decode delta
	IDs   []int64        // the prompt
	Fed   []int64        // generated tokens fed back so far
	Embed *tensor.Tensor // (1, T, D) prompt input embeddings, media spliced in
	// Hidden is the prompt's hidden_states[accept_hidden_layer] (1, T, D),
	// kept when the talker is loaded.
	Hidden *tensor.Tensor
	// The prompt's media grids (the talker's MRoPE positions need them).
	Images, Videos []*Qwen3OmniVisual
	AudioLens      []int // tokens per audio clip, in prompt order
}

// embedPrompt builds the input embeddings (media spliced in at their
// placeholder runs) and the deepstack additions of a prompt.
func (m *Qwen3Omni) embedPrompt(p Qwen3OmniPrompt) (*tensor.Tensor, []*tensor.Tensor, error) {
	tk := m.Cfg.Tokens
	ids, err := tensor.New(p.IDs, []int{1, len(p.IDs)}, m.dev)
	if err != nil {
		return nil, nil, err
	}
	h, err := m.Thinker.Embed(ids)
	if err != nil {
		return nil, nil, err
	}
	cat := func(ts []*tensor.Tensor) (*tensor.Tensor, error) {
		if len(ts) == 1 {
			return ts[0], nil
		}
		return ops.Concat(ts, 0)
	}
	count := func(tok int64) int {
		n := 0
		for _, id := range p.IDs {
			if id == tok {
				n++
			}
		}
		return n
	}
	if len(p.Audio) > 0 {
		a, err := cat(p.Audio)
		if err != nil {
			return nil, nil, err
		}
		if h, err = scatterImage(h, p.IDs, tk.Audio, a); err != nil {
			return nil, nil, fmt.Errorf("qwen3_omni audio: %w", err)
		}
	} else if count(tk.Audio) > 0 {
		return nil, nil, fmt.Errorf("qwen3_omni: audio placeholders without audio")
	}
	visual := []struct {
		tok int64
		vs  []*Qwen3OmniVisual
	}{{tk.Image, p.Images}, {tk.Video, p.Videos}}
	nDeep := 0
	for _, v := range visual {
		if len(v.vs) == 0 {
			if count(v.tok) > 0 {
				return nil, nil, fmt.Errorf("qwen3_omni: image or video placeholders without media")
			}
			continue
		}
		var rows []*tensor.Tensor
		for _, x := range v.vs {
			rows = append(rows, x.Merged)
			nDeep = max(nDeep, len(x.Deep))
		}
		r, err := cat(rows)
		if err != nil {
			return nil, nil, err
		}
		if h, err = scatterImage(h, p.IDs, v.tok, r); err != nil {
			return nil, nil, fmt.Errorf("qwen3_omni visual: %w", err)
		}
	}
	var deep []*tensor.Tensor
	for i := range nDeep {
		d, err := tensor.Zeros(h.DType(), []int{1, h.Dim(1), h.Dim(2)}, m.dev)
		if err != nil {
			return nil, nil, err
		}
		for _, v := range visual {
			if len(v.vs) == 0 {
				continue
			}
			var rows []*tensor.Tensor
			for _, x := range v.vs {
				if i >= len(x.Deep) {
					return nil, nil, fmt.Errorf("qwen3_omni: media with different deepstack depths")
				}
				rows = append(rows, x.Deep[i])
			}
			r, err := cat(rows)
			if err != nil {
				return nil, nil, err
			}
			if d, err = scatterImage(d, p.IDs, v.tok, r); err != nil {
				return nil, nil, err
			}
		}
		deep = append(deep, d)
	}
	return h, deep, nil
}

// Prefill runs the thinker on a prompt and returns the conversation state
// and the last position's logits (V) on the CPU.
func (m *Qwen3Omni) Prefill(p Qwen3OmniPrompt) (*Qwen3OmniState, []float32, error) {
	merge := 2
	if m.Vision != nil {
		merge = m.Vision.Cfg.SpatialMergeSize
	}
	tk := m.Cfg.Tokens
	var lens []int
	for _, a := range p.Audio {
		lens = append(lens, a.Dim(0))
	}
	rt := Qwen3OmniRopeTokens{Image: tk.Image, Video: tk.Video, Audio: tk.Audio, VisionStart: tk.VisionStart, AudioStart: tk.AudioStart}
	pos, delta, err := Qwen3OmniRopeIndex(p.IDs, rt, p.Images, p.Videos, lens, merge, m.Cfg.PositionPerSecond, p.AudioInVideo)
	if err != nil {
		return nil, nil, err
	}
	h, deep, err := m.embedPrompt(p)
	if err != nil {
		return nil, nil, err
	}
	st := &Qwen3OmniState{Cache: NewKVCache(m.Thinker.Cfg.NumLayers), Delta: delta, IDs: p.IDs, Embed: h, Images: p.Images, Videos: p.Videos, AudioLens: lens}
	if m.Talker != nil {
		m.Thinker.CaptureLayer = m.Talker.Cfg.AcceptHiddenLayer
		defer func() { m.Thinker.CaptureLayer, m.Thinker.Captured = 0, nil }()
	}
	logits, err := m.Thinker.forwardMRoPEEmbeds(h, pos, deep, st.Cache)
	if err != nil {
		return nil, nil, err
	}
	if m.Talker != nil {
		st.Hidden = m.Thinker.Captured
		if st.Hidden == nil {
			if m.Talker.Cfg.AcceptHiddenLayer != 0 {
				return nil, nil, fmt.Errorf("qwen3_omni: accept_hidden_layer %d outside the thinker's %d layers", m.Talker.Cfg.AcceptHiddenLayer, m.Thinker.Cfg.NumLayers)
			}
			st.Hidden = h
		}
	}
	row, err := lastRow(logits)
	return st, row, err
}

// Step feeds one generated token and returns the next logits (V).
func (m *Qwen3Omni) Step(st *Qwen3OmniState, tok int64) ([]float32, error) {
	ids, err := tensor.New([]int64{tok}, []int{1, 1}, m.dev)
	if err != nil {
		return nil, err
	}
	h, err := m.Thinker.Embed(ids)
	if err != nil {
		return nil, err
	}
	p := int64(st.Cache.Len) + st.Delta
	logits, err := m.Thinker.forwardMRoPEEmbeds(h, [3][]int64{{p}, {p}, {p}}, nil, st.Cache)
	if err != nil {
		return nil, err
	}
	st.Fed = append(st.Fed, tok)
	return lastRow(logits)
}

// Qwen3OmniTextOptions controls GenerateText.
type Qwen3OmniTextOptions struct {
	MaxTokens int
	Sample    SampleOpts // zero value: greedy
	EOS       []int64    // default: <|im_end|>
	// OnToken, when set, receives each generated token as it is produced.
	OnToken func(id int64) bool // return false to stop
}

// GenerateText prefills the prompt and decodes up to MaxTokens tokens. The
// returned ids include the end-of-turn token when one was produced (the
// talker reads the thinker's output up to it).
func (m *Qwen3Omni) GenerateText(p Qwen3OmniPrompt, o Qwen3OmniTextOptions) (*Qwen3OmniState, []int64, error) {
	if o.MaxTokens <= 0 {
		o.MaxTokens = 1024
	}
	eos := o.EOS
	if len(eos) == 0 {
		eos = m.Cfg.EOS
	}
	st, row, err := m.Prefill(p)
	if err != nil {
		return nil, nil, err
	}
	var out []int64
	for len(out) < o.MaxTokens {
		next := int64(SampleLogits(row, o.Sample))
		out = append(out, next)
		if o.OnToken != nil && !o.OnToken(next) {
			break
		}
		stop := false
		for _, e := range eos {
			stop = stop || next == e
		}
		if stop || len(out) == o.MaxTokens {
			break
		}
		if row, err = m.Step(st, next); err != nil {
			return st, out, err
		}
	}
	return st, out, nil
}

// Speak turns a finished thinker turn into codec codes and audio: the
// talker reads st (the prompt's embeddings and hidden states) and the
// generated tokens (gen, as GenerateText returns them). Returns the codes
// (NumCodeGroups rows of frames) and the waveform at 24 kHz.
func (m *Qwen3Omni) Speak(st *Qwen3OmniState, gen []int64, o Qwen3OmniSpeechOptions) ([][]int64, []float32, error) {
	if m.Talker == nil || m.Code2Wav == nil {
		return nil, nil, fmt.Errorf("qwen3_omni: loaded without the talker (Qwen3OmniOptions.Speech)")
	}
	codes, err := m.talkerCodes(st, gen, o)
	if err != nil {
		return nil, nil, err
	}
	if len(codes) == 0 || len(codes[0]) == 0 {
		return codes, nil, nil
	}
	wav, err := m.Code2Wav.ChunkedDecode(codes, 300, 25)
	return codes, wav, err
}

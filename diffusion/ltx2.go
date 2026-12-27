package diffusion

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
	"github.com/sushvibez/light/video"
)

// LTX2 is diffusers' LTX2Pipeline (Lightricks/LTX-2: text to video with
// its soundtrack): Gemma 3 states of the prompt (every layer, normalised
// per layer), the text connectors, the joint audio-video DiT denoising
// video and audio latents together with LTX-2's guidance stack (CFG, STG,
// modality-isolation guidance and rescaling in x0 space; STG is a no-op
// for LTX-2's blocks, which have no perturbed attention), flow-match
// Euler, then the video VAE, and the audio VAE + vocoder for a stereo
// waveform. The distilled checkpoint (rootonchair/LTX-2-19b-distilled's
// transformer) runs with LTX2DistilledSigmas and no guidance. LTX-2.3
// pipelines (diffusers/LTX-2.3-Distilled-Diffusers: gated attention,
// prompt modulation, per-modality connectors, the BWE vocoder) load the
// same way.
type LTX2 struct {
	// TextEncoder is Gemma 3 (LTX-2, LTX-2.3) or Gemma 4 Unified (LTX-2.5).
	TextEncoder LTX2TextEncoder
	Tok         tokenizer.Tokenizer
	Connectors  *models.LTX2Connectors
	Transformer *models.LTX2Transformer
	VAE         *models.LTX2VAE
	AudioVAE    *models.LTX2AudioVAE
	Vocoder     *models.LTX2Vocoder
	Upsampler   *models.LTX2LatentUpsampler // loaded by Upsample
	// DurationHead (LTX-2.5's duration_head/, optional) picks the frame
	// count from the prompt when LTX2Options.Frames is 0.
	DurationHead *models.LTX2DurationHead
	// DiffusionDecoder (LTX-2.5's diffusion_decoder/) replaces the VAE's
	// convolutional decoder when present (LTX2LoadOptions.VAEDecoder keeps
	// the VAE's).
	DiffusionDecoder *models.LTX2DiffusionDecoder
	// TemporalUpsampler is the temporal latent upsampler (x2 frames),
	// loaded by UpsampleTemporal.
	TemporalUpsampler *models.LTX2LatentUpsampler
	Scheduler         *FlowMatchEuler
	Dev               device.Device

	// Notes, when set, receives one-line notices.
	Notes io.Writer

	cfg      models.LTX2Config
	encDev   device.Device
	audioDev device.Device
	dir      string
	repo     string
	opts     LTX2LoadOptions
	prompt   ltx2Prompt
}

// LTX2TextEncoder is what the pipeline needs of its text encoder: every
// hidden state of a prompt (models.Gemma3, models.Gemma4).
type LTX2TextEncoder interface {
	HiddenStates(tokens *tensor.Tensor) ([]*tensor.Tensor, error)
}

type ltx2Prompt struct {
	key, posKey        string
	video, audio       *tensor.Tensor // (1, L, D) connector states
	negVideo, negAudio *tensor.Tensor
	ids                []int64
	encodes            int
}

// LTX2DistilledSigmas is the distilled checkpoint's 8-step schedule
// (diffusers' DISTILLED_SIGMA_VALUES).
var LTX2DistilledSigmas = []float32{1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875}

// LTX2Stage2Sigmas is the two-stage pipeline's refinement schedule
// (diffusers' STAGE_2_DISTILLED_SIGMA_VALUES, the distilled schedule's
// tail), run unshifted after the 2x latent upsampler.
var LTX2Stage2Sigmas = []float32{0.909375, 0.725, 0.421875}

// LTX2LoadOptions adjust LoadLTX2.
type LTX2LoadOptions struct {
	TokenizerJSON string // overrides <repo>/tokenizer/tokenizer.json
	// Storage16 stores the text encoder, connectors and transformer at BF16
	// (the transformer computing at BF16 on CUDA, as diffusers runs it).
	Storage16     bool
	EncoderDevice device.Device // the text encoder's device (nil: dev)
	// Sequential keeps only the VAEs and scheduler resident: the text
	// encoder + connectors are loaded, run and freed before the transformer
	// loads, and the transformer is freed before decoding.
	Sequential bool
	// Transformer replaces <repo>/transformer (a folder: the distilled
	// checkpoint's, or a weight-only FP8 one from
	// scripts/verify/make_ltx2_fp8_real.py).
	Transformer string
	KeepFP8     bool // keep an FP8 transformer at 8 bits
	// F32Attention / ExactLinears: the transformer's attention at F32, and
	// with ExactLinears its linears' inputs unrounded too
	// (models.LTX2TransformerLoadOptions; parity checks, slower).
	F32Attention, ExactLinears bool
	// StreamBlocks keeps ResidentBlocks DiT blocks loaded and streams the
	// rest per forward pass, StreamSlots at a time.
	StreamBlocks   bool
	ResidentBlocks int
	StreamSlots    int
	// NoAudio skips the vocoder (no waveform; the audio latents are still
	// denoised, as the video depends on them).
	NoAudio bool
	// Upsampler is the latent upsampler's folder for Upsample /
	// GenerateTwoStage ("": the pipeline's latent_upsampler/, fetched
	// from the Hub repo on first use).
	Upsampler string
	// TemporalUpsampler is the temporal upsampler's folder ("": the
	// pipeline's temporal_latent_upsampler/, fetched on first use).
	TemporalUpsampler string
	// DurationHead replaces <repo>/duration_head (a folder or the
	// original ltx-2.5-duration-head-bf16.safetensors).
	DurationHead string
	// VAEDecoder decodes with the VAE's convolutional decoder even when the
	// pipeline has a diffusion decoder (LTX-2.5).
	VAEDecoder bool
	Notes      io.Writer
}

// ltx2Snapshot fetches what LoadLTX2 reads from a Hub repo: the component
// folders' configs and weights, without text_encoder's duplicate
// diffusion_pytorch_model shards, the latent upsampler, the root
// single-file checkpoints, and the transformer when it is overridden.
func ltx2Snapshot(repo string, skipTransformer, noAudio bool) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	idx, err := hub.Download(repo, "main", "model_index.json")
	if err != nil {
		return "", fmt.Errorf("ltx2: %s: %w", repo, err)
	}
	if err := ltx2CheckIndex(idx); err != nil {
		return "", err
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	fetch := func(name string) (string, error) {
		var path string
		var derr error
		for attempt := range 4 {
			if attempt > 0 {
				time.Sleep(time.Duration(attempt) * 2 * time.Second)
			}
			if path, derr = hub.Download(repo, "main", name); derr == nil {
				return path, nil
			}
		}
		return "", fmt.Errorf("ltx2: %s/%s: %w", repo, name, derr)
	}
	wanted := func(dir, rest string, weights bool) bool {
		switch {
		case dir == "text_encoder" && strings.HasPrefix(rest, "diffusion_pytorch_model"):
			return false
		case dir == "transformer" && skipTransformer && weights:
			return false
		case noAudio && dir == "vocoder" && weights:
			return false
		case !strings.Contains(rest, ".") || strings.HasSuffix(rest, ".mp4"):
			return false
		}
		return slices.Contains([]string{"text_encoder", "tokenizer", "transformer", "connectors", "vae", "audio_vae",
			"vocoder", "scheduler", "duration_head", "diffusion_decoder"}, dir)
	}
	// A folder with a shard index loads only the shards it names
	// (Lightricks/LTX-2.5-Diffusers keeps a second shard layout and a
	// single-file copy beside them in transformer/ and connectors/).
	shards := map[string]map[string]bool{}
	for _, f := range files {
		dir, rest, ok := strings.Cut(f.Name, "/")
		if !ok || !strings.HasSuffix(rest, ".safetensors.index.json") || !wanted(dir, rest, true) {
			continue
		}
		path, err := fetch(f.Name)
		if err != nil {
			return "", err
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return "", err
		}
		var ix struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(raw, &ix); err != nil {
			return "", fmt.Errorf("ltx2: %s: %w", f.Name, err)
		}
		if shards[dir] == nil {
			shards[dir] = map[string]bool{}
		}
		for _, s := range ix.WeightMap {
			shards[dir][s] = true
		}
	}
	for _, f := range files {
		dir, rest, ok := strings.Cut(f.Name, "/")
		if !ok {
			continue
		}
		weights := strings.HasSuffix(f.Name, ".safetensors") || strings.HasSuffix(f.Name, ".safetensors.index.json")
		if !wanted(dir, rest, weights) || strings.HasSuffix(rest, ".safetensors.index.json") {
			continue
		}
		if s := shards[dir]; s != nil && strings.HasSuffix(rest, ".safetensors") && !s[rest] {
			continue
		}
		if _, err := fetch(f.Name); err != nil {
			return "", err
		}
	}
	return filepath.Dir(idx), nil
}

// ltx2TextEncoders are the text encoders LoadLTX2 runs: Gemma 3 (LTX-2,
// LTX-2.3) and Gemma 4 Unified (LTX-2.5).
var ltx2TextEncoders = []string{"Gemma3ForConditionalGeneration", "Gemma4UnifiedForConditionalGeneration"}

// ltx2CheckIndex refuses a pipeline whose text encoder Light does not run,
// before its weights are fetched.
func ltx2CheckIndex(path string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var idx struct {
		TE []any `json:"text_encoder"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return err
	}
	if len(idx.TE) == 2 {
		if c, _ := idx.TE[1].(string); c != "" && !slices.Contains(ltx2TextEncoders, c) {
			return fmt.Errorf("ltx2: text encoder %s is not supported (%s)", c, strings.Join(ltx2TextEncoders, ", "))
		}
	}
	return nil
}

// LoadLTX2 loads an LTX2Pipeline folder (or Hub repo) such as
// Lightricks/LTX-2 or diffusers/LTX-2.3-Distilled-Diffusers.
func LoadLTX2(repo string, dev device.Device, o LTX2LoadOptions) (*LTX2, error) {
	dir, err := ltx2Snapshot(repo, o.Transformer != "", o.NoAudio)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class string `json:"_class_name"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	if idx.Class != "LTX2Pipeline" && idx.Class != "LTX2ImageToVideoPipeline" {
		return nil, fmt.Errorf("ltx2: %s is a %s, not an LTX2Pipeline", repo, idx.Class)
	}
	if err := ltx2CheckIndex(filepath.Join(dir, "model_index.json")); err != nil {
		return nil, err
	}
	p := &LTX2{Dev: dev, encDev: dev, dir: dir, repo: repo, opts: o, Notes: o.Notes}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	if p.cfg, err = models.ReadLTX2Config(p.transformerDir()); err != nil {
		return nil, fmt.Errorf("ltx2 transformer: %w", err)
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = filepath.Join(dir, "tokenizer", "tokenizer.json")
	}
	if _, err := os.Stat(tj); err == nil || o.TokenizerJSON != "" {
		if p.Tok, err = tokenizer.Load(tj); err != nil {
			return nil, fmt.Errorf("ltx2 tokenizer: %w", err)
		}
	}
	if !o.Sequential {
		if err := p.loadEncoder(); err != nil {
			return nil, err
		}
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
	}
	if p.VAE, err = models.LoadLTX2VAE(filepath.Join(dir, "vae"), dev); err != nil {
		return nil, fmt.Errorf("ltx2 vae: %w", err)
	}
	// The audio decoder and vocoder need Conv1d / ConvTranspose (CPU, CUDA):
	// on WebGPU they run on the CPU.
	p.audioDev = dev
	if device.IsWebGPU(dev) {
		p.audioDev = device.CPU()
	}
	if p.AudioVAE, err = models.LoadLTX2AudioVAE(filepath.Join(dir, "audio_vae"), p.audioDev); err != nil {
		return nil, fmt.Errorf("ltx2 audio_vae: %w", err)
	}
	if !o.NoAudio {
		if p.Vocoder, err = models.LoadLTX2Vocoder(filepath.Join(dir, "vocoder"), p.audioDev); err != nil {
			return nil, fmt.Errorf("ltx2 vocoder: %w", err)
		}
	}
	dh := o.DurationHead
	if dh == "" {
		if _, err := os.Stat(filepath.Join(dir, "duration_head", "config.json")); err == nil {
			dh = filepath.Join(dir, "duration_head")
		}
	}
	if dh != "" {
		if p.DurationHead, err = models.LoadLTX2DurationHead(dh); err != nil {
			return nil, fmt.Errorf("ltx2 duration_head: %w", err)
		}
	}
	if dd := filepath.Join(dir, "diffusion_decoder"); !o.VAEDecoder {
		if _, err := os.Stat(filepath.Join(dd, "config.json")); err == nil {
			if p.DiffusionDecoder, err = models.LoadLTX2DiffusionDecoder(dd, dev); err != nil {
				return nil, fmt.Errorf("ltx2 diffusion_decoder: %w", err)
			}
		}
	}
	if p.Scheduler, err = LoadFlowMatchEuler(filepath.Join(dir, "scheduler")); err != nil {
		return nil, fmt.Errorf("ltx2 scheduler: %w", err)
	}
	if p.cfg.InChannels != p.VAE.Cfg.LatentChannels || p.cfg.AudioInChannels != p.AudioVAE.PackedFeatures() {
		return nil, fmt.Errorf("ltx2: transformer in_channels %d / %d, VAEs give %d / %d", p.cfg.InChannels,
			p.cfg.AudioInChannels, p.VAE.Cfg.LatentChannels, p.AudioVAE.PackedFeatures())
	}
	return p, nil
}

func (p *LTX2) transformerDir() string {
	if p.opts.Transformer != "" {
		return p.opts.Transformer
	}
	return filepath.Join(p.dir, "transformer")
}

// DefaultImageCRF is the H.264 CRF diffusers re-compresses image
// conditions with (resolve_default_image_crf): 18 for LTX-2.5's Gemma 4
// pipelines, 33 before.
func (p *LTX2) DefaultImageCRF() int {
	var hf struct {
		ModelType string `json:"model_type"`
	}
	raw, err := os.ReadFile(filepath.Join(p.dir, "text_encoder", "config.json"))
	if err == nil && json.Unmarshal(raw, &hf) == nil && strings.HasPrefix(hf.ModelType, "gemma4") {
		return 18
	}
	return 33
}

func (p *LTX2) loadEncoder() error {
	load := func(f func() error) error { return f() }
	wdt := dtype.F32
	if p.opts.Storage16 {
		wdt = dtype.BF16
		load = func(f func() error) error { return nn.WithWeightStorage16(dtype.BF16, f) }
	}
	te := filepath.Join(p.dir, "text_encoder")
	var hf struct {
		ModelType string `json:"model_type"`
	}
	raw, err := os.ReadFile(filepath.Join(te, "config.json"))
	if err != nil {
		return fmt.Errorf("ltx2 text_encoder: %w", err)
	}
	if err := json.Unmarshal(raw, &hf); err != nil {
		return fmt.Errorf("ltx2 text_encoder: %w", err)
	}
	if strings.HasPrefix(hf.ModelType, "gemma4") { // LTX-2.5: Gemma 4 Unified
		g, err := models.LoadGemma4FromHF(te, p.encDev, wdt)
		if err != nil {
			return fmt.Errorf("ltx2 text_encoder: %w", err)
		}
		p.TextEncoder = g
	} else {
		g, err := models.LoadGemma3FromHF(te, p.encDev, wdt)
		if err != nil {
			return fmt.Errorf("ltx2 text_encoder: %w", err)
		}
		p.TextEncoder = g
	}
	return load(func() (err error) {
		if p.Connectors, err = models.LoadLTX2Connectors(filepath.Join(p.dir, "connectors"), p.encDev); err != nil {
			return fmt.Errorf("ltx2 connectors: %w", err)
		}
		return nil
	})
}

func (p *LTX2) loadTransformer() error {
	load := func(f func() error) error { return f() }
	if p.opts.Storage16 {
		load = func(f func() error) error { return nn.WithWeightStorage16Mixed(dtype.BF16, f) }
	}
	o := models.LTX2TransformerLoadOptions{KeepFP8: p.opts.KeepFP8, Stream: p.opts.StreamBlocks,
		Resident: p.opts.ResidentBlocks, Slots: p.opts.StreamSlots,
		F32Attention: p.opts.F32Attention, ExactLinears: p.opts.ExactLinears}
	return load(func() (err error) {
		if p.Transformer, err = models.LoadLTX2TransformerOpts(p.transformerDir(), p.Dev, o); err != nil {
			return fmt.Errorf("ltx2 transformer: %w", err)
		}
		return nil
	})
}

// LTX2Options control one generation. Guidance 0 takes LTX-2's defaults
// (diffusers' LTX2Pipeline): CFG 3 (audio 7), STG 1 (audio 1) at block 28,
// modality guidance 3 (audio 3), rescale 0.7 (audio 0.7). With Guidance
// set the other scales are as given: AudioGuidance 0 = Guidance, STG 0 =
// off, AudioSTG 0 = STG, Modality 0 = off, AudioModality 0 = Modality,
// AudioRescale 0 = Rescale (diffusers' `or` defaults). Scales <= 1 (STG
// and rescale 0) turn a term off; with every term off a step is one
// conditional pass (the distilled checkpoint).
type LTX2Options struct {
	Prompt, NegativePrompt string
	// PromptIDs / NegativeIDs replace the tokenized prompts (<bos> first).
	PromptIDs, NegativeIDs []int64
	Width, Height          int     // pixels (multiples of 32), default 768 x 512
	Frames                 int     // 1 + 8k, default 121
	FPS                    float64 // default 24
	// MotionSpeed scales the motion against real time (default 1): the
	// DiT's video positions use FPS / MotionSpeed (diffusers'
	// conditioning_frame_rate), the audio length and the duration head's
	// frames stay at FPS. Below 1 is slow motion (0.2: the Slow-Motion
	// LoRA's 5x).
	MotionSpeed float64
	Steps       int // default 40 (len(Sigmas) when set)
	// Sigmas replaces linspace(1, 1/Steps, Steps) before the scheduler's
	// shift (LTX2DistilledSigmas for the distilled transformer).
	Sigmas                  []float32
	Guidance, AudioGuidance float32
	Modality, AudioModality float32
	Rescale, AudioRescale   float32
	// STG / AudioSTG are spatio-temporal guidance scales: + s·(x0_c −
	// x0_stg), x0_stg from a pass with STGBlocks' self-attention perturbed
	// (LTX-2.3; a no-op for LTX-2's DiT, whose pass is skipped).
	STG, AudioSTG     float32
	STGBlocks         []int
	MaxSequenceLength int // default 1024
	Seed              uint64
	// Latents / AudioLatents are the initial noise as diffusers draws it
	// (randn of (1, C, F, H, W), then of (1, C, L, M)), not normalised.
	// With InitLatents they are the noise mixed in at NoiseScale.
	Latents, AudioLatents *tensor.Tensor
	// InitLatents / InitAudioLatents start from de-normalised latents (an
	// LTX2Result's, or Upsample's) instead of noise: normalised, then
	// NoiseScale·noise + (1 − NoiseScale)·latents (diffusers' latents=,
	// audio_latents=, noise_scale=). The size and the audio length follow
	// them. With Image as well, the first latent frame is held clean (the
	// image is not re-encoded: LTX2ImageToVideoPipeline's two-stage path).
	InitLatents, InitAudioLatents *tensor.Tensor
	NoiseScale                    float32
	// NoShift runs the sigmas as given (a scheduler without dynamic
	// shifting or terminal stretch, as the two-stage recipe's refinement
	// and the distilled checkpoint's scheduler).
	NoShift     bool
	SeparateCFG bool // conditional and unconditional passes in turn (not one batch of two)
	// OnStep sees the packed video (1, F·H·W, C) and audio (1, L, C·M)
	// latents (host copies) after each step.
	OnStep func(step int, video, audio *tensor.Tensor)
	// Image runs image-to-video (LTX2ImageToVideoPipeline): resized to
	// Width x Height (Pillow bilinear, as LTX-2's processor), its VAE latent is the first latent
	// frame, kept clean (timestep 0) through the steps. ImageCRF > 0 first
	// re-compresses it as one H.264 frame at that CRF through ffmpeg, as
	// diffusers does with PyAV (image_crf; LTX-2 trains with 33).
	Image    image.Image
	ImageCRF int
	// Keyframes are LTX2ConditionPipeline's conditions: images or videos
	// at latent frames (at 0 they replace the first frames; Image is the
	// image-to-video pipeline's first frame instead). With InitLatents they
	// are mixed in at NoiseScale (the two-stage recipe's refinement).
	// KeyframeNoise replaces the noise of the appended (index > 0) ones:
	// diffusers' draw for those tokens, packed (1, K·h·w, C).
	Keyframes     []LTX2Keyframe
	KeyframeNoise *tensor.Tensor
	// DecodeAudio also makes the waveform (audio VAE + vocoder);
	// SkipVideoDecode leaves Video nil (latents only).
	DecodeAudio, SkipVideoDecode bool
	// MinSeconds / MaxSeconds bound the duration head's pick when Frames
	// is 0 (default 1 and 20 s).
	MinSeconds, MaxSeconds float64
	// DecoderSteps is the diffusion decoder's step count (0: its config's,
	// 1 for LTX-2.5); its noise comes from Seed.
	DecoderSteps int
	// DecoderTiling decodes with the diffusion decoder in overlapping
	// tiles when the latents exceed one (nil: one pass).
	DecoderTiling *models.LTX2DecodeTiling

	keepTransformer bool // GenerateTwoStage's first pass: no Sequential release
	// teach (tests only, nil otherwise) replaces the latents each step
	// starts from and sees the velocities it takes: the real check's
	// teacher pass (ltx2_23_real_test.go).
	teach *ltx2Teach
}

// ltx2Teach is LTX2Options.teach: before overwrites the packed video and
// audio latents step i starts from (in place); vel sees the guided video
// and audio velocities of step i (host values, not to be kept); block, when
// set, sees step i's hidden states after transformer block bi
// (LTX2Transformer.OnBlock; device tensors valid during the call).
type ltx2Teach struct {
	before func(i int, x, ax []float32) error
	vel    func(i int, v, a []float32)
	block  func(i, bi int, x, ax *tensor.Tensor)
}

// LTX2Keyframe is a condition of LTX2ConditionPipeline: an image, or a
// video (several frames), the clip should pass through. It is resized to
// cover the clip's size and centre-cropped (torch's bilinear, no
// antialiasing), VAE-encoded (mode) and normalised. At Index 0 its latent
// frames replace the clip's first ones; at a later index they are
// appended to the noisy sequence as extra tokens placed from the pixel
// frame (Index − 1)·8 + 1 (an image: a one-frame extent; over FPS /
// MotionSpeed) and dropped at the end. Each step conditioned frames run at
// timestep t·(1 − Strength) and the prediction is blended toward the clean
// latent by Strength (1 holds them clean). A video is trimmed to 1 + 8k
// frames that fit in the clip. CRF > 0 first round-trips an image (not a
// video) through H.264 (diffusers' default for LTX-2.5 is 18).
type LTX2Keyframe struct {
	Image    image.Image
	Video    []image.Image // a multi-frame condition (instead of Image)
	Index    int           // latent frame, 0..F−1 (0 not with LTX2Options.Image); negative counts from the end (−1: the last)
	Strength float32       // 0 means 1
	CRF      int
}

// LTX2Result is a generated clip and its soundtrack.
type LTX2Result struct {
	Video        *tensor.Tensor // (1, 3, F, H, W) in [0, 1] on the CPU (nil with SkipVideoDecode)
	Latents      *tensor.Tensor // denoised video latents (1, C, f, h, w), de-normalised (diffusers' output_type="latent")
	AudioLatents *tensor.Tensor // denoised audio latents (1, C, L, M), de-normalised
	Audio        *tensor.Tensor // (1, channels, samples) waveform in [-1, 1] on the CPU (DecodeAudio)
	SampleRate   int
	Frames       int     // the clip's frame count (the duration head's pick when Frames was 0)
	Seconds      float64 // the duration head's prediction (0 when not used)
	IDs          []int64
	Sigmas       []float32
}

// guidance resolves the scales (see LTX2Options).
func (o *LTX2Options) guidance() {
	if o.Guidance == 0 {
		o.Guidance, o.AudioGuidance, o.Modality, o.AudioModality, o.Rescale, o.AudioRescale = 3, 7, 3, 3, 0.7, 0.7
		o.STG, o.AudioSTG = 1, 1
		if o.STGBlocks == nil {
			o.STGBlocks = []int{28}
		}
		return
	}
	if o.AudioGuidance == 0 {
		o.AudioGuidance = o.Guidance
	}
	if o.AudioSTG == 0 {
		o.AudioSTG = o.STG
	}
	if o.Modality == 0 {
		o.Modality = 1
	}
	if o.AudioModality == 0 {
		o.AudioModality = o.Modality
	}
	if o.AudioRescale == 0 {
		o.AudioRescale = o.Rescale
	}
}

// tokenize is _get_gemma_prompt_embeds' tokenizer call: the stripped
// prompt with <bos>, truncated to max tokens (the left padding is not
// passed: the connectors replace it).
func (p *LTX2) tokenize(prompt string, max int) ([]int64, error) {
	if p.Tok == nil {
		return nil, fmt.Errorf("ltx2: no tokenizer (pass LTX2Options.PromptIDs or LTX2LoadOptions.TokenizerJSON)")
	}
	prompt = strings.TrimSpace(prompt)
	var raw []int32
	if te, ok := p.Tok.(tokenizer.TemplateEncoder); ok {
		raw = te.EncodeWithSpecial(prompt)
	} else {
		raw = p.Tok.Encode(prompt)
	}
	if len(raw) > max {
		raw = raw[:max]
	}
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	return ids, nil
}

// EncodeIDs runs ids through Gemma 3 and the connectors: the video and
// audio text states (1, L, D) on the pipeline's device.
func (p *LTX2) EncodeIDs(ids []int64, L int) (*tensor.Tensor, *tensor.Tensor, error) {
	if len(ids) == 0 || len(ids) > L {
		return nil, nil, fmt.Errorf("ltx2: %d prompt tokens (1..%d)", len(ids), L)
	}
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	hs, err := p.TextEncoder.HiddenStates(x)
	if err != nil {
		return nil, nil, err
	}
	st, err := p.Connectors.TextStates(hs, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	v, a, err := p.Connectors.Forward(st, L)
	if err != nil {
		return nil, nil, err
	}
	if v, err = v.To(p.Dev); err != nil {
		return nil, nil, err
	}
	if a, err = a.To(p.Dev); err != nil {
		return nil, nil, err
	}
	return v, a, nil
}

// Encodes counts text encoder runs.
func (p *LTX2) Encodes() int { return p.prompt.encodes }

// ltx2Shifted applies the scheduler's shift (exponential time shift at mu
// under dynamic shifting, else the static shift) and terminal stretch to
// base sigmas in F32, with the terminal 0 appended.
func ltx2Shifted(s *FlowMatchEuler, base []float32, mu float64) []float32 {
	n := len(base)
	out := make([]float32, n+1)
	for i, sg := range base {
		if s.UseDynamicShifting {
			e := float32(math.Exp(mu))
			sg = e / (e + (1/sg - 1))
		} else {
			sh := float32(s.Shift)
			sg = sh * sg / (1 + (sh-1)*sg)
		}
		out[i] = sg
	}
	s.stretch(out, n)
	return out
}

// ltx2Mu is calculate_shift for the video's token count.
func ltx2Mu(s *FlowMatchEuler, seq int) float64 {
	m := (s.MaxShift - s.BaseShift) / float64(s.MaxImageSeqLen-s.BaseImageSeqLen)
	return float64(seq)*m + (s.BaseShift - m*float64(s.BaseImageSeqLen))
}

// rescaleStd is the unbiased standard deviation of v (torch.std).
func rescaleStd(v []float32) float32 {
	var mean float64
	for _, x := range v {
		mean += float64(x)
	}
	mean /= float64(len(v))
	var ss float64
	for _, x := range v {
		d := float64(x) - mean
		ss += d * d
	}
	return float32(math.Sqrt(ss / float64(len(v)-1)))
}

// ltx2Guide is one stream's guided velocity on the host (F32 as the
// pipeline computes it): predictions converted to x0 = x − v·σ, x0_c +
// (g−1)(x0_c − x0_u) + s(x0_c − x0_stg) + (m−1)(x0_c − x0_iso), rescaled
// toward x0_c's std (rescale_noise_cfg), back to a velocity (x − x0)/σ.
// uncond / stg / iso nil leave their terms out.
func ltx2Guide(x, cond, uncond, stg, iso []float32, sigma, g, s, m, rescale float32) []float32 {
	gd := ltx2GuideX0(x, cond, uncond, stg, iso, sigma, g, s, m, rescale)
	out := make([]float32, len(x))
	for i := range out {
		out[i] = float32(x[i]-gd[i]) / sigma
	}
	return out
}

// ltx2GuideX0 is ltx2Guide's guided (and rescaled) x0.
func ltx2GuideX0(x, cond, uncond, stg, iso []float32, sigma, g, s, m, rescale float32) []float32 {
	n := len(x)
	x0 := func(v []float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = x[i] - float32(v[i]*sigma)
		}
		return out
	}
	c := x0(cond)
	gd := make([]float32, n)
	copy(gd, c)
	if uncond != nil {
		u := x0(uncond)
		for i := range gd {
			gd[i] = gd[i] + float32((g-1)*float32(c[i]-u[i]))
		}
	}
	if stg != nil {
		st := x0(stg)
		for i := range gd {
			gd[i] = gd[i] + float32(s*float32(c[i]-st[i]))
		}
	}
	if iso != nil {
		is := x0(iso)
		for i := range gd {
			gd[i] = gd[i] + float32((m-1)*float32(c[i]-is[i]))
		}
	}
	if rescale > 0 {
		f := rescaleStd(c) / rescaleStd(gd)
		keep := float32(1 - float64(rescale))
		for i := range gd {
			gd[i] = float32(rescale*float32(gd[i]*f)) + float32(keep*gd[i])
		}
	}
	return gd
}

// host copies a tensor's F32 values to the host.
func host(t *tensor.Tensor) ([]float32, error) {
	c, err := ops.Cast(t, dtype.F32)
	if err != nil {
		return nil, err
	}
	if c, err = c.To(device.CPU()); err != nil {
		return nil, err
	}
	if c, err = c.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...), nil
}

// ltx2Noise is n standard normal values from the seed (not torch's stream).
func ltx2Noise(n int, rng *rand.Rand) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(rng.NormFloat64())
	}
	return out
}

// packVideo is (1, C, F, H, W) → (1, F·H·W, C) host values.
func packVideo(t *tensor.Tensor) ([]float32, error) {
	p, err := t.Permute(0, 2, 3, 4, 1)
	if err != nil {
		return nil, err
	}
	return host(p)
}

// packAudio is (1, C, L, M) → (1, L, C·M) host values.
func packAudio(t *tensor.Tensor) ([]float32, error) {
	p, err := t.Permute(0, 2, 1, 3)
	if err != nil {
		return nil, err
	}
	return host(p)
}

// Generate runs text-to-video (with audio latents, and the waveform when
// DecodeAudio).
func (p *LTX2) Generate(o LTX2Options) (*LTX2Result, error) {
	if o.Width == 0 {
		o.Width = 768
	}
	if o.Height == 0 {
		o.Height = 512
	}
	// Frames 0 with a duration head (LTX-2.5): the head picks the length
	// from the prompt once it is encoded.
	auto := o.Frames == 0 && o.InitLatents == nil && p.DurationHead != nil
	if o.Frames == 0 && !auto {
		o.Frames = 121
	}
	if o.FPS == 0 {
		o.FPS = 24
	}
	if o.MotionSpeed == 0 {
		o.MotionSpeed = 1
	}
	if o.MotionSpeed < 0 {
		return nil, fmt.Errorf("ltx2: motion speed %g", o.MotionSpeed)
	}
	if o.MinSeconds == 0 {
		o.MinSeconds = 1
	}
	if o.MaxSeconds == 0 {
		o.MaxSeconds = 20
	}
	if o.MaxSequenceLength == 0 {
		o.MaxSequenceLength = 1024
	}
	base := o.Sigmas
	if base == nil {
		if o.Steps == 0 {
			o.Steps = 40
		}
		base = make([]float32, o.Steps)
		for i := range base {
			lin := 1.0
			if o.Steps > 1 {
				lin = 1 + float64(i)*((1/float64(o.Steps)-1)/float64(o.Steps-1))
			}
			base[i] = float32(lin)
		}
	}
	o.guidance()
	ss, ts := p.VAE.SpatialScale(), p.VAE.TemporalScale()
	if o.InitLatents != nil {
		if o.InitLatents.Rank() != 5 || o.InitLatents.Dim(0) != 1 || o.InitLatents.Dim(1) != p.cfg.InChannels {
			return nil, fmt.Errorf("ltx2: init latents %v, want (1, %d, F, H, W)", o.InitLatents.Shape(), p.cfg.InChannels)
		}
		o.Frames = (o.InitLatents.Dim(2)-1)*ts + 1
		o.Height, o.Width = o.InitLatents.Dim(3)*ss, o.InitLatents.Dim(4)*ss
	}
	if o.Width%ss != 0 || o.Height%ss != 0 {
		return nil, fmt.Errorf("ltx2: width and height must be multiples of %d", ss)
	}
	if !auto && (o.Frames-1)%ts != 0 {
		return nil, fmt.Errorf("ltx2: frames must be 1 + %d·k", ts)
	}
	cfg := o.Guidance > 1 || o.AudioGuidance > 1
	iso := o.Modality > 1 || o.AudioModality > 1
	var stgBlocks []int
	for _, b := range o.STGBlocks {
		if b >= 0 && b < p.cfg.NumLayers {
			stgBlocks = append(stgBlocks, b)
		}
	}
	// Without perturbed attention (LTX-2) the STG pass is the conditional
	// one: its term is zero.
	stg := (o.STG > 0 || o.AudioSTG > 0) && p.cfg.Perturbed() && len(stgBlocks) > 0
	pt := newPhaseTimer()
	L := o.MaxSequenceLength
	ids := o.PromptIDs
	var err error
	if ids == nil {
		if ids, err = p.tokenize(o.Prompt, L); err != nil {
			return nil, err
		}
	}
	neg := o.NegativeIDs
	if cfg && neg == nil {
		if neg, err = p.tokenize(o.NegativePrompt, L); err != nil {
			return nil, err
		}
	}
	key, posKey := fmt.Sprint(ids, "|", neg, "|", L), fmt.Sprint(ids, "|", L)
	pr := &p.prompt
	// Without guidance only the prompt's own states are needed: a cached
	// encoding of the same prompt serves whatever its negative was.
	reuse := pr.video != nil && pr.posKey == posKey && (!cfg || (pr.key == key && pr.negVideo != nil))
	if !reuse {
		if p.TextEncoder == nil {
			if err := p.loadEncoder(); err != nil {
				return nil, err
			}
			pt.mark("load encoder", nil)
		}
		*pr = ltx2Prompt{encodes: pr.encodes}
		if pr.video, pr.audio, err = p.EncodeIDs(ids, L); err != nil {
			return nil, err
		}
		pr.encodes++
		if cfg {
			if pr.negVideo, pr.negAudio, err = p.EncodeIDs(neg, L); err != nil {
				return nil, err
			}
			pr.encodes++
		}
		pr.key, pr.posKey, pr.ids = key, posKey, ids
		pt.mark("encode", pr.video)
	} else if p.Notes != nil {
		fmt.Fprintln(p.Notes, "reusing prompt embeddings")
	}
	var seconds float64
	if auto {
		if seconds, err = p.DurationHead.Seconds(pr.video, pr.audio); err != nil {
			return nil, err
		}
		o.Frames = models.LTX2DurationFrames(seconds, o.FPS, ts, o.MinSeconds, o.MaxSeconds)
		if p.Notes != nil {
			fmt.Fprintf(p.Notes, "duration head: %.2f s, %d frames at %g fps\n", seconds, o.Frames, o.FPS)
		}
	}
	if p.opts.Sequential && p.TextEncoder != nil {
		p.TextEncoder, p.Connectors = nil, nil
		releaseMemory()
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	C, F, h, w := p.cfg.InChannels, (o.Frames-1)/ts+1, o.Height/ss, o.Width/ss
	A := int(math.RoundToEven(float64(o.Frames) / o.FPS * p.AudioVAE.LatentsPerSecond()))
	Ca, M := p.AudioVAE.Cfg.LatentChannels, p.AudioVAE.LatentMelBins()
	if o.InitAudioLatents != nil {
		A = o.InitAudioLatents.Dim(2)
	}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	var x, ax []float32
	if o.Latents != nil {
		if o.Latents.Rank() != 5 || o.Latents.Dim(1) != C || o.Latents.Dim(2) != F || o.Latents.Dim(3) != h || o.Latents.Dim(4) != w {
			return nil, fmt.Errorf("ltx2: latents %v, want (1, %d, %d, %d, %d)", o.Latents.Shape(), C, F, h, w)
		}
		if x, err = packVideo(o.Latents); err != nil {
			return nil, err
		}
	} else {
		v, err := tensor.New(ltx2Noise(C*F*h*w, rng), []int{1, C, F, h, w}, device.CPU())
		if err != nil {
			return nil, err
		}
		if x, err = packVideo(v); err != nil {
			return nil, err
		}
	}
	if o.AudioLatents != nil {
		if o.AudioLatents.Rank() != 4 || o.AudioLatents.Dim(1) != Ca || o.AudioLatents.Dim(2) != A || o.AudioLatents.Dim(3) != M {
			return nil, fmt.Errorf("ltx2: audio latents %v, want (1, %d, %d, %d)", o.AudioLatents.Shape(), Ca, A, M)
		}
		if ax, err = packAudio(o.AudioLatents); err != nil {
			return nil, err
		}
	} else {
		a, err := tensor.New(ltx2Noise(Ca*A*M, rng), []int{1, Ca, A, M}, device.CPU())
		if err != nil {
			return nil, err
		}
		if ax, err = packAudio(a); err != nil {
			return nil, err
		}
	}
	S, Fa := F*h*w, Ca*M
	var cond []float32
	rawNoise := x // the draw, before InitLatents mixes it in (index-0 conditions re-mix theirs)
	if len(o.Keyframes) > 0 && o.InitLatents != nil {
		rawNoise = append([]float32(nil), x...)
	}
	if o.InitLatents != nil {
		var initV, initA []float32
		if initV, err = p.initVideo(o.InitLatents); err != nil {
			return nil, err
		}
		if o.Image != nil { // the first latent frame stays clean
			cond = append([]float32(nil), initV[:h*w*C]...)
		}
		ltx2Noised(x, initV, o.NoiseScale)
		copy(x, cond)
		if o.InitAudioLatents != nil {
			if initA, err = p.initAudio(o.InitAudioLatents, Ca, A, M); err != nil {
				return nil, err
			}
			ltx2Noised(ax, initA, o.NoiseScale)
		}
	}
	// Image-to-video: the image's normalised latent replaces the first
	// latent frame's tokens (diffusers' init * mask + noise * (1 − mask)).
	if o.Image != nil && o.InitLatents == nil {
		if cond, err = p.imageLatent(o.Image, o.Width, o.Height, o.ImageCRF); err != nil {
			return nil, err
		}
		copy(x, cond)
		pt.mark("encode image", nil)
	}
	// Conditions (LTX2ConditionPipeline): index 0 overwrites the first
	// latent frames, later indices append latent frames of extra tokens;
	// each conditioned token starts at noise · m + clean · (1 − m), m = (1 −
	// strength) · the noise scale (diffusers' order of operations).
	ns := float32(1)
	if o.InitLatents != nil {
		ns = o.NoiseScale
	}
	var kfClean []float32
	var kfStrength, kfTimes []float32 // per appended latent frame
	var fmask, fclean []float32       // index-0 conditions: per base latent frame, the clean base tokens
	if len(o.Keyframes) > 0 {
		type encoded struct {
			lat      []float32
			idx, pix int
			st       float32
		}
		var encs []encoded
		K := 0
		for k, kf := range o.Keyframes {
			idx := kf.Index
			if idx < 0 {
				idx = (idx%F + F) % F
			}
			if idx >= F {
				return nil, fmt.Errorf("ltx2: condition %d at latent frame %d of %d", k, kf.Index, F)
			}
			if idx == 0 && o.Image != nil {
				return nil, fmt.Errorf("ltx2: condition %d at latent frame 0 with Image (the first frame is Image)", k)
			}
			st := kf.Strength
			if st == 0 {
				st = 1
			}
			frames := kf.Video
			if frames == nil {
				if kf.Image == nil {
					return nil, fmt.Errorf("ltx2: condition %d has no image", k)
				}
				frames = []image.Image{kf.Image}
			}
			start := max((idx-1)*ts+1, 0)
			n := min(len(frames), o.Frames-start)
			n = (n-1)/ts*ts + 1
			lat, err := p.conditionLatent(frames[:n], o.Width, o.Height, kf.CRF)
			if err != nil {
				return nil, fmt.Errorf("ltx2 condition %d: %w", k, err)
			}
			encs = append(encs, encoded{lat, idx, n, st})
			if idx > 0 {
				K += len(lat) / (h * w * C)
			}
		}
		pt.mark("encode conditions", nil)
		var kn []float32
		if K > 0 {
			if o.KeyframeNoise != nil {
				if o.KeyframeNoise.Shape().NumElements() != K*h*w*C {
					return nil, fmt.Errorf("ltx2: keyframe noise %v, want (1, %d, %d)", o.KeyframeNoise.Shape(), K*h*w, C)
				}
				if kn, err = host(o.KeyframeNoise); err != nil {
					return nil, err
				}
			} else {
				kn = ltx2Noise(K*h*w*C, rng)
			}
		}
		fpsc := float32(o.FPS / o.MotionSpeed)
		for _, e := range encs {
			if e.idx == 0 {
				if fmask == nil {
					fmask, fclean = make([]float32, F), make([]float32, S*C)
				}
				nf := len(e.lat) / (h * w * C)
				for f := range nf {
					fmask[f] = e.st
				}
				copy(fclean, e.lat)
				continue
			}
			mk := (1 - e.st) * ns
			nf := len(e.lat) / (h * w * C)
			off := len(kfClean)
			for j, c := range e.lat {
				x = append(x, float32(kn[off+j]*mk)+float32(c*(1-mk)))
			}
			kfClean = append(kfClean, e.lat...)
			pf := (e.idx-1)*ts + 1
			for j := range nf {
				a, b := float32(pf+j*ts), float32(pf+(j+1)*ts)
				if e.pix == 1 {
					b = a + 1
				}
				kfStrength = append(kfStrength, e.st)
				kfTimes = append(kfTimes, float32(a/fpsc+b/fpsc)/2)
			}
		}
		if fmask != nil { // the first frames re-mixed from the draw
			for f, m := range fmask {
				if m == 0 {
					continue
				}
				mk := (1 - m) * ns
				for j := f * h * w * C; j < (f+1)*h*w*C; j++ {
					x[j] = float32(rawNoise[j]*mk) + float32(fclean[j]*(1-mk))
				}
			}
		}
	}
	K := len(kfStrength)
	St := S + K*h*w
	var sig []float32
	if o.NoShift {
		sig = append(append(make([]float32, 0, len(base)+1), base...), 0)
	} else {
		sig = ltx2Shifted(p.Scheduler, base, ltx2Mu(p.Scheduler, St))
	}
	upload := func(v []float32, shape ...int) (*tensor.Tensor, error) { return tensor.New(v, shape, p.Dev) }
	cat := func(a, b *tensor.Tensor) (*tensor.Tensor, error) { return ops.Concat([]*tensor.Tensor{a, b}, 0) }
	var both, abth *tensor.Tensor
	if cfg && !o.SeparateCFG {
		if both, err = cat(pr.negVideo, pr.video); err != nil {
			return nil, err
		}
		if abth, err = cat(pr.negAudio, pr.audio); err != nil {
			return nil, err
		}
	}
	tr := p.Transformer
	for i := range len(sig) - 1 {
		if o.teach != nil && o.teach.before != nil {
			if err := o.teach.before(i, x, ax); err != nil {
				return nil, fmt.Errorf("ltx2 step %d (teacher): %w", i, err)
			}
		}
		t := float32(sig[i] * 1000)
		endProfile := stepProfile(i, p.Dev)
		in := models.LTX2Inputs{Timesteps: []float32{t}, Sigma: []float32{t}, F: F, H: h, W: w, FPS: o.FPS / o.MotionSpeed,
			KeyframeTimes: kfTimes}
		run := func(text, atext *tensor.Tensor, B int, isolate bool, stgb []int) ([]float32, []float32, error) {
			vx, ax2 := x, ax
			if B == 2 {
				vx = append(append(make([]float32, 0, 2*len(x)), x...), x...)
				ax2 = append(append(make([]float32, 0, 2*len(ax)), ax...), ax...)
			}
			vt, err := upload(vx, B, St, C)
			if err != nil {
				return nil, nil, err
			}
			at, err := upload(ax2, B, A, Fa)
			if err != nil {
				return nil, nil, err
			}
			in := in
			in.Video, in.Audio, in.Text, in.AText, in.Isolate, in.STGBlocks = vt, at, text, atext, isolate, stgb
			if cond != nil || K > 0 || fmask != nil { // per latent frame: conditions at t·(1 − strength)
				G := F + K
				ts := make([]float32, B*G)
				for b := range B {
					for f := range F {
						switch {
						case fmask != nil:
							ts[b*G+f] = t * (1 - fmask[f])
						case f > 0 || cond == nil:
							ts[b*G+f] = t
						}
					}
					for k, st := range kfStrength {
						ts[b*G+F+k] = t * (1 - st)
					}
				}
				in.Timesteps, in.AudioTimesteps = ts, []float32{t}
			}
			if o.teach != nil && o.teach.block != nil {
				step := i
				tr.OnBlock = func(bi int, x, ax *tensor.Tensor) { o.teach.block(step, bi, x, ax) }
			}
			vo, ao, err := tr.Forward(in)
			tr.OnBlock = nil
			if err != nil {
				return nil, nil, err
			}
			hv, err := host(vo)
			if err != nil {
				return nil, nil, err
			}
			ha, err := host(ao)
			return hv, ha, err
		}
		var vc, ac, vu, au, vs, as, vi, ai []float32
		switch {
		case cfg && both != nil:
			v2, a2, err := run(both, abth, 2, false, nil)
			if err != nil {
				return nil, fmt.Errorf("ltx2 step %d: %w", i, err)
			}
			vu, vc = v2[:len(x)], v2[len(x):]
			au, ac = a2[:len(ax)], a2[len(ax):]
		case cfg:
			if vc, ac, err = run(pr.video, pr.audio, 1, false, nil); err != nil {
				return nil, fmt.Errorf("ltx2 step %d: %w", i, err)
			}
			if vu, au, err = run(pr.negVideo, pr.negAudio, 1, false, nil); err != nil {
				return nil, fmt.Errorf("ltx2 step %d (uncond): %w", i, err)
			}
		default:
			if vc, ac, err = run(pr.video, pr.audio, 1, false, nil); err != nil {
				return nil, fmt.Errorf("ltx2 step %d: %w", i, err)
			}
		}
		if stg {
			if vs, as, err = run(pr.video, pr.audio, 1, false, stgBlocks); err != nil {
				return nil, fmt.Errorf("ltx2 step %d (STG): %w", i, err)
			}
		}
		if iso {
			if vi, ai, err = run(pr.video, pr.audio, 1, true, nil); err != nil {
				return nil, fmt.Errorf("ltx2 step %d (isolated): %w", i, err)
			}
		}
		s0, s1 := sig[i], sig[i+1]
		var vg []float32
		if K == 0 && fmask == nil {
			vg = ltx2Guide(x, vc, vu, vs, vi, s0, o.Guidance, o.STG, o.Modality, o.Rescale)
		} else { // the conditions' x0 blended toward their clean latents
			x0 := ltx2GuideX0(x, vc, vu, vs, vi, s0, o.Guidance, o.STG, o.Modality, o.Rescale)
			for f, m := range fmask {
				if m == 0 {
					continue
				}
				for j := f * h * w * C; j < (f+1)*h*w*C; j++ {
					x0[j] = float32(x0[j]*(1-m)) + float32(fclean[j]*m)
				}
			}
			for k, st := range kfStrength {
				off := S*C + k*h*w*C
				for j := range h * w * C {
					x0[off+j] = float32(x0[off+j]*(1-st)) + float32(kfClean[k*h*w*C+j]*st)
				}
			}
			vg = make([]float32, len(x))
			for j := range vg {
				vg[j] = float32(x[j]-x0[j]) / s0
			}
		}
		ag := ltx2Guide(ax, ac, au, as, ai, s0, o.AudioGuidance, o.AudioSTG, o.AudioModality, o.AudioRescale)
		if o.teach != nil && o.teach.vel != nil {
			o.teach.vel(i, vg, ag)
		}
		dt := s1 - s0
		for j := range x {
			x[j] = x[j] + float32(dt*vg[j])
		}
		for j := range ax {
			ax[j] = ax[j] + float32(dt*ag[j])
		}
		copy(x, cond) // the scheduler steps frames 1.. only
		endProfile()
		pt.mark(fmt.Sprintf("step %d", i), nil)
		if o.OnStep != nil {
			vt, _ := tensor.New(append([]float32(nil), x[:S*C]...), []int{1, S, C}, device.CPU())
			at, _ := tensor.New(append([]float32(nil), ax...), []int{1, A, Fa}, device.CPU())
			o.OnStep(i, vt, at)
		}
	}
	if p.opts.Sequential && !o.keepTransformer {
		p.Transformer = nil
		releaseMemory()
	}
	res := &LTX2Result{IDs: ids, Sigmas: sig, Frames: o.Frames, Seconds: seconds}
	// Unpack and de-normalise.
	vt, err := tensor.New(x[:S*C], []int{1, F, h, w, C}, p.Dev)
	if err != nil {
		return nil, err
	}
	if vt, err = permuteVideo(vt); err != nil {
		return nil, err
	}
	if res.Latents, err = p.VAE.DenormalizeLatents(vt); err != nil {
		return nil, err
	}
	at, err := tensor.New(ax, []int{1, A, Fa}, p.Dev)
	if err != nil {
		return nil, err
	}
	if at, err = p.AudioVAE.Denormalize(at); err != nil {
		return nil, err
	}
	if res.AudioLatents, err = p.AudioVAE.Unpack(at); err != nil {
		return nil, err
	}
	if !o.SkipVideoDecode {
		var vid *tensor.Tensor
		if p.DiffusionDecoder != nil {
			p.DiffusionDecoder.Tiling = o.DecoderTiling
			vid, err = p.DiffusionDecoder.Decode(res.Latents, nil, o.DecoderSteps, o.Seed^0xd1ffd3c0de)
		} else {
			vid, err = p.VAE.Decode(res.Latents)
		}
		if err != nil {
			return nil, err
		}
		if res.Video, err = toUnitRange(vid); err != nil {
			return nil, err
		}
		pt.mark("decode", res.Video)
	}
	if o.DecodeAudio {
		if p.Vocoder == nil {
			return nil, fmt.Errorf("ltx2: the audio VAE / vocoder are not loaded (LTX2LoadOptions.NoAudio)")
		}
		az, err := res.AudioLatents.To(p.audioDev)
		if err != nil {
			return nil, err
		}
		mel, err := p.AudioVAE.Decode(az)
		if err != nil {
			return nil, err
		}
		wav, err := p.Vocoder.Forward(mel)
		if err != nil {
			return nil, err
		}
		if res.Audio, err = wav.To(device.CPU()); err != nil {
			return nil, err
		}
		res.SampleRate = p.Vocoder.SampleRate()
		pt.mark("decode audio", nil)
	}
	return res, nil
}

// permuteVideo is (1, F, H, W, C) → (1, C, F, H, W).
func permuteVideo(t *tensor.Tensor) (*tensor.Tensor, error) {
	p, err := t.Permute(0, 4, 1, 2, 3)
	if err != nil {
		return nil, err
	}
	return p.Contiguous()
}

// WriteWAVStereo16 writes interleaved 16-bit PCM of a (1, C, N) waveform
// in [-1, 1] (C channels, 1 or 2).
func WriteWAVStereo16(path string, wav *tensor.Tensor, rate int) error {
	v, err := host(wav)
	if err != nil {
		return err
	}
	if wav.Rank() != 3 || wav.Dim(0) != 1 {
		return fmt.Errorf("ltx2: waveform %v, want (1, C, N)", wav.Shape())
	}
	C, N := wav.Dim(1), wav.Dim(2)
	n := N * C * 2
	buf := make([]byte, 44+n)
	copy(buf[0:], "RIFF")
	binary.LittleEndian.PutUint32(buf[4:], uint32(36+n))
	copy(buf[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(buf[16:], 16)
	binary.LittleEndian.PutUint16(buf[20:], 1)
	binary.LittleEndian.PutUint16(buf[22:], uint16(C))
	binary.LittleEndian.PutUint32(buf[24:], uint32(rate))
	binary.LittleEndian.PutUint32(buf[28:], uint32(rate*C*2))
	binary.LittleEndian.PutUint16(buf[32:], uint16(C*2))
	binary.LittleEndian.PutUint16(buf[34:], 16)
	copy(buf[36:], "data")
	binary.LittleEndian.PutUint32(buf[40:], uint32(n))
	for i := range N {
		for c := range C {
			s := math.Round(float64(max(-1, min(1, v[c*N+i]))) * 32767)
			binary.LittleEndian.PutUint16(buf[44+2*(i*C+c):], uint16(int16(s)))
		}
	}
	return os.WriteFile(path, buf, 0o644)
}

// SaveLTX2 writes a result's clip to path at fps (.avi, .gif, or through
// ffmpeg) and, when it has a waveform, the soundtrack next to it
// (<path without extension>.wav); for .mp4 / .mkv / .mov with ffmpeg on
// PATH the soundtrack is also muxed into the video (AAC). It returns the
// files written.
func SaveLTX2(path string, res *LTX2Result, fps float64) ([]string, error) {
	if res.Video == nil {
		return nil, fmt.Errorf("ltx2: no decoded video")
	}
	ext := strings.ToLower(filepath.Ext(path))
	mux := res.Audio != nil && video.HaveFFmpeg() && (ext == ".mp4" || ext == ".mkv" || ext == ".mov")
	vpath := path
	if mux {
		vpath = strings.TrimSuffix(path, filepath.Ext(path)) + ".silent" + filepath.Ext(path)
	}
	if err := SaveWanVideo(vpath, res.Video, fps); err != nil {
		return nil, err
	}
	files := []string{path}
	if res.Audio == nil {
		return files, nil
	}
	wpath := strings.TrimSuffix(path, filepath.Ext(path)) + ".wav"
	if err := WriteWAVStereo16(wpath, res.Audio, res.SampleRate); err != nil {
		return nil, err
	}
	files = append(files, wpath)
	if mux {
		cmd := exec.Command("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", vpath, "-i", wpath,
			"-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", path)
		if out, err := cmd.CombinedOutput(); err != nil {
			return nil, fmt.Errorf("ltx2: ffmpeg mux: %v: %s", err, out)
		}
		os.Remove(vpath)
	}
	return files, nil
}

// imageLatent is the image-to-video conditioning frame, packed (h·w·C
// values): the image (optionally H.264 re-compressed at crf), resized to
// w x h with Pillow's bilinear, in [-1, 1], through the VAE encoder's mean,
// normalised.
func (p *LTX2) imageLatent(img image.Image, w, h, crf int) ([]float32, error) {
	var err error
	if crf > 0 {
		if img, err = ltx2RecompressH264(img, crf); err != nil {
			return nil, err
		}
	}
	rgb, iw, ih := models.ImageRGB(img)
	if iw != w || ih != h {
		rgb = models.ResizeRGBBilinear(rgb, iw, ih, w, h)
	}
	px := make([]float32, 3*h*w)
	for c := range 3 {
		for i := range h * w {
			px[c*h*w+i] = float32(rgb[i*3+c])/255*2 - 1
		}
	}
	x, err := tensor.New(px, []int{1, 3, 1, h, w}, p.Dev)
	if err != nil {
		return nil, err
	}
	z, err := p.VAE.EncodeMean(x)
	if err != nil {
		return nil, err
	}
	if z, err = p.VAE.NormalizeLatents(z); err != nil {
		return nil, err
	}
	return packVideo(z)
}

// conditionLatent is a condition's latent, packed (f·h·w·C values):
// diffusers' preprocess_conditions (an image H.264 re-compressed at crf
// first; every frame scaled to cover w x h, rounding up, with torch's
// bilinear interpolation without antialiasing, centre-cropped, x/127.5 − 1),
// through the VAE encoder's mean, normalised.
func (p *LTX2) conditionLatent(frames []image.Image, w, h, crf int) ([]float32, error) {
	n := len(frames)
	px := make([]float32, 3*n*h*w)
	for f, img := range frames {
		var err error
		if n == 1 && crf > 0 {
			if img, err = ltx2RecompressH264(img, crf); err != nil {
				return nil, err
			}
		}
		rgb, iw, ih := models.ImageRGB(img)
		sc := max(float64(h)/float64(ih), float64(w)/float64(iw))
		nh, nw := int(math.Ceil(float64(ih)*sc)), int(math.Ceil(float64(iw)*sc))
		src := make([]float32, 3*ih*iw)
		for c := range 3 {
			for i := range ih * iw {
				src[c*ih*iw+i] = float32(rgb[i*3+c])
			}
		}
		if nh != ih || nw != iw {
			t, err := tensor.New(src, []int{1, 3, ih, iw}, device.CPU())
			if err != nil {
				return nil, err
			}
			if t, err = ops.UpsampleBilinear2d(t, nh, nw, false); err != nil {
				return nil, err
			}
			if src, err = host(t); err != nil {
				return nil, err
			}
		}
		top, left := (nh-h)/2, (nw-w)/2
		for c := range 3 {
			for y := range h {
				for x := range w {
					px[((c*n+f)*h+y)*w+x] = src[(c*nh+top+y)*nw+left+x]/127.5 - 1
				}
			}
		}
	}
	x, err := tensor.New(px, []int{1, 3, n, h, w}, p.Dev)
	if err != nil {
		return nil, err
	}
	z, err := p.VAE.EncodeMean(x)
	if err != nil {
		return nil, err
	}
	if z, err = p.VAE.NormalizeLatents(z); err != nil {
		return nil, err
	}
	return packVideo(z)
}

// ltx2RecompressH264 encodes img as one H.264 frame (libx264, preset
// veryfast, yuv420p, the given CRF; cropped to even dimensions) and decodes
// it back, through ffmpeg: apply_image_conditioning_crf (PyAV there; the
// RGB / YUV conversions may differ by a level).
func ltx2RecompressH264(img image.Image, crf int) (image.Image, error) {
	if !video.HaveFFmpeg() {
		return nil, fmt.Errorf("ltx2: the image's H.264 re-compression (CRF %d) needs ffmpeg on PATH (or pass CRF 0)", crf)
	}
	rgb, w, h := models.ImageRGB(img)
	w2, h2 := w/2*2, h/2*2
	raw := make([]byte, 0, 3*w2*h2)
	for y := range h2 {
		raw = append(raw, rgb[3*y*w:3*(y*w+w2)]...)
	}
	tmp, err := os.MkdirTemp("", "ltx2crf")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmp)
	mp4 := filepath.Join(tmp, "frame.mp4")
	enc := exec.Command("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
		"-s", fmt.Sprintf("%dx%d", w2, h2), "-r", "1", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
		"-crf", fmt.Sprint(crf), "-pix_fmt", "yuv420p", mp4)
	enc.Stdin = strings.NewReader(string(raw))
	if out, err := enc.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("ltx2: ffmpeg encode: %v: %s", err, out)
	}
	dec := exec.Command("ffmpeg", "-hide_banner", "-loglevel", "error", "-i", mp4, "-frames:v", "1", "-f", "rawvideo",
		"-pix_fmt", "rgb24", "-")
	out, err := dec.Output()
	if err != nil {
		return nil, fmt.Errorf("ltx2: ffmpeg decode: %w", err)
	}
	if len(out) != 3*w2*h2 {
		return nil, fmt.Errorf("ltx2: ffmpeg decoded %d bytes, want %d", len(out), 3*w2*h2)
	}
	im := image.NewRGBA(image.Rect(0, 0, w2, h2))
	for i := range w2 * h2 {
		im.Pix[4*i], im.Pix[4*i+1], im.Pix[4*i+2], im.Pix[4*i+3] = out[3*i], out[3*i+1], out[3*i+2], 255
	}
	return im, nil
}

// ltx2Noised is _create_noised_state in place: x = s·x + (1 − s)·init,
// x holding the noise.
func ltx2Noised(x, init []float32, s float32) {
	k := 1 - s
	for i := range x {
		x[i] = s*x[i] + k*init[i]
	}
}

// initVideo is de-normalised (1, C, F, H, W) latents normalised and packed.
func (p *LTX2) initVideo(z *tensor.Tensor) ([]float32, error) {
	z, err := ops.Cast(z, dtype.F32)
	if err != nil {
		return nil, err
	}
	if z, err = z.To(p.Dev); err != nil {
		return nil, err
	}
	if z, err = p.VAE.NormalizeLatents(z); err != nil {
		return nil, err
	}
	return packVideo(z)
}

// initAudio is de-normalised (1, C, L, M) audio latents packed and
// normalised.
func (p *LTX2) initAudio(z *tensor.Tensor, C, L, M int) ([]float32, error) {
	if z.Rank() != 4 || z.Dim(0) != 1 || z.Dim(1) != C || z.Dim(2) != L || z.Dim(3) != M {
		return nil, fmt.Errorf("ltx2: init audio latents %v, want (1, %d, L, %d)", z.Shape(), C, M)
	}
	v, err := packAudio(z)
	if err != nil {
		return nil, err
	}
	n := C * M
	if len(p.AudioVAE.Mean) != n || len(p.AudioVAE.Std) != n {
		return nil, fmt.Errorf("ltx2 audio: %d features, statistics for %d", n, len(p.AudioVAE.Std))
	}
	for i := range v {
		f := i % n
		v[i] = (v[i] - p.AudioVAE.Mean[f]) / p.AudioVAE.Std[f]
	}
	return v, nil
}

// LTX2UpsampleOptions adjust Upsample (LTX2LatentUpsamplePipeline's
// adain_factor and tone_map_compression_ratio; 0 leaves either out).
type LTX2UpsampleOptions struct {
	AdaIN, ToneMap float32
}

// loadUpsampler loads the latent upsampler once (LTX2LoadOptions.Upsampler,
// else <pipeline>/latent_upsampler, fetched from the Hub repo if needed);
// temporal: the temporal upsampler (TemporalUpsampler,
// temporal_latent_upsampler/).
func (p *LTX2) loadUpsampler(temporal bool) error {
	dst, dir, sub := &p.Upsampler, p.opts.Upsampler, "latent_upsampler"
	if temporal {
		dst, dir, sub = &p.TemporalUpsampler, p.opts.TemporalUpsampler, "temporal_latent_upsampler"
	}
	if *dst != nil {
		return nil
	}
	if dir == "" {
		dir = filepath.Join(p.dir, sub)
		if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
			if st, serr := os.Stat(p.repo); serr == nil && st.IsDir() {
				return fmt.Errorf("ltx2: %s has no %s/ (LTX2LoadOptions.Upsampler / TemporalUpsampler)", p.repo, sub)
			}
			files, err := hub.ListFiles(p.repo, "main")
			if err != nil {
				return err
			}
			found := false
			for _, f := range files {
				if !strings.HasPrefix(f.Name, sub+"/") {
					continue
				}
				c, err := hub.Download(p.repo, "main", f.Name)
				if err != nil {
					return fmt.Errorf("ltx2: %s/%s: %w", p.repo, f.Name, err)
				}
				dir, found = filepath.Dir(c), true
			}
			if !found {
				return fmt.Errorf("ltx2: %s has no %s/ (pass the upsampler's folder)", p.repo, sub)
			}
		}
	}
	u, err := models.LoadLTX2LatentUpsampler(dir, p.Dev)
	if err != nil {
		return fmt.Errorf("ltx2 %s: %w", sub, err)
	}
	if u.Temporal() != temporal {
		return fmt.Errorf("ltx2: %s is a %s upsampler", dir, map[bool]string{true: "temporal", false: "spatial"}[u.Temporal()])
	}
	*dst = u
	return nil
}

// Upsample is LTX2LatentUpsamplePipeline with output_type="latent" on
// de-normalised video latents (1, C, F, H, W) (an LTX2Result's Latents):
// the latent upsampler, then the optional AdaIN toward the input's
// statistics and tone mapping. The result is de-normalised as well.
func (p *LTX2) Upsample(z *tensor.Tensor, o LTX2UpsampleOptions) (*tensor.Tensor, error) {
	return p.upsample(z, o, false)
}

// UpsampleTemporal is Upsample with the temporal upsampler: (1, C, F, H,
// W) → (1, C, 2F − 1, H, W), twice the frame rate over the same span.
func (p *LTX2) UpsampleTemporal(z *tensor.Tensor, o LTX2UpsampleOptions) (*tensor.Tensor, error) {
	return p.upsample(z, o, true)
}

func (p *LTX2) upsample(z *tensor.Tensor, o LTX2UpsampleOptions, temporal bool) (*tensor.Tensor, error) {
	if err := p.loadUpsampler(temporal); err != nil {
		return nil, err
	}
	u := p.Upsampler
	if temporal {
		u = p.TemporalUpsampler
	}
	up, err := u.Forward(z)
	if err != nil {
		return nil, err
	}
	if o.AdaIN == 0 && o.ToneMap == 0 {
		return up, nil
	}
	v, err := host(up)
	if err != nil {
		return nil, err
	}
	if o.AdaIN != 0 {
		ref, err := host(z)
		if err != nil {
			return nil, err
		}
		v = models.LTX2AdaIN(v, ref, up.Dim(0), up.Dim(1), o.AdaIN)
	}
	if o.ToneMap != 0 {
		v = models.LTX2ToneMap(v, o.ToneMap)
	}
	return tensor.New(v, up.Shape().Dims(), p.Dev)
}

// LTX2TwoStage adjusts GenerateTwoStage.
type LTX2TwoStage struct {
	Upsample LTX2UpsampleOptions
	// Sigmas is the refinement schedule (default LTX2Stage2Sigmas, run
	// unshifted, the first sigma also the noise scale).
	Sigmas []float32
	// Guide keeps the first pass's guidance scales in the refinement
	// (default: none, as Lightricks' two-stage pipelines refine with the
	// distilled model / LoRA).
	Guide bool
	// Noise / AudioNoise are the refinement's noise ((1, C, F, H, W) at
	// full size, (1, C, L, M)); nil draws it from the seed. KeyframeNoise
	// is the refinement's for appended conditions (LTX2Options').
	Noise, AudioNoise, KeyframeNoise *tensor.Tensor
	// OnStage sees each stage start (1: the half-size pass, 2: the
	// refinement).
	OnStage func(stage int)
	// Temporal runs the temporal recipe instead: the first pass at half
	// the frame rate and (Frames − 1)/2 + 1 frames (Frames 1 + 16k), the
	// temporal upsampler (2F − 1 latent frames), the refinement at the full
	// frame rate and size.
	Temporal bool
}

// GenerateTwoStage is LTX-2's two-stage recipe: o at half the width and
// height (multiples of 64), the 2x latent upsampler on its latents, then a
// short refinement at full size from the upsampled video and the first
// pass's audio latents re-noised to the schedule's first sigma (diffusers'
// LTX2Pipeline → LTX2LatentUpsamplePipeline → LTX2Pipeline(latents=...,
// noise_scale=..., sigmas=STAGE_2_DISTILLED_SIGMA_VALUES) with the
// scheduler's shifting off). With Image, both passes hold the first frame;
// Keyframes condition both passes, encoded at each pass's size
// (LTX2ConditionPipeline at both stages, as Lightricks' keyframe
// interpolation recipe; not with Temporal).
// o.Latents / AudioLatents, when set, are the first pass's noise.
func (p *LTX2) GenerateTwoStage(o LTX2Options, t LTX2TwoStage) (*LTX2Result, error) {
	if o.Width == 0 {
		o.Width = 768
	}
	if o.Height == 0 {
		o.Height = 512
	}
	if o.FPS == 0 {
		o.FPS = 24
	}
	if o.Frames == 0 {
		o.Frames = 121
	}
	ss, ts := p.VAE.SpatialScale(), p.VAE.TemporalScale()
	if t.Temporal {
		if (o.Frames-1)%(2*ts) != 0 {
			return nil, fmt.Errorf("ltx2: temporal two-stage frames must be 1 + %d·k", 2*ts)
		}
	} else if o.Width%(2*ss) != 0 || o.Height%(2*ss) != 0 {
		return nil, fmt.Errorf("ltx2: two-stage width and height must be multiples of %d", 2*ss)
	}
	if o.InitLatents != nil {
		return nil, fmt.Errorf("ltx2: GenerateTwoStage starts from noise (InitLatents is set)")
	}
	if len(o.Keyframes) > 0 && t.Temporal {
		return nil, fmt.Errorf("ltx2: the temporal two-stage recipe does not take keyframes")
	}
	sigmas := t.Sigmas
	if sigmas == nil {
		sigmas = LTX2Stage2Sigmas
	}
	o1 := o
	if t.Temporal {
		o1.Frames, o1.FPS = (o.Frames-1)/2+1, o.FPS/2
	} else {
		o1.Width, o1.Height = o.Width/2, o.Height/2
	}
	o1.SkipVideoDecode, o1.DecodeAudio, o1.keepTransformer = true, false, true
	if t.OnStage != nil {
		t.OnStage(1)
	}
	r1, err := p.Generate(o1)
	if err != nil {
		return nil, err
	}
	up, err := p.upsample(r1.Latents, t.Upsample, t.Temporal)
	if err != nil {
		return nil, err
	}
	if p.opts.Sequential { // the upsampler is only needed once
		p.Upsampler, p.TemporalUpsampler = nil, nil
	}
	o2 := o
	o2.Latents, o2.AudioLatents, o2.KeyframeNoise = t.Noise, t.AudioNoise, t.KeyframeNoise
	o2.InitLatents, o2.InitAudioLatents = up, r1.AudioLatents
	o2.Sigmas, o2.Steps, o2.NoShift, o2.NoiseScale = sigmas, 0, true, sigmas[0]
	o2.Seed = o.Seed + 1
	if !t.Guide {
		o2.Guidance, o2.AudioGuidance, o2.Modality, o2.AudioModality, o2.Rescale, o2.AudioRescale = 1, 1, 1, 1, 0, 0
		o2.STG, o2.AudioSTG = 0, 0
	}
	if t.OnStage != nil {
		t.OnStage(2)
	}
	return p.Generate(o2)
}

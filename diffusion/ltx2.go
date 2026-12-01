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
	"strings"
	"time"

	"light/device"
	"light/dtype"
	"light/hub"
	"light/models"
	"light/nn"
	"light/ops"
	"light/tensor"
	"light/tokenizer"
	"light/video"
)

// LTX2 is diffusers' LTX2Pipeline (Lightricks/LTX-2: text to video with
// its soundtrack): Gemma 3 states of the prompt (every layer, normalised
// per layer), the text connectors, the joint audio-video DiT denoising
// video and audio latents together with LTX-2's guidance stack (CFG,
// modality-isolation guidance and rescaling in x0 space; STG is a no-op
// for LTX-2's blocks), flow-match Euler, then the video VAE, and the audio
// VAE + vocoder for a stereo waveform. The distilled checkpoint
// (rootonchair/LTX-2-19b-distilled's transformer) runs with
// LTX2DistilledSigmas and no guidance.
type LTX2 struct {
	TextEncoder *models.Gemma3
	Tok         tokenizer.Tokenizer
	Connectors  *models.LTX2Connectors
	Transformer *models.LTX2Transformer
	VAE         *models.LTX2VAE
	AudioVAE    *models.LTX2AudioVAE
	Vocoder     *models.LTX2Vocoder
	Scheduler   *FlowMatchEuler
	Dev         device.Device

	// Notes, when set, receives one-line notices.
	Notes io.Writer

	cfg      models.LTX2Config
	encDev   device.Device
	audioDev device.Device
	dir      string
	opts     LTX2LoadOptions
	prompt   ltx2Prompt
}

type ltx2Prompt struct {
	key                string
	video, audio       *tensor.Tensor // (1, L, D) connector states
	negVideo, negAudio *tensor.Tensor
	ids                []int64
	encodes            int
}

// LTX2DistilledSigmas is the distilled checkpoint's 8-step schedule
// (diffusers' DISTILLED_SIGMA_VALUES).
var LTX2DistilledSigmas = []float32{1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875}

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
	// StreamBlocks keeps ResidentBlocks DiT blocks loaded and streams the
	// rest per forward pass, StreamSlots at a time.
	StreamBlocks   bool
	ResidentBlocks int
	StreamSlots    int
	// NoAudio skips the vocoder (no waveform; the audio latents are still
	// denoised, as the video depends on them).
	NoAudio bool
	Notes   io.Writer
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
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	for _, f := range files {
		dir, rest, ok := strings.Cut(f.Name, "/")
		if !ok {
			continue
		}
		weights := strings.HasSuffix(f.Name, ".safetensors") || strings.HasSuffix(f.Name, ".safetensors.index.json")
		switch {
		case dir == "latent_upsampler":
			continue
		case dir == "text_encoder" && strings.HasPrefix(rest, "diffusion_pytorch_model"):
			continue
		case dir == "transformer" && skipTransformer && weights:
			continue
		case noAudio && dir == "vocoder" && weights:
			continue
		case !strings.Contains(rest, ".") || strings.HasSuffix(f.Name, ".mp4"):
			continue
		}
		if dir != "text_encoder" && dir != "tokenizer" && dir != "transformer" && dir != "connectors" && dir != "vae" &&
			dir != "audio_vae" && dir != "vocoder" && dir != "scheduler" {
			continue
		}
		var derr error
		for attempt := range 4 {
			if attempt > 0 {
				time.Sleep(time.Duration(attempt) * 2 * time.Second)
			}
			if _, derr = hub.Download(repo, "main", f.Name); derr == nil {
				break
			}
		}
		if derr != nil {
			return "", fmt.Errorf("ltx2: %s/%s: %w", repo, f.Name, derr)
		}
	}
	return filepath.Dir(idx), nil
}

// LoadLTX2 loads an LTX2Pipeline folder (or Hub repo) such as
// Lightricks/LTX-2.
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
	p := &LTX2{Dev: dev, encDev: dev, dir: dir, opts: o, Notes: o.Notes}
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

func (p *LTX2) loadEncoder() error {
	load := func(f func() error) error { return f() }
	wdt := dtype.F32
	if p.opts.Storage16 {
		wdt = dtype.BF16
		load = func(f func() error) error { return nn.WithWeightStorage16(dtype.BF16, f) }
	}
	var err error
	if p.TextEncoder, err = models.LoadGemma3FromHF(filepath.Join(p.dir, "text_encoder"), p.encDev, wdt); err != nil {
		return fmt.Errorf("ltx2 text_encoder: %w", err)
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
		Resident: p.opts.ResidentBlocks, Slots: p.opts.StreamSlots}
	return load(func() (err error) {
		if p.Transformer, err = models.LoadLTX2TransformerOpts(p.transformerDir(), p.Dev, o); err != nil {
			return fmt.Errorf("ltx2 transformer: %w", err)
		}
		return nil
	})
}

// LTX2Options control one generation. Guidance 0 takes LTX-2's defaults
// (diffusers' LTX2Pipeline): CFG 3 (audio 7), modality guidance 3 (audio
// 3), rescale 0.7 (audio 0.7). With Guidance set the other scales are as
// given: AudioGuidance 0 = Guidance, Modality 0 = off, AudioModality 0 =
// Modality, AudioRescale 0 = Rescale (diffusers' `or` defaults). Scales
// <= 1 (rescale 0) turn a term off; with every term off a step is one
// conditional pass (the distilled checkpoint).
type LTX2Options struct {
	Prompt, NegativePrompt string
	// PromptIDs / NegativeIDs replace the tokenized prompts (<bos> first).
	PromptIDs, NegativeIDs []int64
	Width, Height          int     // pixels (multiples of 32), default 768 x 512
	Frames                 int     // 1 + 8k, default 121
	FPS                    float64 // default 24
	Steps                  int     // default 40 (len(Sigmas) when set)
	// Sigmas replaces linspace(1, 1/Steps, Steps) before the scheduler's
	// shift (LTX2DistilledSigmas for the distilled transformer).
	Sigmas                  []float32
	Guidance, AudioGuidance float32
	Modality, AudioModality float32
	Rescale, AudioRescale   float32
	MaxSequenceLength       int // default 1024
	Seed                    uint64
	// Latents / AudioLatents are the initial noise as diffusers draws it
	// (randn of (1, C, F, H, W), then of (1, C, L, M)), not normalised.
	Latents, AudioLatents *tensor.Tensor
	SeparateCFG           bool // conditional and unconditional passes in turn (not one batch of two)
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
	// DecodeAudio also makes the waveform (audio VAE + vocoder);
	// SkipVideoDecode leaves Video nil (latents only).
	DecodeAudio, SkipVideoDecode bool
}

// LTX2Result is a generated clip and its soundtrack.
type LTX2Result struct {
	Video        *tensor.Tensor // (1, 3, F, H, W) in [0, 1] on the CPU (nil with SkipVideoDecode)
	Latents      *tensor.Tensor // denoised video latents (1, C, f, h, w), de-normalised (diffusers' output_type="latent")
	AudioLatents *tensor.Tensor // denoised audio latents (1, C, L, M), de-normalised
	Audio        *tensor.Tensor // (1, channels, samples) waveform in [-1, 1] on the CPU (DecodeAudio)
	SampleRate   int
	IDs          []int64
	Sigmas       []float32
}

// guidance resolves the scales (see LTX2Options).
func (o *LTX2Options) guidance() {
	if o.Guidance == 0 {
		o.Guidance, o.AudioGuidance, o.Modality, o.AudioModality, o.Rescale, o.AudioRescale = 3, 7, 3, 3, 0.7, 0.7
		return
	}
	if o.AudioGuidance == 0 {
		o.AudioGuidance = o.Guidance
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
	st, err := models.LTX2TextStates(hs, p.encDev)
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
// (g−1)(x0_c − x0_u) + (m−1)(x0_c − x0_iso), rescaled toward x0_c's std
// (rescale_noise_cfg), back to a velocity (x − x0)/σ. uncond / iso nil
// leave their terms out.
func ltx2Guide(x, cond, uncond, iso []float32, sigma, g, m, rescale float32) []float32 {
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
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(x[i]-gd[i]) / sigma
	}
	return out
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
	if o.Frames == 0 {
		o.Frames = 121
	}
	if o.FPS == 0 {
		o.FPS = 24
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
	if o.Width%ss != 0 || o.Height%ss != 0 {
		return nil, fmt.Errorf("ltx2: width and height must be multiples of %d", ss)
	}
	if (o.Frames-1)%ts != 0 {
		return nil, fmt.Errorf("ltx2: frames must be 1 + %d·k", ts)
	}
	cfg := o.Guidance > 1 || o.AudioGuidance > 1
	iso := o.Modality > 1 || o.AudioModality > 1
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
	key := fmt.Sprint(ids, "|", neg, "|", L)
	pr := &p.prompt
	if pr.key != key || pr.video == nil || (cfg && pr.negVideo == nil) {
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
		pr.key, pr.ids = key, ids
		pt.mark("encode", pr.video)
	} else if p.Notes != nil {
		fmt.Fprintln(p.Notes, "reusing prompt embeddings")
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
	// Image-to-video: the image's normalised latent replaces the first
	// latent frame's tokens (diffusers' init * mask + noise * (1 − mask)).
	var cond []float32
	if o.Image != nil {
		if cond, err = p.imageLatent(o.Image, o.Width, o.Height, o.ImageCRF); err != nil {
			return nil, err
		}
		copy(x, cond)
		pt.mark("encode image", nil)
	}
	sig := ltx2Shifted(p.Scheduler, base, ltx2Mu(p.Scheduler, S))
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
		t := float32(sig[i] * 1000)
		endProfile := stepProfile(i, p.Dev)
		in := models.LTX2Inputs{Timesteps: []float32{t}, Sigma: []float32{t}, F: F, H: h, W: w, FPS: o.FPS}
		run := func(text, atext *tensor.Tensor, B int, isolate bool) ([]float32, []float32, error) {
			vx, ax2 := x, ax
			if B == 2 {
				vx = append(append(make([]float32, 0, 2*len(x)), x...), x...)
				ax2 = append(append(make([]float32, 0, 2*len(ax)), ax...), ax...)
			}
			vt, err := upload(vx, B, S, C)
			if err != nil {
				return nil, nil, err
			}
			at, err := upload(ax2, B, A, Fa)
			if err != nil {
				return nil, nil, err
			}
			in := in
			in.Video, in.Audio, in.Text, in.AText, in.Isolate = vt, at, text, atext, isolate
			if cond != nil { // per latent frame: the conditioning frame at 0
				ts := make([]float32, B*F)
				for b := range B {
					for f := 1; f < F; f++ {
						ts[b*F+f] = t
					}
				}
				in.Timesteps, in.AudioTimesteps = ts, []float32{t}
			}
			vo, ao, err := tr.Forward(in)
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
		var vc, ac, vu, au, vi, ai []float32
		switch {
		case cfg && both != nil:
			v2, a2, err := run(both, abth, 2, false)
			if err != nil {
				return nil, fmt.Errorf("ltx2 step %d: %w", i, err)
			}
			vu, vc = v2[:len(x)], v2[len(x):]
			au, ac = a2[:len(ax)], a2[len(ax):]
		case cfg:
			if vc, ac, err = run(pr.video, pr.audio, 1, false); err != nil {
				return nil, fmt.Errorf("ltx2 step %d: %w", i, err)
			}
			if vu, au, err = run(pr.negVideo, pr.negAudio, 1, false); err != nil {
				return nil, fmt.Errorf("ltx2 step %d (uncond): %w", i, err)
			}
		default:
			if vc, ac, err = run(pr.video, pr.audio, 1, false); err != nil {
				return nil, fmt.Errorf("ltx2 step %d: %w", i, err)
			}
		}
		if iso {
			if vi, ai, err = run(pr.video, pr.audio, 1, true); err != nil {
				return nil, fmt.Errorf("ltx2 step %d (isolated): %w", i, err)
			}
		}
		s0, s1 := sig[i], sig[i+1]
		vg := ltx2Guide(x, vc, vu, vi, s0, o.Guidance, o.Modality, o.Rescale)
		ag := ltx2Guide(ax, ac, au, ai, s0, o.AudioGuidance, o.AudioModality, o.AudioRescale)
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
			vt, _ := tensor.New(append([]float32(nil), x...), []int{1, S, C}, device.CPU())
			at, _ := tensor.New(append([]float32(nil), ax...), []int{1, A, Fa}, device.CPU())
			o.OnStep(i, vt, at)
		}
	}
	if p.opts.Sequential {
		p.Transformer = nil
		releaseMemory()
	}
	res := &LTX2Result{IDs: ids, Sigmas: sig}
	// Unpack and de-normalise.
	vt, err := tensor.New(x, []int{1, F, h, w, C}, p.Dev)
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
		vid, err := p.VAE.Decode(res.Latents)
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

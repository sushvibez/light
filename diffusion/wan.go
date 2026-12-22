package diffusion

import (
	"encoding/json"
	"fmt"
	"html"
	"image"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
	"github.com/sushvibez/light/video"
)

// Wan is diffusers' WanPipeline / WanImageToVideoPipeline without a CLIP
// image encoder: Wan2.1 text-to-video, Wan2.2-TI2V (expand_timesteps:
// text-to-video, and image-to-video as WanImageToVideoPipeline runs it on
// the same folder) and the two-expert Wan2.2 A14B (boundary_ratio:
// `transformer` denoises the high-noise steps t >= boundary_ratio · 1000,
// `transformer_2` the rest, each with its own guidance scale; the
// image-to-video A14B concatenates a first-frame mask and the VAE latent of
// [image, black frames] to the noisy latents, in_channels 36). UMT5
// states of the prompt's tokens zero-padded to max_sequence_length, the
// Wan video DiT with classifier-free guidance (cond and uncond as one
// batch of two, or in turn as diffusers runs them), flow UniPC, and the
// Wan causal 3D VAE. A WanDMDPipeline (FastVideo's distilled FastWan,
// e.g. FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers) samples in three
// steps without guidance instead (see DMD).
type Wan struct {
	TextEncoder  *models.T5Encoder
	Tok          tokenizer.Tokenizer // nil when the folder has none (WanOptions.PromptIDs then)
	Transformer  *models.WanTransformer
	Transformer2 *models.WanTransformer // the low-noise expert (two-expert pipelines; nil while not loaded)
	VAE          *models.WanVAE
	Scheduler    *FlowUniPC
	Dev          device.Device

	// ExpandTimesteps is Wan2.2-TI2V's per-token timesteps (model_index
	// expand_timesteps): image-to-video conditions the first latent frame,
	// whose timestep is 0.
	ExpandTimesteps bool
	// Boundary is model_index's boundary_ratio (0: one transformer): steps
	// at t >= Boundary · num_train_timesteps run `transformer`, the later
	// ones `transformer_2`.
	Boundary float64
	// ImageConcat marks the image-to-video A14B layout (transformer
	// in_channels = 2 · z + 4): an image is required, and conditions every
	// step through extra input channels.
	ImageConcat bool
	// DMD is a WanDMDPipeline's timesteps (FastVideo's dmd_denoising_steps,
	// 1000, 757, 522): at each the DiT's v gives the clean latents
	// x0 = x − σ(t)·v, then x = (1 − σ(t'))·x0 + σ(t')·noise for the next,
	// σ from a flow-match table at shift 8 (wanDMDSigma). Nil otherwise.
	DMD []int64

	promptMemo
	encDev device.Device
	inC    int
	dir    string
	opts   WanLoadOptions
}

// WanLoadOptions adjust LoadWan.
type WanLoadOptions struct {
	TokenizerJSON string        // overrides <repo>/tokenizer/tokenizer.json
	Storage16     bool          // BF16 weight storage for the text encoder and transformer (BF16 compute on CUDA)
	EncoderF32    bool          // with Storage16: keep the text encoder at F32
	EncoderDevice device.Device // the text encoder's device (nil: dev)
	// Sequential keeps only the tokenizer, VAE and scheduler resident: the
	// text encoder is loaded, run and freed before the transformer loads,
	// and the transformer is freed before decoding.
	Sequential bool
	// VAEConv16 runs the VAE's convolutions at BF16 (models.WanVAE.SetConv16:
	// F32 accumulation, the rest F32). On an L4 a 480 x 832 x 17 decode
	// takes 6.6 s instead of 14.9 s; the clip moves by 8.3e-4 on average
	// (max 0.046) of its [0, 1] range. Meant for CUDA (cuDNN tensor cores).
	VAEConv16 bool
	// Transformer / Transformer2 replace <repo>/transformer and
	// <repo>/transformer_2 (and are not downloaded): a folder (a weight-only
	// FP8 one from scripts/verify/make_wan_fp8_real.py, say) or a single
	// .safetensors file in diffusers' or the Wan repo's naming, such as
	// ComfyUI's wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors.
	Transformer, Transformer2 string
	// KeepFP8 keeps FP8 transformer folders at 8 bits
	// (models.WanTransformerLoadOptions.KeepFP8).
	KeepFP8 bool
	// StreamBlocks keeps ResidentBlocks DiT blocks loaded and streams the
	// rest per forward pass, StreamSlots at a time
	// (models.WanTransformerLoadOptions.Stream).
	StreamBlocks   bool
	ResidentBlocks int
	StreamSlots    int
	// HostCast narrows streamed blocks stored at F32 to the 16-bit storage
	// dtype once, into host memory (models.WanTransformerLoadOptions.HostCast).
	HostCast bool
	// Notes, when set, receives one-line notices (expert switches, reused
	// prompt embeddings).
	Notes io.Writer
	// LoRAs and LoRAs2 adapt transformer and transformer_2 (models.WanLoRA:
	// merged into F32 weights, a side path for 16-bit ones): for Wan2.2-Lightning's 4-step adapters, the
	// high-noise one on transformer, the low-noise one on transformer_2.
	LoRAs, LoRAs2 []models.WanLoRA
}

// LoadWan loads a WanPipeline folder (or Hub repo) such as
// Wan-AI/Wan2.1-T2V-1.3B-Diffusers.
func LoadWan(repo string, dev device.Device, o WanLoadOptions) (*Wan, error) {
	return loadWan(repo, dev, o, "WanPipeline", "WanImageToVideoPipeline", "WanDMDPipeline")
}

// loadWan loads a pipeline folder of one of the given classes: Wan's, or
// Helios', which has the same parts but its own scheduler (helios.go).
func loadWan(repo string, dev device.Device, o WanLoadOptions, classes ...string) (*Wan, error) {
	// Overridden experts' weights are not downloaded (their configs are).
	dir, err := snapshotExcept(repo, map[string]string{"transformer": o.Transformer, "transformer_2": o.Transformer2})
	if err != nil {
		return nil, err
	}
	sub := func(s string) string { return filepath.Join(dir, s) }
	raw, err := os.ReadFile(sub("model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class         string   `json:"_class_name"`
		Boundary      *float64 `json:"boundary_ratio"`
		ExpandTS      bool     `json:"expand_timesteps"`
		Transformer2  []any    `json:"transformer_2"`
		ImageEncoder  []any    `json:"image_encoder"`
		ImageProcesor []any    `json:"image_processor"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	if !slices.Contains(classes, idx.Class) {
		return nil, fmt.Errorf("wan: %s is a %s, not a %s", repo, idx.Class, strings.Join(classes, ", "))
	}
	if len(idx.ImageEncoder) > 0 && idx.ImageEncoder[0] != nil {
		return nil, fmt.Errorf("wan: %s has a CLIP image encoder (Wan2.1 image-to-video), which is not supported", repo)
	}
	p := &Wan{Dev: dev, encDev: dev, dir: dir, opts: o, ExpandTimesteps: idx.ExpandTS}
	p.Notes = o.Notes
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	two := len(idx.Transformer2) > 0 && idx.Transformer2[0] != nil
	if idx.Class == "WanDMDPipeline" {
		if two {
			return nil, fmt.Errorf("wan: %s: a two-expert WanDMDPipeline is not supported", repo)
		}
		p.DMD = []int64{1000, 757, 522}
	}
	if idx.Boundary != nil && *idx.Boundary > 0 {
		if !two {
			return nil, fmt.Errorf("wan: boundary_ratio %v without a transformer_2", *idx.Boundary)
		}
		p.Boundary = *idx.Boundary
	} else if two {
		return nil, fmt.Errorf("wan: a transformer_2 without boundary_ratio")
	}
	if p.inC, err = transformerInChannels(p.ExpertConfigDir(1)); err != nil {
		return nil, fmt.Errorf("wan transformer: %w", err)
	}
	if p.Boundary > 0 {
		c2, err := transformerInChannels(p.ExpertConfigDir(2))
		if err != nil {
			return nil, fmt.Errorf("wan transformer_2: %w", err)
		}
		if c2 != p.inC {
			return nil, fmt.Errorf("wan: transformer in_channels %d, transformer_2 %d", p.inC, c2)
		}
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = sub("tokenizer/tokenizer.json")
	}
	if _, err := os.Stat(tj); err == nil || o.TokenizerJSON != "" {
		if p.Tok, err = tokenizer.Load(tj); err != nil {
			return nil, fmt.Errorf("wan tokenizer: %w", err)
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
	if p.VAE, err = models.LoadWanVAE(sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("wan vae: %w", err)
	}
	if z := p.VAE.Cfg.ZDim; !p.ExpandTimesteps && p.inC != z {
		if p.inC != 2*z+p.VAE.TemporalScale() {
			return nil, fmt.Errorf("wan: transformer in_channels %d fits neither text-to-video (%d) nor image-to-video (%d)", p.inC, z, 2*z+p.VAE.TemporalScale())
		}
		p.ImageConcat = true
	}
	if o.VAEConv16 {
		p.VAE.SetConv16(dtype.BF16)
	}
	if strings.HasPrefix(idx.Class, "Helios") {
		return p, nil
	}
	if p.Scheduler, err = LoadFlowUniPC(sub("scheduler")); err != nil {
		return nil, fmt.Errorf("wan scheduler: %w", err)
	}
	return p, nil
}

func (p *Wan) load16(f func() error) error {
	if p.opts.Storage16 {
		return nn.WithWeightStorage16(dtype.BF16, f)
	}
	return f()
}

func (p *Wan) loadEncoder() error {
	load := p.load16
	if p.opts.EncoderF32 {
		load = func(f func() error) error { return f() }
	}
	return load(func() (err error) {
		if p.TextEncoder, err = models.LoadT5EncoderFromHF(filepath.Join(p.dir, "text_encoder"), p.encDev, dtype.F32); err != nil {
			return fmt.Errorf("wan text_encoder: %w", err)
		}
		return nil
	})
}

// ExpertDir is the folder of transformer k (1: `transformer`, 2:
// `transformer_2`), or its override.
func (p *Wan) ExpertDir(k int) string {
	if k == 2 {
		if p.opts.Transformer2 != "" {
			return p.opts.Transformer2
		}
		return filepath.Join(p.dir, "transformer_2")
	}
	if p.opts.Transformer != "" {
		return p.opts.Transformer
	}
	return filepath.Join(p.dir, "transformer")
}

// ExpertConfigDir is the folder holding transformer k's config.json: the
// override folder, or the pipeline's own expert folder when the override is
// a single checkpoint file.
func (p *Wan) ExpertConfigDir(k int) string {
	d := p.ExpertDir(k)
	if st, err := os.Stat(d); err == nil && !st.IsDir() {
		if k == 2 {
			return filepath.Join(p.dir, "transformer_2")
		}
		return filepath.Join(p.dir, "transformer")
	}
	return d
}

// SetLoadOptions replaces the options the text encoder and transformers
// load with (precision, streaming, residency, notices) before any of them
// is loaded; the VAE's settings stay as loaded.
func (p *Wan) SetLoadOptions(o WanLoadOptions) error {
	if p.TextEncoder != nil || p.Transformer != nil || p.Transformer2 != nil {
		return fmt.Errorf("wan: SetLoadOptions after the models loaded")
	}
	if o.Transformer != p.opts.Transformer || o.Transformer2 != p.opts.Transformer2 {
		return fmt.Errorf("wan: SetLoadOptions cannot change the transformer folders")
	}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	p.Notes = o.Notes
	p.opts = o
	return nil
}

// loadTransformer loads the DiT (both experts of a two-expert pipeline);
// with 16-bit storage its linears compute at BF16 on CUDA
// (nn.WithWeightStorage16Mixed), as diffusers runs it.
func (p *Wan) loadTransformer() error {
	if err := p.loadExpert(1); err != nil {
		return err
	}
	if p.Boundary > 0 {
		return p.loadExpert(2)
	}
	return nil
}

// loadExpert loads transformer k.
func (p *Wan) loadExpert(k int) error {
	load := p.load16
	if p.opts.Storage16 {
		load = func(f func() error) error { return nn.WithWeightStorage16Mixed(dtype.BF16, f) }
	}
	o := models.WanTransformerLoadOptions{KeepFP8: p.opts.KeepFP8, Stream: p.opts.StreamBlocks,
		Resident: p.opts.ResidentBlocks, Slots: p.opts.StreamSlots, ConfigDir: p.ExpertConfigDir(k), HostCast: p.opts.HostCast,
		LoRAs: p.opts.LoRAs}
	if k == 2 {
		o.LoRAs = p.opts.LoRAs2
	}
	return load(func() error {
		m, err := models.LoadWanTransformerOpts(p.ExpertDir(k), p.Dev, o)
		if err != nil {
			if k == 2 {
				return fmt.Errorf("wan transformer_2: %w", err)
			}
			return fmt.Errorf("wan transformer: %w", err)
		}
		if k == 2 {
			p.Transformer2 = m
		} else {
			p.Transformer = m
		}
		return nil
	})
}

// expert returns transformer k, loading it (and, loading in turn, freeing
// the other expert first) when needed.
func (p *Wan) expert(k int) (*models.WanTransformer, error) {
	cur := &p.Transformer
	other := &p.Transformer2
	if k == 2 {
		cur, other = other, cur
	}
	if *cur == nil {
		if p.opts.Sequential && *other != nil {
			*other = nil
			releaseMemory()
		}
		if err := p.loadExpert(k); err != nil {
			return nil, err
		}
	}
	return *cur, nil
}

// WanOptions control one generation.
type WanOptions struct {
	Prompt, NegativePrompt string
	// PromptIDs / NegativeIDs, when set, replace the tokenized prompts
	// (special tokens included, as the tokenizer's template adds them).
	PromptIDs, NegativeIDs []int64
	// Image, with a Wan2.2-TI2V or image-to-video A14B pipeline, runs
	// image-to-video: the image, resized to Width x Height (Pillow Lanczos,
	// as diffusers' video processor), is the first frame.
	Image image.Image
	// LastImage, with an image-to-video A14B pipeline and Image, is the
	// last frame as well (WanImageToVideoPipeline's last_image: the clip
	// [image, black frames, last image] through the VAE, the last pixel
	// frame marked in the mask).
	LastImage     image.Image
	Width, Height int // pixels, default DefaultSize (multiples of 16; Wan2.2: 32)
	Frames        int // default DefaultFrames (1 + 4k)
	Steps         int // default DefaultSteps
	// Guidance is the classifier-free guidance scale (<= 1: none); with two
	// experts, the high-noise one's. Guidance2 is the low-noise expert's
	// (0: Guidance, as diffusers' guidance_scale_2). Both 0: DefaultGuidance.
	Guidance, Guidance2 float32
	MaxSequenceLength   int // default 512
	Seed                uint64
	Latents             *tensor.Tensor // (1, C, 1 + (Frames−1)/4, H/s, W/s) initial noise, to match a reference run
	// SeparateCFG runs the conditional and unconditional DiT passes one
	// after the other (as diffusers does) instead of as one batch of two.
	SeparateCFG bool
	// Renoise, with a DMD pipeline, replaces the noise drawn before each step
	// after the first (len(DMD) − 1 tensors shaped as the latents), to match
	// a reference run.
	Renoise []*tensor.Tensor
	// EulerShift, above 0, samples with plain flow-match Euler on
	// Wan2.2-Lightning's schedule instead of the pipeline's scheduler:
	// σ_i = shift(1 − i/Steps) (σ' = s·σ / (1 + (s − 1)·σ)), timesteps
	// σ_i · 1000 (fractional), x += (σ_{i+1} − σ_i)·v; the experts switch
	// at t < boundary · 1000 as before. Lightning: 4 steps, shift 5, no
	// guidance.
	EulerShift float64
	// OnStep, when set, sees the latents after each step.
	OnStep func(step int, x *tensor.Tensor)
	// OnFrames, when set, receives the decoded frames (1, 3, f, H, W) in
	// [0, 1] on the CPU chunk by chunk as the VAE streams them, and the
	// result holds no video (memory stays flat in the clip length).
	OnFrames func(frames *tensor.Tensor) error
}

// WanResult is a generated clip and what produced it.
type WanResult struct {
	Video   *tensor.Tensor // (1, 3, F, H, W) in [0, 1] on the CPU (nil with OnFrames)
	Latents *tensor.Tensor // the denoised latents before de-normalisation
	IDs     []int64        // the prompt's token ids
	Experts []int          // the transformer each step ran (1, or 2: transformer_2)
}

// DefaultSteps is the step count Generate uses for Steps 0: 40 for the
// two-expert A14B pipelines (the Wan repo's sample_steps), a DMD
// pipeline's timesteps, else 50.
func (p *Wan) DefaultSteps() int {
	if p.DMD != nil {
		return len(p.DMD)
	}
	if p.Boundary > 0 {
		return 40
	}
	return 50
}

// DefaultGuidance is the guidance Generate uses when both scales are 0:
// the Wan repo's sample_guide_scale for A14B (text-to-video 4 high-noise,
// 3 low-noise; image-to-video 3.5 and 3.5), none for DMD, else 5.
func (p *Wan) DefaultGuidance() (high, low float32) {
	switch {
	case p.DMD != nil:
		return 1, 1
	case p.Boundary > 0 && p.ImageConcat:
		return 3.5, 3.5
	case p.Boundary > 0:
		return 4, 3
	}
	return 5, 5
}

// ExpertAt is the transformer step t runs: 1, or 2 (transformer_2) for
// t < Boundary · num_train_timesteps.
func (p *Wan) ExpertAt(t int64) int {
	if p.Boundary > 0 && float64(t) < p.Boundary*float64(p.Scheduler.NumTrainTimesteps) {
		return 2
	}
	return 1
}

// DefaultSize is the width and height Generate uses for 0: 832 x 480 for
// Wan2.1, 1280 x 704 (Wan2.2-TI2V-5B's 720p) with expand_timesteps.
func (p *Wan) DefaultSize() (w, h int) {
	if p.ExpandTimesteps {
		return 1280, 704
	}
	return 832, 480
}

// DefaultFrames is the frame count Generate uses for 0: 81 for Wan2.1,
// 121 for Wan2.2-TI2V.
func (p *Wan) DefaultFrames() int {
	if p.ExpandTimesteps {
		return 121
	}
	return 81
}

// FPS is the frame rate the model was trained at: 16 (Wan2.1), 24
// (Wan2.2-TI2V).
func (p *Wan) FPS() float64 {
	if p.ExpandTimesteps {
		return 24
	}
	return 16
}

var wanSpaces = regexp.MustCompile(`\s+`)

// wanPromptClean is WanPipeline's prompt_clean without ftfy: HTML entities
// unescaped twice, whitespace runs collapsed, trimmed.
func wanPromptClean(s string) string {
	s = strings.TrimSpace(html.UnescapeString(html.UnescapeString(s)))
	return strings.TrimSpace(wanSpaces.ReplaceAllString(s, " "))
}

// tokenize is the tokenizer call of _get_t5_prompt_embeds: the template's
// specials added (UMT5: a trailing </s>), truncated to max tokens.
func (p *Wan) tokenize(prompt string, max int) ([]int64, error) {
	if p.Tok == nil {
		return nil, fmt.Errorf("wan: no tokenizer (pass WanOptions.PromptIDs or WanLoadOptions.TokenizerJSON)")
	}
	prompt = wanPromptClean(prompt)
	var raw []int32
	if te, ok := p.Tok.(tokenizer.TemplateEncoder); ok {
		raw = te.EncodeWithSpecial(prompt)
	} else {
		raw = p.Tok.Encode(prompt)
	}
	if len(raw) > max {
		raw = append(raw[:max-1], raw[len(raw)-1]) // keep the closing special
	}
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	return ids, nil
}

// EncodeIDs returns the UMT5 states (1, maxLen, D) of ids (no padding
// passed to the encoder, so no mask is needed: diffusers masks the padding
// it adds), zero-padded to maxLen as WanPipeline pads them.
func (p *Wan) EncodeIDs(ids []int64, maxLen int) (*tensor.Tensor, error) {
	if len(ids) == 0 || len(ids) > maxLen {
		return nil, fmt.Errorf("wan: %d prompt tokens (1..%d)", len(ids), maxLen)
	}
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, err
	}
	h, err := p.TextEncoder.Forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Cast(h, dtype.F32); err != nil {
		return nil, err
	}
	if h, err = h.To(p.Dev); err != nil {
		return nil, err
	}
	if len(ids) == maxLen {
		return h, nil
	}
	pad, err := tensor.Zeros(dtype.F32, []int{1, maxLen - len(ids), h.Dim(2)}, p.Dev)
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{h, pad}, 1)
}

// promptStates encodes the prompt (ids, or its text) and, with cfg, the
// negative prompt, reusing the last call's states for the same ids; the text
// encoder is loaded when needed and, loading in turn, freed.
func (p *Wan) promptStates(prompt, negative string, ids, neg []int64, maxLen int, cfg bool, pt *phaseTimer) (embeds, negEmbeds *tensor.Tensor, _ []int64, err error) {
	if ids == nil {
		if ids, err = p.tokenize(prompt, maxLen); err != nil {
			return nil, nil, nil, err
		}
	}
	if cfg && neg == nil {
		if neg, err = p.tokenize(negative, maxLen); err != nil {
			return nil, nil, nil, err
		}
	}
	key := fmt.Sprint(ids, "|", neg, "|", maxLen)
	if c, ok := p.reuse(key, cfg); ok {
		embeds, negEmbeds = c.embeds, c.neg
	} else {
		if p.TextEncoder == nil {
			if err := p.loadEncoder(); err != nil {
				return nil, nil, nil, err
			}
			pt.mark("load encoder", nil)
		}
		if embeds, err = p.EncodeIDs(ids, maxLen); err != nil {
			return nil, nil, nil, err
		}
		p.encodes++
		if cfg {
			if negEmbeds, err = p.EncodeIDs(neg, maxLen); err != nil {
				return nil, nil, nil, err
			}
			p.encodes++
		}
		pt.mark("encode", embeds)
		p.prompt = promptCache{key: key, embeds: embeds, neg: negEmbeds, ids: ids}
	}
	if p.opts.Sequential && p.TextEncoder != nil {
		p.TextEncoder = nil
		releaseMemory()
	}
	return embeds, negEmbeds, ids, nil
}

// Generate runs text-to-video.
func (p *Wan) Generate(o WanOptions) (*WanResult, error) {
	if o.Steps == 0 {
		o.Steps = p.DefaultSteps()
	}
	dw, dh := p.DefaultSize()
	if o.Width == 0 {
		o.Width = dw
	}
	if o.Height == 0 {
		o.Height = dh
	}
	if o.Frames == 0 {
		o.Frames = p.DefaultFrames()
	}
	if o.Image != nil && !p.ExpandTimesteps && !p.ImageConcat {
		return nil, fmt.Errorf("wan: image-to-video needs a Wan2.2-TI2V or image-to-video A14B pipeline")
	}
	if o.LastImage != nil && (o.Image == nil || !p.ImageConcat) {
		return nil, fmt.Errorf("wan: a last frame needs an image-to-video A14B pipeline and a first frame")
	}
	if o.Image == nil && p.ImageConcat {
		return nil, fmt.Errorf("wan: an image-to-video pipeline needs an image")
	}
	if o.Guidance == 0 && o.Guidance2 == 0 {
		o.Guidance, o.Guidance2 = p.DefaultGuidance()
	}
	if o.Guidance2 == 0 {
		o.Guidance2 = o.Guidance
	}
	if p.DMD != nil {
		switch {
		case o.Steps != len(p.DMD):
			return nil, fmt.Errorf("wan: this distilled pipeline samples in %d steps", len(p.DMD))
		case o.Guidance > 1:
			return nil, fmt.Errorf("wan: this distilled pipeline runs without guidance")
		case o.Image != nil:
			return nil, fmt.Errorf("wan: image-to-video with a WanDMDPipeline is not supported yet")
		case o.Renoise != nil && len(o.Renoise) != len(p.DMD)-1:
			return nil, fmt.Errorf("wan: %d re-noising tensors, want %d", len(o.Renoise), len(p.DMD)-1)
		}
	}
	if o.MaxSequenceLength == 0 {
		o.MaxSequenceLength = 512
	}
	ss, ts := p.VAE.SpatialScale(), p.VAE.TemporalScale()
	unit := ss * 2 // the DiT's 2 x 2 patch
	if o.Width%unit != 0 || o.Height%unit != 0 {
		return nil, fmt.Errorf("wan: width and height must be multiples of %d", unit)
	}
	if (o.Frames-1)%ts != 0 {
		return nil, fmt.Errorf("wan: frames must be 1 + %d·k", ts)
	}
	cfg := o.Guidance > 1 || (p.Boundary > 0 && o.Guidance2 > 1)
	pt := newPhaseTimer()
	embeds, negEmbeds, ids, err := p.promptStates(o.Prompt, o.NegativePrompt, o.PromptIDs, o.NegativeIDs, o.MaxSequenceLength, cfg, pt)
	if err != nil {
		return nil, err
	}
	C, F, h, w := p.inC, (o.Frames-1)/ts+1, o.Height/ss, o.Width/ss
	if p.ImageConcat {
		C = p.VAE.Cfg.ZDim
	}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	draw := func() (*tensor.Tensor, error) {
		noise := make([]float32, C*F*h*w)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
		return tensor.New(noise, []int{1, C, F, h, w}, p.Dev)
	}
	x := o.Latents
	if x == nil {
		if x, err = draw(); err != nil {
			return nil, err
		}
	}
	if x.Rank() != 5 || x.Dim(0) != 1 || x.Dim(1) != C || x.Dim(2) != F || x.Dim(3) != h || x.Dim(4) != w {
		return nil, fmt.Errorf("wan: latents %v, want (1, %d, %d, %d, %d)", x.Shape(), C, F, h, w)
	}
	// Image-to-video. Wan2.2-TI2V: the image's normalised latent is the
	// first latent frame of every DiT input and of the result, at timestep
	// 0 (diffusers' first_frame_mask); the scheduler steps all frames.
	// A14B: every DiT input is [latents, mask, latent of the image and
	// black frames] along the channels (the result is the latents).
	var cond, concat *tensor.Tensor
	if o.Image != nil && p.ImageConcat {
		if concat, err = p.concatCondition(o.Image, o.LastImage, o.Width, o.Height, o.Frames); err != nil {
			return nil, err
		}
		pt.mark("encode image", concat)
	} else if o.Image != nil {
		if cond, err = p.imageLatent(o.Image, o.Width, o.Height); err != nil {
			return nil, err
		}
		pt.mark("encode image", cond)
	}
	withCond := func(x *tensor.Tensor) (*tensor.Tensor, error) {
		if cond == nil {
			return x, nil
		}
		if F == 1 {
			return cond, nil
		}
		rest, err := x.Narrow(2, 1, F-1)
		if err != nil {
			return nil, err
		}
		return ops.Concat([]*tensor.Tensor{cond, rest}, 2)
	}
	modelInput := func(x *tensor.Tensor) (*tensor.Tensor, error) {
		if concat != nil {
			return ops.Concat([]*tensor.Tensor{x, concat}, 1)
		}
		return withCond(x)
	}
	// Batched CFG: one forward over [cond, uncond] (B = 2).
	var both *tensor.Tensor
	if cfg && !o.SeparateCFG {
		if both, err = ops.Concat([]*tensor.Tensor{embeds, negEmbeds}, 0); err != nil {
			return nil, err
		}
	}
	timesteps := p.DMD
	var tf, esig []float32 // the steps' timesteps; Euler's sigmas
	switch {
	case o.EulerShift > 0:
		if p.DMD != nil {
			return nil, fmt.Errorf("wan: EulerShift with a distilled (DMD) pipeline")
		}
		esig = WanEulerSigmas(o.Steps, o.EulerShift)
		for i := range o.Steps {
			tf = append(tf, esig[i]*1000)
			timesteps = append(timesteps, int64(esig[i]*1000))
		}
	case timesteps == nil:
		p.Scheduler.SetTimesteps(o.Steps)
		timesteps = p.Scheduler.Timesteps
	}
	if tf == nil {
		for _, t := range timesteps {
			tf = append(tf, float32(t))
		}
	}
	var experts []int
	streamStats := map[int]models.WanStreamStats{}
	for i, t := range timesteps {
		k, g := p.ExpertAt(t), o.Guidance
		if esig != nil {
			k = 1
			if p.Boundary > 0 && float64(tf[i]) < p.Boundary*float64(p.Scheduler.NumTrainTimesteps) {
				k = 2
			}
		}
		if k == 2 {
			g = o.Guidance2
		}
		if i > 0 && k != experts[i-1] && p.Notes != nil {
			fmt.Fprintf(p.Notes, "step %d (t = %d): switching to the low-noise expert (transformer_2)\n", i+1, t)
		}
		experts = append(experts, k)
		loaded := (k == 1 && p.Transformer != nil) || (k == 2 && p.Transformer2 != nil)
		tr, err := p.expert(k)
		if err != nil {
			return nil, err
		}
		if !loaded {
			pt.mark(fmt.Sprintf("load transformer %d", k), nil)
		}
		endProfile := stepProfile(i, p.Dev)
		in, err := modelInput(x)
		if err != nil {
			return nil, err
		}
		ts := []float32{tf[i]}
		if cond != nil { // one per latent frame: the conditioning frame at 0
			ts = make([]float32, F)
			for f := 1; f < F; f++ {
				ts[f] = tf[i]
			}
		}
		uncond, pair := negEmbeds, both
		if g <= 1 {
			uncond, pair = nil, nil
		}
		v, err := guidedWan(tr, in, ts, embeds, uncond, pair, g)
		if err != nil {
			return nil, fmt.Errorf("wan step %d: %w", i, err)
		}
		if p.DMD != nil {
			var noise *tensor.Tensor
			if i+1 < len(timesteps) {
				if o.Renoise != nil {
					noise = o.Renoise[i]
				} else if noise, err = draw(); err != nil {
					return nil, err
				}
			}
			x, err = wanDMDStep(x, v, t, timesteps[min(i+1, len(timesteps)-1)], noise)
		} else if esig != nil {
			var dt *tensor.Tensor
			if dt, err = tensor.New([]float32{esig[i+1] - esig[i]}, []int{1}, p.Dev); err == nil {
				var d *tensor.Tensor
				if d, err = ops.Mul(v, dt); err == nil {
					x, err = ops.Add(x, d)
				}
			}
		} else {
			x, err = p.Scheduler.Step(v, x)
		}
		if err != nil {
			return nil, fmt.Errorf("wan step %d: %w", i, err)
		}
		endProfile()
		before := streamStats[k]
		pt.mark(fmt.Sprintf("step %d", i), x)
		if pt.on {
			// The block stream's share of the step: forward passes waiting
			// for blocks (uploads not hidden behind compute) and loader time.
			st := tr.StreamStats()
			if st.Loads < before.Loads { // the expert was reloaded
				before = models.WanStreamStats{}
			}
			if st.Loads > 0 {
				fmt.Fprintf(os.Stderr, "timing   stream: %d blocks built in %.2f s (loader), forward waited %.2f s for them; host cast %.1f GiB\n",
					st.Loads-before.Loads, (st.Load - before.Load).Seconds(), (st.Wait - before.Wait).Seconds(), float64(st.CastBytes)/(1<<30))
				streamStats[k] = st
			}
		}
		if o.OnStep != nil {
			o.OnStep(i, x)
		}
	}
	if p.opts.Sequential {
		p.Transformer, p.Transformer2 = nil, nil
		releaseMemory()
	}
	if x, err = withCond(x); err != nil {
		return nil, err
	}
	res := &WanResult{Latents: x, IDs: ids, Experts: experts}
	z, err := p.VAE.DenormalizeLatents(x)
	if err != nil {
		return nil, err
	}
	if o.OnFrames != nil {
		err = p.VAE.DecodeStream(z, 1, func(f *tensor.Tensor) error {
			u, err := toUnitRange(f)
			if err != nil {
				return err
			}
			return o.OnFrames(u)
		})
		pt.mark("decode", nil)
		return res, err
	}
	vid, err := p.VAE.Decode(z)
	if err != nil {
		return nil, err
	}
	if res.Video, err = toUnitRange(vid); err != nil {
		return nil, err
	}
	pt.mark("decode", res.Video)
	return res, nil
}

// wanDMDSigma is σ of the timestep nearest t in FastVideo's DMD training
// schedule: FlowMatchEulerDiscreteScheduler(shift=8)'s 1000 entries
// σ = 8s / (1 + 7s), s = k / 1000, timestep 1000σ, in float32 as there.
func wanDMDSigma(t int64) float64 {
	best, bestD := 0.0, math.Inf(1)
	for k := 1000; k >= 1; k-- { // the table's order: the first of equals wins
		s := float32(k) / 1000
		s = 8 * s / (1 + 7*s)
		if d := math.Abs(float64(s*1000) - float64(t)); d < bestD {
			best, bestD = float64(s), d
		}
	}
	return best
}

// wanDMDStep is one DMD step: the clean latents x0 = x − σ(t)·v, and
// unless this is the last step (noise nil), x0 noised again to t':
// (1 − σ(t'))·x0 + σ(t')·noise.
func wanDMDStep(x, v *tensor.Tensor, t, next int64, noise *tensor.Tensor) (*tensor.Tensor, error) {
	x0, err := axpy(x, float32(-wanDMDSigma(t)), v)
	if err != nil || noise == nil {
		return x0, err
	}
	s := wanDMDSigma(next)
	if x0, err = ops.Affine(x0, 1-s, 0); err != nil {
		return nil, err
	}
	return axpy(x0, float32(s), noise)
}

// guidedWan is one step's velocity of tr at timesteps tt (one, or one per
// latent frame): the conditional prediction, or with unconditional states
// uncond + g·(cond − uncond), from one batch-of-two forward when both
// ([cond, uncond]) is set, else from two passes.
func guidedWan(tr *models.WanTransformer, x *tensor.Tensor, tt []float32, cond, uncond, both *tensor.Tensor, g float32) (*tensor.Tensor, error) {
	if uncond == nil {
		return tr.Forward(x, tt, cond)
	}
	var v, u *tensor.Tensor
	var err error
	if both != nil {
		x2, err := ops.Concat([]*tensor.Tensor{x, x}, 0)
		if err != nil {
			return nil, err
		}
		vu, err := tr.Forward(x2, append(slices.Clone(tt), tt...), both)
		if err != nil {
			return nil, err
		}
		if v, err = vu.Narrow(0, 0, 1); err != nil {
			return nil, err
		}
		if u, err = vu.Narrow(0, 1, 1); err != nil {
			return nil, err
		}
	} else {
		if v, err = tr.Forward(x, tt, cond); err != nil {
			return nil, err
		}
		if u, err = tr.Forward(x, tt, uncond); err != nil {
			return nil, fmt.Errorf("uncond: %w", err)
		}
	}
	d, err := ops.Sub(v, u)
	if err != nil {
		return nil, err
	}
	return axpy(u, g, d)
}

// imageLatent is the TI2V conditioning frame: img resized to w x h
// (Pillow Lanczos on 8 bits, as diffusers' VideoProcessor), in [-1, 1],
// through the VAE encoder's mean, normalised: (1, z, 1, h/s, w/s).
func (p *Wan) imageLatent(img image.Image, w, h int) (*tensor.Tensor, error) {
	px, err := wanImagePixels(img, w, h, p.Dev)
	if err != nil {
		return nil, err
	}
	if px, err = px.Reshape(1, 3, 1, h, w); err != nil {
		return nil, err
	}
	z, err := p.VAE.EncodeMean(px)
	if err != nil {
		return nil, err
	}
	return p.VAE.NormalizeLatents(z)
}

// concatCondition is the image-to-video A14B conditioning (1, 4 + z, f,
// h/s, w/s) of WanImageToVideoPipeline.prepare_latents: the frame mask
// and the normalised VAE mean of the clip [image, frames − 1 black frames]
// (black: 0 in [-1, 1]), or [image, frames − 2 black frames, last] with a
// last frame. The mask is the pixel frames' (1: given) with the first
// repeated four times, folded into 4 channels per latent frame: all ones on
// latent frame 0, and with a last frame a one in channel 3 of the last.
func (p *Wan) concatCondition(img, last image.Image, w, h, frames int) (*tensor.Tensor, error) {
	px, err := wanImagePixels(img, w, h, p.Dev)
	if err != nil {
		return nil, err
	}
	if px, err = px.Reshape(1, 3, 1, h, w); err != nil {
		return nil, err
	}
	clip := px
	if last != nil && frames < 2 {
		return nil, fmt.Errorf("wan: a last frame needs at least 2 frames")
	}
	if frames > 1 {
		parts := []*tensor.Tensor{px}
		black := frames - 1
		var lp *tensor.Tensor
		if last != nil {
			black--
			if lp, err = wanImagePixels(last, w, h, p.Dev); err != nil {
				return nil, err
			}
			if lp, err = lp.Reshape(1, 3, 1, h, w); err != nil {
				return nil, err
			}
		}
		if black > 0 {
			zeros, err := tensor.Zeros(dtype.F32, []int{1, 3, black, h, w}, p.Dev)
			if err != nil {
				return nil, err
			}
			parts = append(parts, zeros)
		}
		if lp != nil {
			parts = append(parts, lp)
		}
		if clip, err = ops.Concat(parts, 2); err != nil {
			return nil, err
		}
	}
	z, err := p.VAE.EncodeMean(clip)
	if err != nil {
		return nil, err
	}
	if z, err = p.VAE.NormalizeLatents(z); err != nil {
		return nil, err
	}
	T, F, lh, lw := p.VAE.TemporalScale(), z.Dim(2), z.Dim(3), z.Dim(4)
	mask := make([]float32, T*F*lh*lw)
	for c := range T {
		for f := range F {
			// Expanded frame f·T + c: the first T are pixel frame 0, then
			// pixel frames 1, 2, ...
			j := f*T + c
			pf := max(0, j-T+1)
			if pf != 0 && (last == nil || pf != frames-1) {
				continue
			}
			for i := range lh * lw {
				mask[(c*F+f)*lh*lw+i] = 1
			}
		}
	}
	m, err := tensor.New(mask, []int{1, T, F, lh, lw}, p.Dev)
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{m, z}, 1)
}

// wanImagePixels is VideoProcessor.preprocess for one image: RGB resized to
// w x h with Pillow's Lanczos (none when the size matches), / 255 · 2 − 1,
// as (1, 3, h, w).
func wanImagePixels(img image.Image, w, h int, dev device.Device) (*tensor.Tensor, error) {
	rgb, iw, ih := models.ImageRGB(img)
	if iw != w || ih != h {
		rgb = models.ResizeRGBLanczos(rgb, iw, ih, w, h)
	}
	px := make([]float32, 3*h*w)
	for c := range 3 {
		for i := range h * w {
			px[c*h*w+i] = float32(rgb[i*3+c])/255*2 - 1
		}
	}
	return tensor.New(px, []int{1, 3, h, w}, dev)
}

// WanFrames converts a (1, 3, F, H, W) clip in [0, 1] to F RGBA images
// (rounded as diffusers' numpy_to_pil).
func WanFrames(clip *tensor.Tensor) ([]image.Image, error) {
	c, err := clip.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if c.Rank() != 5 || c.Dim(0) != 1 || c.Dim(1) != 3 {
		return nil, fmt.Errorf("wan: clip %v, want (1, 3, F, H, W)", c.Shape())
	}
	F := c.Dim(2)
	out := make([]image.Image, 0, F)
	for f := range F {
		fr, err := c.Narrow(2, f, 1)
		if err != nil {
			return nil, err
		}
		if fr, err = fr.Contiguous(); err != nil {
			return nil, err
		}
		if fr, err = fr.Reshape(1, 3, c.Dim(3), c.Dim(4)); err != nil {
			return nil, err
		}
		img, err := Image{Pixels: fr}.RGBA()
		if err != nil {
			return nil, err
		}
		out = append(out, img)
	}
	return out, nil
}

// SaveWanVideo writes a clip to path (.avi, .gif, or .mp4 etc. through
// ffmpeg) at fps (Wan2.1: 16).
func SaveWanVideo(path string, clip *tensor.Tensor, fps float64) error {
	frames, err := WanFrames(clip)
	if err != nil {
		return err
	}
	return video.Save(path, frames, fps)
}

// WanEulerSigmas is Wan2.2-Lightning's EulerScheduler schedule: steps + 1
// sigmas from linspace(1000, 0, steps + 1) / 1000, each shifted as
// s·σ / (1 + (s − 1)·σ), in F32 as the reference computes them.
func WanEulerSigmas(steps int, shift float64) []float32 {
	sh := float32(shift)
	sig := make([]float32, steps+1)
	for i := range sig {
		s := float32(1000-1000*float64(i)/float64(steps)) / 1000
		sig[i] = sh * s / (1 + (sh-1)*s)
	}
	return sig
}

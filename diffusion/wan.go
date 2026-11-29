package diffusion

import (
	"encoding/json"
	"fmt"
	"html"
	"image"
	"math/rand/v2"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"light/device"
	"light/dtype"
	"light/models"
	"light/nn"
	"light/ops"
	"light/tensor"
	"light/tokenizer"
	"light/video"
)

// Wan is diffusers' WanPipeline for Wan2.1 text-to-video (one
// transformer; Wan2.2's two-stage boundary_ratio and expand_timesteps are
// not supported yet): UMT5 states of the prompt's tokens zero-padded to
// max_sequence_length, the Wan video DiT with classifier-free guidance
// (cond and uncond run in turn, as diffusers does), flow UniPC, and the Wan
// causal 3D VAE.
type Wan struct {
	TextEncoder *models.T5Encoder
	Tok         tokenizer.Tokenizer // nil when the folder has none (WanOptions.PromptIDs then)
	Transformer *models.WanTransformer
	VAE         *models.WanVAE
	Scheduler   *FlowUniPC
	Dev         device.Device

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
}

// LoadWan loads a WanPipeline folder (or Hub repo) such as
// Wan-AI/Wan2.1-T2V-1.3B-Diffusers.
func LoadWan(repo string, dev device.Device, o WanLoadOptions) (*Wan, error) {
	dir, err := Snapshot(repo)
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
	if idx.Class != "WanPipeline" {
		return nil, fmt.Errorf("wan: %s is a %s, not a WanPipeline", repo, idx.Class)
	}
	if idx.Boundary != nil || idx.ExpandTS || (len(idx.Transformer2) > 0 && idx.Transformer2[0] != nil) {
		return nil, fmt.Errorf("wan: Wan2.2 pipelines (boundary_ratio / transformer_2 / expand_timesteps) are not supported yet")
	}
	p := &Wan{Dev: dev, encDev: dev, dir: dir, opts: o}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	if p.inC, err = transformerInChannels(sub("transformer")); err != nil {
		return nil, fmt.Errorf("wan transformer: %w", err)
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
	if o.VAEConv16 {
		p.VAE.SetConv16(dtype.BF16)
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

// loadTransformer loads the DiT; with 16-bit storage its linears compute
// at BF16 on CUDA (nn.WithWeightStorage16Mixed), as diffusers runs it.
func (p *Wan) loadTransformer() error {
	load := p.load16
	if p.opts.Storage16 {
		load = func(f func() error) error { return nn.WithWeightStorage16Mixed(dtype.BF16, f) }
	}
	return load(func() (err error) {
		if p.Transformer, err = models.LoadWanTransformer(filepath.Join(p.dir, "transformer"), p.Dev); err != nil {
			return fmt.Errorf("wan transformer: %w", err)
		}
		return nil
	})
}

// WanOptions control one generation.
type WanOptions struct {
	Prompt, NegativePrompt string
	// PromptIDs / NegativeIDs, when set, replace the tokenized prompts
	// (special tokens included, as the tokenizer's template adds them).
	PromptIDs, NegativeIDs []int64
	Width, Height          int     // pixels, default 832 x 480 (multiples of 16)
	Frames                 int     // default 81 (1 + 4k)
	Steps                  int     // default 50
	Guidance               float32 // default 5; <= 1 runs without guidance
	MaxSequenceLength      int     // default 512
	Seed                   uint64
	Latents                *tensor.Tensor // (1, C, 1 + (Frames−1)/4, H/8, W/8) initial noise, to match a reference run
	// SeparateCFG runs the conditional and unconditional DiT passes one
	// after the other (as diffusers does) instead of as one batch of two.
	SeparateCFG bool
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
}

// DefaultSteps is the step count Generate uses for Steps 0.
func (p *Wan) DefaultSteps() int { return 50 }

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

// Generate runs text-to-video.
func (p *Wan) Generate(o WanOptions) (*WanResult, error) {
	if o.Steps == 0 {
		o.Steps = p.DefaultSteps()
	}
	if o.Width == 0 {
		o.Width = 832
	}
	if o.Height == 0 {
		o.Height = 480
	}
	if o.Frames == 0 {
		o.Frames = 81
	}
	if o.Guidance == 0 {
		o.Guidance = 5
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
	cfg := o.Guidance > 1
	pt := newPhaseTimer()
	ids := o.PromptIDs
	var err error
	if ids == nil {
		if ids, err = p.tokenize(o.Prompt, o.MaxSequenceLength); err != nil {
			return nil, err
		}
	}
	neg := o.NegativeIDs
	if cfg && neg == nil {
		if neg, err = p.tokenize(o.NegativePrompt, o.MaxSequenceLength); err != nil {
			return nil, err
		}
	}
	if p.TextEncoder == nil {
		if err := p.loadEncoder(); err != nil {
			return nil, err
		}
		pt.mark("load encoder", nil)
	}
	embeds, err := p.EncodeIDs(ids, o.MaxSequenceLength)
	if err != nil {
		return nil, err
	}
	var negEmbeds *tensor.Tensor
	if cfg {
		if negEmbeds, err = p.EncodeIDs(neg, o.MaxSequenceLength); err != nil {
			return nil, err
		}
	}
	pt.mark("encode", embeds)
	if p.opts.Sequential {
		p.TextEncoder = nil
		releaseMemory()
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	C, F, h, w := p.inC, (o.Frames-1)/ts+1, o.Height/ss, o.Width/ss
	x := o.Latents
	if x == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		noise := make([]float32, C*F*h*w)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
		if x, err = tensor.New(noise, []int{1, C, F, h, w}, p.Dev); err != nil {
			return nil, err
		}
	}
	if x.Rank() != 5 || x.Dim(0) != 1 || x.Dim(1) != C || x.Dim(2) != F || x.Dim(3) != h || x.Dim(4) != w {
		return nil, fmt.Errorf("wan: latents %v, want (1, %d, %d, %d, %d)", x.Shape(), C, F, h, w)
	}
	// Batched CFG: one forward over [cond, uncond] (B = 2).
	var both *tensor.Tensor
	if cfg && !o.SeparateCFG {
		if both, err = ops.Concat([]*tensor.Tensor{embeds, negEmbeds}, 0); err != nil {
			return nil, err
		}
	}
	p.Scheduler.SetTimesteps(o.Steps)
	for i, t := range p.Scheduler.Timesteps {
		endProfile := stepProfile(i, p.Dev)
		v, err := p.guided(x, float32(t), embeds, negEmbeds, both, o.Guidance)
		if err != nil {
			return nil, fmt.Errorf("wan step %d: %w", i, err)
		}
		if x, err = p.Scheduler.Step(v, x); err != nil {
			return nil, fmt.Errorf("wan step %d: %w", i, err)
		}
		endProfile()
		pt.mark(fmt.Sprintf("step %d", i), x)
		if o.OnStep != nil {
			o.OnStep(i, x)
		}
	}
	if p.opts.Sequential {
		p.Transformer = nil
		releaseMemory()
	}
	res := &WanResult{Latents: x, IDs: ids}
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

// guided is one step's velocity: the conditional prediction, or with
// unconditional states uncond + g·(cond − uncond), from one batch-of-two
// forward when both ([cond, uncond]) is set, else from two passes.
func (p *Wan) guided(x *tensor.Tensor, t float32, cond, uncond, both *tensor.Tensor, g float32) (*tensor.Tensor, error) {
	tt := []float32{t}
	if uncond == nil {
		return p.Transformer.Forward(x, tt, cond)
	}
	var v, u *tensor.Tensor
	var err error
	if both != nil {
		x2, err := ops.Concat([]*tensor.Tensor{x, x}, 0)
		if err != nil {
			return nil, err
		}
		vu, err := p.Transformer.Forward(x2, []float32{t, t}, both)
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
		if v, err = p.Transformer.Forward(x, tt, cond); err != nil {
			return nil, err
		}
		if u, err = p.Transformer.Forward(x, tt, uncond); err != nil {
			return nil, fmt.Errorf("uncond: %w", err)
		}
	}
	d, err := ops.Sub(v, u)
	if err != nil {
		return nil, err
	}
	return axpy(u, g, d)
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

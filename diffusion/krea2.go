package diffusion

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Krea2 is diffusers' Krea2Pipeline (Krea-2-Turbo, Krea-2-Raw): twelve
// hidden states of a Qwen3-VL text encoder per prompt token, the Krea 2
// single-stream DiT over 2 x 2-packed latents, flow-matching Euler with a
// time shift (fixed for the distilled checkpoint, by resolution
// otherwise), classifier-free guidance v = cond + g·(cond − uncond), and
// the first Qwen-Image VAE.
type Krea2 struct {
	TextEncoder *models.Llama // the language model of Qwen3-VL
	Tok         tokenizer.Tokenizer
	Transformer *models.Krea2Transformer
	VAE         *models.QwenImageVAE
	Scheduler   *FlowMatchEuler
	Distilled   bool
	Dev         device.Device

	layers []int         // text_encoder_select_layers
	patch  int           // latent patch size
	encDev device.Device // the text encoder's device
	dir    string
	opts   Krea2LoadOptions
	loras  []*models.FluxLoRA // parsed once, applied per transformer load
	// promptMemo is the last prompt's text states (and the negative
	// prompt's under guidance).
	promptMemo
	residency
	teach *teacherForcing // tests: cond["states"] (and "neg" under guidance)
}

// Krea2LoadOptions adjust LoadKrea2; the fields are ZImageLoadOptions' and
// Flux2LoadOptions'.
type Krea2LoadOptions struct {
	// Loras are adapters applied to the transformer as side paths, in
	// order (models.LoadKrea2LoRA: diffusers / PEFT and original names).
	Loras         []FluxLoRA
	TokenizerJSON string // overrides <repo>/tokenizer/tokenizer.json
	// Storage16 keeps the text encoder's and transformer's weights in BF16;
	// the transformer then also computes at BF16 on CUDA, as diffusers runs
	// it.
	Storage16     bool
	EncoderDevice device.Device // runs the text encoder elsewhere (nil: dev)
	Sequential    bool          // load text encoder, transformer in turn
	HostCache     bool          // Sequential from a host copy of the files
	StreamEncoder bool          // transformer resident, encoder layer by layer
	// KeepFP8 keeps an FP8 transformer (light convert) at 8 bits.
	KeepFP8 bool
	// StreamBlocks uploads the transformer's blocks per step, StreamSlots
	// (default 2) at a time, from the mapped files or the host cache.
	StreamBlocks bool
	StreamSlots  int
	// Components overrides a component folder by its model_index name; the
	// repo's weights for it are not downloaded.
	Components map[string]string
}

// krea2DefaultLayers are the Qwen3-VL-4B states Krea 2 reads (0 is the
// embedding) when model_index.json names none.
var krea2DefaultLayers = []int{2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35}

// krea2Index is the part of model_index.json the pipeline reads.
type krea2Index struct {
	Class     string `json:"_class_name"`
	Layers    []int  `json:"text_encoder_select_layers"`
	Distilled bool   `json:"is_distilled"`
	PatchSize int    `json:"patch_size"`
}

func (p *Krea2) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

// openKrea2 reads the pipeline's index, without any weight.
func openKrea2(repo string, o Krea2LoadOptions) (*Krea2, error) {
	dir, err := snapshotExcept(repo, o.Components)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	idx := krea2Index{PatchSize: 2}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	if idx.Class != "Krea2Pipeline" {
		return nil, fmt.Errorf("krea2: %s is a %s, not a Krea2Pipeline", repo, idx.Class)
	}
	if len(idx.Layers) == 0 {
		idx.Layers = krea2DefaultLayers
	}
	if slices.Min(idx.Layers) < 0 || idx.PatchSize < 1 {
		return nil, fmt.Errorf("krea2: text_encoder_select_layers %v, patch_size %d", idx.Layers, idx.PatchSize)
	}
	return &Krea2{Distilled: idx.Distilled, layers: idx.Layers, patch: idx.PatchSize, dir: dir, opts: o}, nil
}

// LoadKrea2 loads a Krea2Pipeline folder (or Hub repo) onto dev at F32.
func LoadKrea2(repo string, dev device.Device, o Krea2LoadOptions) (*Krea2, error) {
	p, err := openKrea2(repo, o)
	if err != nil {
		return nil, err
	}
	p.Dev, p.encDev = dev, dev
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = filepath.Join(p.sub("tokenizer"), "tokenizer.json")
	}
	if p.Tok, err = tokenizer.Load(tj); err != nil {
		return nil, fmt.Errorf("krea2 tokenizer: %w", err)
	}
	if p.Scheduler, err = LoadFlowMatchEuler(p.sub("scheduler")); err != nil {
		return nil, err
	}
	p.res = residencyOf(o.Sequential, o.HostCache)
	if o.StreamEncoder {
		p.res = StreamedEncoder
	}
	if !p.inTurn() {
		if err := p.loadEncoder(); err != nil {
			return nil, err
		}
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
	}
	if p.VAE, err = models.LoadQwenImageVAE(p.sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("krea2 vae: %w", err)
	}
	if c := p.VAE.Cfg; len(c.LatentsMean) != c.ZDim || len(c.LatentsStd) != c.ZDim {
		return nil, fmt.Errorf("krea2 vae: %d latents_mean / %d latents_std values for %d channels", len(c.LatentsMean), len(c.LatentsStd), c.ZDim)
	}
	if err := p.finishLoad(p.SetResidency); err != nil {
		return nil, err
	}
	return p, nil
}

func (p *Krea2) loadEncoder() error {
	o := encoderOptions(slices.Max(p.layers), p.res, p.encDev)
	load := func() (err error) {
		p.TextEncoder, err = models.LoadCausalLMFromHFOpts(p.sub("text_encoder"), p.encDev, dtype.F32, o)
		return
	}
	var err error
	if p.opts.Storage16 {
		err = nn.WithWeightStorage16(dtype.BF16, load)
	} else {
		err = load()
	}
	if err != nil {
		return fmt.Errorf("krea2 text_encoder: %w", err)
	}
	return nil
}

func (p *Krea2) loadTransformer() error {
	load := func() (err error) {
		if p.Transformer, err = models.LoadKrea2TransformerOpts(p.sub("transformer"), p.Dev, models.Krea2TransformerLoadOptions{
			KeepFP8: p.opts.KeepFP8, Stream: p.opts.StreamBlocks, Slots: p.opts.StreamSlots}); err != nil {
			return err
		}
		return applyLoadedLoras(p.Transformer, p.opts.Loras, &p.loras, models.LoadKrea2LoRA)
	}
	var err error
	if p.opts.Storage16 {
		err = nn.WithWeightStorage16Mixed(dtype.BF16, load)
	} else {
		err = load()
	}
	if err != nil {
		p.Transformer = nil
		return fmt.Errorf("krea2 transformer: %w", err)
	}
	if n := p.Transformer.Cfg.NumTextLayers; n != len(p.layers) {
		return fmt.Errorf("krea2: the pipeline reads %d text encoder layers, the transformer takes %d", len(p.layers), n)
	}
	return nil
}

// Krea2Options control one generation.
type Krea2Options struct {
	Prompt         string
	NegativePrompt string
	Width, Height  int // pixels, default 1024; multiples of 16
	Steps          int // default 8 (distilled), else 28
	// Guidance is g in v = cond + g·(cond − uncond), on when > 0. 0 is the
	// checkpoint's default (distilled: off, else 4.5); < 0 turns it off.
	Guidance  float32
	MaxSeqLen int // prompt tokens with the template's suffix, default 512
	Seed      uint64
	Latents   *tensor.Tensor // (1, C, H/8, W/8) initial noise, to match a reference run
	// OnStep, when set, sees the packed latents (1, tokens, 4·C) after each
	// step and the velocity the step used.
	OnStep func(step int, x, v *tensor.Tensor)
}

// Krea2Result is a generated image and what produced it.
type Krea2Result struct {
	Image        *tensor.Tensor // (1, 3, H, W) in [0, 1], on the CPU
	PromptStates *tensor.Tensor // (L, text layers, D) text conditioning
	IDs          []int64        // all tokens, the template's included
	Sigmas       []float32
}

// The template Krea 2's prompt goes in. The states of the prefix's tokens
// are dropped.
const (
	krea2Prefix = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, " +
		"spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
	krea2Suffix       = "<|im_end|>\n<|im_start|>assistant\n"
	krea2PrefixTokens = 34
	krea2SuffixTokens = 5
)

// encode returns the selected hidden states (L, layers, D) of the prompt
// and the suffix. The reference pads the prompt to its window before the
// suffix, masks the pads as keys and gives them no position, so running the
// real tokens alone gives the same states.
func (p *Krea2) encode(prompt string, maxLen int) (*tensor.Tensor, []int64, error) {
	raw := p.Tok.Encode(krea2Prefix + prompt)
	if n := maxLen + krea2PrefixTokens - krea2SuffixTokens; len(raw) > n {
		raw = raw[:n]
	}
	raw = append(raw[:len(raw):len(raw)], p.Tok.Encode(krea2Suffix)...)
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	L := len(ids) - krea2PrefixTokens
	if L <= 0 {
		return nil, nil, fmt.Errorf("krea2: the tokenizer gives %d tokens for the template, want more than %d", len(ids), krea2PrefixTokens)
	}
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	p.encodes++
	hs, err := p.TextEncoder.HiddenStates(x, p.layers, 0)
	if err != nil {
		return nil, nil, err
	}
	parts := make([]*tensor.Tensor, len(hs))
	for i, h := range hs {
		if h, err = h.Narrow(1, krea2PrefixTokens, L); err != nil {
			return nil, nil, err
		}
		if h, err = h.Contiguous(); err != nil {
			return nil, nil, err
		}
		if parts[i], err = h.Reshape(L, 1, h.Dim(2)); err != nil {
			return nil, nil, err
		}
	}
	s, err := ops.Concat(parts, 1)
	if err != nil {
		return nil, nil, err
	}
	s, err = s.To(p.Dev)
	return s, ids, err
}

// conditioning returns the prompt's text states (and the negative prompt's
// under guidance): the last image's when nothing changed, else encoded,
// loading and freeing the text encoder as the residency says.
func (p *Krea2) conditioning(o Krea2Options, cfg bool, pt *phaseTimer) (pos, neg *tensor.Tensor, ids []int64, err error) {
	if p.teach.forced() {
		if pos, err = p.teach.need("states"); err == nil && cfg {
			neg, err = p.teach.need("neg")
		}
		return pos, neg, nil, err
	}
	key := fmt.Sprintf("%q %q %d", o.Prompt, o.NegativePrompt, o.MaxSeqLen)
	if c, ok := p.reuse(key, cfg); ok {
		return c.embeds, c.neg, c.ids, nil
	}
	if p.TextEncoder == nil {
		if err := p.loadEncoder(); err != nil {
			return nil, nil, nil, err
		}
		pt.mark("load encoder", nil)
	}
	if pos, ids, err = p.encode(o.Prompt, o.MaxSeqLen); err != nil {
		return nil, nil, nil, err
	}
	pt.mark(encodePhase(p.TextEncoder), pos)
	if cfg {
		if neg, _, err = p.encode(o.NegativePrompt, o.MaxSeqLen); err != nil {
			return nil, nil, nil, err
		}
	}
	p.prompt = promptCache{key: key, embeds: pos, neg: neg, ids: ids}
	p.afterEncode(p.TextEncoder, func() { p.TextEncoder = nil }, pt)
	return pos, neg, ids, nil
}

// DefaultSteps is the step count Generate uses for Steps 0.
func (p *Krea2) DefaultSteps() int { return krea2Steps(p.Distilled) }

func krea2Steps(distilled bool) int {
	if distilled {
		return 8
	}
	return 28
}

// krea2Guidance is the default guidance of the undistilled checkpoint.
const krea2Guidance = 4.5

// sigmas is the schedule for an image of tokens patches: the distilled
// checkpoint's shift is fixed, the other's follows the resolution.
func (p *Krea2) sigmas(steps, tokens int) []float32 {
	if p.Distilled {
		return p.Scheduler.SigmasMu(steps, 1.15)
	}
	return p.Scheduler.Sigmas(steps, tokens)
}

// Generate runs text-to-image.
func (p *Krea2) Generate(o Krea2Options) (*Krea2Result, error) {
	if o.Steps == 0 {
		o.Steps = p.DefaultSteps()
	}
	if o.Guidance == 0 && !p.Distilled {
		o.Guidance = krea2Guidance
	}
	if o.MaxSeqLen == 0 {
		o.MaxSeqLen = 512
	}
	if o.Width == 0 {
		o.Width = 1024
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	unit := p.VAE.Scale() * p.patch
	if o.Width%unit != 0 || o.Height%unit != 0 {
		return nil, fmt.Errorf("krea2: width and height must be multiples of %d", unit)
	}
	C, P := p.VAE.Cfg.ZDim, p.patch
	h, w := o.Height/unit, o.Width/unit // patches
	x := o.Latents
	if x == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		noise := make([]float32, C*h*P*w*P)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
		var err error
		if x, err = tensor.New(noise, []int{1, C, h * P, w * P}, p.Dev); err != nil {
			return nil, err
		}
	}
	if x.Rank() != 4 || x.Dim(0) != 1 || x.Dim(1) != C || x.Dim(2) != h*P || x.Dim(3) != w*P {
		return nil, fmt.Errorf("krea2: latents %v, want (1, %d, %d, %d)", x.Shape(), C, h*P, w*P)
	}
	cfg := o.Guidance > 0
	pt := newPhaseTimer()
	states, negStates, ids, err := p.conditioning(o, cfg, pt)
	if err != nil {
		return nil, err
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	// The text tokens do not depend on the timestep.
	ctx, err := p.Transformer.TextContext(states)
	if err != nil {
		return nil, err
	}
	var neg *tensor.Tensor
	if cfg {
		if neg, err = p.Transformer.TextContext(negStates); err != nil {
			return nil, err
		}
	}
	if x, err = krea2Pack(x, P); err != nil {
		return nil, err
	}
	sigmas := p.sigmas(o.Steps, h*w)
	scalar := func(v float32) (*tensor.Tensor, error) { return tensor.New([]float32{v}, []int{1}, p.Dev) }
	for i := range o.Steps {
		if x, err = p.teach.start(i, x); err != nil {
			return nil, err
		}
		t := sigmas[i] * 1000 / 1000 // the scheduler's timestep over 1000, in F32
		endProfile := stepProfile(i, p.Dev)
		v, err := p.Transformer.Forward(x, ctx, t, h, w)
		if err != nil {
			return nil, fmt.Errorf("krea2 step %d: %w", i, err)
		}
		if cfg {
			u, err := p.Transformer.Forward(x, neg, t, h, w)
			if err != nil {
				return nil, fmt.Errorf("krea2 step %d (negative): %w", i, err)
			}
			d, err := ops.Sub(v, u)
			if err != nil {
				return nil, err
			}
			g, err := scalar(o.Guidance)
			if err != nil {
				return nil, err
			}
			if d, err = ops.Mul(d, g); err != nil {
				return nil, err
			}
			if v, err = ops.Add(v, d); err != nil {
				return nil, err
			}
		}
		dt, err := scalar(sigmas[i+1] - sigmas[i])
		if err != nil {
			return nil, err
		}
		s, err := ops.Mul(v, dt)
		if err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, s); err != nil {
			return nil, err
		}
		if o.OnStep != nil {
			o.OnStep(i, x, v)
		}
		endProfile()
		pt.mark(fmt.Sprintf("step %d", i), x)
	}
	if p.inTurn() {
		p.Transformer = nil
		releaseMemory()
	}
	pt.mark("free transformer", nil)
	z, err := krea2Unpack(x, P, h, w)
	if err != nil {
		return nil, err
	}
	std, err := tensor.New(p.VAE.Cfg.LatentsStd, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	mean, err := tensor.New(p.VAE.Cfg.LatentsMean, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	if z, err = ops.Mul(z, std); err != nil {
		return nil, err
	}
	if z, err = ops.Add(z, mean); err != nil {
		return nil, err
	}
	img, err := decodeVAE(p.VAE.Decode, z, p.VAE.Scale(), p.offload)
	if err != nil {
		return nil, err
	}
	if img, err = toUnitRange(img); err != nil {
		return nil, err
	}
	pt.mark("vae decode", img)
	return &Krea2Result{Image: img, PromptStates: states, IDs: ids, Sigmas: sigmas}, nil
}

// krea2Pack maps latents (1, C, h·P, w·P) to tokens (1, h·w, C·P·P), each
// patch's values in (channel, row, column) order.
func krea2Pack(x *tensor.Tensor, P int) (*tensor.Tensor, error) {
	C, h, w := x.Dim(1), x.Dim(2)/P, x.Dim(3)/P
	x, err := x.Reshape(C, h, P, w, P)
	if err != nil {
		return nil, err
	}
	if x, err = x.Permute(1, 3, 0, 2, 4); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return x.Reshape(1, h*w, C*P*P)
}

// krea2Unpack undoes krea2Pack.
func krea2Unpack(x *tensor.Tensor, P, h, w int) (*tensor.Tensor, error) {
	C := x.Dim(2) / (P * P)
	x, err := x.Reshape(h, w, C, P, P)
	if err != nil {
		return nil, err
	}
	if x, err = x.Permute(2, 0, 3, 1, 4); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return x.Reshape(1, C, h*P, w*P)
}

// SetResidency is ZImage.SetResidency.
func (p *Krea2) SetResidency(r Residency) error {
	if r == StreamedEncoder {
		p.setStreamed(func() { p.TextEncoder = nil }, p.drop)
		return nil
	}
	if p.res == StreamedEncoder {
		p.TextEncoder = nil // a streamed encoder; the next one loads as r says
	}
	return p.set(r, p.Dev, p.drop, p.sub("text_encoder"), p.sub("transformer"))
}

// HostCache is ZImage.HostCache.
func (p *Krea2) HostCache() (bytes int64, pinned bool) {
	if p.res == StreamedEncoder {
		return streamedHostCache(p.TextEncoder, p.encDev)
	}
	return p.residency.HostCache()
}

// StreamHostErr is why a streamed encoder reads its layers from the mapped
// files instead of a host copy (nil otherwise).
func (p *Krea2) StreamHostErr() error { return streamedHostErr(p.res, p.TextEncoder) }

// Krea2Footprint estimates the device memory of LoadKrea2(repo, o) without
// loading any weight (configs and safetensors headers).
func Krea2Footprint(repo string, o Krea2LoadOptions) (PipelineSizes, error) {
	p, err := openKrea2(repo, o)
	if err != nil {
		return PipelineSizes{}, err
	}
	return pipelineSizes(p.sub("text_encoder"), slices.Max(p.layers), p.sub("transformer"), o.Storage16, o.KeepFP8)
}

func (p *Krea2) drop() { p.TextEncoder, p.Transformer = nil, nil }

// offload frees resident models for the decode.
func (p *Krea2) offload() bool {
	if p.TextEncoder == nil && p.Transformer == nil {
		return false
	}
	p.drop()
	return true
}

// SetLoras is Flux.SetLoras for Krea 2.
func (p *Krea2) SetLoras(ls []FluxLoRA) error {
	var tr loraTransformer
	if p.Transformer != nil {
		tr = p.Transformer
	}
	ads, err := swapLoras(tr, p.opts.Loras, p.loras, ls, models.LoadKrea2LoRA)
	if err != nil {
		return err
	}
	p.opts.Loras, p.loras = append([]FluxLoRA(nil), ls...), ads
	return nil
}

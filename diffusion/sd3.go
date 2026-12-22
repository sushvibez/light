package diffusion

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// SD3 is diffusers' StableDiffusion3Pipeline (SD3 Medium, SD3.5 Large /
// Large Turbo / Medium): CLIP-L and CLIP-G penultimate states (zero-padded
// to T5's width) followed by T5-XXL states, the pooled CLIP projections,
// the MMDiT (MMDiT-X for SD3.5 Medium) stepped by flow-matching Euler with
// classifier-free guidance, and the 16-channel VAE.
type SD3 struct {
	CLIPL, CLIPG       *models.CLIPText
	TokL, TokG         *tokenizer.CLIPTokenizer
	PadL, PadG         int32
	T5                 *models.T5Encoder // nil: the pipeline has no text_encoder_3 (zeros instead)
	T5Tok              tokenizer.Tokenizer
	Transformer        *models.SD3Transformer
	VAE                *models.FluxVAE
	Scheduler          *FlowMatchEuler
	Dev                device.Device
	Turbo              bool // Large Turbo: 4 steps without guidance by default
	vaeScale, jointDim int
	hasT5              bool
	dir                string
	opts               SD3LoadOptions
	cfg                models.SD3Config
	residency
}

// SD3LoadOptions adjust LoadSD3.
type SD3LoadOptions struct {
	// Storage16 keeps matmul weights in BF16 (F32 compute): SD3.5 Large's
	// 8B transformer then takes 16 GB, T5-XXL 9.5.
	Storage16 bool
	// Sequential loads the encoders, encodes, frees them, then loads the
	// transformer per image (FluxLoadOptions.Sequential).
	Sequential bool
	// HostCache is Sequential with the checkpoint files held in host memory.
	HostCache bool
	// Components overrides component folders by model_index name
	// ("transformer", "vae", "text_encoder_3", ...).
	Components map[string]string
	// NoT5 skips text_encoder_3 (T5-XXL), as text_encoder_3=None in
	// diffusers: zeros stand in for its states. Saves ~9.5 GB at some
	// prompt adherence.
	NoT5 bool
}

// LoadSD3 loads a StableDiffusion3Pipeline folder or Hub repo onto dev.
func LoadSD3(repo string, dev device.Device, o SD3LoadOptions) (*SD3, error) {
	skip := o.Components
	if o.NoT5 {
		skip = map[string]string{"text_encoder_3": "-"}
		for k, v := range o.Components {
			skip[k] = v
		}
	}
	dir, err := snapshotExcept(repo, skip)
	if err != nil {
		return nil, err
	}
	p := &SD3{Dev: dev, dir: dir, opts: o, Turbo: strings.Contains(strings.ToLower(repo), "turbo")}
	if p.cfg, err = models.SD3ConfigAt(p.sub("transformer")); err != nil {
		return nil, err
	}
	p.jointDim = p.cfg.JointDim
	if !o.NoT5 {
		if _, err := os.Stat(filepath.Join(p.sub("text_encoder_3"), "config.json")); err == nil {
			p.hasT5 = true
		}
	}
	p.res = residencyOf(o.Sequential, o.HostCache)
	if p.TokL, err = loadCLIPTokenizerFolder(p.sub("tokenizer")); err != nil {
		return nil, fmt.Errorf("sd3 tokenizer: %w", err)
	}
	if p.TokG, err = loadCLIPTokenizerFolder(p.sub("tokenizer_2")); err != nil {
		return nil, fmt.Errorf("sd3 tokenizer_2: %w", err)
	}
	p.PadL, p.PadG = clipPad(p.sub("tokenizer"), p.TokL), clipPad(p.sub("tokenizer_2"), p.TokG)
	if p.hasT5 {
		if p.T5Tok, err = tokenizer.Load(filepath.Join(p.sub("tokenizer_3"), "tokenizer.json")); err != nil {
			return nil, fmt.Errorf("sd3 tokenizer_3: %w", err)
		}
	}
	if !p.inTurn() {
		if err := p.loadEncoders(); err != nil {
			return nil, err
		}
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
	}
	if p.VAE, err = models.LoadFluxVAE(p.sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("sd3 vae: %w", err)
	}
	if p.Scheduler, err = LoadFlowMatchEuler(p.sub("scheduler")); err != nil {
		return nil, err
	}
	if p.Scheduler.UseDynamicShifting {
		return nil, fmt.Errorf("sd3: a dynamically shifted scheduler is not supported")
	}
	raw, err := os.ReadFile(filepath.Join(p.sub("vae"), "config.json"))
	if err != nil {
		return nil, err
	}
	var vc struct {
		BlockOut []int `json:"block_out_channels"`
	}
	if err := json.Unmarshal(raw, &vc); err != nil {
		return nil, err
	}
	p.vaeScale = 1 << (len(vc.BlockOut) - 1)
	if err := p.finishLoad(p.SetResidency); err != nil {
		return nil, err
	}
	return p, nil
}

func (p *SD3) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

func (p *SD3) load16(f func() error) error {
	if p.opts.Storage16 {
		return nn.WithWeightStorage16(dtype.BF16, f)
	}
	return f()
}

func (p *SD3) loadEncoders() error {
	return p.load16(func() (err error) {
		if p.CLIPL, err = models.LoadCLIPTextFromDir(p.sub("text_encoder"), p.Dev); err != nil {
			return fmt.Errorf("sd3 text_encoder: %w", err)
		}
		if p.CLIPG, err = models.LoadCLIPTextFromDir(p.sub("text_encoder_2"), p.Dev); err != nil {
			return fmt.Errorf("sd3 text_encoder_2: %w", err)
		}
		if p.hasT5 {
			if p.T5, err = models.LoadT5EncoderFromHF(p.sub("text_encoder_3"), p.Dev, dtype.F32); err != nil {
				return fmt.Errorf("sd3 text_encoder_3: %w", err)
			}
		}
		return nil
	})
}

func (p *SD3) loadTransformer() error {
	return p.load16(func() (err error) {
		if p.Transformer, err = models.LoadSD3Transformer(p.sub("transformer"), p.Dev); err != nil {
			return fmt.Errorf("sd3 transformer: %w", err)
		}
		return nil
	})
}

// SetResidency switches how the encoders and transformer are held.
func (p *SD3) SetResidency(r Residency) error {
	comps := []string{p.sub("text_encoder"), p.sub("text_encoder_2"), p.sub("transformer")}
	if p.hasT5 {
		comps = append(comps, p.sub("text_encoder_3"))
	}
	return p.set(r, p.Dev, p.drop, comps...)
}

func (p *SD3) drop() { p.CLIPL, p.CLIPG, p.T5, p.Transformer = nil, nil, nil, nil }

func (p *SD3) offload() bool {
	if p.CLIPL == nil && p.CLIPG == nil && p.T5 == nil && p.Transformer == nil {
		return false
	}
	p.drop()
	return true
}

// SizeUnit is what the image width and height must be multiples of (the
// VAE scale times the patch size).
func (p *SD3) SizeUnit() int { return p.vaeScale * p.cfg.PatchSize }

// DefaultSteps is the step count for Steps 0: 28 (SD3.5 Large's card), 4
// for Large Turbo.
func (p *SD3) DefaultSteps() int {
	if p.Turbo {
		return 4
	}
	return 28
}

// DefaultGuidance is the guidance for SD3Options.Guidance 0: 4.5, or none
// (1) for Large Turbo.
func (p *SD3) DefaultGuidance() float32 {
	if p.Turbo {
		return 1
	}
	return 4.5
}

// SD3Options control one generation.
type SD3Options struct {
	Prompt, NegativePrompt string
	Width, Height          int     // pixels (multiples of vaeScale · patch size); default 1024
	Steps                  int     // 0: DefaultSteps
	Guidance               float32 // classifier-free guidance scale; 0: DefaultGuidance, ≤ 1: none
	MaxSeqLen              int     // T5 tokens, default 256
	Seed                   uint64
	// Latents, when set, is the initial (1, 16, h, w) noise (with Img2Img
	// the noise mixed into the image's latents).
	Latents *tensor.Tensor
	// Img2Img, when its Image is set, is StableDiffusion3Img2ImgPipeline:
	// the image VAE-encoded (mode), noised to the schedule's strength point
	// (scale_noise), and only the remaining steps run. The image is resized
	// to Width x Height when its size differs. Not with SkipLayers (the
	// img2img pipeline has no skip-layer guidance).
	Img2Img Img2Img
	// SkipLayers turns on skip-layer guidance (SD3.5 Medium: [7, 8, 9]):
	// between SLGStart and SLGStop of the steps (defaults 0.01, 0.2) the
	// prediction moves by SLGScale (default 2.8) · (text − text with these
	// blocks skipped). Needs guidance.
	SkipLayers                  []int
	SLGScale, SLGStart, SLGStop float32
}

// SD3Result is a generated image and what produced it.
type SD3Result struct {
	Image         *tensor.Tensor // (1, 3, H, W) in [0, 1], on the CPU
	PromptEmbeds  *tensor.Tensor // (1, 77 + MaxSeqLen, joint) [CLIP-L ⊕ CLIP-G ⊕ 0 ; T5]
	Pooled        *tensor.Tensor // (1, pooled)
	NegEmbeds     *tensor.Tensor // nil without guidance
	NegPooled     *tensor.Tensor
	Sigmas        []float32
	CLIPIDs       []int32 // CLIP-L ids of the prompt
	CLIPGIDs      []int32
	T5IDs         []int64
	SkippedLayers int // steps that ran skip-layer guidance
}

// encode is encode_prompt for one prompt: (1, 77 + n, joint) states and
// (1, pooled) projections.
func (p *SD3) encode(prompt string, n int, r *SD3Result) (*tensor.Tensor, *tensor.Tensor, error) {
	ids := func(c []int32) (*tensor.Tensor, error) {
		v := make([]int64, len(c))
		for i, x := range c {
			v[i] = int64(x)
		}
		return tensor.New(v, []int{1, len(v)}, p.Dev)
	}
	idL := p.TokL.EncodeWithPad(prompt, p.CLIPL.Cfg.MaxPosition, p.PadL)
	idG := p.TokG.EncodeWithPad(prompt, p.CLIPG.Cfg.MaxPosition, p.PadG)
	if r != nil {
		r.CLIPIDs, r.CLIPGIDs = idL, idG
	}
	tl, err := ids(idL)
	if err != nil {
		return nil, nil, err
	}
	tg, err := ids(idG)
	if err != nil {
		return nil, nil, err
	}
	hl, pl, err := p.CLIPL.ForwardPenultimate(tl)
	if err != nil {
		return nil, nil, err
	}
	hg, pg, err := p.CLIPG.ForwardPenultimate(tg)
	if err != nil {
		return nil, nil, err
	}
	clip, err := ops.Concat([]*tensor.Tensor{hl, hg}, 2)
	if err != nil {
		return nil, nil, err
	}
	if pad := p.jointDim - clip.Dim(2); pad > 0 {
		z, err := tensor.Zeros(dtype.F32, []int{1, clip.Dim(1), pad}, p.Dev)
		if err != nil {
			return nil, nil, err
		}
		if clip, err = ops.Concat([]*tensor.Tensor{clip, z}, 2); err != nil {
			return nil, nil, err
		}
	} else if pad < 0 {
		return nil, nil, fmt.Errorf("sd3: CLIP states (%d wide) exceed joint_attention_dim %d", clip.Dim(2), p.jointDim)
	}
	var t5 *tensor.Tensor
	if p.T5 != nil {
		tid, err := t5PaddedIDs(p.T5Tok, prompt, n)
		if err != nil {
			return nil, nil, err
		}
		if r != nil {
			r.T5IDs = tid
		}
		tt, err := tensor.New(tid, []int{1, n}, p.Dev)
		if err != nil {
			return nil, nil, err
		}
		if t5, err = p.T5.Forward(tt); err != nil {
			return nil, nil, err
		}
	} else if t5, err = tensor.Zeros(dtype.F32, []int{1, n, p.jointDim}, p.Dev); err != nil {
		return nil, nil, err
	}
	embeds, err := ops.Concat([]*tensor.Tensor{clip, t5}, 1)
	if err != nil {
		return nil, nil, err
	}
	pooled, err := ops.Concat([]*tensor.Tensor{pl, pg}, 1)
	if err != nil {
		return nil, nil, err
	}
	return embeds, pooled, nil
}

// t5PaddedIDs tokenizes like T5TokenizerFast(padding="max_length",
// truncation=True): content, </s>, then <pad> up to n.
func t5PaddedIDs(tok tokenizer.Tokenizer, text string, n int) ([]int64, error) {
	eos, pad := tok.TokenToID("</s>"), tok.TokenToID("<pad>")
	if eos < 0 || pad < 0 {
		return nil, fmt.Errorf("T5 tokenizer lacks </s> / <pad>")
	}
	ids := tok.Encode(text)
	if len(ids) > n-1 {
		ids = ids[:n-1]
	}
	out := make([]int64, n)
	for i := range out {
		switch {
		case i < len(ids):
			out[i] = int64(ids[i])
		case i == len(ids):
			out[i] = int64(eos)
		default:
			out[i] = int64(pad)
		}
	}
	return out, nil
}

// Generate runs text-to-image.
func (p *SD3) Generate(o SD3Options) (*SD3Result, error) {
	if o.Steps == 0 {
		o.Steps = p.DefaultSteps()
	}
	if o.Guidance == 0 {
		o.Guidance = p.DefaultGuidance()
	}
	if o.MaxSeqLen == 0 {
		o.MaxSeqLen = 256
	}
	if o.Width == 0 {
		o.Width = 1024
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	if o.SLGScale == 0 {
		o.SLGScale = 2.8
	}
	if o.SLGStart == 0 && o.SLGStop == 0 {
		o.SLGStart, o.SLGStop = 0.01, 0.2
	}
	cfgOn := o.Guidance > 1
	i2i := o.Img2Img.Image != nil
	if i2i && len(o.SkipLayers) > 0 {
		return nil, fmt.Errorf("sd3: skip-layer guidance is not part of image-to-image (StableDiffusion3Img2ImgPipeline)")
	}
	if len(o.SkipLayers) > 0 && !cfgOn {
		return nil, fmt.Errorf("sd3: skip-layer guidance needs classifier-free guidance (> 1)")
	}
	for _, l := range o.SkipLayers {
		if l < 0 || l >= p.cfg.NumLayers {
			return nil, fmt.Errorf("sd3: skip layer %d out of range (%d blocks)", l, p.cfg.NumLayers)
		}
	}
	unit := p.vaeScale * p.cfg.PatchSize
	if o.Width%unit != 0 || o.Height%unit != 0 {
		return nil, fmt.Errorf("sd3: width and height must be multiples of %d (got %d × %d)", unit, o.Width, o.Height)
	}
	r := &SD3Result{}
	if p.CLIPL == nil {
		if err := p.loadEncoders(); err != nil {
			return nil, err
		}
	}
	embeds, pooled, err := p.encode(o.Prompt, o.MaxSeqLen, r)
	if err != nil {
		return nil, err
	}
	r.PromptEmbeds, r.Pooled = embeds, pooled
	ctx, pool := embeds, pooled
	if cfgOn {
		if r.NegEmbeds, r.NegPooled, err = p.encode(o.NegativePrompt, o.MaxSeqLen, nil); err != nil {
			return nil, err
		}
		if ctx, err = ops.Concat([]*tensor.Tensor{r.NegEmbeds, embeds}, 0); err != nil {
			return nil, err
		}
		if pool, err = ops.Concat([]*tensor.Tensor{r.NegPooled, pooled}, 0); err != nil {
			return nil, err
		}
	}
	if p.inTurn() {
		p.CLIPL, p.CLIPG, p.T5 = nil, nil, nil
		releaseMemory()
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
	}
	C, h, w := p.cfg.InChannels, o.Height/p.vaeScale, o.Width/p.vaeScale
	x := o.Latents
	if x == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		noise := make([]float32, C*h*w)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
		if x, err = tensor.New(noise, []int{1, C, h, w}, p.Dev); err != nil {
			return nil, err
		}
	} else if x.Rank() != 4 || x.Dim(1) != C || x.Dim(2) != h || x.Dim(3) != w {
		return nil, fmt.Errorf("sd3: latents %v, want (1, %d, %d, %d)", x.Shape(), C, h, w)
	} else if x, err = x.To(p.Dev); err != nil {
		return nil, err
	}
	sigmas := p.Scheduler.SigmasDefault(o.Steps)
	r.Sigmas = sigmas
	first := 0
	if i2i {
		first = startStep(o.Steps, o.Img2Img.Strength)
		if first >= o.Steps {
			return nil, fmt.Errorf("sd3: strength %g leaves no steps", o.Img2Img.Strength)
		}
		z, err := imageLatents(p.VAE, o.Img2Img.Image, o.Width, o.Height, p.Dev)
		if err != nil {
			return nil, fmt.Errorf("sd3 init image: %w", err)
		}
		if x, err = noised(z, x, sigmas[first]); err != nil {
			return nil, err
		}
	}
	scalar := func(v float32) (*tensor.Tensor, error) { return tensor.New([]float32{v}, []int{1}, p.Dev) }
	gs, err := scalar(o.Guidance)
	if err != nil {
		return nil, err
	}
	for i := first; i < o.Steps; i++ {
		t := sigmas[i] * float32(p.Scheduler.NumTrainTimesteps)
		in := x
		ts := []float32{t}
		if cfgOn {
			if in, err = ops.Concat([]*tensor.Tensor{x, x}, 0); err != nil {
				return nil, err
			}
			ts = []float32{t, t}
		}
		v, err := p.Transformer.Forward(models.SD3Inputs{Latents: in, Text: ctx, Pooled: pool, Timestep: ts})
		if err != nil {
			return nil, fmt.Errorf("sd3 step %d: %w", i, err)
		}
		if cfgOn {
			un, err := v.Narrow(0, 0, 1)
			if err != nil {
				return nil, err
			}
			tx, err := v.Narrow(0, 1, 1)
			if err != nil {
				return nil, err
			}
			d, err := ops.Sub(tx, un)
			if err != nil {
				return nil, err
			}
			if d, err = ops.Mul(d, gs); err != nil {
				return nil, err
			}
			if v, err = ops.Add(un, d); err != nil {
				return nil, err
			}
			fi := float32(i)
			if len(o.SkipLayers) > 0 && fi > float32(o.Steps)*o.SLGStart && fi < float32(o.Steps)*o.SLGStop {
				sk, err := p.Transformer.Forward(models.SD3Inputs{Latents: x, Text: embeds, Pooled: pooled,
					Timestep: []float32{t}, SkipLayers: o.SkipLayers})
				if err != nil {
					return nil, fmt.Errorf("sd3 step %d (skip layers): %w", i, err)
				}
				if d, err = ops.Sub(tx, sk); err != nil {
					return nil, err
				}
				if d, err = ops.Affine(d, float64(o.SLGScale), 0); err != nil {
					return nil, err
				}
				if v, err = ops.Add(v, d); err != nil {
					return nil, err
				}
				r.SkippedLayers++
			}
		}
		dt, err := scalar(sigmas[i+1] - sigmas[i])
		if err != nil {
			return nil, err
		}
		if v, err = ops.Mul(v, dt); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, v); err != nil {
			return nil, err
		}
	}
	if p.inTurn() {
		p.Transformer = nil
		releaseMemory()
	}
	sc, err := scalar(p.VAE.ScalingFactor)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Div(x, sc); err != nil {
		return nil, err
	}
	sh, err := scalar(p.VAE.ShiftFactor)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, sh); err != nil {
		return nil, err
	}
	img, err := decodeVAE(p.VAE.Decoder.Decode, x, p.vaeScale, p.offload)
	if err != nil {
		return nil, err
	}
	if img, err = img.To(device.CPU()); err != nil {
		return nil, err
	}
	if img, err = ops.Affine(img, 0.5, 0.5); err != nil {
		return nil, err
	}
	if img, err = ops.Clamp(img, 0, 1); err != nil {
		return nil, err
	}
	r.Image = img
	return r, nil
}

// loadCLIPTokenizerFolder reads a CLIPTokenizer folder (vocab.json,
// merges.txt).
func loadCLIPTokenizerFolder(dir string) (*tokenizer.CLIPTokenizer, error) {
	vocab, err := os.Open(filepath.Join(dir, "vocab.json"))
	if err != nil {
		return nil, err
	}
	defer vocab.Close()
	merges, err := os.Open(filepath.Join(dir, "merges.txt"))
	if err != nil {
		return nil, err
	}
	defer merges.Close()
	return tokenizer.LoadCLIPTokenizer(vocab, merges)
}

// clipPad is the folder's pad token id (special_tokens_map.json, else
// tokenizer_config.json; a string or {"content": ...}), defaulting to EOS.
func clipPad(dir string, tok *tokenizer.CLIPTokenizer) int32 {
	for _, f := range []string{"special_tokens_map.json", "tokenizer_config.json"} {
		raw, err := os.ReadFile(filepath.Join(dir, f))
		if err != nil {
			continue
		}
		var m struct {
			Pad json.RawMessage `json:"pad_token"`
		}
		if json.Unmarshal(raw, &m) != nil || m.Pad == nil {
			continue
		}
		var s string
		if json.Unmarshal(m.Pad, &s) != nil {
			var o struct {
				Content string `json:"content"`
			}
			if json.Unmarshal(m.Pad, &o) != nil {
				continue
			}
			s = o.Content
		}
		if id, ok := tok.TokenID(s); ok {
			return id
		}
	}
	return tok.EOS()
}

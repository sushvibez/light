package diffusion

import (
	"fmt"
	"image"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// NextStep is NextStepPipeline (stepfun-ai/NextStep-1.1 and
// NextStep-1-Large-Edit): the prompt (and, editing, the reference image's
// tokens) through the Qwen2 decoder, then one continuous image token per
// step, each sampled by the flow-matching head, then the VAE.
type NextStep struct {
	AR  *models.NextStepAR
	VAE *models.NextStepVAE
	Tok tokenizer.Tokenizer
	Dev device.Device
	// Edit is the Edit release's pipeline: its defaults, and the VAE
	// decodes the sampled tokens as they come from the head (before
	// use_norm); NextStep-1.1's decodes the normed ones it feeds back.
	Edit bool
}

// NextStepNegative is NextStep-1.1's card's negative prompt.
const NextStepNegative = "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry."

// IsNextStep reports whether repo names a NextStep image release.
func IsNextStep(repo string) bool {
	b := strings.ToLower(filepath.Base(strings.TrimRight(repo, "/\\")))
	return strings.HasPrefix(b, "nextstep") && !strings.Contains(b, "tokenizer")
}

// LoadNextStep loads a release folder or Hub repo, the decoder and head at
// wdt (BF16 on GPUs as released; F32 on the CPU), the VAE at F32.
func LoadNextStep(repo string, dev device.Device, wdt dtype.DType) (*NextStep, error) {
	tj, err := hub.Download(repo, "main", "tokenizer.json")
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(tj)
	if err != nil {
		return nil, err
	}
	p := &NextStep{Tok: tok, Dev: dev, Edit: strings.Contains(strings.ToLower(filepath.Base(strings.TrimRight(repo, "/\\"))), "edit")}
	if p.VAE, err = models.LoadNextStepVAE(repo, dev); err != nil {
		return nil, err
	}
	if p.AR, err = models.LoadNextStepAR(repo, dev, wdt); err != nil {
		return nil, err
	}
	return p, nil
}

// NextStepOptions configures one image. Zero values take the release's
// card settings: NextStep-1.1 CFG 7.5, 28 steps, shift 1, no norm, its
// negative prompt; the Edit release CFG 7.5, image CFG 2, 50 steps, shift
// 3.2, norm, "Copy original image.".
type NextStepOptions struct {
	Prompt string
	// Positive is appended to the prompt after a space (the Edit release
	// appends the space even when it is empty).
	Positive string
	// Negative replaces the release's negative prompt when set.
	Negative *string
	// Ref is the reference image to edit, already at its size (see
	// models.NextStepCrop); the prompt's "<image>" marks where its tokens
	// go (added at the start when missing).
	Ref image.Image
	// Width and Height default to the reference's size, else 512; they
	// must be multiples of 16.
	Width, Height int
	Steps         int     // head sampling steps
	Guidance      float64 // cfg (1: none)
	ImageGuidance float64 // cfg_img, editing only (1: none)
	Linear        bool    // cfg_schedule "linear" (Muse's ramp) instead of "constant"
	Norm          *bool   // use_norm: layer-norm each sampled token
	Shift         float64 // timesteps_shift
	Seed          uint64
	// Noise, when set, replaces the seeded draws (n standard normals per
	// call).
	Noise func(n int) []float32
	// OnStep sees each finished token (i from 1 of n).
	OnStep func(i, n int)
	// OnPrompt (tests) sees each condition row's ids.
	OnPrompt func(rows [][]int64)
	// OnHead (tests) sees token i's head conditions (G·D) and the sampled
	// token (before the norm).
	OnHead func(i int, cond, tok []float32)
}

// NextStepResult is a generated image with its latent.
type NextStepResult struct {
	Latent *tensor.Tensor // (1, C, h, w) as decoded, host
	RefLat []float32      // editing: the reference's latent (C·h·w)
	Pixels *tensor.Tensor // the VAE's output (1, 3, H, W), F32 host
	Image  image.Image
}

func (p *NextStep) encode(s string) []int64 {
	var ids []int64
	for _, id := range p.Tok.Encode(s) {
		ids = append(ids, int64(id))
	}
	return ids
}

// down is the pixels per token side (VAE factor x patch).
func (p *NextStep) down() int { return p.VAE.Factor() * p.AR.Cfg.LatentPatch }

// imageStr is _image_str: the area header, then <|begin_of_image|>, one
// placeholder per token and <|end_of_image|>.
func (p *NextStep) imageStr(gh, gw int) string {
	return models.NextStepAreaText(gh, gw) + "<|begin_of_image|>" + strings.Repeat("<|image_placeholder|>", gh*gw) + "<|end_of_image|>"
}

func nextstepHost(t *tensor.Tensor) ([]float32, error) {
	var err error
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
	}
	if t, err = t.To(device.CPU()); err != nil {
		return nil, err
	}
	if t, err = t.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](t)...), nil
}

// GenerateLatent runs generate_image and returns the image with its latent.
func (p *NextStep) GenerateLatent(o NextStepOptions) (*NextStepResult, error) {
	cfgG, cfgI, steps, shift, norm, neg := 7.5, 1.0, 28, 1.0, false, NextStepNegative
	if p.Edit {
		cfgI, steps, shift, norm, neg = 2, 50, 3.2, true, "Copy original image."
	}
	if o.Guidance != 0 {
		cfgG = o.Guidance
	}
	if o.ImageGuidance != 0 {
		cfgI = o.ImageGuidance
	}
	if o.Ref == nil {
		cfgI = 1
	}
	if o.Steps != 0 {
		steps = o.Steps
	}
	if o.Shift != 0 {
		shift = o.Shift
	}
	if o.Norm != nil {
		norm = *o.Norm
	}
	if o.Negative != nil {
		neg = *o.Negative
	}
	if cfgG < 1 || cfgI < 1 {
		return nil, fmt.Errorf("nextstep: guidance below 1 (%g, image %g)", cfgG, cfgI)
	}
	if cfgI != 1 && cfgG == 1 {
		return nil, fmt.Errorf("nextstep: image guidance needs text guidance above 1 (the release's rows)")
	}
	down := p.down()
	W, H := o.Width, o.Height
	if W == 0 && H == 0 && o.Ref != nil {
		W, H = o.Ref.Bounds().Dx(), o.Ref.Bounds().Dy()
	}
	if W == 0 {
		W = 512
	}
	if H == 0 {
		H = 512
	}
	if W%down != 0 || H%down != 0 {
		return nil, fmt.Errorf("nextstep: %d x %d is not a multiple of %d", W, H, down)
	}
	gh, gw := H/down, W/down
	noise := o.Noise
	if noise == nil {
		noise = models.BitDanceNoise(o.Seed) // torch.randn's CPU stream
	}

	caption := o.Prompt
	if p.Edit || o.Positive != "" {
		caption += " " + o.Positive
	}
	var refTok []float32
	var res NextStepResult
	refStr := ""
	if o.Ref != nil {
		rw, rh := o.Ref.Bounds().Dx(), o.Ref.Bounds().Dy()
		if rw%down != 0 || rh%down != 0 {
			return nil, fmt.Errorf("nextstep: the reference image (%d x %d) is not a multiple of %d", rw, rh, down)
		}
		if n := strings.Count(caption, "<image>"); n > 1 {
			return nil, fmt.Errorf("nextstep: the prompt has %d <image> marks, one reference image", n)
		} else if n == 0 {
			caption = "<image>" + caption
		}
		refStr = p.imageStr(rh/down, rw/down)
		caption = strings.Replace(caption, "<image>", refStr, 1)
		rgb, _, _ := models.ImageRGB(o.Ref)
		x, err := tensor.New(models.NextStepPixels(rgb, rw, rh), []int{1, 3, rh, rw}, p.Dev)
		if err != nil {
			return nil, err
		}
		lat, err := p.VAE.Encode(x)
		if err != nil {
			return nil, err
		}
		if res.RefLat, err = nextstepHost(lat); err != nil {
			return nil, err
		}
		pp := p.AR.Cfg.LatentPatch
		refTok = models.NextStepPatchify(res.RefLat, lat.Dim(1), lat.Dim(2), lat.Dim(3), pp)
	}
	captions := []string{caption}
	switch {
	case cfgG != 1 && cfgI != 1:
		captions = append(captions, refStr+neg, neg)
	case cfgG != 1:
		captions = append(captions, neg)
	}
	prefix := append(p.encode(models.NextStepAreaText(gh, gw)), p.AR.Cfg.BOI)
	rows := make([][]int64, len(captions))
	for g, c := range captions {
		rows[g] = append(p.encode(c), prefix...)
	}
	if o.OnPrompt != nil {
		o.OnPrompt(rows)
	}

	// Prefill each row in its own cache (the release left-pads them into
	// one batch; RoPE sees only relative positions, so the states match).
	G := len(rows)
	caches := make([]*models.KVCache, G)
	states := make([][]float32, G)
	defer func() {
		for _, c := range caches {
			if c != nil {
				c.Reset()
			}
		}
	}()
	for g, ids := range rows {
		var toks []float32
		if strings.Contains(captions[g], "<|image_placeholder|>") {
			toks = refTok
		}
		h, err := p.AR.Embed(ids, toks)
		if err != nil {
			return nil, err
		}
		caches[g] = models.NewKVCache(p.AR.LM.NumLayers())
		st, err := p.AR.Run(h, caches[g])
		if err != nil {
			return nil, err
		}
		if states[g], err = nextstepHost(st); err != nil {
			return nil, err
		}
	}

	n := gh * gw
	Z := p.AR.Cfg.TokenDim()
	D := len(states[0])
	decoded := make([]float32, 0, n*Z)
	for i := range n {
		gt, gi := float32(cfgG), float32(cfgI)
		if o.Linear { // max(cfg / 2, 1 + (cfg − 1) · i / n)
			gt = float32(max(cfgG/2, 1+(cfgG-1)*float64(i)/float64(n)))
			gi = float32(max(cfgI/2, 1+(cfgI-1)*float64(i)/float64(n)))
		}
		cond := make([]float32, 0, G*D)
		for g := range G {
			cond = append(cond, states[g]...)
		}
		c, err := tensor.New(cond, []int{G, D}, p.Dev)
		if err != nil {
			return nil, err
		}
		tok, err := p.AR.Head.Sample(c, models.NextStepGuidance{Text: gt, Image: gi}, steps, float32(shift), noise)
		if err != nil {
			return nil, fmt.Errorf("nextstep token %d: %w", i, err)
		}
		if o.OnHead != nil {
			o.OnHead(i, cond, tok)
		}
		feed := tok
		if norm {
			feed = models.NextStepNorm(tok)
		}
		if p.Edit {
			decoded = append(decoded, tok...)
		} else {
			decoded = append(decoded, feed...)
		}
		if i+1 < n {
			x, err := p.AR.Project(feed)
			if err != nil {
				return nil, err
			}
			for g := range G {
				st, err := p.AR.Run(x, caches[g])
				if err != nil {
					return nil, fmt.Errorf("nextstep token %d: %w", i, err)
				}
				if states[g], err = nextstepHost(st); err != nil {
					return nil, err
				}
			}
		}
		if o.OnStep != nil {
			o.OnStep(i+1, n)
		}
	}
	C, pp := p.AR.Cfg.LatentChannels, p.AR.Cfg.LatentPatch
	lat, err := tensor.New(models.NextStepUnpatchify(decoded, C, gh, gw, pp), []int{1, C, gh * pp, gw * pp}, device.CPU())
	if err != nil {
		return nil, err
	}
	res.Latent = lat
	ld, err := lat.To(p.Dev)
	if err != nil {
		return nil, err
	}
	px, err := p.VAE.Decode(ld)
	if err != nil {
		return nil, err
	}
	v, err := nextstepHost(px)
	if err != nil {
		return nil, err
	}
	if res.Pixels, err = tensor.New(v, []int{1, 3, H, W}, device.CPU()); err != nil {
		return nil, err
	}
	res.Image = rgbImage(models.NextStepRGB(v, W, H), W, H)
	return &res, nil
}

// Generate makes one image.
func (p *NextStep) Generate(o NextStepOptions) (image.Image, error) {
	r, err := p.GenerateLatent(o)
	if err != nil {
		return nil, err
	}
	return r.Image, nil
}

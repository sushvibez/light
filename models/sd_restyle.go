package models

import (
	"fmt"
	"image"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// Restyler is the streaming restyle path of ROADMAP 1.4 item 5: a game's
// frames through one- to four-step image-to-image (SD-Turbo, SDXL-Turbo,
// LCM-LoRA) with an optional depth ControlNet fed by the engine, and style
// LoRAs whose weights change per frame. The model stays loaded, the prompt
// is encoded once (again only when the prompt, the frame size or a text
// encoder LoRA's weight changes), and the initial and per-step noise are
// fixed across frames (the same seed every frame) so a static scene
// restyles the same way frame after frame.
type Restyler struct {
	sd   *StableDiffusion
	sdxl *StableDiffusionXL
	dev  device.Device
	opts RestyleOptions

	condKey string
	conds   [2]sdCond
	noise   map[string]*tensor.Tensor   // by latent shape
	steps   map[string][]*tensor.Tensor // per-step noise by latent shape
	graphs  *sdGraphs                   // on CUDA: the passes as graphs
}

// RestyleOptions are the per-session settings.
type RestyleOptions struct {
	Prompt, Negative string
	// Steps is the sampler's step count before Strength (diffusers'
	// num_inference_steps); the frame runs int(Steps · Strength) of them.
	// SD-Turbo / SDXL-Turbo: 2 steps at strength 0.5 (one UNet call).
	Steps    int
	Strength float32
	Guidance float32 // 0 or 1: no classifier-free guidance (turbo, LCM)
	// Sampler overrides the pipeline's scheduler (nil: the repo's own
	// few-step config; LCM-LoRA needs SDSamplerConfig.With(SamplerLCM)).
	Sampler *SDSamplerConfig
	// Control is the depth (or other) ControlNet for RestyleFrame.Control,
	// at ControlScale (0: 1).
	Control      *SDControlNet
	ControlScale float32
	Seed         uint64
	OnStep       func(step, total, t int, elapsed time.Duration)
}

// RestyleFrame is one frame's inputs.
type RestyleFrame struct {
	Image   image.Image // the engine's frame (its size, rounded down to 8 pixels, unless Width / Height)
	Control image.Image // the control image (a depth map); nil runs without the ControlNet
	// Weights sets LoRA weights by name before the frame (others keep theirs).
	Weights map[string]float64
	// Width, Height override the output size (0: the frame's).
	Width, Height int
	// Noise / StepNoise replace the session's fixed noise (tests).
	Noise     *tensor.Tensor
	StepNoise []*tensor.Tensor
}

// NewRestyler wraps a loaded SD 1.x / 2.x pipeline.
func NewRestyler(sd *StableDiffusion, o RestyleOptions, dev device.Device) *Restyler {
	return &Restyler{sd: sd, dev: dev, opts: o.defaults(), graphs: newSDGraphs(dev)}
}

// NewRestylerXL wraps a loaded SDXL pipeline (SDXL-Turbo).
func NewRestylerXL(sd *StableDiffusionXL, o RestyleOptions, dev device.Device) *Restyler {
	return &Restyler{sdxl: sd, dev: dev, opts: o.defaults(), graphs: newSDGraphs(dev)}
}

// Close frees the session's captured graphs and their device memory. The
// Restyler stays usable (it captures again).
func (r *Restyler) Close() { r.graphs.close() }

func (o RestyleOptions) defaults() RestyleOptions {
	if o.Steps == 0 {
		o.Steps = 2
	}
	if o.Strength == 0 {
		o.Strength = 0.5
	}
	return o
}

// Options are the session settings; SetPrompt changes the prompt.
func (r *Restyler) Options() RestyleOptions { return r.opts }

// SetOptions replaces the session settings (the prompt is re-encoded when
// it changed; the fixed noise is drawn again).
func (r *Restyler) SetOptions(o RestyleOptions) {
	r.opts, r.noise, r.steps = o.defaults(), nil, nil
}

// SetControl sets the ControlNet for RestyleFrame.Control at scale (0: 1).
func (r *Restyler) SetControl(net *SDControlNet, scale float32) {
	r.opts.Control, r.opts.ControlScale = net, scale
}

// SetPrompt changes the prompts (re-encoded on the next frame).
func (r *Restyler) SetPrompt(prompt, negative string) {
	r.opts.Prompt, r.opts.Negative = prompt, negative
}

// SetStrength changes the denoising strength.
func (r *Restyler) SetStrength(s float32) { r.opts.Strength = s }

// AddLoRA attaches a LoRA as a live side branch at weight w.
func (r *Restyler) AddLoRA(l *SDLoRA, w float64) error {
	for _, x := range r.LoRAs() {
		if x.Name == l.Name {
			return fmt.Errorf("restyle: a LoRA named %s is attached already", l.Name)
		}
	}
	if r.sdxl != nil {
		return r.sdxl.AttachLoRA(l, w)
	}
	return r.sd.AttachLoRA(l, w)
}

// LoRAs are the attached LoRAs.
func (r *Restyler) LoRAs() []*SDLoRA {
	if r.sdxl != nil {
		return r.sdxl.LoRAs()
	}
	return r.sd.LoRAs()
}

// SetWeights sets LoRA weights by name (between frames: a style switch or
// cross-fade costs nothing).
func (r *Restyler) SetWeights(w map[string]float64) error {
	for name, v := range w {
		found := false
		for _, l := range r.LoRAs() {
			if l.Name == name {
				l.SetWeight(v)
				found = true
			}
		}
		if !found {
			return fmt.Errorf("restyle: no LoRA named %s", name)
		}
	}
	return nil
}

// Freeze folds the LoRAs at their current weights into the model's
// weights: faster frames (no side branches, the fused kernels apply), but
// the mix is fixed from then on.
func (r *Restyler) Freeze() error {
	if r.sdxl != nil {
		return r.sdxl.MergeLoRAs()
	}
	return r.sd.MergeLoRAs()
}

// condKeyFor is what the cached conditioning depends on.
func (r *Restyler) condKeyFor(w, h int) string {
	var b strings.Builder
	b.WriteString(r.opts.Prompt + "\x00" + r.opts.Negative + "\x00" + strconv.Itoa(w) + "x" + strconv.Itoa(h))
	if r.opts.Guidance > 1 { // the negative prompt is encoded only then
		b.WriteString("\x00cfg")
	}
	ls := append([]*SDLoRA(nil), r.LoRAs()...)
	sort.Slice(ls, func(i, j int) bool { return ls[i].Name < ls[j].Name })
	for _, l := range ls {
		if l.HasTextEncoder() {
			b.WriteString("\x00" + l.Name + "=" + strconv.FormatFloat(l.Weight(), 'g', -1, 64))
		}
	}
	return b.String()
}

// Frame restyles one frame: an (H, W, 3) F32 image in [0, 1].
func (r *Restyler) Frame(fr RestyleFrame) (*tensor.Tensor, error) {
	if fr.Image == nil {
		return nil, fmt.Errorf("restyle: no frame")
	}
	if err := r.SetWeights(fr.Weights); err != nil {
		return nil, err
	}
	f := 8
	if r.sdxl != nil && r.sdxl.LatentScale > 0 {
		f = r.sdxl.LatentScale
	} else if r.sd != nil && r.sd.LatentScale > 0 {
		f = r.sd.LatentScale
	}
	w, h := fr.Width, fr.Height
	if w == 0 || h == 0 {
		b := fr.Image.Bounds()
		w, h = b.Dx()/f*f, b.Dy()/f*f
	}
	o := DefaultSDGenerateOpts(r.opts.Prompt)
	o.Negative, o.Width, o.Height = r.opts.Negative, w, h
	o.NumInference, o.GuidanceScale, o.Strength, o.InitImage = r.opts.Steps, r.opts.Guidance, r.opts.Strength, fr.Image
	o.Sampler, o.Seed, o.SeedZero, o.OnStep = r.opts.Sampler, r.opts.Seed, true, r.opts.OnStep
	if fr.Control != nil {
		if r.opts.Control == nil {
			return nil, fmt.Errorf("restyle: a control image but no ControlNet")
		}
		o.Controls = []SDControl{{Net: r.opts.Control, Image: fr.Control, Scale: r.opts.ControlScale}}
	}
	// The prompts' conditioning, encoded when it changed.
	if key := r.condKeyFor(w, h); key != r.condKey {
		var err error
		if r.sdxl != nil {
			r.conds, err = r.sdxl.encodeConds(o, r.sdxl.UNet.ConvIn.Weight.DType(), r.dev)
		} else {
			r.conds, err = r.sd.encodeConds(o, r.dev)
		}
		if err != nil {
			return nil, err
		}
		r.condKey = key
	}
	conds := r.conds
	o.conds, o.graphs = &conds, r.graphs
	r.graphs.nextFrame()
	// The session's fixed noise for this latent size.
	C := 4
	if r.sdxl != nil {
		C = r.sdxl.UNet.Cfg.OutChannels
	} else {
		C = r.sd.UNet.Cfg.OutChannels
	}
	dims := []int{1, C, h / f, w / f}
	shape := fmt.Sprint(dims)
	if r.noise == nil {
		r.noise, r.steps = map[string]*tensor.Tensor{}, map[string][]*tensor.Tensor{}
	}
	if fr.Noise != nil {
		o.Noise = fr.Noise
	} else {
		if r.noise[shape] == nil {
			n, err := sdNoise(o, C, h/f, w/f, r.dev)
			if err != nil {
				return nil, err
			}
			r.noise[shape] = n
			next := sdStepNoise(o, dims, r.dev)
			for i := range r.opts.Steps {
				z, err := next(i)
				if err != nil {
					return nil, err
				}
				r.steps[shape] = append(r.steps[shape], z)
			}
		}
		o.Noise = r.noise[shape]
	}
	o.StepNoise = fr.StepNoise
	if o.StepNoise == nil {
		o.StepNoise = r.steps[shape]
	}
	if r.sdxl != nil {
		return r.sdxl.Generate(o, r.dev)
	}
	return r.sd.Generate(o, r.dev)
}

// encodeConds is the (uncond, cond) conditioning of opts' prompts at the
// UNet's dtype (the negative only with classifier-free guidance).
func (s *StableDiffusion) encodeConds(opts SDGenerateOpts, dev device.Device) (conds [2]sdCond, err error) {
	dt := s.UNet.ConvIn.Weight.DType()
	for i, p := range []string{opts.Negative, opts.Prompt} {
		if i == 0 && opts.GuidanceScale <= 1 {
			continue
		}
		ctx, err := s.EncodePrompt(p, dev)
		if err != nil {
			return conds, err
		}
		if conds[i].Ctx, err = castNil(ctx, dt); err != nil {
			return conds, err
		}
	}
	return conds, nil
}

package diffusion

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"

	"github.com/sushvibez/light/chattemplate"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Ideogram4Class is the model_index.json class of Ideogram 4.
const Ideogram4Class = "Ideogram4Pipeline"

// Ideogram4 is diffusers' Ideogram4Pipeline (ideogram-ai/ideogram-4-fp8,
// non-commercial licence): the hidden states of 13 Qwen3-VL-8B decoder
// layers concatenated per prompt token (the chat template, no system
// prompt), a 9.3B flow-matching DiT over one sequence of text then 2 x 2-
// packed image tokens, a second, unconditional DiT over the image tokens
// alone, blended v = g·cond + (1 − g)·uncond (g = 7, then 3 for the last
// three steps), Euler steps on a resolution-dependent logit-normal
// schedule, and the FLUX.2 VAE with its batch-norm statistics.
type Ideogram4 struct {
	TextEncoder *models.Llama // the language model of Qwen3-VL
	Tok         tokenizer.Tokenizer
	Template    *chattemplate.Template
	Transformer *models.Ideogram4Transformer
	Uncond      *models.Ideogram4Transformer // unconditional_transformer
	VAE         *models.FluxVAE
	Scheduler   *FlowMatchEuler
	Dev         device.Device
	// Notes, when set, gets "reusing prompt embeddings".
	Notes io.Writer

	layers   []int // hidden-state indices (1 + decoder layer)
	encDev   device.Device
	dir      string
	opts     Ideogram4LoadOptions
	vaeScale int
	latentC  int // VAE latent channels
	memoKey  string
	memo     *tensor.Tensor
	memoIDs  []int64
	teach    *teacherForcing // tests: cond["features"] (the text features)
}

// Ideogram4LoadOptions adjust LoadIdeogram4.
type Ideogram4LoadOptions struct {
	TokenizerJSON string // overrides <repo>/tokenizer/tokenizer.json
	// Storage16 keeps the text encoder's and transformers' weights in BF16;
	// the transformers then also compute at BF16 on CUDA, as diffusers runs
	// them (and, like it, see the model time rounded to BF16).
	Storage16     bool
	EncoderDevice device.Device // runs the text encoder elsewhere (nil: dev)
	// Sequential loads the text encoder, then the two transformers, for
	// each image and frees them after use.
	Sequential bool
	// KeepFP8 keeps FP8 weights (the release's) at 8 bits.
	KeepFP8 bool
	// StreamBlocks uploads both transformers' blocks per step, StreamSlots
	// (default 2) at a time, from the mapped files: the two 9.3 GB FP8
	// transformers then fit a 16 GB card.
	StreamBlocks bool
	StreamSlots  int
	// Components overrides a component folder (or, for the transformers,
	// one .safetensors file, e.g. Comfy-Org/Ideogram-4's) by its
	// model_index name.
	Components map[string]string
	// Layers overrides the tapped Qwen3-VL decoder layers (default
	// ideogram4Layers; their number times the encoder's width must be the
	// transformer's llm_features_dim).
	Layers []int
}

// ideogram4Layers are QWEN3_VL_ACTIVATION_LAYERS: the decoder layers whose
// outputs (the last one's before the final norm) make the text features.
var ideogram4Layers = []int{0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35}

func (p *Ideogram4) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

// LoadIdeogram4 loads an Ideogram4Pipeline folder (or Hub repo) onto dev at
// F32 (Storage16: BF16, KeepFP8: FP8 kept).
func LoadIdeogram4(repo string, dev device.Device, o Ideogram4LoadOptions) (*Ideogram4, error) {
	dir, err := snapshotExcept(repo, o.Components)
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
	if idx.Class != Ideogram4Class {
		return nil, fmt.Errorf("ideogram4: %s is a %s, not an %s", repo, idx.Class, Ideogram4Class)
	}
	p := &Ideogram4{Dev: dev, encDev: dev, dir: dir, opts: o}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	layers := o.Layers
	if len(layers) == 0 {
		layers = ideogram4Layers
	}
	if slices.Min(layers) < 0 {
		return nil, fmt.Errorf("ideogram4: layers %v", layers)
	}
	for _, l := range layers {
		p.layers = append(p.layers, l+1) // hidden_states[0] is the embedding
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = filepath.Join(p.sub("tokenizer"), "tokenizer.json")
	}
	if p.Tok, err = tokenizer.Load(tj); err != nil {
		return nil, fmt.Errorf("ideogram4 tokenizer: %w", err)
	}
	if p.Template, err = chattemplate.LoadDir(p.sub("tokenizer")); err != nil {
		return nil, fmt.Errorf("ideogram4 chat template: %w", err)
	}
	if p.Scheduler, err = LoadFlowMatchEuler(p.sub("scheduler")); err != nil {
		return nil, err
	}
	if p.Scheduler.UseDynamicShifting {
		return nil, fmt.Errorf("ideogram4: the scheduler shifts dynamically; the pipeline passes no mu")
	}
	if p.VAE, err = models.LoadFluxVAE(p.sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("ideogram4 vae: %w", err)
	}
	if p.VAE.BNMean == nil {
		return nil, fmt.Errorf("ideogram4 vae: no batch-norm statistics (not an AutoencoderKLFlux2)")
	}
	raw, err = os.ReadFile(filepath.Join(p.sub("vae"), "config.json"))
	if err != nil {
		return nil, err
	}
	var vc struct {
		BlockOut []int `json:"block_out_channels"`
		Latent   int   `json:"latent_channels"`
	}
	if err := json.Unmarshal(raw, &vc); err != nil {
		return nil, err
	}
	if len(vc.BlockOut) == 0 || len(p.VAE.BNMean) != 4*vc.Latent {
		return nil, fmt.Errorf("ideogram4 vae: %d batch-norm channels for %d latent channels", len(p.VAE.BNMean), vc.Latent)
	}
	p.vaeScale, p.latentC = 1<<(len(vc.BlockOut)-1), vc.Latent
	if !o.Sequential {
		if err := p.loadEncoder(); err != nil {
			return nil, err
		}
		if err := p.loadTransformers(); err != nil {
			return nil, err
		}
	}
	return p, nil
}

func (p *Ideogram4) loadEncoder() error {
	o := models.CausalLMOptions{Layers: slices.Max(p.layers)}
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
		return fmt.Errorf("ideogram4 text_encoder: %w", err)
	}
	return nil
}

func (p *Ideogram4) loadTransformers() error {
	one := func(name string, noText bool) (m *models.Ideogram4Transformer, err error) {
		load := func() (err error) {
			m, err = models.LoadIdeogram4TransformerOpts(p.sub(name), p.Dev, models.Ideogram4TransformerLoadOptions{
				KeepFP8: p.opts.KeepFP8, Stream: p.opts.StreamBlocks, Slots: p.opts.StreamSlots, NoText: noText})
			return err
		}
		if p.opts.Storage16 {
			err = nn.WithWeightStorage16Mixed(dtype.BF16, load)
		} else {
			err = load()
		}
		if err != nil {
			return nil, fmt.Errorf("ideogram4 %s: %w", name, err)
		}
		return m, nil
	}
	var err error
	if p.Transformer, err = one("transformer", false); err != nil {
		return err
	}
	if p.Uncond, err = one("unconditional_transformer", true); err != nil {
		p.Transformer = nil
		return err
	}
	c, u := p.Transformer.Cfg, p.Uncond.Cfg
	if c.InChannels != 4*p.latentC || u.InChannels != c.InChannels {
		return fmt.Errorf("ideogram4: transformers take %d / %d channels, the VAE packs %d", c.InChannels, u.InChannels, 4*p.latentC)
	}
	return nil
}

// Ideogram4Options control one generation.
type Ideogram4Options struct {
	Prompt        string
	Width, Height int // pixels, default 2048; multiples of 16
	Steps         int // default 48
	// Guidance is a constant g in v = g·cond + (1 − g)·uncond; 0 is the
	// pipeline's schedule (GuidanceSchedule, else 7 then 3 for the last
	// three steps).
	Guidance         float32
	GuidanceSchedule []float32 // one weight per step
	Mu               float64   // base mean of the logit-normal schedule (0)
	Std              float64   // its standard deviation, default 1.5
	MaxSeqLen        int       // prompt tokens with the template, default 2048
	Seed             uint64
	Latents          *tensor.Tensor // (1, H/16 · W/16, 4·C) initial noise in the pipeline's layout
	// OnStep, when set, sees the latents after each step and the blended
	// velocity the step used.
	OnStep func(step int, x, v *tensor.Tensor)
}

// Ideogram4Result is a generated image and what produced it.
type Ideogram4Result struct {
	Image        *tensor.Tensor // (1, 3, H, W) in [0, 1], on the CPU
	TextFeatures *tensor.Tensor // (L, llm_features_dim) of the template's tokens
	IDs          []int64
	Sigmas       []float32
	Guidance     []float32
}

// encode returns the text features (L, layers · width) of the chat-
// formatted prompt: per token, the tapped states interleaved (feature
// d · layers + k is width d of layer k). The reference left-pads the
// prompt and masks the pads; they are causal-masked keys at no position,
// so the real tokens alone give the same states.
func (p *Ideogram4) encode(prompt string, maxLen int) (*tensor.Tensor, []int64, error) {
	msgs, err := json.Marshal([]map[string]any{{"role": "user", "content": []map[string]string{{"type": "text", "text": prompt}}}})
	if err != nil {
		return nil, nil, err
	}
	text, err := p.Template.RenderJSON(msgs, chattemplate.Options{AddGenerationPrompt: true})
	if err != nil {
		return nil, nil, err
	}
	raw := p.Tok.Encode(text)
	if len(raw) > maxLen {
		return nil, nil, fmt.Errorf("ideogram4: the prompt has %d tokens, more than %d", len(raw), maxLen)
	}
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	L := len(ids)
	x, err := tensor.New(ids, []int{1, L}, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	hs, err := p.TextEncoder.HiddenStatesPreNorm(x, p.layers)
	if err != nil {
		return nil, nil, err
	}
	parts := make([]*tensor.Tensor, len(hs))
	for i, h := range hs {
		if h, err = h.Contiguous(); err != nil {
			return nil, nil, err
		}
		if h, err = ops.Cast(h, dtype.F32); err != nil {
			return nil, nil, err
		}
		if parts[i], err = h.Reshape(L, h.Dim(2), 1); err != nil {
			return nil, nil, err
		}
	}
	f, err := ops.Concat(parts, 2)
	if err != nil {
		return nil, nil, err
	}
	if f, err = f.Reshape(L, f.Dim(1)*len(hs)); err != nil {
		return nil, nil, err
	}
	f, err = f.To(p.Dev)
	return f, ids, err
}

// conditioning returns the prompt's text features: the last image's when
// the prompt is the same, else encoded (loading and, in turn, freeing the
// text encoder).
func (p *Ideogram4) conditioning(prompt string, maxLen int, pt *phaseTimer) (*tensor.Tensor, []int64, error) {
	if p.teach.forced() {
		f, err := p.teach.need("features")
		return f, nil, err
	}
	key := fmt.Sprintf("%q %d", prompt, maxLen)
	if p.memo != nil && p.memoKey == key {
		if p.Notes != nil {
			fmt.Fprintln(p.Notes, "reusing prompt embeddings")
		}
		return p.memo, p.memoIDs, nil
	}
	if p.TextEncoder == nil {
		if err := p.loadEncoder(); err != nil {
			return nil, nil, err
		}
		pt.mark("load encoder", nil)
	}
	f, ids, err := p.encode(prompt, maxLen)
	if err != nil {
		return nil, nil, err
	}
	pt.mark("encode", f)
	p.memoKey, p.memo, p.memoIDs = key, f, ids
	if p.opts.Sequential {
		p.TextEncoder = nil
		releaseMemory()
		pt.mark("free encoder", nil)
	}
	return f, ids, nil
}

// Ideogram4Sigmas is the pipeline's resolution-aware logit-normal schedule
// for an image of width × height pixels before the scheduler's shift:
// σ = 1 − clamp(1 − expit(μ + std · Φ⁻¹(s))) over s = linspace(0, 1, n + 1),
// reversed, the last dropped, in F64; μ = mu + ½ ln(pixels / 512²).
func Ideogram4Sigmas(n, width, height int, mu, std float64) []float64 {
	mu += 0.5 * math.Log(float64(width*height)/(512*512))
	tMin := 1 / (1 + math.Exp(0.5*18))
	tMax := 1 / (1 + math.Exp(0.5*-15))
	N := n + 1
	t := make([]float64, N)
	step := 1 / float64(N-1)
	for i := range N {
		s := float64(i) * step // torch.linspace from both ends
		if i >= N/2 {
			s = 1 - step*float64(N-i-1)
		}
		z := math.Sqrt2 * math.Erfinv(2*s-1) // ndtri
		y := mu + std*z
		e := 1 / (1 + math.Exp(-y)) // expit
		t[i] = min(max(1-e, tMin), tMax)
	}
	out := make([]float64, n)
	for k := range n {
		out[k] = 1 - t[N-1-k]
	}
	return out
}

// ideogram4GuidanceSchedule is the per-step weight: a constant g, the
// given schedule, or 7 then 3 for the last three steps.
func ideogram4GuidanceSchedule(o Ideogram4Options) ([]float32, error) {
	if len(o.GuidanceSchedule) > 0 {
		if o.Guidance != 0 {
			return nil, fmt.Errorf("ideogram4: a constant guidance and a schedule; pick one")
		}
		if len(o.GuidanceSchedule) != o.Steps {
			return nil, fmt.Errorf("ideogram4: %d guidance weights for %d steps", len(o.GuidanceSchedule), o.Steps)
		}
		return o.GuidanceSchedule, nil
	}
	g := make([]float32, o.Steps)
	for i := range g {
		switch {
		case o.Guidance != 0:
			g[i] = o.Guidance
		case i < o.Steps-3:
			g[i] = 7
		default:
			g[i] = 3
		}
	}
	return g, nil
}

// Generate runs text-to-image.
func (p *Ideogram4) Generate(o Ideogram4Options) (*Ideogram4Result, error) {
	if o.Steps == 0 {
		o.Steps = 48
	}
	if o.Std == 0 {
		o.Std = 1.5
	}
	if o.MaxSeqLen == 0 {
		o.MaxSeqLen = 2048
	}
	if o.Width == 0 {
		o.Width = 2048
	}
	if o.Height == 0 {
		o.Height = 2048
	}
	unit := p.vaeScale * 2
	if o.Width%unit != 0 || o.Height%unit != 0 || o.Width <= 0 || o.Height <= 0 {
		return nil, fmt.Errorf("ideogram4: width and height must be positive multiples of %d", unit)
	}
	gw, err := ideogram4GuidanceSchedule(o)
	if err != nil {
		return nil, err
	}
	h, w, C4 := o.Height/unit, o.Width/unit, 4*p.latentC
	x := o.Latents
	if x == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		noise := make([]float32, h*w*C4)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
		if x, err = tensor.New(noise, []int{1, h * w, C4}, p.Dev); err != nil {
			return nil, err
		}
	}
	if x.Rank() != 3 || x.Dim(0) != 1 || x.Dim(1) != h*w || x.Dim(2) != C4 {
		return nil, fmt.Errorf("ideogram4: latents %v, want (1, %d, %d)", x.Shape(), h*w, C4)
	}
	if x, err = x.To(p.Dev); err != nil {
		return nil, err
	}
	pt := newPhaseTimer()
	feats, ids, err := p.conditioning(o.Prompt, o.MaxSeqLen, pt)
	if err != nil {
		return nil, err
	}
	if p.Transformer == nil || p.Uncond == nil {
		if err := p.loadTransformers(); err != nil {
			return nil, err
		}
		pt.mark("load transformers", nil)
	}
	text, err := p.Transformer.TextTokens(feats)
	if err != nil {
		return nil, err
	}
	sigmas := p.Scheduler.SigmasFrom(Ideogram4Sigmas(o.Steps, o.Width, o.Height, o.Mu, o.Std), h*w)
	scalar := func(v float32) (*tensor.Tensor, error) { return tensor.New([]float32{v}, []int{1}, p.Dev) }
	// Only CUDA computes the transformers at 16 bits (Linear.Mixed16); on
	// CPU and WebGPU they compute in F32, so the time stays F32 too.
	round16 := p.Transformer.Mixed16() && device.IsCUDA(p.Dev)
	for i := range o.Steps {
		if x, err = p.teach.start(i, x); err != nil {
			return nil, err
		}
		ts := float32(sigmas[i] * float32(p.Scheduler.NumTrainTimesteps))
		t := float32(1 - float32(ts/float32(p.Scheduler.NumTrainTimesteps))) // model time: 0 = noise
		if round16 {
			t = dtype.BF16FromF32(t).ToF32() // t_model.to(transformer.dtype)
		}
		endProfile := stepProfile(i, p.Dev)
		pos, err := p.Transformer.Forward(x, text, t, h, w)
		if err != nil {
			return nil, fmt.Errorf("ideogram4 step %d: %w", i, err)
		}
		neg, err := p.Uncond.Forward(x, nil, t, h, w)
		if err != nil {
			return nil, fmt.Errorf("ideogram4 step %d (unconditional): %w", i, err)
		}
		g, err := scalar(gw[i])
		if err != nil {
			return nil, err
		}
		g1, err := scalar(float32(1 - gw[i]))
		if err != nil {
			return nil, err
		}
		if pos, err = ops.Mul(pos, g); err != nil {
			return nil, err
		}
		if neg, err = ops.Mul(neg, g1); err != nil {
			return nil, err
		}
		v, err := ops.Add(pos, neg)
		if err != nil {
			return nil, err
		}
		// scheduler.step(-v): x + (σ_next − σ)·(−v).
		dt, err := scalar(-(sigmas[i+1] - sigmas[i]))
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
	if p.opts.Sequential {
		p.Transformer, p.Uncond = nil, nil
		releaseMemory()
		pt.mark("free transformers", nil)
	}
	z, err := p.unpack(x, h, w)
	if err != nil {
		return nil, err
	}
	img, err := decodeVAE(p.VAE.Decoder.Decode, z, p.vaeScale, p.offload)
	if err != nil {
		return nil, err
	}
	if img, err = toUnitRange(img); err != nil {
		return nil, err
	}
	pt.mark("vae decode", img)
	return &Ideogram4Result{Image: img, TextFeatures: feats, IDs: ids, Sigmas: sigmas, Guidance: gw}, nil
}

// unpack undoes the batch norm on packed latents (1, h·w, 4·C), whose
// channel index is (row, column, channel) within each 2 x 2 patch, as
// are the statistics', and unpatchifies them to (1, C, 2h, 2w).
func (p *Ideogram4) unpack(x *tensor.Tensor, h, w int) (*tensor.Tensor, error) {
	C4 := x.Dim(2)
	std, err := tensor.New(p.VAE.BNStd, []int{1, 1, C4}, p.Dev)
	if err != nil {
		return nil, err
	}
	mean, err := tensor.New(p.VAE.BNMean, []int{1, 1, C4}, p.Dev)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Mul(x, std); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, mean); err != nil {
		return nil, err
	}
	C := C4 / 4
	if x, err = x.Reshape(h, w, 2, 2, C); err != nil {
		return nil, err
	}
	if x, err = x.Permute(4, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return x.Reshape(1, C, 2*h, 2*w)
}

// offload frees resident models for the decode.
func (p *Ideogram4) offload() bool {
	if p.TextEncoder == nil && p.Transformer == nil && p.Uncond == nil {
		return false
	}
	p.TextEncoder, p.Transformer, p.Uncond = nil, nil, nil
	return true
}

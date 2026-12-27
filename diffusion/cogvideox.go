package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// CogVideoXClass is the pipeline class of zai-org/CogVideoX-5b.
const CogVideoXClass = "CogVideoXPipeline"

// CogVideoXI2VClass is the pipeline class of zai-org/CogVideoX-5b-I2V.
const CogVideoXI2VClass = "CogVideoXImageToVideoPipeline"

// CogVideoXMaxText is the T5 prompt length CogVideoX is trained with.
const CogVideoXMaxText = 226

// CogVideoX is diffusers' CogVideoXPipeline (zai-org/CogVideoX-5b, the 2B and
// the 1.5-5B, whose latent frames are padded at the front to whole temporal
// patches and dropped before the decode): text to video; and
// CogVideoXImageToVideoPipeline (zai-org/CogVideoX-5b-I2V, CogVideoX1.5-5B-I2V
// with the ofs embedding): the first frame's VAE latent (a posterior
// sample times scaling_factor, zero frames after it) is concatenated to
// the noisy latents on the channels at every step. The prompt and the
// negative prompt go through T5-XXL padded to 226 tokens (no attention
// mask); the expert transformer predicts v with classifier-free guidance
// (optionally the pipeline's dynamic, cosine-ramped guidance);
// CogVideoXDDIMScheduler (the release's) or CogVideoXDPMScheduler
// steps the latents; the 3D VAE decodes them after division by
// scaling_factor. The text encoder is loaded for the prompts and freed
// before the transformer loads.
type CogVideoX struct {
	Dir         string
	Dev         device.Device
	EncoderDev  device.Device // where T5 runs (default Dev)
	Tok         *tokenizer.SentencePieceModel
	Transformer *models.CogVideoXTransformer // loaded on the first Generate
	VAE         *models.CogVideoXVAE
	Sched       CogVideoXScheduler
	SchedClass  string // the scheduler class model_index.json names
	I2V         bool   // CogVideoXImageToVideoPipeline
	// Storage16 keeps T5's and the transformer's weights 16-bit (default on
	// a GPU), else F32: at EncoderDType and TransformerDType, the
	// checkpoints' own (FP16 for the 2B, BF16 for the 5Bs), the
	// transformer's matmuls at that type as diffusers runs them.
	Storage16                      bool
	EncoderDType, TransformerDType dtype.DType
	// Cfg is the transformer's config (read at load; zero: the loaded
	// Transformer's).
	Cfg models.CogVideoXConfig
}

// checkpoint16 is the 16-bit type a folder's safetensors store their
// weights at: F16 when any is F16, else BF16.
func checkpoint16(dir string) dtype.DType {
	paths, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	for _, path := range paths {
		f, err := os.Open(path)
		if err != nil {
			continue
		}
		infos, _, err := safetensors.Header(f)
		f.Close()
		if err != nil {
			continue
		}
		for _, in := range infos {
			if in.DType == "F16" {
				return dtype.F16
			}
		}
	}
	return dtype.BF16
}

// cfg is the transformer's config.
func (p *CogVideoX) cfg() models.CogVideoXConfig {
	if p.Transformer != nil {
		return p.Transformer.Cfg
	}
	return p.Cfg
}

// LoadTransformer loads the transformer as Generate does (16-bit at
// TransformerDType with Storage16).
func (p *CogVideoX) LoadTransformer() (err error) {
	load := func() (err error) {
		p.Transformer, err = models.LoadCogVideoXTransformer(filepath.Join(p.Dir, "transformer"), p.Dev)
		return err
	}
	if p.Storage16 {
		return nn.WithWeightStorage16Mixed(p.transformerDType(), load)
	}
	return load()
}

func (p *CogVideoX) transformerDType() dtype.DType {
	if p.TransformerDType == dtype.F16 {
		return dtype.F16
	}
	return dtype.BF16
}

// CogVideoXScheduler is the config CogVideoX's DDIM and DPM schedulers share.
type CogVideoXScheduler struct {
	NumTrainTimesteps int     `json:"num_train_timesteps"`
	BetaStart         float64 `json:"beta_start"`
	BetaEnd           float64 `json:"beta_end"`
	BetaSchedule      string  `json:"beta_schedule"`
	PredictionType    string  `json:"prediction_type"`
	RescaleZeroSNR    bool    `json:"rescale_betas_zero_snr"`
	SetAlphaToOne     *bool   `json:"set_alpha_to_one"`
	SNRShiftScale     float64 `json:"snr_shift_scale"`
	StepsOffset       int     `json:"steps_offset"`
	TimestepSpacing   string  `json:"timestep_spacing"`
	ClipSample        bool    `json:"clip_sample"`
	Thresholding      bool    `json:"thresholding"`
}

// DefaultCogVideoXScheduler is CogVideoX-5b's scheduler_config.json.
func DefaultCogVideoXScheduler() CogVideoXScheduler {
	return CogVideoXScheduler{NumTrainTimesteps: 1000, BetaStart: 0.00085, BetaEnd: 0.012, BetaSchedule: "scaled_linear",
		PredictionType: "v_prediction", RescaleZeroSNR: true, SNRShiftScale: 1, TimestepSpacing: "trailing"}
}

func (s CogVideoXScheduler) check() error {
	switch {
	case s.BetaSchedule != "scaled_linear" && s.BetaSchedule != "linear":
		return fmt.Errorf("cogvideox scheduler: beta_schedule %q not supported", s.BetaSchedule)
	case s.PredictionType != "v_prediction" && s.PredictionType != "epsilon":
		return fmt.Errorf("cogvideox scheduler: prediction_type %q not supported", s.PredictionType)
	case s.ClipSample || s.Thresholding:
		return fmt.Errorf("cogvideox scheduler: clip_sample / thresholding not supported")
	case s.TimestepSpacing != "trailing" && s.TimestepSpacing != "leading" && s.TimestepSpacing != "linspace":
		return fmt.Errorf("cogvideox scheduler: timestep_spacing %q not supported", s.TimestepSpacing)
	case s.NumTrainTimesteps < 1:
		return fmt.Errorf("cogvideox scheduler: num_train_timesteps %d", s.NumTrainTimesteps)
	}
	return nil
}

// AlphasCumprod is the schedulers' alphas_cumprod in float64: the betas,
// their cumulative product, the SNR shift ᾱ / (s + (1 − s)·ᾱ) and the
// zero-terminal-SNR rescale.
func (s CogVideoXScheduler) AlphasCumprod() []float64 {
	n := s.NumTrainTimesteps
	betas := make([]float64, n)
	for i := range n {
		f := 0.0
		if n > 1 {
			f = float64(i) / float64(n-1)
		}
		if s.BetaSchedule == "linear" {
			betas[i] = float64(float32(s.BetaStart + (s.BetaEnd-s.BetaStart)*f))
		} else {
			a, b := math.Sqrt(s.BetaStart), math.Sqrt(s.BetaEnd)
			v := linspace64(a, b, n, i)
			betas[i] = v * v
		}
	}
	ac := make([]float64, n)
	p := 1.0
	for i, b := range betas {
		p *= 1 - b
		ac[i] = p
	}
	sh := s.SNRShiftScale
	if sh == 0 {
		sh = 1
	}
	for i := range ac {
		ac[i] /= sh + (1-sh)*ac[i]
	}
	if s.RescaleZeroSNR {
		s0, sT := math.Sqrt(ac[0]), math.Sqrt(ac[n-1])
		for i := range ac {
			v := (math.Sqrt(ac[i]) - sT) * (s0 / (s0 - sT))
			ac[i] = v * v
		}
	}
	return ac
}

// linspace64 is element i of torch.linspace(a, b, n) at float64.
func linspace64(a, b float64, n, i int) float64 {
	if n == 1 {
		return a
	}
	step := (b - a) / float64(n-1)
	if i < n/2 {
		return a + step*float64(i)
	}
	return b - step*float64(n-1-i)
}

// Timesteps are set_timesteps(steps)'s timesteps.
func (s CogVideoXScheduler) Timesteps(steps int) []int {
	T := s.NumTrainTimesteps
	var ts []int
	switch s.TimestepSpacing {
	case "linspace":
		for i := steps - 1; i >= 0; i-- {
			ts = append(ts, int(math.RoundToEven(linspace64(0, float64(T-1), steps, i))))
		}
	case "leading":
		r := T / steps
		for i := steps - 1; i >= 0; i-- {
			ts = append(ts, i*r+s.StepsOffset)
		}
	default: // trailing: round(arange(T, 0, −T/steps)) − 1
		r := float64(T) / float64(steps)
		n := int(math.Ceil(float64(T) / r))
		for i := range n {
			ts = append(ts, int(math.RoundToEven(float64(T)+float64(i)*-r))-1)
		}
	}
	return ts
}

// cogStepper runs one scheduler's steps.
type cogStepper struct {
	s      CogVideoXScheduler
	ac     []float64
	final  float64
	stride int // num_train_timesteps // steps
	dpm    bool
	old    *tensor.Tensor // the DPM solver's previous x0
	noise  func() (*tensor.Tensor, error)
}

func newCogStepper(s CogVideoXScheduler, steps int, dpm bool, noise func() (*tensor.Tensor, error)) *cogStepper {
	st := &cogStepper{s: s, ac: s.AlphasCumprod(), stride: s.NumTrainTimesteps / steps, dpm: dpm, noise: noise}
	st.final = 1
	if s.SetAlphaToOne != nil && !*s.SetAlphaToOne {
		st.final = st.ac[0]
	}
	return st
}

// lin is a·x + b·y (b·y skipped when y is nil), each product at float32.
func lin(a float64, x *tensor.Tensor, b float64, y *tensor.Tensor) (*tensor.Tensor, error) {
	ax, err := ops.Affine(x, float64(float32(a)), 0)
	if err != nil || y == nil {
		return ax, err
	}
	by, err := ops.Affine(y, float64(float32(b)), 0)
	if err != nil {
		return nil, err
	}
	return ops.Add(ax, by)
}

// step is the scheduler's step for the guided prediction v at timestep t;
// back is the previous timestep (DPM's look-back), −1 at the first step.
func (st *cogStepper) step(v *tensor.Tensor, t, back int, x *tensor.Tensor) (*tensor.Tensor, error) {
	prevT := t - st.stride
	at := st.ac[t]
	ap := st.final
	if prevT >= 0 {
		ap = st.ac[prevT]
	}
	bt := 1 - at
	var x0 *tensor.Tensor
	var err error
	if st.s.PredictionType == "epsilon" {
		if x0, err = lin(1, x, -math.Sqrt(bt), v); err == nil {
			x0, err = ops.Affine(x0, float64(float32(1/math.Sqrt(at))), 0)
		}
	} else {
		x0, err = lin(math.Sqrt(at), x, -math.Sqrt(bt), v)
	}
	if err != nil {
		return nil, err
	}
	if !st.dpm {
		a := math.Sqrt((1 - ap) / (1 - at))
		b := math.Sqrt(ap) - math.Sqrt(at)*a
		return lin(a, x, b, x0)
	}
	// CogVideoXDPMScheduler: SDE DPM-Solver++ (2M), noise drawn every step.
	lamb := math.Log(math.Sqrt(at / (1 - at)))
	h := math.Log(math.Sqrt(ap/(1-ap))) - lamb
	m1 := math.Sqrt((1-ap)/(1-at)) * math.Exp(-h)
	m2 := math.Expm1(-2*h) * math.Sqrt(ap)
	mn := math.Sqrt(1-ap) * math.Sqrt(1-math.Exp(-2*h))
	z, err := st.noise()
	if err != nil {
		return nil, err
	}
	old := st.old
	st.old = x0
	d := x0
	if old != nil && prevT >= 0 && back >= 0 {
		ab := st.ac[back]
		r := (lamb - math.Log(math.Sqrt(ab/(1-ab)))) / h
		if d, err = lin(1+1/(2*r), x0, -1/(2*r), old); err != nil {
			return nil, err
		}
		if z, err = st.noise(); err != nil {
			return nil, err
		}
	}
	y, err := lin(m1, x, -m2, d)
	if err != nil {
		return nil, err
	}
	nz, err := ops.Affine(z, float64(float32(mn)), 0)
	if err != nil {
		return nil, err
	}
	return ops.Add(y, nz)
}

// CogVideoXGuidance is the guidance scale at timestep t of steps: g, or with
// dynamic CFG 1 + g·(1 − cos(π·((steps − t)/steps)⁵))/2 as the pipeline
// computes it.
func CogVideoXGuidance(g float64, t, steps int, dynamic bool) float64 {
	if !dynamic {
		return g
	}
	return 1 + g*(1-math.Cos(math.Pi*math.Pow(float64(steps-t)/float64(steps), 5)))/2
}

// CogVideoXDenoiseOptions are the denoise loop's settings.
type CogVideoXDenoiseOptions struct {
	Sched    CogVideoXScheduler
	Steps    int
	Guidance float64 // <= 1: no guidance (neg unused)
	Dynamic  bool    // use_dynamic_cfg
	DPM      bool    // CogVideoXDPMScheduler, else DDIM
	// Noise gives the DPM solver's draws in order (one a step, two in a
	// second-order step, as diffusers draws them); nil: none (zeros).
	Noise func() (*tensor.Tensor, error)
	// Image, image to video, is the image latents (1, F, C, h, w)
	// concatenated to the latents on the channels for every call.
	Image  *tensor.Tensor
	OnStep func(step, total int)
}

// CogVideoXDenoise runs the pipeline's loop from the latents x (1, F, C, h,
// w) with the T5 states pos and neg (1, 226, 4096).
func CogVideoXDenoise(tr *models.CogVideoXTransformer, x, pos, neg *tensor.Tensor, o CogVideoXDenoiseOptions) (*tensor.Tensor, error) {
	if err := o.Sched.check(); err != nil {
		return nil, err
	}
	noise := o.Noise
	if noise == nil {
		noise = func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, x.Shape().Dims(), x.Device()) }
	}
	ts := o.Sched.Timesteps(o.Steps)
	st := newCogStepper(o.Sched, o.Steps, o.DPM, noise)
	cfg := o.Guidance > 1 && neg != nil
	for i, t := range ts {
		in := x
		if o.Image != nil {
			var err error
			if in, err = ops.Concat([]*tensor.Tensor{x, o.Image}, 2); err != nil {
				return nil, err
			}
		}
		v, err := tr.Forward(in, float32(t), pos)
		if err != nil {
			return nil, fmt.Errorf("cogvideox step %d: %w", i, err)
		}
		if cfg {
			vu, err := tr.Forward(in, float32(t), neg)
			if err != nil {
				return nil, fmt.Errorf("cogvideox step %d: %w", i, err)
			}
			d, err := ops.Sub(v, vu)
			if err != nil {
				return nil, err
			}
			g := CogVideoXGuidance(o.Guidance, t, o.Steps, o.Dynamic)
			if v, err = lin(1, vu, g, d); err != nil {
				return nil, err
			}
		}
		back := -1
		if i > 0 {
			back = ts[i-1]
		}
		if x, err = st.step(v, t, back, x); err != nil {
			return nil, fmt.Errorf("cogvideox step %d: %w", i, err)
		}
		if o.OnStep != nil {
			o.OnStep(i+1, len(ts))
		}
	}
	return x, nil
}

// LoadCogVideoX opens a CogVideoX pipeline (a folder or a Hub id,
// downloaded on first use) on dev: the tokenizer, the scheduler and the VAE
// now, T5 and the transformer when Generate needs them.
func LoadCogVideoX(repo string, dev device.Device) (*CogVideoX, error) {
	dir, err := snapshotExcept(repo, nil)
	if err != nil {
		return nil, err
	}
	sub := func(s string) string { return filepath.Join(dir, s) }
	p := &CogVideoX{Dir: dir, Dev: dev, EncoderDev: dev, Storage16: !device.IsCPU(dev), Sched: DefaultCogVideoXScheduler(),
		SchedClass: "CogVideoXDDIMScheduler"}
	if raw, err := os.ReadFile(sub("model_index.json")); err == nil {
		var idx struct {
			Class     string   `json:"_class_name"`
			Scheduler []string `json:"scheduler"`
		}
		if json.Unmarshal(raw, &idx) == nil && len(idx.Scheduler) == 2 {
			p.SchedClass = idx.Scheduler[1]
		}
		p.I2V = idx.Class == CogVideoXI2VClass
	}
	if p.SchedClass != "CogVideoXDDIMScheduler" && p.SchedClass != "CogVideoXDPMScheduler" {
		return nil, fmt.Errorf("cogvideox: scheduler %s not supported", p.SchedClass)
	}
	if raw, err := os.ReadFile(sub("scheduler/scheduler_config.json")); err == nil {
		if err := json.Unmarshal(raw, &p.Sched); err != nil {
			return nil, fmt.Errorf("cogvideox scheduler: %w", err)
		}
	}
	if err := p.Sched.check(); err != nil {
		return nil, err
	}
	if p.Cfg, err = models.ReadCogVideoXConfig(sub("transformer")); err != nil {
		return nil, err
	}
	p.EncoderDType, p.TransformerDType = checkpoint16(sub("text_encoder")), checkpoint16(sub("transformer"))
	if p.Tok, err = tokenizer.LoadSentencePieceModel(sub("tokenizer/spiece.model")); err != nil {
		return nil, fmt.Errorf("cogvideox tokenizer: %w", err)
	}
	if p.VAE, err = models.LoadCogVideoXVAE(sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("cogvideox vae: %w", err)
	}
	return p, nil
}

// CogVideoXPromptIDs tokenizes like the pipeline's T5Tokenizer call
// (padding="max_length", truncation=True): the pieces (at most n − 1),
// </s> (1), then <pad> (0) up to n.
func CogVideoXPromptIDs(tok *tokenizer.SentencePieceModel, text string, n int) []int64 {
	ids := tok.Encode(text)
	if len(ids) > n-1 {
		ids = ids[:n-1]
	}
	out := make([]int64, n)
	for i, v := range ids {
		out[i] = int64(v)
	}
	out[len(ids)] = 1
	return out
}

// CogVideoXOptions are one generation's settings; zero values take the
// release's defaults.
type CogVideoXOptions struct {
	Prompt   string
	Negative string // "" as the pipeline's default
	Width    int    // 720
	Height   int    // 480
	Frames   int    // 49, of the form 4n + 1
	Steps    int    // 50
	Guidance float64
	// StaticCFG turns the pipeline's use_dynamic_cfg off (on by default, as
	// CogVideo's own 5B demo runs it).
	StaticCFG bool
	Scheduler string // "ddim" or "dpm"; "": the pipeline's (DDIM for the 5B)
	Seed      uint64
	Latents   *tensor.Tensor // (1, 1 + (Frames−1)/4, 16, H/8, W/8) initial noise, to match a reference run
	// Image is the first frame for image to video (CogVideoX-5B-I2V),
	// resized to Width x Height (Lanczos, as diffusers' VideoProcessor).
	Image image.Image
	// ImagePixels (1, 3, H, W) in [−1, 1], when set, replaces Image (the
	// preprocessed frame of a reference run); ImageNoise (1, 16, 1, H/8,
	// W/8), when set, is the posterior sample's noise.
	ImagePixels, ImageNoise *tensor.Tensor
	// StepNoise, when set, gives the DPM solver's noise draws in order (to
	// match a reference run); nil: drawn from Seed.
	StepNoise func() (*tensor.Tensor, error)
	// PromptStates and NegativeStates (1, 226, 4096), when set, replace T5.
	PromptStates, NegativeStates *tensor.Tensor
	// VAETiling is "on" for diffusers' tiled VAE decode (enable_tiling's
	// defaults), "off" for the whole decode, "" or "auto" to tile when the
	// whole decode would not fit in the device's free memory (or it runs
	// out of memory). LIGHT_VAE_TILED=1 / 0 stands for "on" / "off" when
	// VAETiling is "".
	VAETiling string
	OnStep    func(step, total int)
}

// CogVideoXResult is a generated clip.
type CogVideoXResult struct {
	Video   *tensor.Tensor // (1, 3, F, H, W) in [0, 1]
	Latents *tensor.Tensor // the denoised latents (1, F, C, h, w) before scaling
	// ImageLatents (1, F, C, h, w) are image to video's image latents.
	ImageLatents *tensor.Tensor
	FPS          float64 // 8, as CogVideoX-5B's clips play
}

// defaults fills the zero settings: the transformer's training size and
// frame count (720x480, 49 frames for CogVideoX 1.0; 1360x768, 81 for 1.5),
// 50 steps, guidance 6.
func (o *CogVideoXOptions) defaults(c models.CogVideoXConfig) {
	if o.Width == 0 {
		o.Width = 720
		if c.SampleWidth > 0 {
			o.Width = 8 * c.SampleWidth
		}
	}
	if o.Height == 0 {
		o.Height = 480
		if c.SampleHeight > 0 {
			o.Height = 8 * c.SampleHeight
		}
	}
	if o.Frames == 0 {
		o.Frames = 49
		if c.SampleFrames > 0 {
			o.Frames = c.SampleFrames
		}
	}
	if o.Steps == 0 {
		o.Steps = 50
	}
	if o.Guidance == 0 {
		o.Guidance = 6
	}
}

// encode returns the prompt's and (with guidance) the negative prompt's T5
// states, the encoder loaded for them and freed after.
func (p *CogVideoX) encode(o CogVideoXOptions) (pos, neg *tensor.Tensor, err error) {
	var enc *models.T5Encoder
	load := func() (err error) {
		enc, err = models.LoadT5EncoderFromHF(filepath.Join(p.Dir, "text_encoder"), p.EncoderDev, dtype.F32)
		return err
	}
	if p.Storage16 {
		dt := dtype.BF16
		if p.EncoderDType == dtype.F16 {
			dt = dtype.F16
		}
		err = nn.WithWeightStorage16(dt, load)
	} else {
		err = load()
	}
	if err != nil {
		return nil, nil, fmt.Errorf("cogvideox text encoder: %w", err)
	}
	defer releaseMemory()
	one := func(s string) (*tensor.Tensor, error) {
		ids := CogVideoXPromptIDs(p.Tok, s, CogVideoXMaxText)
		x, err := tensor.New(ids, []int{1, len(ids)}, p.EncoderDev)
		if err != nil {
			return nil, err
		}
		h, err := enc.Forward(x)
		if err != nil {
			return nil, err
		}
		return toF32Dev(h, p.Dev)
	}
	if pos, err = one(o.Prompt); err != nil {
		return nil, nil, err
	}
	if o.Guidance > 1 {
		if neg, err = one(o.Negative); err != nil {
			return nil, nil, err
		}
	}
	return pos, neg, nil
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

// imageLatents are CogVideoXImageToVideoPipeline.prepare_latents' image
// latents (1, F, C, h, w): the frame through the VAE encoder (loaded for
// it and freed after), a posterior sample (o.ImageNoise or randn's),
// times scaling_factor (divided by it with invert_scale_latents), then
// F − 1 zero frames.
func (p *CogVideoX) imageLatents(o CogVideoXOptions, F int, randn func(...int) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	px := o.ImagePixels
	var err error
	if px == nil {
		if px, err = wanImagePixels(o.Image, o.Width, o.Height, p.Dev); err != nil {
			return nil, err
		}
	}
	if px.Rank() != 4 || px.Dim(0) != 1 || px.Dim(1) != 3 || px.Dim(2) != o.Height || px.Dim(3) != o.Width {
		return nil, fmt.Errorf("cogvideox: image pixels %v, want (1, 3, %d, %d)", px.Shape(), o.Height, o.Width)
	}
	if px, err = px.Reshape(1, 3, 1, o.Height, o.Width); err != nil {
		return nil, err
	}
	enc, err := models.LoadCogVideoXVAEEncoder(filepath.Join(p.Dir, "vae"), p.Dev)
	if err != nil {
		return nil, fmt.Errorf("cogvideox vae encoder: %w", err)
	}
	mom, err := enc.Encode(px)
	enc = nil
	defer releaseMemory()
	if err != nil {
		return nil, err
	}
	z := mom.Dim(1) / 2
	eps := o.ImageNoise
	if eps == nil {
		if eps, err = randn(1, z, mom.Dim(2), mom.Dim(3), mom.Dim(4)); err != nil {
			return nil, err
		}
	}
	lat, err := models.CogVideoXPosteriorSample(mom, eps)
	if err != nil {
		return nil, err
	}
	sf := p.VAE.Cfg.ScalingFactor
	if p.VAE.Cfg.InvertScale {
		sf = 1 / sf
	}
	if lat, err = ops.Affine(lat, float64(float32(sf)), 0); err != nil {
		return nil, err
	}
	// (1, C, 1, h, w) -> (1, 1, C, h, w), then F − 1 zero frames
	if lat, err = lat.Reshape(1, 1, z, lat.Dim(3), lat.Dim(4)); err != nil {
		return nil, err
	}
	if F > 1 {
		return ops.Pad(lat, 1, 0, F-1)
	}
	return lat, nil
}

// Generate makes a clip.
func (p *CogVideoX) Generate(o CogVideoXOptions) (*CogVideoXResult, error) {
	o.defaults(p.cfg())
	ts, ss := p.VAE.TemporalScale(), p.VAE.SpatialScale()
	if (o.Frames-1)%ts != 0 {
		return nil, fmt.Errorf("cogvideox: frames %d is not of the form %dn + 1", o.Frames, ts)
	}
	dpm := p.SchedClass == "CogVideoXDPMScheduler"
	switch o.Scheduler {
	case "":
	case "ddim":
		dpm = false
	case "dpm":
		dpm = true
	default:
		return nil, fmt.Errorf("cogvideox: scheduler %q (ddim or dpm)", o.Scheduler)
	}
	z := p.VAE.Cfg.LatentChannels
	F, h, w := (o.Frames-1)/ts+1, o.Height/ss, o.Width/ss
	// CogVideoX 1.5: latent frames padded at the front to a whole number of
	// temporal patches, dropped before the decode (as the pipelines do).
	extra := 0
	if pt := p.cfg().PatchT(); F%pt != 0 {
		extra = pt - F%pt
		F += extra
	}
	if o.Width%ss != 0 || o.Height%ss != 0 {
		return nil, fmt.Errorf("cogvideox: %dx%d is not a multiple of %d", o.Width, o.Height, ss)
	}
	hasImage := o.Image != nil || o.ImagePixels != nil
	if p.I2V && !hasImage {
		return nil, fmt.Errorf("cogvideox: an image-to-video pipeline needs an image")
	}
	if !p.I2V && hasImage {
		return nil, fmt.Errorf("cogvideox: an image needs an image-to-video pipeline (zai-org/CogVideoX-5b-I2V)")
	}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	randn := func(shape ...int) (*tensor.Tensor, error) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		d := make([]float32, n)
		for i := range d {
			d[i] = float32(rng.NormFloat64())
		}
		return tensor.New(d, shape, p.Dev)
	}
	pos, neg := o.PromptStates, o.NegativeStates
	var err error
	if pos == nil {
		if pos, neg, err = p.encode(o); err != nil {
			return nil, err
		}
	}
	var img *tensor.Tensor
	if hasImage {
		if img, err = p.imageLatents(o, F, randn); err != nil {
			return nil, err
		}
	}
	if p.Transformer == nil {
		if err = p.LoadTransformer(); err != nil {
			return nil, err
		}
	}
	ps := p.Transformer.Cfg.PatchSize
	if o.Width%(ss*ps) != 0 || o.Height%(ss*ps) != 0 {
		return nil, fmt.Errorf("cogvideox: %dx%d is not a multiple of %d", o.Width, o.Height, ss*ps)
	}
	if F%p.Transformer.Cfg.PatchT() != 0 {
		return nil, fmt.Errorf("cogvideox: %d latent frames for a temporal patch of %d", F, p.Transformer.Cfg.PatchT())
	}
	if c, want := p.Transformer.Cfg.InChannels, z*(1+btoi(hasImage)); c != want {
		return nil, fmt.Errorf("cogvideox: transformer in_channels %d, want %d (VAE latents %d, image to video %v)", c, want, z, hasImage)
	}
	noise := func() (*tensor.Tensor, error) { return randn(1, F, z, h, w) }
	stepNoise := noise
	if o.StepNoise != nil {
		stepNoise = o.StepNoise
	}
	x := o.Latents
	if x == nil {
		if x, err = noise(); err != nil {
			return nil, err
		}
	} else if x.Rank() != 5 || x.Dim(1) != F || x.Dim(2) != z || x.Dim(3) != h || x.Dim(4) != w {
		return nil, fmt.Errorf("cogvideox: latents %v, want (1, %d, %d, %d, %d)", x.Shape(), F, z, h, w)
	} else if x, err = toF32Dev(x, p.Dev); err != nil {
		return nil, err
	}
	if x, err = CogVideoXDenoise(p.Transformer, x, pos, neg, CogVideoXDenoiseOptions{Sched: p.Sched, Steps: o.Steps,
		Guidance: o.Guidance, Dynamic: !o.StaticCFG, DPM: dpm, Noise: stepNoise, Image: img, OnStep: o.OnStep}); err != nil {
		return nil, err
	}
	fps := 8.0
	if p.Transformer.Cfg.PatchT() > 1 {
		fps = 16 // CogVideoX 1.5's clips
	}
	p.Transformer = nil
	releaseMemory()
	res := &CogVideoXResult{Latents: x, ImageLatents: img, FPS: fps}
	// (1, F, C, h, w) -> (1, C, F, h, w) without the padding frames, / scaling_factor
	kept := x
	if extra > 0 {
		if kept, err = x.Narrow(1, extra, F-extra); err != nil {
			return nil, err
		}
	}
	lat, err := kept.Permute(0, 2, 1, 3, 4)
	if err != nil {
		return nil, err
	}
	if lat, err = lat.Contiguous(); err != nil {
		return nil, err
	}
	if lat, err = ops.Affine(lat, float64(float32(1/p.VAE.Cfg.ScalingFactor)), 0); err != nil {
		return nil, err
	}
	vid, err := p.decodeVAE(lat, o.VAETiling)
	if err != nil {
		return nil, err
	}
	if res.Video, err = toUnitRange(vid); err != nil {
		return nil, err
	}
	return res, nil
}

// decodeVAE decodes latents (1, C, T, h, w) whole or in diffusers' tiles,
// as tiling ("on", "off", "" or "auto") says; auto tiles on a GPU when the
// whole decode's activations are too large for cuDNN or the free device
// memory, after freeing the steps' intermediates, is below the VAE's
// estimate for the whole decode, and retries tiled after an out-of-memory
// error.
func (p *CogVideoX) decodeVAE(lat *tensor.Tensor, tiling string) (*tensor.Tensor, error) {
	if tiling == "" {
		switch os.Getenv("LIGHT_VAE_TILED") {
		case "1":
			tiling = "on"
		case "0":
			tiling = "off"
		}
	}
	tiled := false
	switch tiling {
	case "on":
		tiled = true
	case "off":
	case "", "auto":
		if !device.IsCUDA(lat.Device()) {
			break
		}
		if p.VAE.DecodeTooLarge(lat.Dim(2), lat.Dim(3), lat.Dim(4)) {
			tiled = true
			fmt.Fprintln(os.Stderr, "decode: in tiles (the whole decode's activations are too large for cuDNN)")
		} else {
			need := p.VAE.DecodeNeed(lat.Dim(2), lat.Dim(3), lat.Dim(4))
			if deviceFree() < need {
				releaseMemory()
				if free := deviceFree(); free < need {
					tiled = true
					fmt.Fprintf(os.Stderr, "decode: in tiles (the whole decode needs about %.0f GB, %.0f GB free)\n",
						float64(need)/1e9, float64(free)/1e9)
				}
			}
		}
	default:
		return nil, fmt.Errorf("cogvideox: VAE tiling %q, want on, off or auto", tiling)
	}
	if tiled {
		return p.VAE.DecodeTiled(lat, p.VAE.Tiling())
	}
	vid, err := p.VAE.Decode(lat)
	if isOOMError(err) && tiling != "off" {
		releaseMemory()
		fmt.Fprintln(os.Stderr, "decode: out of memory, retrying in tiles")
		return p.VAE.DecodeTiled(lat, p.VAE.Tiling())
	}
	return vid, err
}

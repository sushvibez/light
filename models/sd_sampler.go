package models

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// Few-step samplers for the Stable Diffusion family, as diffusers runs
// them: EulerDiscreteScheduler (SD-Turbo), EulerAncestralDiscreteScheduler
// (SDXL-Turbo; "trailing" spacing for both) and LCMScheduler (LCM-LoRA),
// beside the DDIM sampler the pipelines used so far. Epsilon and
// v-prediction models. The schedule is built in F32 as diffusers' torch
// tensors are (linspace, square, cumprod), so few-step runs match it.

// SDSamplerConfig is a diffusers scheduler_config.json.
type SDSamplerConfig struct {
	Class           string  `json:"_class_name"`
	NumTrain        int     `json:"num_train_timesteps"`
	BetaStart       float64 `json:"beta_start"`
	BetaEnd         float64 `json:"beta_end"`
	BetaSchedule    string  `json:"beta_schedule"`
	Spacing         string  `json:"timestep_spacing"`
	StepsOffset     int     `json:"steps_offset"`
	Prediction      string  `json:"prediction_type"`
	SetAlphaToOne   *bool   `json:"set_alpha_to_one"`
	OriginalSteps   int     `json:"original_inference_steps"`
	TimestepScaling float64 `json:"timestep_scaling"`
	Interpolation   string  `json:"interpolation_type"`
	UseKarras       bool    `json:"use_karras_sigmas"`
	FinalSigmas     string  `json:"final_sigmas_type"`
	TimestepType    string  `json:"timestep_type"`
	ZeroSNR         bool    `json:"rescale_betas_zero_snr"`
	ClipSample      bool    `json:"clip_sample"`
	Thresholding    bool    `json:"thresholding"`
}

// Sampler class names (diffusers').
const (
	SamplerDDIM   = "DDIMScheduler"
	SamplerEuler  = "EulerDiscreteScheduler"
	SamplerEulerA = "EulerAncestralDiscreteScheduler"
	SamplerLCM    = "LCMScheduler"
)

// SDSamplerByName maps the CLI names (ddim, euler, euler_a, lcm) to class
// names.
func SDSamplerByName(name string) (string, error) {
	switch strings.ToLower(name) {
	case "ddim":
		return SamplerDDIM, nil
	case "euler":
		return SamplerEuler, nil
	case "euler_a", "euler-a", "eulera", "euler_ancestral":
		return SamplerEulerA, nil
	case "lcm":
		return SamplerLCM, nil
	}
	return "", fmt.Errorf("sampler %q: one of ddim, euler, euler_a, lcm", name)
}

// DefaultSDSamplerConfig is SD 1.5's DDIM config (the schedule every SD
// 1.x / 2.x / XL checkpoint was trained on).
func DefaultSDSamplerConfig() SDSamplerConfig {
	f := false
	return SDSamplerConfig{Class: SamplerDDIM, NumTrain: 1000, BetaStart: 0.00085, BetaEnd: 0.012,
		BetaSchedule: "scaled_linear", Spacing: "leading", StepsOffset: 1, Prediction: "epsilon", SetAlphaToOne: &f}
}

// With is c for another sampler class with the same schedule settings, as
// diffusers' Scheduler.from_config(pipe.scheduler.config) is.
func (c SDSamplerConfig) With(class string) SDSamplerConfig {
	c.Class = class
	return c
}

// FewStep reports whether c is a distilled model's few-step sampler
// ("trailing" spacing or LCM), which the pipelines then use instead of DDIM.
func (c SDSamplerConfig) FewStep() bool {
	return c.Class == SamplerLCM || (c.Spacing == "trailing" && (c.Class == SamplerEuler || c.Class == SamplerEulerA))
}

// sdSamplerConfigFromRepo reads scheduler/scheduler_config.json (the DDIM
// default without one).
func sdSamplerConfigFromRepo(repo string) (SDSamplerConfig, error) {
	c := DefaultSDSamplerConfig()
	c.Class, c.Spacing, c.StepsOffset = "", "", 0
	if err := readRepoJSON(repo, "scheduler/scheduler_config.json", &c); err != nil {
		if repoNotFound(err) {
			return DefaultSDSamplerConfig(), nil
		}
		return SDSamplerConfig{}, err
	}
	return c, nil
}

// sdSampler is one sampling run's schedule: the timesteps and the update.
type sdSampler interface {
	// steps is the number of timesteps.
	steps() int
	// timestep is the model's timestep at step i.
	timestep(i int) float64
	// alphaCumprod is ᾱ at step i's timestep (v-prediction → ε).
	alphaCumprod(i int) float64
	// initSigma scales pure noise into the first step's latent.
	initSigma() float64
	// scaleInput is the model input for latent x at step i.
	scaleInput(x *tensor.Tensor, i int) (*tensor.Tensor, error)
	// update is the latent after step i from the model's ε; noise is the
	// step's fresh noise (needsNoise).
	update(i int, x, eps, noise *tensor.Tensor) (*tensor.Tensor, error)
	// needsNoise reports whether step i draws fresh noise.
	needsNoise(i int) bool
	// addNoise noises clean latents x0 to step i's timestep.
	addNoise(x0, noise *tensor.Tensor, i int) (*tensor.Tensor, error)
}

// DDIMScheduler as an sdSampler (ε prediction, eta 0).
func (s *DDIMScheduler) steps() int                 { return len(s.Timesteps) }
func (s *DDIMScheduler) timestep(i int) float64     { return float64(s.Timesteps[i]) }
func (s *DDIMScheduler) alphaCumprod(i int) float64 { return s.AlphasCumprod[s.Timesteps[i]] }
func (s *DDIMScheduler) initSigma() float64         { return 1 }
func (s *DDIMScheduler) needsNoise(int) bool        { return false }
func (s *DDIMScheduler) scaleInput(x *tensor.Tensor, i int) (*tensor.Tensor, error) {
	return s.ScaleModelInput(x, i), nil
}
func (s *DDIMScheduler) update(i int, x, eps, _ *tensor.Tensor) (*tensor.Tensor, error) {
	return s.Step(i, x, eps)
}
func (s *DDIMScheduler) addNoise(x0, noise *tensor.Tensor, i int) (*tensor.Tensor, error) {
	ac := s.alphaCumprod(i)
	return ddimAxBy(x0, noise, float32(math.Sqrt(ac)), float32(math.Sqrt(1-ac)))
}

// sdAlphasCumprod32 is diffusers' alphas_cumprod in F32: betas from
// torch.linspace (F32, its two-sided formula), squared for scaled_linear,
// and the running product of 1 − β in F32.
func sdAlphasCumprod32(c SDSamplerConfig) ([]float32, error) {
	n := c.NumTrain
	if n <= 1 {
		return nil, fmt.Errorf("sampler: num_train_timesteps %d", n)
	}
	lin := func(a, b float32) []float32 {
		out := make([]float32, n)
		step := (b - a) / float32(n-1)
		half := n / 2
		for i := range n {
			if i < half {
				out[i] = a + step*float32(i)
			} else {
				out[i] = b - step*float32(n-i-1)
			}
		}
		return out
	}
	var betas []float32
	switch c.BetaSchedule {
	case "scaled_linear":
		betas = lin(float32(math.Sqrt(c.BetaStart)), float32(math.Sqrt(c.BetaEnd)))
		for i := range betas {
			betas[i] *= betas[i]
		}
	case "linear":
		betas = lin(float32(c.BetaStart), float32(c.BetaEnd))
	default:
		return nil, fmt.Errorf("sampler: beta_schedule %q not supported (scaled_linear, linear)", c.BetaSchedule)
	}
	ac := make([]float32, n)
	cum := float32(1)
	for i, b := range betas {
		cum *= 1 - b
		ac[i] = cum
	}
	return ac, nil
}

// sdTimesteps is diffusers' set_timesteps grid for the spacing (F32
// values, descending).
func sdTimesteps(c SDSamplerConfig, n int) ([]float64, error) {
	T := c.NumTrain
	ts := make([]float64, n)
	switch c.Spacing {
	case "linspace":
		for i := range n {
			v := float32(0)
			if n > 1 {
				v = float32(float64(T-1) * float64(i) / float64(n-1))
			}
			ts[n-1-i] = float64(v)
		}
	case "leading", "":
		ratio := T / n
		for i := range n {
			ts[n-1-i] = float64(i*ratio + c.StepsOffset)
		}
	case "trailing":
		ratio := float64(T) / float64(n)
		for i := range n {
			ts[i] = math.RoundToEven(float64(T)-float64(i)*ratio) - 1
		}
	default:
		return nil, fmt.Errorf("sampler: timestep_spacing %q not supported", c.Spacing)
	}
	return ts, nil
}

// newSDSampler builds c's sampler for n steps (strength 1).
func newSDSampler(c SDSamplerConfig, n int) (sdSampler, error) {
	if n < 1 {
		return nil, fmt.Errorf("sampler: %d steps", n)
	}
	if c.Prediction != "" && c.Prediction != "epsilon" && c.Prediction != "v_prediction" {
		return nil, fmt.Errorf("sampler: prediction_type %q not supported (epsilon, v_prediction)", c.Prediction)
	}
	if c.ZeroSNR || c.Thresholding || c.ClipSample && c.Class == SamplerLCM {
		return nil, fmt.Errorf("sampler: rescale_betas_zero_snr / thresholding / clip_sample not supported")
	}
	switch c.Class {
	case SamplerDDIM, "":
		if c.Spacing != "" && c.Spacing != "leading" || c.BetaSchedule != "" && c.BetaSchedule != "scaled_linear" {
			return nil, fmt.Errorf("sampler: DDIM with %s spacing, %s betas not supported", c.Spacing, c.BetaSchedule)
		}
		s := NewDDIMScheduler(n) // steps_offset 1, set_alpha_to_one false
		if c.SetAlphaToOne != nil && *c.SetAlphaToOne {
			s.FinalAlphaCumprod = 1
		}
		if d := c.StepsOffset - 1; d != 0 {
			// leading spacing: i * (T / n) + steps_offset; Step reads the
			// previous ᾱ from the next grid entry, as diffusers does.
			for i := range s.Timesteps {
				s.Timesteps[i] += d
				if s.Timesteps[i] < 0 || s.Timesteps[i] >= s.NumTrainTimesteps {
					return nil, fmt.Errorf("sampler: DDIM steps_offset %d out of range for %d steps", c.StepsOffset, n)
				}
			}
		}
		return s, nil
	case SamplerEuler, SamplerEulerA:
		return newSDEuler(c, n)
	case SamplerLCM:
		return newSDLCM(c, n)
	}
	return nil, fmt.Errorf("sampler %s not supported (DDIM, Euler, Euler ancestral, LCM)", c.Class)
}

// sdEuler is EulerDiscreteScheduler (s_churn 0) and, ancestral,
// EulerAncestralDiscreteScheduler, in diffusers' σ parametrisation: x_σ =
// x0 + σ ε.
type sdEuler struct {
	ts        []float64
	sigmas    []float32 // one per step and the final 0
	acs       []float64 // ᾱ at each step's timestep
	ancestral bool
	trailing  bool // init σ is σ_max for linspace / trailing, else sqrt(σ_max² + 1)
}

func newSDEuler(c SDSamplerConfig, n int) (*sdEuler, error) {
	if c.UseKarras || (c.Interpolation != "" && c.Interpolation != "linear") || (c.TimestepType != "" && c.TimestepType != "discrete") {
		return nil, fmt.Errorf("sampler: Euler with karras sigmas / %s interpolation / %s timesteps not supported", c.Interpolation, c.TimestepType)
	}
	if c.FinalSigmas != "" && c.FinalSigmas != "zero" {
		return nil, fmt.Errorf("sampler: final_sigmas_type %q not supported", c.FinalSigmas)
	}
	ac, err := sdAlphasCumprod32(c)
	if err != nil {
		return nil, err
	}
	ts, err := sdTimesteps(c, n)
	if err != nil {
		return nil, err
	}
	all := make([]float32, len(ac))
	for i, a := range ac {
		all[i] = float32(math.Sqrt(float64((1 - a) / a)))
	}
	e := &sdEuler{ts: ts, ancestral: c.Class == SamplerEulerA, trailing: c.Spacing == "linspace" || c.Spacing == "trailing"}
	for _, t := range ts {
		// np.interp over the integer grid.
		lo := int(math.Floor(t))
		frac := t - float64(lo)
		s := float64(all[lo])
		a := float64(ac[lo])
		if frac > 0 && lo+1 < len(all) {
			s += frac * (float64(all[lo+1]) - s)
			a += frac * (float64(ac[lo+1]) - a)
		}
		e.sigmas = append(e.sigmas, float32(s))
		e.acs = append(e.acs, 1/(1+s*s))
	}
	e.sigmas = append(e.sigmas, 0)
	return e, nil
}

func (e *sdEuler) steps() int                 { return len(e.ts) }
func (e *sdEuler) timestep(i int) float64     { return e.ts[i] }
func (e *sdEuler) alphaCumprod(i int) float64 { return e.acs[i] }
func (e *sdEuler) needsNoise(int) bool        { return e.ancestral }

func (e *sdEuler) initSigma() float64 {
	m := float64(e.sigmas[0])
	for _, s := range e.sigmas {
		m = math.Max(m, float64(s))
	}
	if e.trailing {
		return m
	}
	return math.Sqrt(m*m + 1)
}

func (e *sdEuler) scaleInput(x *tensor.Tensor, i int) (*tensor.Tensor, error) {
	s := float64(e.sigmas[i])
	return sdLinComb(x.Device(), x.Shape().Dims(), sdTerm{x, 1 / math.Sqrt(s*s+1)})
}

func (e *sdEuler) update(i int, x, eps, noise *tensor.Tensor) (*tensor.Tensor, error) {
	s, next := float64(e.sigmas[i]), float64(e.sigmas[i+1])
	// x0 = x − σ ε; d = (x − x0) / σ = ε; x' = x + d (σ_down − σ) (+ σ_up z).
	down, up := next, 0.0
	if e.ancestral {
		up = math.Sqrt(next * next * (s*s - next*next) / (s * s))
		down = math.Sqrt(next*next - up*up)
	}
	terms := []sdTerm{{x, 1}, {eps, down - s}}
	if e.ancestral {
		if noise == nil {
			return nil, fmt.Errorf("Euler ancestral step %d: no noise", i)
		}
		terms = append(terms, sdTerm{noise, up})
	}
	return sdLinComb(x.Device(), x.Shape().Dims(), terms...)
}

func (e *sdEuler) addNoise(x0, noise *tensor.Tensor, i int) (*tensor.Tensor, error) {
	return sdLinComb(x0.Device(), x0.Shape().Dims(), sdTerm{x0, 1}, sdTerm{noise, float64(e.sigmas[i])})
}

// sdLCM is LCMScheduler: x0 from ε, the consistency boundary condition
// (c_skip, c_out at timestep · timestep_scaling), then the next timestep's
// noise level with fresh noise (none after the last step).
type sdLCM struct {
	ts      []int
	ac      []float32
	scaling float64
	nInfer  int
}

func newSDLCM(c SDSamplerConfig, n int) (*sdLCM, error) {
	ac, err := sdAlphasCumprod32(c)
	if err != nil {
		return nil, err
	}
	orig := c.OriginalSteps
	if orig == 0 {
		orig = 50
	}
	scaling := c.TimestepScaling
	if scaling == 0 {
		scaling = 10
	}
	if orig > c.NumTrain || n > orig {
		return nil, fmt.Errorf("LCM: %d steps of an original %d-step schedule", n, orig)
	}
	k := c.NumTrain / orig
	origin := make([]int, orig) // descending
	for i := range orig {
		origin[orig-1-i] = (i+1)*k - 1
	}
	skip := len(origin) / n
	if skip < 1 {
		return nil, fmt.Errorf("LCM: %d steps of %d", n, len(origin))
	}
	l := &sdLCM{ac: ac, scaling: scaling, nInfer: n}
	for i := range n {
		idx := int(math.Floor(float64(i) * (float64(len(origin)) / float64(n)))) // np.linspace(..., endpoint=False)
		l.ts = append(l.ts, origin[idx])
	}
	return l, nil
}

func (l *sdLCM) steps() int                 { return len(l.ts) }
func (l *sdLCM) timestep(i int) float64     { return float64(l.ts[i]) }
func (l *sdLCM) alphaCumprod(i int) float64 { return float64(l.ac[l.ts[i]]) }
func (l *sdLCM) initSigma() float64         { return 1 }
func (l *sdLCM) needsNoise(i int) bool      { return i != l.nInfer-1 }
func (l *sdLCM) scaleInput(x *tensor.Tensor, _ int) (*tensor.Tensor, error) {
	return x, nil
}

func (l *sdLCM) update(i int, x, eps, noise *tensor.Tensor) (*tensor.Tensor, error) {
	t := l.ts[i]
	acT := float64(l.ac[t])
	acPrev := float64(l.ac[t]) // prev_timestep = timestep at the last step (no noise then)
	if i+1 < len(l.ts) {
		acPrev = float64(l.ac[l.ts[i+1]])
	}
	st := float64(t) * l.scaling
	cSkip := 0.25 / (st*st + 0.25)
	cOut := st / math.Sqrt(st*st+0.25)
	// denoised = c_out · (x − sqrt(1 − ᾱ) ε) / sqrt(ᾱ) + c_skip · x.
	a := cOut/math.Sqrt(acT) + cSkip
	b := -cOut * math.Sqrt(1-acT) / math.Sqrt(acT)
	if !l.needsNoise(i) {
		return sdLinComb(x.Device(), x.Shape().Dims(), sdTerm{x, a}, sdTerm{eps, b})
	}
	if noise == nil {
		return nil, fmt.Errorf("LCM step %d: no noise", i)
	}
	sa := math.Sqrt(acPrev)
	return sdLinComb(x.Device(), x.Shape().Dims(), sdTerm{x, sa * a}, sdTerm{eps, sa * b}, sdTerm{noise, math.Sqrt(1 - acPrev)})
}

func (l *sdLCM) addNoise(x0, noise *tensor.Tensor, i int) (*tensor.Tensor, error) {
	ac := float64(l.ac[l.ts[i]])
	return sdLinComb(x0.Device(), x0.Shape().Dims(), sdTerm{x0, math.Sqrt(ac)}, sdTerm{noise, math.Sqrt(1 - ac)})
}

// sdTerm is one coefficient · tensor of a linear combination.
type sdTerm struct {
	t *tensor.Tensor
	c float64
}

// sdLinComb is Σ cᵢ tᵢ (F32, same shapes) on dev, summed in F64 on the
// host: the latents are small.
func sdLinComb(dev device.Device, dims []int, terms ...sdTerm) (*tensor.Tensor, error) {
	var out []float64
	for _, tm := range terms {
		t := tm.t
		if t.DType() != dtype.F32 {
			return nil, fmt.Errorf("sampler: %v latents (F32 only)", t.DType())
		}
		c, err := t.To(device.CPU())
		if err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		v := tensor.MustSlice[float32](c)
		if out == nil {
			out = make([]float64, len(v))
		} else if len(v) != len(out) {
			return nil, fmt.Errorf("sampler: %d values, want %d", len(v), len(out))
		}
		for i, x := range v {
			out[i] += tm.c * float64(x)
		}
	}
	res := make([]float32, len(out))
	for i, v := range out {
		res[i] = float32(v)
	}
	return tensor.New(res, dims, dev)
}

// sdVToEps converts a v-prediction to ε for the model input xin (= the
// variance-preserving x_t at ᾱ): ε = sqrt(ᾱ) v + sqrt(1 − ᾱ) x_t.
func sdVToEps(v, xin *tensor.Tensor, ac float64) (*tensor.Tensor, error) {
	return sdLinComb(v.Device(), v.Shape().Dims(), sdTerm{v, math.Sqrt(ac)}, sdTerm{xin, math.Sqrt(1 - ac)})
}

// sdPickSampler is the sampler for a run of n steps: opts.Sampler when set,
// else the pipeline's own config when it is a few-step one (turbo, LCM),
// else DDIM (*legacy, rebuilt for n steps), as the pipelines always ran.
// vpred reports a v-prediction model.
func sdPickSampler(opts SDGenerateOpts, pipe SDSamplerConfig, legacy **DDIMScheduler) (s sdSampler, vpred bool, err error) {
	c := pipe
	if opts.Sampler != nil {
		c = *opts.Sampler
	}
	vpred = c.Prediction == "v_prediction"
	n := opts.NumInference
	if opts.Sampler == nil && !c.FewStep() {
		if *legacy == nil || len((*legacy).Timesteps) != n {
			*legacy = NewDDIMScheduler(n)
		}
		return *legacy, vpred, nil
	}
	s, err = newSDSampler(c, n)
	return s, vpred, err
}

// sdStepNoise is the per-step noise source of a run: opts.StepNoise in
// order, else seeded N(0, 1) draws (a stream apart from the initial
// noise's), shaped as the latent.
func sdStepNoise(opts SDGenerateOpts, dims []int, dev device.Device) func(int) (*tensor.Tensor, error) {
	next := 0
	var rng *rand.Rand
	return func(int) (*tensor.Tensor, error) {
		if opts.StepNoise != nil {
			if next >= len(opts.StepNoise) {
				return nil, fmt.Errorf("SD: %d step noises given, the run needs more", len(opts.StepNoise))
			}
			z := opts.StepNoise[next]
			next++
			return z.To(dev)
		}
		if rng == nil {
			seed := opts.Seed
			if seed == 0 && !opts.SeedZero {
				seed = rand.Uint64()
			}
			rng = rand.New(rand.NewPCG(seed^0x5DEECE66D, seed+0x2545F4914F6CDD1D))
		}
		n := 1
		for _, d := range dims {
			n *= d
		}
		z := make([]float32, n)
		for i := range z {
			u1, u2 := rng.Float64(), rng.Float64()
			if u1 < 1e-30 {
				u1 = 1e-30
			}
			z[i] = float32(math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2))
		}
		return tensor.New(z, dims, dev)
	}
}

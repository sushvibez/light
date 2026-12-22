package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// HeliosScheduler is diffusers' HeliosScheduler (flow UniPC or Euler) and
// HeliosDMDScheduler (the distilled model's re-noising steps). With several
// stages each stage has its own range of timesteps and its sigmas run from
// near 1 to 0 again; a stage starts from the previous one's upsampled result
// with correlated noise added.
type HeliosScheduler struct {
	Class             string    `json:"_class_name"`
	SchedulerType     string    `json:"scheduler_type"` // "unipc" or "euler" (HeliosScheduler)
	NumTrainTimesteps int       `json:"num_train_timesteps"`
	Shift             float64   `json:"shift"`
	Stages            int       `json:"stages"`
	StageRange        []float64 `json:"stage_range"`
	Gamma             float64   `json:"gamma"`
	Dynamic           bool      `json:"use_dynamic_shifting"`
	TimeShiftType     string    `json:"time_shift_type"` // "exponential" or "linear"
	SolverOrder       int       `json:"solver_order"`
	SolverType        string    `json:"solver_type"`
	LowerOrderFinal   bool      `json:"lower_order_final"`
	DisableCorrector  []int     `json:"disable_corrector"`
	BaseSeqLen        float64   `json:"base_image_seq_len"`
	MaxSeqLen         float64   `json:"max_image_seq_len"`
	BaseShift         float64   `json:"base_shift"`
	MaxShift          float64   `json:"max_shift"`

	// DMD marks HeliosDMDScheduler.
	DMD bool `json:"-"`
	// OriStart are the stages' start sigmas before the correction for the
	// correlated noise.
	OriStart []float64 `json:"-"`
	// Sigmas (n+1, the last 0) and Timesteps (n) of the current stage.
	Sigmas, Timesteps []float64 `json:"-"`

	stageMax, stageMin []float64 // first and last of a stage's 1000 timesteps
	step               int
	uni                *FlowUniPC
}

// LoadHeliosScheduler reads <dir>/scheduler_config.json.
func LoadHeliosScheduler(dir string) (*HeliosScheduler, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "scheduler_config.json"))
	if err != nil {
		return nil, err
	}
	third := 1.0 / 3
	s := &HeliosScheduler{SchedulerType: "unipc", NumTrainTimesteps: 1000, Shift: 1, Stages: 3, StageRange: []float64{0, third, 2.0 / 3, 1},
		Gamma: third, SolverOrder: 2, SolverType: "bh2", LowerOrderFinal: true,
		BaseSeqLen: 256, MaxSeqLen: 4096, BaseShift: 0.5, MaxShift: 1.15}
	var probe struct {
		Prediction   string `json:"prediction_type"`
		FlowSigmas   *bool  `json:"use_flow_sigmas"`
		PredictX0    *bool  `json:"predict_x0"`
		Thresholding bool   `json:"thresholding"`
		SolverP      any    `json:"solver_p"`
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return nil, fmt.Errorf("helios scheduler config: %w", err)
	}
	if err := json.Unmarshal(raw, s); err != nil {
		return nil, fmt.Errorf("helios scheduler config: %w", err)
	}
	no := func(b *bool) bool { return b != nil && !*b }
	if probe.Prediction != "flow_prediction" || no(probe.FlowSigmas) || no(probe.PredictX0) || probe.Thresholding || probe.SolverP != nil {
		return nil, fmt.Errorf("helios scheduler: only flow_prediction with flow sigmas and predict_x0 is supported")
	}
	switch s.Class {
	case "HeliosDMDScheduler":
		s.DMD = true
		if s.TimeShiftType == "" {
			s.TimeShiftType = "linear"
		}
	case "HeliosScheduler":
		if s.TimeShiftType == "" {
			s.TimeShiftType = "exponential"
		}
		if s.SchedulerType != "unipc" && s.SchedulerType != "euler" {
			return nil, fmt.Errorf("helios scheduler: scheduler_type %q (unipc, euler)", s.SchedulerType)
		}
	default:
		return nil, fmt.Errorf("scheduler %q is not HeliosScheduler or HeliosDMDScheduler", s.Class)
	}
	return s, s.init()
}

// init computes the stages' timestep ranges (init_sigmas_for_each_stage).
func (s *HeliosScheduler) init() error {
	T := s.NumTrainTimesteps
	if s.Stages < 1 || len(s.StageRange) != s.Stages+1 || T < 2 || s.Gamma <= 0 {
		return fmt.Errorf("helios scheduler: stages %d, stage_range %v, gamma %v", s.Stages, s.StageRange, s.Gamma)
	}
	if s.Dynamic && s.Shift != 1 {
		return fmt.Errorf("helios scheduler: dynamic shifting with shift %v", s.Shift)
	}
	// The training sigmas, from near 1 down.
	alphas := linspace(1, 1/float64(T), T+1)
	sigmas := make([]float64, T)
	for i := range sigmas {
		v := 1 - alphas[T-i]
		sigmas[i] = s.Shift * v / (1 + (s.Shift-1)*v)
	}
	var dist []float64
	total := 0.0
	for i := range s.Stages {
		a, b := max(int(s.StageRange[i]*float64(T)), 0), min(int(s.StageRange[i+1]*float64(T)), T)
		start, end := sigmas[a], 0.0
		if b < T {
			end = sigmas[b]
		}
		s.OriStart = append(s.OriStart, start)
		if i > 0 {
			ori := 1 - start
			start = 1 - 1/(math.Sqrt(1+1/s.Gamma)*(1-ori)+ori)*ori
		}
		dist = append(dist, start-end)
		total += start - end
	}
	sum := 0.0
	for i := range s.Stages {
		from := sum / total
		sum += dist[i]
		to := sum / total
		if i == s.Stages-1 {
			to = 0.9999999999999999
		}
		hi := min(sigmas[int(from*float64(T))]*float64(T), 999)
		lo := sigmas[min(int(to*float64(T)), T-1)] * float64(T)
		s.stageMax = append(s.stageMax, hi)
		s.stageMin = append(s.stageMin, linspace(hi, lo, T+1)[T-1])
	}
	return nil
}

// Mu is the dynamic shift for a latent of tokens transformer tokens.
func (s *HeliosScheduler) Mu(tokens int) float64 {
	m := (s.MaxShift - s.BaseShift) / (s.MaxSeqLen - s.BaseSeqLen)
	return float64(tokens)*m + s.BaseShift - m*s.BaseSeqLen
}

func (s *HeliosScheduler) timeShift(mu, t float64) float64 {
	if t == 0 {
		return 0
	}
	if s.TimeShiftType == "exponential" {
		mu = math.Exp(mu)
	}
	return mu / (mu + (1/t - 1))
}

// SetTimesteps sets up n steps of a stage (0 with one stage) with dynamic
// shift mu, and resets the solver. amplify doubles the steps of a distilled
// model (its first chunk).
func (s *HeliosScheduler) SetTimesteps(n, stage int, mu float64, amplify bool) error {
	if n < 1 || stage < 0 || stage >= s.Stages {
		return fmt.Errorf("helios scheduler: %d steps at stage %d of %d", n, stage, s.Stages)
	}
	T := float64(s.NumTrainTimesteps)
	var sig, ts []float64
	switch {
	case s.Stages == 1 && s.DMD:
		return fmt.Errorf("helios scheduler: a distilled schedule with one stage is not supported")
	case s.Stages == 1: // HeliosPipeline passes these sigmas itself
		sig = linspace(0.999, 0, n+1)[:n]
		for _, v := range sig {
			ts = append(ts, v*T)
		}
	default:
		m := n
		if s.DMD { // one more, dropped again below
			if amplify {
				m *= 2
			}
			m++
		}
		last := linspace(0.999, 0, int(T)+1)[int(T)-1]
		if m == 1 {
			sig, ts = []float64{0.999}, []float64{s.stageMax[stage]}
		} else {
			sig, ts = linspace(0.999, last, m), linspace(s.stageMax[stage], s.stageMin[stage], m)
		}
		if s.DMD {
			sig, ts = sig[:m-1], ts[:m-1]
		}
	}
	if s.Dynamic {
		for i, v := range sig {
			sig[i] = s.timeShift(mu, v)
			ts[i] = sig[i] * T
			if s.Stages > 1 {
				ts[i] = s.stageMin[stage] + sig[i]*(s.stageMax[stage]-s.stageMin[stage])
			}
		}
	}
	s.Sigmas, s.Timesteps, s.step = append(sig, 0), ts, 0
	if !s.DMD && s.SchedulerType == "unipc" {
		u := &FlowUniPC{NumTrainTimesteps: s.NumTrainTimesteps, SolverOrder: s.SolverOrder, SolverType: s.SolverType,
			LowerOrderFinal: s.LowerOrderFinal, DisableCorrector: s.DisableCorrector, outputs: make([]*tensor.Tensor, s.SolverOrder)}
		for i, v := range s.Sigmas {
			u.Sigmas = append(u.Sigmas, float32(max(v, 1e-8)))
			if i < len(ts) {
				u.Timesteps = append(u.Timesteps, int64(ts[i]))
			}
		}
		s.uni = u
	}
	return nil
}

// Step advances x given the model's flow v at the next timestep. noise is
// the stage's starting point, which a distilled model mixes in again after
// every step but the last (unused otherwise).
func (s *HeliosScheduler) Step(v, x, noise *tensor.Tensor) (*tensor.Tensor, error) {
	i := s.step
	if i >= len(s.Timesteps) {
		return nil, fmt.Errorf("helios scheduler: step %d of %d", i, len(s.Timesteps))
	}
	s.step++
	if s.uni != nil {
		return s.uni.Step(v, x)
	}
	if !s.DMD {
		return axpy(x, float32(s.Sigmas[i+1]-s.Sigmas[i]), v)
	}
	// The sigma whose timestep is nearest to the (truncated) timestep.
	at := func(k int) float64 {
		t, best := math.Trunc(s.Timesteps[k]), 0
		for j, u := range s.Timesteps {
			if math.Abs(u-t) < math.Abs(s.Timesteps[best]-t) {
				best = j
			}
		}
		return s.Sigmas[best]
	}
	x0, err := axpy(x, float32(-at(i)), v)
	if err != nil || i == len(s.Timesteps)-1 {
		return x0, err
	}
	next := at(i + 1)
	if x0, err = ops.Affine(x0, 1-next, 0); err != nil {
		return nil, err
	}
	return axpy(x0, float32(next), noise)
}

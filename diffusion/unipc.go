package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// FlowUniPC is diffusers' UniPCMultistepScheduler on the flow-matching
// path Wan2.1 / Wan2.2 configure (prediction_type "flow_prediction",
// use_flow_sigmas, flow_shift, predict_x0, final sigma 0): the UniP
// predictor with the UniC corrector, B(h) bh1 / bh2 (diffusers turns bh1's
// last step into NaN, 0·∞; here it is the x0 prediction). WanSpacing selects the
// Wan repo's FlowUniPCMultistepScheduler instead, which spaces the unshifted
// sigmas over linspace(0.999, 0) rather than linspace(1, 1/T) (same solver).
type FlowUniPC struct {
	NumTrainTimesteps int     `json:"num_train_timesteps"`
	FlowShift         float64 `json:"flow_shift"`
	SolverOrder       int     `json:"solver_order"`
	SolverType        string  `json:"solver_type"` // "bh1" or "bh2"
	LowerOrderFinal   bool    `json:"lower_order_final"`
	DisableCorrector  []int   `json:"disable_corrector"`
	WanSpacing        bool    `json:"-"`
	// InitShift, with WanSpacing, is the shift the repo scheduler's
	// constructor already applied to its training sigmas (HiDream-O1 builds
	// it with its shift; Wan with 1): sigma_max is the shifted first one,
	// and SetTimesteps shifts the spaced sigmas again.
	InitShift float64 `json:"-"`
	// AliasLast is diffusers' SkyReels-V2 DF pipelines' use: they step each
	// frame on a view of the latents that the step's result then overwrites,
	// so after a step without the corrector the stored last sample has become
	// the next step's input (the corrector after the first step sees x1, not
	// x0).
	AliasLast bool `json:"-"`

	Sigmas    []float32 // n+1, the last 0 (set by SetTimesteps)
	Timesteps []int64   // n, the model's timesteps (sigma·T, truncated)

	step, lowerOrderNums, thisOrder int
	outputs                         []*tensor.Tensor // x0 predictions, oldest first
	last                            *tensor.Tensor   // the sample before the last predictor
	lastIsInput                     bool             // last is the sample the step was given (no corrector ran)
}

// NewFlowUniPC is the scheduler with Wan's settings at shift.
func NewFlowUniPC(shift float64) *FlowUniPC {
	return &FlowUniPC{NumTrainTimesteps: 1000, FlowShift: shift, SolverOrder: 2, SolverType: "bh2", LowerOrderFinal: true}
}

// LoadFlowUniPC reads a scheduler_config.json of UniPCMultistepScheduler
// on the flow path (as Wan-AI's *-Diffusers repos ship it).
func LoadFlowUniPC(dir string) (*FlowUniPC, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "scheduler_config.json"))
	if err != nil {
		return nil, err
	}
	var probe struct {
		Class          string   `json:"_class_name"`
		Prediction     string   `json:"prediction_type"`
		FlowSigmas     bool     `json:"use_flow_sigmas"`
		PredictX0      *bool    `json:"predict_x0"`
		FinalSigmas    string   `json:"final_sigmas_type"`
		Thresholding   bool     `json:"thresholding"`
		Dynamic        bool     `json:"use_dynamic_shifting"`
		Karras         bool     `json:"use_karras_sigmas"`
		Exponential    bool     `json:"use_exponential_sigmas"`
		Beta           bool     `json:"use_beta_sigmas"`
		ShiftTerminal  *float64 `json:"shift_terminal"`
		SolverPPresent any      `json:"solver_p"`
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return nil, fmt.Errorf("scheduler config: %w", err)
	}
	if probe.Class != "UniPCMultistepScheduler" {
		return nil, fmt.Errorf("scheduler %q is not UniPCMultistepScheduler", probe.Class)
	}
	if probe.Prediction != "flow_prediction" || !probe.FlowSigmas || (probe.PredictX0 != nil && !*probe.PredictX0) ||
		(probe.FinalSigmas != "" && probe.FinalSigmas != "zero") || probe.Thresholding || probe.Dynamic ||
		probe.Karras || probe.Exponential || probe.Beta || (probe.ShiftTerminal != nil && *probe.ShiftTerminal != 0) || probe.SolverPPresent != nil {
		return nil, fmt.Errorf("FlowUniPC: only flow_prediction with flow sigmas, predict_x0, a static shift and a zero final sigma is supported")
	}
	s := NewFlowUniPC(1)
	if err := json.Unmarshal(raw, s); err != nil {
		return nil, err
	}
	if s.SolverType != "bh1" && s.SolverType != "bh2" {
		return nil, fmt.Errorf("FlowUniPC: solver_type %q (bh1, bh2)", s.SolverType)
	}
	return s, nil
}

// linspace is numpy's linspace(start, stop, num) in F64.
func linspace(start, stop float64, num int) []float64 {
	out := make([]float64, num)
	step := (stop - start) / float64(num-1)
	for i := range out {
		out[i] = float64(i)*step + start
	}
	out[num-1] = stop
	return out
}

// SetTimesteps builds the n-step schedule and resets the solver state.
func (s *FlowUniPC) SetTimesteps(n int) {
	T := float64(s.NumTrainTimesteps)
	var sig []float64
	if s.WanSpacing {
		// sigma_max = float32(1 − 1/T) (the init schedule's first sigma,
		// shifted in F32 by InitShift), sigma_min 0.
		smax := float32(1 - 1/T)
		if is := float32(s.InitShift); is > 0 && is != 1 {
			smax = is * smax / (1 + (is-1)*smax)
		}
		sig = linspace(float64(smax), 0, n+1)[:n]
	} else {
		sig = linspace(1, 1/T, n+1)[:n]
	}
	sh := s.FlowShift
	for i, v := range sig {
		sig[i] = sh * v / (1 + (sh-1)*v)
	}
	if !s.WanSpacing && math.Abs(sig[0]-1) < 1e-6 {
		sig[0] -= 1e-6 // keeps log(sigma) finite in the first updates
	}
	s.Sigmas = make([]float32, n+1)
	s.Timesteps = make([]int64, n)
	for i, v := range sig {
		s.Sigmas[i] = float32(v)
		s.Timesteps[i] = int64(v * T)
	}
	s.step, s.lowerOrderNums, s.thisOrder = 0, 0, 0
	s.outputs = make([]*tensor.Tensor, s.SolverOrder)
	s.last, s.lastIsInput = nil, false
}

// lambda is log(alpha) − log(sigma) with alpha = 1 − sigma, in F32.
func flowLambda(sigma float32) float32 {
	return float32(math.Log(float64(1-sigma))) - float32(math.Log(float64(sigma)))
}

// bhCoeffs is the shared part of the UniP / UniC updates between sigma s0
// and t: h·phi_1, B(h), and the R matrix rows / b vector over rks.
func (s *FlowUniPC) bhCoeffs(h float32, rks []float32) (hPhi1, bh float32, R [][]float32, b []float32) {
	hh := -h // predict_x0
	hPhi1 = float32(math.Expm1(float64(hh)))
	hPhiK := hPhi1/hh - 1
	fact := float32(1)
	if s.SolverType == "bh1" {
		bh = hh
	} else {
		bh = float32(math.Expm1(float64(hh)))
	}
	for i := 1; i <= len(rks); i++ {
		row := make([]float32, len(rks))
		for j, r := range rks {
			row[j] = float32(math.Pow(float64(r), float64(i-1)))
		}
		R = append(R, row)
		b = append(b, hPhiK*fact/bh)
		fact *= float32(i + 1)
		hPhiK = hPhiK/hh - 1/fact
	}
	return
}

// solve is a small Gaussian elimination with partial pivoting (F32, as
// torch.linalg.solve on the F32 rows).
func solve(R [][]float32, b []float32) []float32 {
	n := len(b)
	a := make([][]float32, n)
	for i := range a {
		a[i] = append(slices.Clone(R[i][:n]), b[i])
	}
	for c := range n {
		p := c
		for r := c + 1; r < n; r++ {
			if abs32(a[r][c]) > abs32(a[p][c]) {
				p = r
			}
		}
		a[c], a[p] = a[p], a[c]
		for r := c + 1; r < n; r++ {
			f := a[r][c] / a[c][c]
			for k := c; k <= n; k++ {
				a[r][k] -= f * a[c][k]
			}
		}
	}
	x := make([]float32, n)
	for i := n - 1; i >= 0; i-- {
		v := a[i][n]
		for k := i + 1; k < n; k++ {
			v -= a[i][k] * x[k]
		}
		x[i] = v / a[i][i]
	}
	return x
}

func abs32(v float32) float32 { return float32(math.Abs(float64(v))) }

// axpy returns x + c·y.
func axpy(x *tensor.Tensor, c float32, y *tensor.Tensor) (*tensor.Tensor, error) {
	cy, err := ops.Affine(y, float64(c), 0)
	if err != nil {
		return nil, err
	}
	return ops.Add(x, cy)
}

// update is x_t = (σ_t/σ_s0)·x − α_t·hφ₁·m0 − α_t·B(h)·(Σ ρ_k·D1_k [+ ρ_last·(model_t − m0)]),
// the common form of UniP (modelT nil) and UniC; si are the sigma indices
// of the older outputs m_i = outputs[len−1−i] (i ≥ 1).
func (s *FlowUniPC) update(x *tensor.Tensor, sigT, sigS0 float32, si []int, order int, modelT *tensor.Tensor) (*tensor.Tensor, error) {
	k := len(s.outputs)
	m0 := s.outputs[k-1]
	lS0 := flowLambda(sigS0)
	h := flowLambda(sigT) - lS0
	alphaT := 1 - sigT
	var rks []float32
	var d1s []*tensor.Tensor
	for i := 1; i < order; i++ {
		rk := (flowLambda(s.Sigmas[si[i-1]]) - lS0) / h
		rks = append(rks, rk)
		d, err := ops.Sub(s.outputs[k-1-i], m0)
		if err != nil {
			return nil, err
		}
		if d, err = ops.Affine(d, float64(1/rk), 0); err != nil {
			return nil, err
		}
		d1s = append(d1s, d)
	}
	rks = append(rks, 1)
	hPhi1, bh, R, b := s.bhCoeffs(h, rks)
	var rhos []float32
	switch {
	case modelT == nil && order == 2:
		rhos = []float32{0.5}
	case modelT == nil && order > 2:
		rhos = solve(R[:order-1], b[:order-1])
	case modelT != nil && order == 1:
		rhos = []float32{0.5}
	case modelT != nil:
		rhos = solve(R, b)
	}
	xt, err := ops.Affine(x, float64(sigT/sigS0), 0)
	if err != nil {
		return nil, err
	}
	if xt, err = axpy(xt, -(alphaT * hPhi1), m0); err != nil {
		return nil, err
	}
	var res *tensor.Tensor
	for j, d := range d1s {
		if res == nil {
			if res, err = ops.Affine(d, float64(rhos[j]), 0); err != nil {
				return nil, err
			}
		} else if res, err = axpy(res, rhos[j], d); err != nil {
			return nil, err
		}
	}
	if modelT != nil {
		dt, err := ops.Sub(modelT, m0)
		if err != nil {
			return nil, err
		}
		c := rhos[len(rhos)-1]
		if res == nil {
			if res, err = ops.Affine(dt, float64(c), 0); err != nil {
				return nil, err
			}
		} else if res, err = axpy(res, c, dt); err != nil {
			return nil, err
		}
	}
	if res == nil {
		return xt, nil
	}
	return axpy(xt, -(alphaT * bh), res)
}

// Step advances sample by one step given the model's flow prediction at
// Timesteps[i] (i counts the calls since SetTimesteps) and returns the
// sample at the next sigma.
func (s *FlowUniPC) Step(modelOutput, sample *tensor.Tensor) (*tensor.Tensor, error) {
	i := s.step
	if s.Sigmas == nil || i >= len(s.Timesteps) {
		return nil, fmt.Errorf("FlowUniPC: step %d outside the %d-step schedule (call SetTimesteps)", i, len(s.Timesteps))
	}
	m, err := axpy(sample, -s.Sigmas[i], modelOutput) // x0 = sample − σ·v
	if err != nil {
		return nil, err
	}
	if s.AliasLast && s.lastIsInput {
		s.last = sample
	}
	s.lastIsInput = true
	if i > 0 && s.last != nil && !slices.Contains(s.DisableCorrector, i-1) {
		s.lastIsInput = false
		si := make([]int, 0, s.thisOrder)
		for j := 1; j < s.thisOrder; j++ {
			si = append(si, i-(j+1))
		}
		if sample, err = s.update(s.last, s.Sigmas[i], s.Sigmas[i-1], si, s.thisOrder, m); err != nil {
			return nil, err
		}
	}
	copy(s.outputs, s.outputs[1:])
	s.outputs[len(s.outputs)-1] = m
	order := s.SolverOrder
	if s.LowerOrderFinal {
		order = min(order, len(s.Timesteps)-i)
	}
	s.thisOrder = min(order, s.lowerOrderNums+1)
	s.last = sample
	si := make([]int, 0, s.thisOrder)
	for j := 1; j < s.thisOrder; j++ {
		si = append(si, i-j)
	}
	prev, err := s.update(sample, s.Sigmas[i+1], s.Sigmas[i], si, s.thisOrder, nil)
	if err != nil {
		return nil, err
	}
	if s.lowerOrderNums < s.SolverOrder {
		s.lowerOrderNums++
	}
	s.step++
	return prev, nil
}

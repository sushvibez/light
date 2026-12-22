package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// ootdUniPC is diffusers' (0.24) UniPCMultistepScheduler as OOTDiffusion
// builds it, UniPCMultistepScheduler.from_config of its
// DPMSolverMultistepScheduler config: SD 1.5's scaled-linear betas,
// epsilon prediction, predict_x0, solver order 2, bh2 (the config's
// "midpoint" maps to it), lower_order_final and Karras sigmas. With Karras
// sigmas the schedule ends on sigma_min repeated, not 0: the last step's
// predictor is the identity, so the final latents keep sigma_min's noise
// (diffusers does the same).
type ootdUniPC struct {
	Timesteps []int64   // n, from the Karras sigmas (rounded)
	Sigmas    []float64 // n + 1, sqrt((1 - ᾱ) / ᾱ); the last repeats sigma_min

	step, lowerOrderNums, thisOrder int
	outputs                         [2]*tensor.Tensor // x0 predictions, oldest first
	last                            *tensor.Tensor    // the sample before the last predictor
}

// newOOTDUniPC sets the n-step schedule (set_timesteps with
// use_karras_sigmas).
func newOOTDUniPC(n int) (*ootdUniPC, error) {
	if n < 1 {
		return nil, fmt.Errorf("ootd: %d steps", n)
	}
	// The training schedule in diffusers' precision: torch.linspace of the
	// sqrt betas in F32 (from both ends, as ATen's kernel does), squared
	// in F32, cumprod accumulated in F64 and stored as F32, the sigmas and
	// their logs in F32. In F64 sigma_min comes out 1.3e-5 lower.
	const train = 1000
	sb0, sb1 := float32(math.Sqrt(0.00085)), float32(math.Sqrt(0.012))
	step := (sb1 - sb0) / float32(train-1)
	sig := make([]float64, train)
	logs := make([]float64, train)
	cum := 1.0
	for i := range train {
		var s float32
		if i < train/2 {
			s = sb0 + float32(step*float32(i))
		} else {
			s = sb1 - float32(step*float32(train-1-i))
		}
		cum *= float64(1 - float32(s*s))
		ac := float32(cum)
		sg := float32(math.Sqrt(float64((1 - ac) / ac)))
		sig[i] = float64(sg)
		logs[i] = float64(float32(math.Log(float64(sg))))
	}
	const rho = 7.0
	minInv, maxInv := math.Pow(sig[0], 1/rho), math.Pow(sig[train-1], 1/rho)
	s := &ootdUniPC{}
	for i := range n {
		ramp := 0.0
		if n > 1 {
			ramp = float64(i) / float64(n-1)
		}
		sigma := math.Pow(maxInv+ramp*(minInv-maxInv), rho)
		s.Timesteps = append(s.Timesteps, int64(math.RoundToEven(sigmaToT(sigma, logs))))
		s.Sigmas = append(s.Sigmas, float64(float32(sigma))) // diffusers keeps them as F32
	}
	s.Sigmas = append(s.Sigmas, s.Sigmas[n-1])
	return s, nil
}

// sigmaToT is _sigma_to_t: the fractional training timestep whose log
// sigma interpolates log(sigma) linearly.
func sigmaToT(sigma float64, logs []float64) float64 {
	ls := math.Log(math.Max(sigma, 1e-10))
	low := 0
	for i, l := range logs { // the last index with log_sigmas <= log(sigma)
		if ls-l >= 0 {
			low = i
		}
	}
	low = min(low, len(logs)-2)
	w := (logs[low] - ls) / (logs[low] - logs[low+1])
	w = math.Max(0, math.Min(1, w))
	return (1-w)*float64(low) + w*float64(low+1)
}

// alphaSigma is _sigma_to_alpha_sigma_t: the VP coefficients of sigma.
func alphaSigma(sigma float64) (alpha, sig float64) {
	alpha = 1 / math.Sqrt(sigma*sigma+1)
	return alpha, sigma * alpha
}

func ootdLambda(sigma float64) float64 {
	a, s := alphaSigma(sigma)
	return math.Log(a) - math.Log(s)
}

// ootdAxpy returns a·x + c·y.
func ootdAxpy(a float64, x *tensor.Tensor, c float64, y *tensor.Tensor) (*tensor.Tensor, error) {
	ax, err := ops.Affine(x, a, 0)
	if err != nil {
		return nil, err
	}
	cy, err := ops.Affine(y, c, 0)
	if err != nil {
		return nil, err
	}
	return ops.Add(ax, cy)
}

// update is UniP (modelT nil) or UniC from sigma index s0 to t:
// x_t = (σ_t/σ_s0)·x − α_t·hφ₁·m0 − α_t·B(h)·(Σ ρ_k·D1_k [+ ρ_last·(model_t − m0)]),
// with the VP α, σ of each sigma; si are the sigma indices of the older
// outputs m_i = outputs[len−1−i].
func (s *ootdUniPC) update(x *tensor.Tensor, t, s0 int, si []int, order int, modelT *tensor.Tensor) (*tensor.Tensor, error) {
	k := len(s.outputs)
	m0 := s.outputs[k-1]
	alphaT, sigmaT := alphaSigma(s.Sigmas[t])
	_, sigmaS0 := alphaSigma(s.Sigmas[s0])
	lS0 := ootdLambda(s.Sigmas[s0])
	h := ootdLambda(s.Sigmas[t]) - lS0
	var rks []float64
	var d1s []*tensor.Tensor
	for i := 1; i < order; i++ {
		rk := (ootdLambda(s.Sigmas[si[i-1]]) - lS0) / h
		rks = append(rks, rk)
		d, err := ops.Sub(s.outputs[k-1-i], m0)
		if err != nil {
			return nil, err
		}
		if d, err = ops.Affine(d, 1/rk, 0); err != nil {
			return nil, err
		}
		d1s = append(d1s, d)
	}
	rks = append(rks, 1)
	hh := -h
	hPhi1 := math.Expm1(hh)
	hPhiK := hPhi1/hh - 1
	bh := math.Expm1(hh) // bh2
	fact := 1.0
	var R [][]float32
	var b []float32
	for i := 1; i <= order; i++ {
		row := make([]float32, len(rks))
		for j, r := range rks {
			row[j] = float32(math.Pow(r, float64(i-1)))
		}
		R = append(R, row)
		b = append(b, float32(hPhiK*fact/bh))
		fact *= float64(i + 1)
		hPhiK = hPhiK/hh - 1/fact
	}
	var rhos []float32
	switch {
	case modelT == nil && order == 2:
		rhos = []float32{0.5}
	case modelT == nil && order > 2:
		rhos = ootdSolve(R[:order-1], b[:order-1])
	case modelT != nil && order == 1:
		rhos = []float32{0.5}
	case modelT != nil:
		rhos = ootdSolve(R, b)
	}
	xt, err := ootdAxpy(sigmaT/sigmaS0, x, -alphaT*hPhi1, m0)
	if err != nil {
		return nil, err
	}
	var res *tensor.Tensor
	add := func(c float64, d *tensor.Tensor) error {
		var err error
		if res == nil {
			res, err = ops.Affine(d, c, 0)
		} else {
			res, err = ootdAxpy(1, res, c, d)
		}
		return err
	}
	for j, d := range d1s {
		if err := add(float64(rhos[j]), d); err != nil {
			return nil, err
		}
	}
	if modelT != nil {
		dt, err := ops.Sub(modelT, m0)
		if err != nil {
			return nil, err
		}
		if err := add(float64(rhos[len(rhos)-1]), dt); err != nil {
			return nil, err
		}
	}
	if res == nil {
		return xt, nil
	}
	return ootdAxpy(1, xt, -alphaT*bh, res)
}

// ootdSolve is torch.linalg.solve on the small F32 system (Gaussian
// elimination with partial pivoting).
func ootdSolve(R [][]float32, b []float32) []float32 {
	n := len(b)
	a := make([][]float32, n)
	for i := range a {
		a[i] = append(append([]float32(nil), R[i][:n]...), b[i])
	}
	for c := range n {
		p := c
		for r := c + 1; r < n; r++ {
			if math.Abs(float64(a[r][c])) > math.Abs(float64(a[p][c])) {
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

// Step advances sample given the model's noise prediction eps at
// Timesteps[i] (i counts the calls) and returns the sample at the next
// sigma.
func (s *ootdUniPC) Step(eps, sample *tensor.Tensor) (*tensor.Tensor, error) {
	i := s.step
	if i >= len(s.Timesteps) {
		return nil, fmt.Errorf("ootd: step %d outside the %d-step schedule", i, len(s.Timesteps))
	}
	alpha, sigma := alphaSigma(s.Sigmas[i])
	m, err := ootdAxpy(1/alpha, sample, -sigma/alpha, eps) // x0 = (sample − σ_t·ε) / α_t
	if err != nil {
		return nil, err
	}
	if i > 0 && s.last != nil {
		var si []int
		for j := 1; j < s.thisOrder; j++ {
			si = append(si, i-(j+1))
		}
		if sample, err = s.update(s.last, i, i-1, si, s.thisOrder, m); err != nil {
			return nil, err
		}
	}
	s.outputs[0], s.outputs[1] = s.outputs[1], m
	order := min(2, len(s.Timesteps)-i)
	s.thisOrder = min(order, s.lowerOrderNums+1)
	s.last = sample
	var si []int
	for j := 1; j < s.thisOrder; j++ {
		si = append(si, i-j)
	}
	prev, err := s.update(sample, i+1, i, si, s.thisOrder, nil)
	if err != nil {
		return nil, err
	}
	if s.lowerOrderNums < 2 {
		s.lowerOrderNums++
	}
	s.step++
	return prev, nil
}

// AddNoise is add_noise at sigma index i: α·x + σ·noise (VP).
func (s *ootdUniPC) AddNoise(x, noise *tensor.Tensor, i int) (*tensor.Tensor, error) {
	a, sg := alphaSigma(s.Sigmas[i])
	return ootdAxpy(a, x, sg, noise)
}

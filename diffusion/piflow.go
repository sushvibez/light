package diffusion

import (
	"fmt"
	"math"
)

// PiFlow is diffusers' PiflowScheduler (π-Flow distilled sampling, used by
// Kandinsky 6's distilled models): each step's model output carries NGrid
// x0 predictions per latent channel, read as a policy over the step's time
// segment (linear interpolation between grid points), and the step
// integrates that policy with many small Euler substeps; no extra model
// calls. Times: raw t on [0, 1], sigma = shift·t / (1 + (shift−1)·t). F32
// arithmetic in diffusers' order.
type PiFlow struct {
	Shift     float32
	NGrid     int
	Eps       float32
	Substeps  int
	Raw       []float32 // per step
	Sigmas    []float32 // per step, then 0
	Timesteps []float32 // sigma · 1000
}

// NewPiFlow is the schedule for steps model calls with the released config
// (shift 5, 10 grid points, eps 1e-6, final step half size, 128 substeps).
func NewPiFlow(steps int) (*PiFlow, error) {
	return NewPiFlowWith(steps, 5, 10, 1e-6, 0.5, 128)
}

// NewPiFlowWith takes the scheduler config's values.
func NewPiFlowWith(steps int, shift float32, nGrid int, eps, finalScale float32, substeps int) (*PiFlow, error) {
	if steps < 1 || nGrid < 1 {
		return nil, fmt.Errorf("piflow: %d steps, %d grid points", steps, nGrid)
	}
	p := &PiFlow{Shift: shift, NGrid: nGrid, Eps: eps, Substeps: substeps}
	seg := 1 / (float32(steps) - (1 - finalScale))
	for i := range steps {
		r := 1 - float32(float32(i)*seg)
		s := p.shift(r)
		p.Raw = append(p.Raw, r)
		p.Sigmas = append(p.Sigmas, s)
		p.Timesteps = append(p.Timesteps, s*1000)
	}
	p.Sigmas = append(p.Sigmas, 0)
	return p, nil
}

// The float32() around products in this file keep arm64 from fusing them
// into FMAs, so every platform rounds as PyTorch does.

func (p *PiFlow) shift(t float32) float32 { return p.Shift * t / (1 + float32((p.Shift-1)*t)) }

func (p *PiFlow) unwarp(s float32) float32 { return s / (p.Shift + float32((1-p.Shift)*s)) }

// Step advances x (tokens × chans, F32, in place) by step i given the
// model output u (tokens × NGrid × chans: per token, NGrid groups).
func (p *PiFlow) Step(u, x []float32, chans, i int) error {
	G := p.NGrid
	if chans < 1 || len(x)%chans != 0 || len(u) != G*len(x) {
		return fmt.Errorf("piflow: output of %d values for a sample of %d (grid %d, %d channels)", len(u), len(x), G, chans)
	}
	if i < 0 || i >= len(p.Raw) {
		return fmt.Errorf("piflow: step %d of %d", i, len(p.Raw))
	}
	rawSrc := p.Raw[i]
	rawDst := p.Eps
	if i+1 < len(p.Raw) {
		rawDst = p.Raw[i+1]
	}
	sigSrc := p.Sigmas[i]
	// DXPolicy over the segment.
	segment := rawSrc - rawDst
	rtSrc := p.unwarp(sigSrc)
	rtDst := max(rtSrc-segment, 0)
	segSize := max(rtSrc-rtDst, p.Eps)
	// x0 grid: x_src − sigma_src · u_k, laid out like u.
	tokens := len(x) / chans
	x0 := make([]float32, len(u))
	for t := range tokens {
		for k := range G {
			for c := range chans {
				j := (t*G+k)*chans + c
				x0[j] = x[t*chans+c] - float32(sigSrc*u[j])
			}
		}
	}
	// Rollout from rawSrc to rawDst.
	delta := rawSrc - rawDst
	ns := int(math.RoundToEven(float64(delta * float32(p.Substeps))))
	ns = max(ns, 1)
	step := delta / float32(ns)
	raw, sigma := rawSrc, sigSrc
	for range ns {
		rt := p.unwarp(sigma)
		tt := (rt - rtDst) / segSize
		tt = float32(min(max(tt, 0), 1) * float32(G-1))
		k0 := 0
		if G >= 2 {
			k0 = min(max(int(math.Floor(float64(tt))), 0), G-2)
		}
		w0, w1 := float32(k0+1)-tt, tt-float32(k0)
		denom := max(sigma, p.Eps)
		rawM := max(raw-step, 0)
		sigM := p.shift(rawM)
		ds := sigM - sigma
		for t := range tokens {
			b := t * G * chans
			for c := range chans {
				var xv float32
				if G < 2 {
					xv = x0[b+c]
				} else {
					xv = float32(w0*x0[b+k0*chans+c]) + float32(w1*x0[b+(k0+1)*chans+c])
				}
				xi := t*chans + c
				vel := (x[xi] - xv) / denom
				x[xi] += float32(vel * ds)
			}
		}
		raw, sigma = rawM, sigM
	}
	return nil
}

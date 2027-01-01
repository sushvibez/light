//go:build darwin && arm64 && !nometal

package metal_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Parity of the Mamba-2 conv and scan (mamba2.go) against the CPU kernels:
// the outputs and the final states, with the sequence in one piece, cut
// unevenly, and as a prefill then one-token steps that update the states in
// place (as a decode step does), from a given state and from none. Each
// Metal run must take no CPU fallback.

type m2Case struct {
	m       ops.Mamba2
	K, B, T int
}

var m2Cases = []m2Case{
	{ops.Mamba2{Heads: 6, HeadDim: 12, Groups: 3, State: 10}, 4, 1, 45}, // the tiny Nemotron-H's mixer
	{ops.Mamba2{Heads: 6, HeadDim: 12, Groups: 3, State: 10}, 4, 2, 37},
	{ops.Mamba2{Heads: 4, HeadDim: 8, Groups: 4, State: 16}, 4, 1, 131}, // conv: three 64-token segments
	{ops.Mamba2{Heads: 2, HeadDim: 5, Groups: 1, State: 3}, 3, 1, 9},
	{ops.Mamba2{Heads: 3, HeadDim: 40, Groups: 1, State: 128}, 5, 2, 20},
	{ops.Mamba2{Heads: 128, HeadDim: 80, Groups: 8, State: 128}, 4, 1, 17}, // Nemotron Nano 9B v2
}

// m2Schedules are the ways a case's T tokens are fed: name, piece lengths,
// whether one-token pieces update the state in place, whether to start
// from no state (zeros).
func m2Schedules(T int) []struct {
	name    string
	pieces  []int
	inPlace bool
	zero    bool
} {
	return []struct {
		name    string
		pieces  []int
		inPlace bool
		zero    bool
	}{
		{"whole", []int{T}, false, false},
		{"whole from zeros", []int{T}, false, true},
		{"uneven", []int{1, T / 3, T - 1 - T/3}, false, false},
		{"prefill then steps", []int{T - 3, 1, 1, 1}, false, false},
		{"prefill then in-place steps", []int{T - 3, 1, 1, 1}, true, false},
		{"in-place steps from zeros", []int{T - 3, 1, 1, 1}, true, true},
	}
}

func m2Vec(r *rand.Rand, n int, center, spread float64) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(center + spread*(2*r.Float64()-1))
	}
	return v
}

// m2Feed runs step over the pieces of seq (cut along dim 1), carrying the
// state (a copy of st, or nil for zeros), and returns the concatenated
// outputs and the final state on the CPU.
func m2Feed(t *testing.T, seqs []*tensor.Tensor, st *tensor.Tensor, pieces []int, inPlace bool,
	step func(parts []*tensor.Tensor, state *tensor.Tensor, inPlace bool) (*tensor.Tensor, *tensor.Tensor, error)) (out, fin []float32) {
	t.Helper()
	var state *tensor.Tensor
	var err error
	if st != nil {
		if state, err = ops.Affine(st, 1, 0); err != nil { // a copy: the in-place steps write over it
			t.Fatal(err)
		}
	}
	var outs []*tensor.Tensor
	off := 0
	for _, n := range pieces {
		parts := make([]*tensor.Tensor, len(seqs))
		for i, s := range seqs {
			if parts[i], err = s.Narrow(1, off, n); err != nil {
				t.Fatal(err)
			}
		}
		o, f, err := step(parts, state, inPlace && n == 1)
		if err != nil {
			t.Fatal(err)
		}
		if inPlace && n == 1 && state != nil && f != state {
			t.Fatalf("an in-place step returned a new state")
		}
		outs = append(outs, o)
		state = f
		off += n
	}
	cat, err := ops.Concat(outs, 1)
	if err != nil {
		t.Fatal(err)
	}
	return toCPUF32(t, cat), toCPUF32(t, state)
}

// m2Parity runs feed on the CPU and on Metal and compares outputs and states
// with outCmp and stCmp.
func m2Parity(t *testing.T, name string, outCmp, stCmp func(t *testing.T, name string, want, got []float32),
	feed func(dev device.Device) (out, fin []float32)) {
	t.Helper()
	g := metalOrSkip(t)
	wantO, wantS := feed(device.CPU())
	registry.FallbackCounts(device.KindMetal, true)
	gotO, gotS := feed(g)
	if fb := registry.FallbackCounts(device.KindMetal, true); len(fb) > 0 {
		t.Errorf("%s: %s", name, devtest.FallbackSummary(fb))
	}
	outCmp(t, name+" out", wantO, gotO)
	stCmp(t, name+" state", wantS, gotS)
}

// assertScaled fails when the largest difference exceeds tol times the
// largest |want| (ops' TestMamba2 measure: a y_t is a sum of N products
// that can cancel, so a per-value bar would measure the cancellation).
func assertScaled(t *testing.T, name string, want, got []float32, tol float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: length CPU=%d Metal=%d", name, len(want), len(got))
	}
	worst, size, at := 0.0, 0.0, 0
	for i := range want {
		size = max(size, math.Abs(float64(want[i])))
		if d := math.Abs(float64(got[i]) - float64(want[i])); !(d <= worst) {
			worst, at = d, i
		}
	}
	if !(worst <= tol*size) {
		t.Errorf("%s: Metal %v at %d, CPU %v: difference %g over %g x size %g", name, got[at], at, want[at], worst, tol, size)
	}
	t.Logf("%s: Metal vs CPU max diff %.3g (%.3g of size %.3g)", name, worst, worst/max(size, 1e-30), size)
}

func TestMamba2ConvParity(t *testing.T) {
	cpu := device.CPU()
	for ci, c := range m2Cases {
		m, K, B, T := c.m, c.K, c.B, c.T
		C, W := m.ConvDim(), m.Width()
		r := rand.New(rand.NewPCG(uint64(ci)+1, 7))
		proj := make([]float32, B*T*W)
		for i := range proj {
			proj[i] = float32(1.5 * r.NormFloat64())
		}
		pT := mustNew(t, proj, []int{B, T, W}, cpu)
		wT := mustNew(t, m2Vec(r, C*K, 0, 0.8), []int{C, K}, cpu)
		bT := mustNew(t, m2Vec(r, C, 0, 0.1), []int{C}, cpu)
		sT := mustNew(t, m2Vec(r, B*C*(K-1), 0, 1.5), []int{B, C, K - 1}, cpu)
		for _, s := range m2Schedules(T) {
			name := fmt.Sprintf("%v K%d B%d T%d %s", m, K, B, T, s.name)
			t.Run(name, func(t *testing.T) {
				// The output is a K-term sum and a SiLU (exp's rounding),
				// as the other convs' bar; the state is copied inputs, bit
				// for bit.
				outCmp := func(t *testing.T, name string, want, got []float32) {
					t.Helper()
					assertClose(t, name, want, got, 1e-5)
				}
				stCmp := func(t *testing.T, name string, want, got []float32) { t.Helper(); assertClose(t, name, want, got, 0) }
				m2Parity(t, name, outCmp, stCmp, func(dev device.Device) ([]float32, []float32) {
					var st *tensor.Tensor
					if !s.zero {
						st = toGPU(t, sT, dev)
					}
					w, b := toGPU(t, wT, dev), toGPU(t, bT, dev)
					return m2Feed(t, []*tensor.Tensor{toGPU(t, pT, dev)}, st, s.pieces, s.inPlace,
						func(parts []*tensor.Tensor, state *tensor.Tensor, inPlace bool) (*tensor.Tensor, *tensor.Tensor, error) {
							return m.Conv(parts[0], w, b, state, inPlace)
						})
				})
			})
		}
	}
}

func TestMamba2ScanParity(t *testing.T) {
	cpu := device.CPU()
	for ci, c := range m2Cases {
		m, B, T := c.m, c.B, c.T
		H, P, N, C, W := m.Heads, m.HeadDim, m.State, m.ConvDim(), m.Width()
		r := rand.New(rand.NewPCG(uint64(ci)+11, 13))
		proj := make([]float32, B*T*W)
		for i := range proj {
			proj[i] = float32(1.5 * r.NormFloat64())
		}
		pT := mustNew(t, proj, []int{B, T, W}, cpu)
		// xbc as a SiLU output; dt_bias, neg_a and d in the checkpoints' ranges.
		xT := mustNew(t, m2Vec(r, B*T*C, 0.6, 1.4), []int{B, T, C}, cpu)
		dbT := mustNew(t, m2Vec(r, H, -3, 3), []int{H}, cpu)
		aT := mustNew(t, m2Vec(r, H, -8.5, 7.5), []int{H}, cpu)
		dT := mustNew(t, m2Vec(r, H, 1, 0.5), []int{H}, cpu)
		sT := mustNew(t, m2Vec(r, B*H*P*N, 0, 1), []int{B, H, P, N}, cpu)
		for _, s := range m2Schedules(T) {
			name := fmt.Sprintf("%v B%d T%d %s", m, B, T, s.name)
			t.Run(name, func(t *testing.T) {
				// F32 sums of N products in another order than the CPU's
				// vector dot, exp / log to a few ulps (an emulation of the
				// kernel on these cases: up to 2.3e-7 of size).
				cmp := func(t *testing.T, name string, want, got []float32) {
					t.Helper()
					assertScaled(t, name, want, got, 2e-6)
				}
				m2Parity(t, name, cmp, cmp, func(dev device.Device) ([]float32, []float32) {
					var st *tensor.Tensor
					if !s.zero {
						st = toGPU(t, sT, dev)
					}
					db, a, d := toGPU(t, dbT, dev), toGPU(t, aT, dev), toGPU(t, dT, dev)
					return m2Feed(t, []*tensor.Tensor{toGPU(t, xT, dev), toGPU(t, pT, dev)}, st, s.pieces, s.inPlace,
						func(parts []*tensor.Tensor, state *tensor.Tensor, inPlace bool) (*tensor.Tensor, *tensor.Tensor, error) {
							return m.Scan(parts[0], parts[1], db, a, d, state, inPlace)
						})
				})
			})
		}
	}
}

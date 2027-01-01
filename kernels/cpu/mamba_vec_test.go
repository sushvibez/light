package cpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// The four-channel vector scan gives the scalar scan's bits (outputs and
// final state), steps past decayExp's polynomial range included. On arm64
// both sides are the fused forms (mambaStep4NEON against the compiled
// scalar loop).
func TestMambaScan4MatchesScalar(t *testing.T) {
	if !mambaStep4OK {
		t.Skip("needs AVX2 or NEON")
	}
	rng := rand.New(rand.NewPCG(13, 14))
	const B, T, E, R, N = 2, 23, 12, 3, 16
	mk := func(scale float64, dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		x, err := tensor.New(v, dims, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	x, dt, xdbc, proj := mk(1, B, T, E), mk(1, B, T, E), mk(1, B, T, R+2*N), mk(1, B, T, 2*E)
	coef, state := mk(1, E, N+2), mk(0.5, B, E, N)
	c := tensor.MustSlice[float32](coef)
	for e := range E {
		for n := range N {
			c[e*(N+2)+n] = -float32(math.Exp(rng.NormFloat64())) // negA
		}
	}
	c[5*(N+2)+3] = -900                       // a·dt below -700 for that group
	tensor.MustSlice[float32](dt)[7*E+9] = 40 // dt 40: past -700 with negA = -20
	c[9*(N+2)+2] = -20
	c[2*(N+2)+1] = 0.25 // a positive a: that group scalar
	run := func(vec bool) ([]float32, []float32) {
		old := mambaVec
		mambaVec = vec
		defer func() { mambaVec = old }()
		y, _ := tensor.Empty(x.DType(), []int{B, T, E}, device.CPU())
		fin, _ := tensor.Empty(x.DType(), []int{B, E, N}, device.CPU())
		if err := mambaScan(&registry.Context{Inputs: []*tensor.Tensor{x, dt, xdbc, proj, coef, state, fin}, Output: y,
			Attrs: map[string]any{"rank": R, "state": N}}); err != nil {
			t.Fatal(err)
		}
		return append([]float32(nil), tensor.MustSlice[float32](y)...), append([]float32(nil), tensor.MustSlice[float32](fin)...)
	}
	wy, wf := run(false)
	gy, gf := run(true)
	for name, p := range map[string][2][]float32{"y": {gy, wy}, "final": {gf, wf}} {
		for i := range p[1] {
			if math.Float32bits(p[0][i]) != math.Float32bits(p[1][i]) {
				t.Fatalf("%s[%d]: vector %g, scalar %g", name, i, p[0][i], p[1][i])
			}
		}
	}
}

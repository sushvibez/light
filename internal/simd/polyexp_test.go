package simd

import (
	"math"
	"math/rand"
	"testing"
)

func TestSwooshMatchesScalar(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	x := make([]float32, 4099)
	for i := range x {
		switch i % 4 {
		case 0:
			x[i] = float32(r.NormFloat64() * 3)
		case 1:
			x[i] = float32(r.NormFloat64() * 40)
		case 2:
			x[i] = float32(r.Float64()*400 - 200)
		default:
			x[i] = float32(r.NormFloat64() * 1e-3)
		}
	}
	x[0], x[1], x[2] = 0, float32(math.Copysign(0, -1)), 1
	for _, sc := range [][2]float32{{4, 0.035}, {1, 0.3132617}} {
		y := append([]float32(nil), x...)
		Swoosh(y, sc[0], sc[1])
		for i, v := range x {
			want := SoftplusPoly(v-sc[0]) - 0.08*v - sc[1]
			ref := float32(math.Log1p(math.Exp(-math.Abs(float64(v-sc[0])))) + math.Max(float64(v-sc[0]), 0) - 0.08*float64(v) - float64(sc[1]))
			if y[i] != want {
				t.Fatalf("x %g (shift %g): kernel %g, scalar %g", v, sc[0], y[i], want)
			}
			if d := math.Abs(float64(want - ref)); d > 1e-4*math.Max(1, math.Abs(float64(ref))) {
				t.Fatalf("x %g (shift %g): %g, exact %g", v, sc[0], want, ref)
			}
		}
	}
}

func TestMulAddMatchesLoop(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	for _, n := range []int{1, 7, 8, 9, 31, 32, 33, 128, 517} {
		a, b, d := make([]float32, n), make([]float32, n), make([]float32, n)
		for i := range a {
			a[i], b[i], d[i] = float32(r.NormFloat64()), float32(r.NormFloat64()), float32(r.NormFloat64())
		}
		want := append([]float32(nil), d...)
		for i := range want {
			want[i] += a[i] * b[i]
		}
		MulAdd(d, a, b)
		for i := range d {
			if d[i] != want[i] {
				t.Fatalf("n %d, i %d: %g, loop %g", n, i, d[i], want[i])
			}
		}
	}
}

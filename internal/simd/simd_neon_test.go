package simd

import (
	"math"
	"math/rand/v2"
	"testing"
)

// The NEON kernels (on arm64; elsewhere their Go models, which checks the
// Go glue and the orders) against the pure-Go forms, bit for bit. arm64's
// Go compiler fuses s += a*b into FMADD (one rounding, as FMLA), so the Go
// forms round as the assembly should; a mismatch prints the first
// differing element with both bit patterns.

func neonRand(rng *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(rng.NormFloat64())
	}
	return s
}

func bitsEq(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }

func TestNEONDotMatchesGo(t *testing.T) {
	t.Logf("NEON assembly: %v", useNEON)
	rng := rand.New(rand.NewPCG(11, 12))
	for n := 1; n < 300; n++ {
		a, b := neonRand(rng, n), neonRand(rng, n)
		got := dotNEON(&a[0], &b[0], n)
		if want := dotNEONGo(a, b); !bitsEq(got, want) {
			t.Fatalf("n=%d: dotNEON %g (%#08x), Go model %g (%#08x)", n, got, math.Float32bits(got), want, math.Float32bits(want))
		}
		if n < 32 {
			if want := dotGo(a, b); !bitsEq(got, want) {
				t.Fatalf("n=%d (< 32): dotNEON %g (%#08x), dotGo %g (%#08x)", n, got, math.Float32bits(got), want, math.Float32bits(want))
			}
		}
	}
}

func TestNEONAxpyMatchesGo(t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 14))
	for n := 1; n < 100; n++ {
		x, y := neonRand(rng, n+2), neonRand(rng, n+2)
		want := append([]float32(nil), y...)
		axpyGo(-1.3, x[:n], want)
		axpyNEON(-1.3, &x[0], &y[0], n)
		for i := range y {
			if !bitsEq(y[i], want[i]) {
				t.Fatalf("n=%d [%d]: axpyNEON %g (%#08x), axpyGo %g (%#08x)", n, i, y[i], math.Float32bits(y[i]), want[i], math.Float32bits(want[i]))
			}
		}
	}
}

// Every matTBNEON output (4 × 4 tiles, edge rows and columns, k % 4
// tails, k < 4, padded strides) has dotGo's bits: the generic MatTB's.
func TestNEONMatTBMatchesGo(t *testing.T) {
	rng := rand.New(rand.NewPCG(15, 16))
	for _, sh := range [][3]int{{1, 1, 1}, {1, 1, 3}, {1, 1, 4}, {4, 4, 4}, {5, 6, 7}, {3, 2, 9}, {9, 7, 64}, {8, 5, 33}, {13, 11, 896}, {2, 9, 130}, {7, 3, 2}, {6, 10, 0}} {
		m, n, k := sh[0], sh[1], sh[2]
		lda, ldw, ldo := k+5, k+3, n+2
		a, w := neonRand(rng, m*lda), neonRand(rng, n*ldw)
		out := make([]float32, m*ldo)
		for i := range out {
			out[i] = 7
		}
		matTBNEON(a, lda, w, ldw, out, ldo, m, n, k)
		for i := range m {
			for j := range ldo {
				got := out[i*ldo+j]
				if j >= n {
					if got != 7 {
						t.Fatalf("%v: wrote padding [%d,%d]", sh, i, j)
					}
					continue
				}
				want := dotGo(a[i*lda:i*lda+k], w[j*ldw:j*ldw+k])
				if !bitsEq(got, want) {
					t.Fatalf("%v [%d,%d]: MatTB %g (%#08x), dotGo %g (%#08x)", sh, i, j, got, math.Float32bits(got), want, math.Float32bits(want))
				}
			}
		}
	}
}

// dot4x4NEON's raw lanes against its Go model.
func TestNEONTileLanes(t *testing.T) {
	rng := rand.New(rand.NewPCG(17, 18))
	for _, k := range []int{4, 12, 64} {
		a, w := neonRand(rng, 4*k), neonRand(rng, 4*k)
		var got, want [64]float32
		dot4x4NEON(&a[0], &a[k], &a[2*k], &a[3*k], &w[0], &w[k], &w[2*k], &w[3*k], k, &got[0])
		dot4x4Go(&a[0], &a[k], &a[2*k], &a[3*k], &w[0], &w[k], &w[2*k], &w[3*k], k, &want[0])
		for i := range got {
			if !bitsEq(got[i], want[i]) {
				q, c, l := i/16, i/4%4, i%4
				t.Fatalf("k=%d row %d col %d lane %d: %g, want %g", k, q, c, l, got[i], want[i])
			}
		}
	}
}

// The polynomial activations' NEON kernel against the scalar forms on
// whole vectors (TestActPolyMatchesScalar covers the public path).
func TestNEONActPolyMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewPCG(21, 22))
	x := make([]float32, 400)
	for i := range x {
		x[i] = float32(rng.NormFloat64() * 30)
	}
	x[0], x[1], x[2], x[3] = 0, float32(math.Copysign(0, -1)), 200, -200
	for mode, f := range []func(float32) float32{ExpPoly, SigmoidPoly, TanhPoly} {
		y := make([]float32, len(x))
		actPolyNEON(&y[0], &x[0], len(x), mode)
		for i, v := range x {
			if want := f(v); !bitsEq(y[i], want) {
				t.Fatalf("mode %d x=%g: kernel %g (%#08x), scalar %g (%#08x)", mode, v, y[i], math.Float32bits(y[i]), want, math.Float32bits(want))
			}
		}
	}
}

// Swoosh's NEON kernel against the scalar form on whole vectors, inputs
// from tiny to past ExpPoly's clamp (TestSwooshMatchesScalar covers the
// public path with its tail).
func TestNEONSwooshMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewPCG(23, 24))
	x := make([]float32, 1024)
	for i := range x {
		x[i] = float32(rng.NormFloat64() * []float64{1e-3, 3, 40, 300}[i%4])
	}
	x[0], x[1], x[2], x[3] = 0, float32(math.Copysign(0, -1)), 4, -4
	for _, sc := range [][2]float32{{4, 0.035}, {1, 0.3132617}, {0, 0}} {
		y := append([]float32(nil), x...)
		swooshNEON(&y[0], len(y), sc[0], sc[1])
		for i, v := range x {
			if want := SoftplusPoly(v-sc[0]) - float32(0.08*v) - sc[1]; !bitsEq(y[i], want) {
				t.Fatalf("shift %g x=%g: kernel %g (%#08x), scalar %g (%#08x)", sc[0], v, y[i], math.Float32bits(y[i]), want, math.Float32bits(want))
			}
		}
	}
}

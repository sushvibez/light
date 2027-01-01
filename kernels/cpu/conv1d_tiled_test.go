package cpu

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"
)

// conv1dUnfold (tiled transposes at stride 1, edge loops, sub-ranges)
// writes exactly the naive receptive fields.
func TestConv1dUnfoldMatchesNaive(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	for _, c := range []struct{ Cin, L, k, s, pad, o0, o1 int }{
		{5, 100, 3, 1, 2, 0, 102}, {9, 77, 7, 1, 6, 3, 80}, {16, 64, 1, 1, 0, 0, 64}, {3, 50, 4, 2, 1, 0, 25},
		{7, 40, 3, 1, 1, 10, 30}, {4, 12, 5, 1, 0, 0, 8}, {6, 33, 2, 1, 3, 0, 35},
	} {
		x := make([]float32, c.Cin*c.L)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		K := c.Cin * c.k
		got := make([]float32, (c.o1-c.o0)*K)
		for i := range got {
			got[i] = 99
		}
		conv1dUnfold(got, x, c.Cin, c.L, c.k, c.s, c.pad, c.o0, c.o1)
		for o := c.o0; o < c.o1; o++ {
			for ci := range c.Cin {
				for j := range c.k {
					var want float32
					if p := o*c.s - c.pad + j; p >= 0 && p < c.L {
						want = x[ci*c.L+p]
					}
					if g := got[(o-c.o0)*K+ci*c.k+j]; g != want {
						t.Fatalf("%+v: row %d [%d, %d] = %v, want %v", c, o, ci, j, g, want)
					}
				}
			}
		}
	}
}

// conv1dTiled gives the bits of the whole-sequence unfold and matmul when
// it unfolds (strided, 1x1; partial blocks; 1 and 3 procs), and at stride
// 1 (conv1dWindows: padded both sides, a Cout of 1) the float64 sums
// within float32 rounding.
func TestConv1dTiledMatchesWhole(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	rnd := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	for _, procs := range []int{1, 3} {
		runtime.GOMAXPROCS(procs)
		for _, c := range []struct{ N, Cin, L, Cout, k, s, pad int }{
			{1, 16, 3001, 8, 3, 1, 2}, {2, 7, 1999, 1, 7, 1, 6}, {1, 12, 2500, 20, 1, 1, 0}, {1, 9, 4001, 5, 4, 2, 1},
		} {
			Lout := (c.L+2*c.pad-c.k)/c.s + 1
			K := c.Cin * c.k
			x, w, b := rnd(c.N*c.Cin*c.L), rnd(c.Cout*K), rnd(c.Cout)
			want := make([]float32, c.N*c.Cout*Lout)
			colT := make([]float32, Lout*K)
			for n := range c.N {
				conv1dUnfold(colT, x[n*c.Cin*c.L:(n+1)*c.Cin*c.L], c.Cin, c.L, c.k, c.s, c.pad, 0, Lout)
				o := want[n*c.Cout*Lout:][:c.Cout*Lout]
				if !matmulF32Fast(w, 0, []int{K, 1}, colT, 0, []int{1, K}, o, c.Cout, K, Lout) {
					t.Fatal("layout")
				}
				for co := range c.Cout {
					for i := range Lout {
						o[co*Lout+i] += b[co]
					}
				}
			}
			got := make([]float32, len(want))
			conv1dTiled(x, w, b, got, c.N, c.Cin, c.L, c.Cout, c.k, Lout, c.s, c.pad)
			if c.s != 1 || c.k == 1 {
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("%+v procs %d: out[%d] = %v, whole %v", c, procs, i, got[i], want[i])
					}
				}
				continue
			}
			// conv1dWindows sums tap-major: against float64, within a few
			// float32 roundings of the terms' magnitude.
			for n := range c.N {
				for co := range c.Cout {
					for o := range Lout {
						acc, mag := float64(b[co]), math.Abs(float64(b[co]))
						for ci := range c.Cin {
							for j := range c.k {
								if p := o - c.pad + j; p >= 0 && p < c.L {
									v := float64(x[(n*c.Cin+ci)*c.L+p]) * float64(w[(co*c.Cin+ci)*c.k+j])
									acc += v
									mag += math.Abs(v)
								}
							}
						}
						g := float64(got[(n*c.Cout+co)*Lout+o])
						if d := math.Abs(g - acc); d > 4e-7*mag+1e-7 {
							t.Fatalf("%+v procs %d: out[%d, %d, %d] = %v, float64 %v (diff %.3g, terms %.3g)", c, procs, n, co, o, g, acc, d, mag)
						}
					}
				}
			}
		}
	}
}

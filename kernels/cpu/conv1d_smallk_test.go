package cpu

import (
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/sushvibez/light/internal/simd"
)

// conv1dMatmulPaths is conv1dF32's dispatch without conv1dSmallK: the
// batched unfold, the tiled paths (conv1dWindows at stride 1) or the
// whole-sequence unfold and matmul.
func conv1dMatmulPaths(t *testing.T, x, w, b, out []float32, N, Cin, L, Cout, k, Lout, pad int) string {
	K := Cin * k
	switch {
	case N > 1 && Lout < conv1dBatchLen:
		if err := conv1dBatched(x, w, b, out, N, Cin, L, Cout, k, Lout, 1, pad); err != nil {
			t.Fatal(err)
		}
		return "batched"
	case Lout*K > conv1dTileMin && Cout*K <= conv1dTileMaxW:
		conv1dTiled(x, w, b, out, N, Cin, L, Cout, k, Lout, 1, pad)
		return "tiled"
	}
	colT := make([]float32, Lout*K)
	for n := range N {
		conv1dUnfold(colT, x[n*Cin*L:(n+1)*Cin*L], Cin, L, k, 1, pad, 0, Lout)
		o := out[n*Cout*Lout:][:Cout*Lout]
		if !matmulF32Fast(w, 0, []int{K, 1}, colT, 0, []int{1, K}, o, Cout, K, Lout) {
			t.Fatal("layout")
		}
		if b != nil {
			for co := range Cout {
				for i := range Lout {
					o[co*Lout+i] += b[co]
				}
			}
		}
	}
	return "unfold"
}

// conv1dSmallK (K < 8, stride 1) gives the bits of the path conv1dF32 took
// before it: the whole unfold (Mimi's first conv), conv1dWindows
// (tap-major), the tiled 1x1 unfold and the batched unfold; with and
// without bias, zero and asymmetric edges, 1 and 3 procs.
func TestConv1dSmallKMatchesMatmulPaths(t *testing.T) {
	if !simd.Accelerated() {
		t.Skip("conv1dSmallK runs on AVX2 only")
	}
	rng := rand.New(rand.NewPCG(9, 10))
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
		for _, c := range []struct {
			N, Cin, L, Cout, k, pad, lout int
			path                          string
		}{
			{1, 1, 20011, 16, 7, 6, 0, "unfold"},
			{2, 1, 5000, 8, 4, 0, 4990, "unfold"}, // output shorter than the padding allows
			{1, 2, 400003, 2, 3, 2, 0, "tiled"},   // conv1dWindows: tap-major
			{1, 5, 500000, 2, 1, 0, 0, "tiled"},   // 1x1 unfold
			{3, 3, 300, 80, 2, 1, 0, "batched"},
		} {
			Lout := c.L + 2*c.pad - c.k + 1
			if c.lout > 0 {
				Lout = c.lout
			}
			K := c.Cin * c.k
			x, w, b := rnd(c.N*c.Cin*c.L), rnd(c.Cout*K), rnd(c.Cout)
			for _, bias := range [][]float32{nil, b} {
				want := make([]float32, c.N*c.Cout*Lout)
				if p := conv1dMatmulPaths(t, x, w, bias, want, c.N, c.Cin, c.L, c.Cout, c.k, Lout, c.pad); p != c.path {
					t.Fatalf("%+v: old path %s", c, p)
				}
				got := make([]float32, len(want))
				for i := range got {
					got[i] = 99
				}
				conv1dSmallK(x, w, bias, got, c.N, c.Cin, c.L, c.Cout, c.k, Lout, c.pad, c.path == "tiled" && c.k > 1)
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("%+v procs %d bias %v: out[%d] = %v, %s path %v", c, procs, bias != nil, i, got[i], c.path, want[i])
					}
				}
			}
		}
	}
}

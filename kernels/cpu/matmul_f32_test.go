package cpu

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"
)

// matmulF32Fast against float64 sums for both b layouts (x · Wᵀ rows and
// row-major b, below and above transposeRows A rows), k % 8 tails and
// padded A rows included.
func TestMatmulF32FastLayouts(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	for _, sh := range [][3]int{{1, 5, 9}, {7, 3, 16}, {16, 3, 8}, {17, 5, 13}, {33, 72, 729}, {40, 19, 64}, {64, 130, 100}} {
		M, N, K := sh[0], sh[1], sh[2]
		lda := K + 3
		a := make([]float32, M*lda)
		b := make([]float32, K*N)
		for i := range a {
			a[i] = float32(rng.NormFloat64())
		}
		for i := range b {
			b[i] = float32(rng.NormFloat64())
		}
		bt := make([]float32, N*K) // the same matrix as (N, K) rows
		for k := range K {
			for j := range N {
				bt[j*K+k] = b[k*N+j]
			}
		}
		for _, c := range []struct {
			name string
			b    []float32
			str  []int
		}{{"row-major", b, []int{N, 1}}, {"transposed", bt, []int{1, K}}} {
			out := make([]float32, M*N)
			if !matmulF32Fast(a, 0, []int{lda, 1}, c.b, 0, c.str, out, M, K, N) {
				t.Fatalf("%v %s: not taken", sh, c.name)
			}
			for i := range M {
				for j := range N {
					var want, mag float64
					for k := range K {
						p := float64(a[i*lda+k]) * float64(b[k*N+j])
						want += p
						mag += math.Abs(p)
					}
					if d := math.Abs(float64(out[i*N+j]) - want); d > 1e-5*(1+mag) {
						t.Fatalf("%v %s [%d,%d] = %g, want %g", sh, c.name, i, j, out[i*N+j], want)
					}
				}
			}
		}
	}
}

// A row's result does not depend on how many rows run together: the
// transposed path (M >= transposeRows) and the Axpy rows give the same
// bits, as chunked attention needs.
func TestMatmulF32FastRowsIndependent(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	const M, K, N = 37, 29, 8
	a, b := make([]float32, M*K), make([]float32, K*N)
	for i := range a {
		a[i] = float32(rng.NormFloat64())
	}
	for i := range b {
		b[i] = float32(rng.NormFloat64())
	}
	whole := make([]float32, M*N)
	matmulF32Fast(a, 0, []int{K, 1}, b, 0, []int{N, 1}, whole, M, K, N)
	for _, rows := range []int{1, 5, 16} {
		for i0 := 0; i0 < M; i0 += rows {
			r := min(rows, M-i0)
			part := make([]float32, r*N)
			matmulF32Fast(a, i0*K, []int{K, 1}, b, 0, []int{N, 1}, part, r, K, N)
			for q, v := range part {
				if v != whole[i0*N+q] {
					t.Fatalf("%d rows at %d: element %d = %g, whole %g", rows, i0, q, v, whole[i0*N+q])
				}
			}
		}
	}
}

// The row-block path of x · Wᵀ (A over aBlockFloats values) gives the bits
// of the column split, which runs for a few rows at a time, at any
// GOMAXPROCS.
func TestMatmulF32FastRowBlocks(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	const M, K, N = 1100, 1001, 53
	a, w := make([]float32, M*K), make([]float32, N*K)
	for i := range a {
		a[i] = float32(rng.NormFloat64())
	}
	for i := range w {
		w[i] = float32(rng.NormFloat64())
	}
	for _, procs := range []int{1, 3} {
		prev := runtime.GOMAXPROCS(procs)
		whole := make([]float32, M*N)
		matmulF32Fast(a, 0, []int{K, 1}, w, 0, []int{1, K}, whole, M, K, N)
		runtime.GOMAXPROCS(prev)
		for i0 := 0; i0 < M; i0 += 7 {
			r := min(7, M-i0)
			part := make([]float32, r*N)
			matmulF32Fast(a, i0*K, []int{K, 1}, w, 0, []int{1, K}, part, r, K, N)
			for q, v := range part {
				if math.Float32bits(v) != math.Float32bits(whole[i0*N+q]) {
					t.Fatalf("procs %d: rows at %d: element %d = %g, whole %g", procs, i0, q, v, whole[i0*N+q])
				}
			}
		}
	}
}

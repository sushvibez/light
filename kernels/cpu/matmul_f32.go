package cpu

import (
	"runtime"
	"sync"

	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/simd"
)

// tileRows is the weight-row block the x · Wᵀ paths keep hot in cache.
const tileRows = 48

// transposeRows is the fewest A rows for which a row-major b is transposed
// for the x · Wᵀ tiles: the copy costs one pass over b, the product M.
const transposeRows = 16

// blockRows is the A row block of the row-parallel x · Wᵀ path, taken when
// A has more than aBlockFloats values (about the last-level cache's share).
const (
	blockRows    = 128
	aBlockFloats = 1 << 20
)

var transposedPool sync.Pool

func getTransposed(n int) *[]float32 {
	if p, ok := transposedPool.Get().(*[]float32); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p
	}
	s := make([]float32, n)
	return &s
}

func putTransposed(p *[]float32) { transposedPool.Put(p) }

// matmulF32Fast handles the F32 layouts models produce, in parallel over
// output columns with SIMD inner loops; it reports false for any other
// stride pattern (the caller then runs the generic loop).
//
//   - b is a transposed row-major weight (b[k, j] at k + j·K: nn.Linear's
//     x · Wᵀ): every output is a dot product of an A row with a W row.
//   - b is row-major (b[k, j] at k·N + j): transposed once for the tiles
//     when there are transposeRows A rows or more, else output rows
//     accumulate a[i, k] · b[k, :] (Axpy), summed as the tiles sum.
//
// A's rows must be contiguous (stride 1 along K).
func matmulF32Fast(aS []float32, aOff int, aStr []int, bS []float32, bOff int, bStr []int, out []float32, M, K, N int) bool {
	if M == 0 || N == 0 {
		return true
	}
	if aStr[1] != 1 && K > 1 {
		return false
	}
	aRow := func(i int) []float32 { return aS[aOff+i*aStr[0]:][:K] }
	switch {
	case (bStr[0] == 1 || K == 1) && (bStr[1] == K || N == 1):
		// out[i, j] = a_i · w_j with w_j = b[:, j], contiguous: 4 × 3
		// register tiles (simd.MatTB) over sub-blocks of tileRows weight
		// rows, which stay in cache while the A rows stream past.
		grain := max(1, 32768/(K*M+1))
		lda, ldw := aStr[0], bStr[1]
		if M == 1 {
			lda = K
		}
		if N == 1 {
			ldw = K
		}
		if mBlocks := (M + blockRows - 1) / blockRows; M*K > aBlockFloats && mBlocks >= 2*runtime.GOMAXPROCS(0) {
			// Many A rows (more than the caches hold): blocks of blockRows
			// A rows in parallel, each against every weight block in turn,
			// so A is read from memory once and each pass over a weight
			// block streams the A block from cache (the column split below
			// re-reads all of A per tileRows weights). MatTB's outputs do
			// not depend on the tiling, so the bits are the same.
			parallel.For(mBlocks, 1, func(lo, hi int) {
				for mb := lo; mb < hi; mb++ {
					i0 := mb * blockRows
					m := min(blockRows, M-i0)
					for j0 := 0; j0 < N; j0 += tileRows {
						j1 := min(j0+tileRows, N)
						simd.MatTB(aS[aOff+i0*lda:], lda, bS[bOff+j0*ldw:], ldw, out[i0*N+j0:], N, m, j1-j0, K)
					}
				}
			})
			return true
		}
		parallel.For(N, grain, func(lo, hi int) {
			for j0 := lo; j0 < hi; j0 += tileRows {
				j1 := min(j0+tileRows, hi)
				simd.MatTB(aS[aOff:], lda, bS[bOff+j0*ldw:], ldw, out[j0:], N, M, j1-j0, K)
			}
		})
		return true
	case (bStr[1] == 1 || N == 1) && M >= transposeRows && (simd.Accelerated() || simd.NEON()):
		// Row-major b with many A rows (attention's probabilities x values,
		// Flax-layout weights): transpose b once into (N, K) rows and run
		// the x · Wᵀ tiles, which load each vector once per 12
		// multiply-adds where Axpy rows reload and store the output row
		// for every k. (On NEON, MatTB and TBLanes both sum as dotGo, so
		// this path gives the Axpy rows' bits there too.)
		bt := getTransposed(N * K)
		defer putTransposed(bt)
		t := *bt
		ldb := bStr[0]
		parallel.For((N+15)/16, max(1, 16384/(K*16+1)), func(lo, hi int) {
			for jb := lo; jb < hi; jb++ {
				j0, j1 := jb*16, min(jb*16+16, N)
				for k := range K {
					row := bS[bOff+k*ldb:]
					for j := j0; j < j1; j++ {
						t[j*K+k] = row[j]
					}
				}
			}
		})
		return matmulF32Fast(aS, aOff, aStr, t, 0, []int{1, K}, out, M, K, N)
	case bStr[1] == 1 || N == 1:
		// out[i, j0:j1] = Σ_k a[i, k] · b[k, j0:j1] by Axpy rows, column
		// blocks in parallel. With AVX2 the rows accumulate in MatTB's
		// order (simd.TBLanes), so a row's result does not depend on M
		// and equals the transposed path above (chunked attention gives
		// the bits of the whole).
		const block = 256
		blocks := (N + block - 1) / block
		parallel.For(blocks*M, max(1, 65536/(K*block+1)), func(lo, hi int) {
			lanes := make([]float32, 8*block)
			for t := lo; t < hi; t++ {
				i, j0 := t/blocks, (t%blocks)*block
				j1 := min(j0+block, N)
				simd.TBLanes(aRow(i), bS[bOff+j0:], bStr[0], out[i*N+j0:i*N+j1], j1-j0, K, lanes)
			}
		})
		return true
	}
	return false
}

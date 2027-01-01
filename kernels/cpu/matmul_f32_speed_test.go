package cpu

import (
	"fmt"
	"testing"
)

// BenchmarkMatmulF32Linear times x · Wᵀ (nn.Linear's layout) through
// matmulF32Fast at transformer shapes (M tokens, K in, N out); the "MB/s"
// column is MFLOP/s (2·M·K·N per op). Run with GOMAXPROCS=1 for the
// single-thread figure.
func BenchmarkMatmulF32Linear(b *testing.B) {
	for _, sh := range [][3]int{{3072, 1024, 1024}, {3072, 1024, 3072}, {3072, 1024, 4096}, {3072, 4096, 1024}, {512, 1024, 1024}, {64, 896, 96}} {
		M, K, N := sh[0], sh[1], sh[2]
		a, w, out := make([]float32, M*K), make([]float32, N*K), make([]float32, M*N)
		for i := range a {
			a[i] = float32(i%7) - 3
		}
		for i := range w {
			w[i] = float32(i%5) - 2
		}
		b.Run(fmt.Sprintf("%dx%dx%d", M, K, N), func(b *testing.B) {
			b.SetBytes(int64(2 * M * K * N))
			for b.Loop() {
				matmulF32Fast(a, 0, []int{K, 1}, w, 0, []int{1, K}, out, M, K, N)
			}
		})
	}
}

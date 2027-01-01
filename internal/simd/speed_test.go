package simd

import (
	"fmt"
	"testing"
)

// BenchmarkAdd times Add against the plain loop, in L1 and past the
// last-level cache; "MB/s" counts the three arrays' bytes.
func BenchmarkAdd(b *testing.B) {
	for _, n := range []int{4096, 3 << 20} {
		x, y, d := make([]float32, n), make([]float32, n), make([]float32, n)
		for i := range x {
			x[i], y[i] = float32(i%7), float32(i%5)
		}
		b.Run(fmt.Sprintf("%d/Add", n), func(b *testing.B) {
			b.SetBytes(int64(12 * n))
			for b.Loop() {
				Add(d, x, y)
			}
		})
		b.Run(fmt.Sprintf("%d/loop", n), func(b *testing.B) {
			b.SetBytes(int64(12 * n))
			for b.Loop() {
				for i := range d {
					d[i] = x[i] + y[i]
				}
			}
		})
	}
}

// BenchmarkMatTBShapes times MatTB (k-blocked past matKC) against the
// unblocked tiles at one call's sizes, from L1-resident to k = 4096;
// "MB/s" is MFLOP/s.
func BenchmarkMatTBShapes(b *testing.B) {
	for _, sh := range [][3]int{{16, 24, 256}, {128, 48, 1024}, {128, 48, 4096}, {64, 48, 2304}, {64, 48, 9216}} {
		m, n, k := sh[0], sh[1], sh[2]
		a, w, out := make([]float32, m*k), make([]float32, n*k), make([]float32, m*n)
		for i := range a {
			a[i] = float32(i % 7)
		}
		for i := range w {
			w[i] = float32(i % 5)
		}
		for _, v := range []struct {
			name string
			f    func(a []float32, lda int, w []float32, ldw int, out []float32, ldo, m, n, k int)
		}{{"MatTB", MatTB}, {"tiles", matTBTiles}} {
			if v.name == "tiles" && !useAVX2 {
				continue
			}
			b.Run(fmt.Sprintf("%dx%dx%d/%s", m, n, k, v.name), func(b *testing.B) {
				b.SetBytes(int64(2 * m * n * k))
				for b.Loop() {
					v.f(a, k, w, k, out, n, m, n, k)
				}
			})
		}
	}
}

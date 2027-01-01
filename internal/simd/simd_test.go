package simd

import (
	"math"
	"math/rand/v2"
	"testing"
)

// Dot and Axpy (the AVX2 path where available) agree with float64 sums
// for every length around the 8- and 32-lane boundaries.
func TestDotAxpy(t *testing.T) {
	t.Logf("accelerated: %v", Accelerated())
	rng := rand.New(rand.NewPCG(1, 2))
	for n := 0; n < 200; n++ {
		a, b, y := make([]float32, n+3), make([]float32, n+3), make([]float32, n+3)
		for i := range a {
			a[i], b[i], y[i] = float32(rng.NormFloat64()), float32(rng.NormFloat64()), float32(rng.NormFloat64())
		}
		var want, mag float64
		for i := range n {
			want += float64(a[i]) * float64(b[i])
			mag += math.Abs(float64(a[i]) * float64(b[i]))
		}
		if got := Dot(a[:n], b); math.Abs(float64(got)-want) > 1e-5*(1+mag) {
			t.Fatalf("Dot n=%d: %g, want %g", n, got, want)
		}
		y0 := append([]float32(nil), y...)
		Axpy(0.75, a[:n], y)
		for i := range y {
			w := y0[i]
			if i < n {
				w = float32(float64(y0[i]) + 0.75*float64(a[i]))
			}
			if math.Abs(float64(y[i]-w)) > 1e-5*(1+math.Abs(float64(w))) {
				t.Fatalf("Axpy n=%d [%d]: %g, want %g", n, i, y[i], w)
			}
		}
	}
}

func BenchmarkDot4096(b *testing.B) {
	x, y := make([]float32, 4096), make([]float32, 4096)
	for i := range x {
		x[i], y[i] = float32(i%7), float32(i%5)
	}
	b.SetBytes(2 * 4 * 4096)
	for b.Loop() {
		_ = Dot(x, y)
	}
}

// MatTB (4 × 3 AVX2 tiles plus Dot edges) agrees with float64 sums for
// shapes around the tile and k % 8 boundaries, with padded strides.
func TestMatTB(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for _, sh := range [][3]int{{1, 1, 8}, {4, 3, 8}, {5, 4, 16}, {9, 7, 64}, {8, 6, 13}, {13, 11, 896}, {3, 2, 40}, {8, 6, 23}, {12, 9, 729}, {4, 3, 24}, {37, 8, 1301}, {4, 1, 1040}} {
		m, n, k := sh[0], sh[1], sh[2]
		lda, ldw, ldo := k+5, k+3, n+2
		a, w := make([]float32, m*lda), make([]float32, n*ldw)
		for i := range a {
			a[i] = float32(rng.NormFloat64())
		}
		for i := range w {
			w[i] = float32(rng.NormFloat64())
		}
		out := make([]float32, m*ldo)
		MatTB(a, lda, w, ldw, out, ldo, m, n, k)
		for i := range m {
			for j := range n {
				var want, mag float64
				for t := range k {
					p := float64(a[i*lda+t]) * float64(w[j*ldw+t])
					want += p
					mag += math.Abs(p)
				}
				if d := math.Abs(float64(out[i*ldo+j]) - want); d > 1e-5*(1+mag) {
					t.Fatalf("%v [%d,%d] = %g, want %g", sh, i, j, out[i*ldo+j], want)
				}
			}
		}
	}
}

// An output of MatTB depends on its A and W rows only: the same bits for
// the whole block, one row, one column, or a row-major w through TBLanes.
func TestMatTBPositionFree(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	// The k &^ 7 > matKBlock shapes take the k-blocked path for their whole
	// 4-row tiles (and matMB row blocks for m > 32); a single row never does.
	for _, sh := range [][3]int{{7, 5, 29}, {9, 8, 64}, {6, 4, 8}, {5, 7, 101}, {3, 2, 5}, {3, 7, 64}, {2, 5, 40}, {7, 4, 19},
		{4, 3, 1032}, {9, 8, 1100}, {8, 7, 1039}, {38, 10, 1301}, {13, 2, 2050}, {5, 1, 1033}} {
		m, n, k := sh[0], sh[1], sh[2]
		a, w := make([]float32, m*k), make([]float32, n*k)
		for i := range a {
			a[i] = float32(rng.NormFloat64())
		}
		for i := range w {
			w[i] = float32(rng.NormFloat64())
			if i%11 == 0 {
				w[i] = 0
			}
		}
		a[1] = 0
		wr := make([]float32, k*n) // w as row-major (k, n)
		for j := range n {
			for q := range k {
				wr[q*n+j] = w[j*k+q]
			}
		}
		whole := make([]float32, m*n)
		MatTB(a, k, w, k, whole, n, m, n, k)
		one, lanes := make([]float32, n), make([]float32, 8*n)
		for i := range m {
			MatTB(a[i*k:], k, w, k, one, n, 1, n, k)
			for j := range n {
				var c [1]float32
				MatTB(a[i*k:], k, w[j*k:], k, c[:], 1, 1, 1, k)
				if one[j] != whole[i*n+j] || c[0] != whole[i*n+j] {
					t.Fatalf("%v [%d,%d]: whole %g, row %g, single %g", sh, i, j, whole[i*n+j], one[j], c[0])
				}
			}
			TBLanes(a[i*k:(i+1)*k], wr, n, one, n, k, lanes)
			for j := range n {
				if one[j] != whole[i*n+j] {
					t.Fatalf("%v [%d,%d]: TBLanes %g, MatTB %g", sh, i, j, one[j], whole[i*n+j])
				}
			}
		}
	}
}

// The k-blocked tiles give the unblocked tiles' bits, with padded strides,
// edge rows and edge columns.
func TestMatTBBlockedBits(t *testing.T) {
	if !useAVX2 {
		t.Skip("AVX2 path only")
	}
	rng := rand.New(rand.NewPCG(9, 10))
	for _, sh := range [][3]int{{4, 3, 264}, {8, 5, 512}, {36, 7, 1001}, {70, 49, 777}, {12, 1, 300}, {33, 2, 4100}} {
		m, n, k := sh[0], sh[1], sh[2]
		lda, ldw, ldo := k+5, k+3, n+2
		a, w := make([]float32, m*lda), make([]float32, n*ldw)
		for i := range a {
			a[i] = float32(rng.NormFloat64())
		}
		for i := range w {
			w[i] = float32(rng.NormFloat64())
		}
		got, want := make([]float32, m*ldo), make([]float32, m*ldo)
		m4 := m &^ 3
		matTBBlocked(a, lda, w, ldw, got, ldo, m4, n, k)
		matTBTiles(a, lda, w, ldw, want, ldo, m, n, k)
		for i := range m4 {
			for j := range n {
				if got[i*ldo+j] != want[i*ldo+j] {
					t.Fatalf("%v [%d,%d]: blocked %g, tiles %g", sh, i, j, got[i*ldo+j], want[i*ldo+j])
				}
			}
		}
		MatTB(a, lda, w, ldw, got, ldo, m, n, k)
		for i := range m {
			for j := range n {
				if got[i*ldo+j] != want[i*ldo+j] {
					t.Fatalf("%v [%d,%d]: MatTB %g, tiles %g", sh, i, j, got[i*ldo+j], want[i*ldo+j])
				}
			}
		}
	}
}

func BenchmarkMatTB(b *testing.B) {
	const m, n, k = 64, 96, 896
	a, w, out := make([]float32, m*k), make([]float32, n*k), make([]float32, m*n)
	for i := range a {
		a[i] = float32(i % 7)
	}
	for i := range w {
		w[i] = float32(i % 5)
	}
	b.Run("tiled", func(b *testing.B) {
		b.SetBytes(int64(2 * m * n * k)) // FLOPs, reported as "MB/s" = MFLOP/s
		for b.Loop() {
			MatTB(a, k, w, k, out, n, m, n, k)
		}
	})
	b.Run("dots", func(b *testing.B) {
		b.SetBytes(int64(2 * m * n * k))
		for b.Loop() {
			for i := range m {
				for j := range n {
					out[i*n+j] = Dot(a[i*k:i*k+k], w[j*k:j*k+k])
				}
			}
		}
	})
}

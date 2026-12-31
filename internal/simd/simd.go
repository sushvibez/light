// Package simd holds the CPU vector kernels the hot loops use: Dot (Σ a·b)
// and Axpy (y += α·x) on float32, the MatTB register tiles, and the
// transcendentals of vmath.go (Exp, ExpSum, Sigmoid, SiLU, Erf, GELUErf,
// GELUTanh). On amd64 with AVX2 and FMA they run Go assembly (8 lanes);
// elsewhere, or when the CPU lacks them, pure Go. No cgo.
package simd

// Dot returns Σ a[i]·b[i] over len(a) elements (b must be at least as long).
func Dot(a, b []float32) float32 {
	if len(a) == 0 {
		return 0
	}
	_ = b[len(a)-1]
	if useAVX2 {
		return dotAVX2(&a[0], &b[0], len(a))
	}
	return dotGo(a, b)
}

// Axpy sets y[i] += alpha·x[i] over len(x) elements (y at least as long).
func Axpy(alpha float32, x, y []float32) {
	if len(x) == 0 {
		return
	}
	_ = y[len(x)-1]
	if useAVX2 {
		axpyAVX2(alpha, &x[0], &y[0], len(x))
		return
	}
	axpyGo(alpha, x, y)
}

// Accelerated reports whether the vector path is in use.
func Accelerated() bool { return useAVX2 }

// F16C reports AVX2 plus the F16C half-precision conversions (VCVTPH2PS).
func F16C() bool { return hasF16C }

func dotGo(a, b []float32) float32 {
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

func axpyGo(alpha float32, x, y []float32) {
	for i, v := range x {
		y[i] += alpha * v
	}
}

// MatTB computes out[i·ldo + j] = Σ_t a[i·lda + t] · w[j·ldw + t] for
// i < m, j < n, t < k: a block of x · Wᵀ (rows of A against rows of W).
// On AVX2 (k ≥ 8) it runs 4 × 3 register tiles, loading each A and W vector
// once per 12 multiply-adds. Every output is summed the same way wherever
// it falls: eight lanes over the first k &^ 7 terms (lane l takes the
// terms t ≡ l mod 8, in order), reduced as HSUM does, then the k % 8 tail
// in order (TBLanes does the same from a row-major w). The m % 4 edge rows
// run one row at a time, the n % 3 edge columns with the column repeated,
// so an output depends on its A and W rows only, not on m, n or the tile.
func MatTB(a []float32, lda int, w []float32, ldw int, out []float32, ldo, m, n, k int) {
	if !useAVX2 || k < 8 {
		for i := range m {
			for j := range n {
				out[i*ldo+j] = Dot(a[i*lda:i*lda+k], w[j*ldw:])
			}
		}
		return
	}
	var t [12]float32
	k8 := k &^ 7
	tail := func(s float32, i, j int) float32 {
		for q, av := range a[i*lda+k8 : i*lda+k] {
			s += av * w[j*ldw+k8+q]
		}
		return s
	}
	i := 0
	for ; i+4 <= m; i += 4 {
		_ = a[(i+3)*lda+k-1]
		j := 0
		for ; j+3 <= n; j += 3 {
			_ = w[(j+2)*ldw+k-1]
			dot4x3AVX2(&a[i*lda], lda, &w[j*ldw], ldw, k8, &t[0])
			for r := range 4 {
				o := out[(i+r)*ldo+j:]
				for c := range 3 {
					o[c] = tail(t[3*r+c], i+r, j+c)
				}
			}
		}
		for ; j < n; j++ {
			_ = w[j*ldw+k-1]
			dot4x3AVX2(&a[i*lda], lda, &w[j*ldw], 0, k8, &t[0])
			for r := range 4 {
				out[(i+r)*ldo+j] = tail(t[3*r], i+r, j)
			}
		}
	}
	for ; i < m; i++ {
		_ = a[i*lda+k-1]
		j := 0
		for ; j+3 <= n; j += 3 {
			_ = w[(j+2)*ldw+k-1]
			dot1x3AVX2(&a[i*lda], &w[j*ldw], ldw, k8, &t[0])
			for c := range 3 {
				out[i*ldo+j+c] = tail(t[c], i, j+c)
			}
		}
		for ; j < n; j++ {
			_ = w[j*ldw+k-1]
			dot1x3AVX2(&a[i*lda], &w[j*ldw], 0, k8, &t[0])
			out[i*ldo+j] = tail(t[0], i, j)
		}
	}
}

// TBLanes computes out[j] = Σ_t a[t] · b[t·ldb + j] for j < n, t < k, from
// a row-major b, with MatTB's summation (eight lane rows, HSUM's
// reduction, the k % 8 tail in order) on AVX2 when k ≥ 8, so it gives
// MatTB's bits on the transposed b. lanes is scratch of at least 8·n.
// Terms with a[t] == 0 are skipped (the same sum for finite b).
func TBLanes(a, b []float32, ldb int, out []float32, n, k int, lanes []float32) {
	if !useAVX2 || k < 8 {
		clear(out[:n])
		for t, av := range a[:k] {
			if av != 0 {
				Axpy(av, b[t*ldb:t*ldb+n], out)
			}
		}
		return
	}
	_ = b[(k-1)*ldb+n-1]
	k8 := k &^ 7
	l := lanes[:8*n]
	clear(l)
	for t, av := range a[:k8] {
		if av != 0 {
			axpyAVX2(av, &b[t*ldb], &l[(t&7)*n], n)
		}
	}
	for j := range n {
		s0, s1, s2, s3 := l[j]+l[4*n+j], l[n+j]+l[5*n+j], l[2*n+j]+l[6*n+j], l[3*n+j]+l[7*n+j]
		s := (s0 + s1) + (s2 + s3)
		for q, av := range a[k8:k] {
			s += av * b[(k8+q)*ldb+j]
		}
		out[j] = s
	}
}

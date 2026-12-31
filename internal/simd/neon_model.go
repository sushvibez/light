package simd

import "unsafe"

// Pure-Go forms of the NEON kernels' summation orders: the stand-ins for
// the assembly where it is not built (simd_noneon.go), so matTBNEON's
// glue and the orders are tested on every architecture, and the models the
// arm64 tests hold the assembly to. Each s += a*b is one FMLA lane on arm64
// (the compiler fuses it there; amd64 rounds the product, and so the
// models then agree with amd64's dotGo instead).

// dotNEONGo is dotNEON: eight 4-lane accumulators over 32-term blocks
// (vector v of a block into accumulator v), the 4-term blocks after them
// into the first, ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)), the
// n % 4 tail into lane 0, then (s0 + s1) + (s2 + s3).
func dotNEONGo(a, b []float32) float32 {
	var acc [8][4]float32
	n, i := len(a), 0
	b = b[:n]
	for ; i+32 <= n; i += 32 {
		for v := range 8 {
			for l := range 4 {
				acc[v][l] += a[i+4*v+l] * b[i+4*v+l]
			}
		}
	}
	for ; i+4 <= n; i += 4 {
		for l := range 4 {
			acc[0][l] += a[i+l] * b[i+l]
		}
	}
	var s [4]float32
	for l := range 4 {
		s[l] = ((acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l])) + ((acc[4][l] + acc[5][l]) + (acc[6][l] + acc[7][l]))
	}
	for ; i < n; i++ {
		s[0] += a[i] * b[i]
	}
	return (s[0] + s[1]) + (s[2] + s[3])
}

// dot4x4Go is dot4x4NEON: out[(4q + c)·4 + l] = Σ over t ≡ l mod 4, t < k,
// in order, of aq[t]·wc[t].
func dot4x4Go(a0, a1, a2, a3, w0, w1, w2, w3 *float32, k int, out *float32) {
	as := [4][]float32{unsafe.Slice(a0, k), unsafe.Slice(a1, k), unsafe.Slice(a2, k), unsafe.Slice(a3, k)}
	ws := [4][]float32{unsafe.Slice(w0, k), unsafe.Slice(w1, k), unsafe.Slice(w2, k), unsafe.Slice(w3, k)}
	o := unsafe.Slice(out, 64)
	for q := range 4 {
		for c := range 4 {
			for l := range 4 {
				var s float32
				for t := l; t < k; t += 4 {
					s += as[q][t] * ws[c][t]
				}
				o[(4*q+c)*4+l] = s
			}
		}
	}
}

package simd

// matTBNEON is MatTB on NEON: 4 × 4 register tiles (dot4x4NEON, sixteen
// 4-lane accumulators) over the first k &^ 3 terms, lane l taking the terms
// t ≡ l mod 4 in order with FMLA, then here the k % 4 tail into lane 0 in
// order and (s0 + s1) + (s2 + s3): dotGo's summation, whose s += a·b the
// arm64 compiler fuses as FMLA rounds. So every output has the generic
// arm64 MatTB's bits (TBLanes' too), wherever it falls. Edge rows and
// columns repeat the last row or column pointer, so the tile shape never
// changes an output.
func matTBNEON(a []float32, lda int, w []float32, ldw int, out []float32, ldo, m, n, k int) {
	if k < 4 {
		for i := range m {
			for j := range n {
				out[i*ldo+j] = dotGo(a[i*lda:i*lda+k], w[j*ldw:j*ldw+k])
			}
		}
		return
	}
	k4 := k &^ 3
	var t [64]float32 // the 16 outputs' 4 lanes, row-major in the tile
	for i := 0; i < m; i += 4 {
		r := min(m-i, 4)
		_ = a[(i+r-1)*lda+k-1]
		ar := func(q int) *float32 { return &a[(i+min(q, r-1))*lda] }
		a0, a1, a2, a3 := ar(0), ar(1), ar(2), ar(3)
		for j := 0; j < n; j += 4 {
			c := min(n-j, 4)
			_ = w[(j+c-1)*ldw+k-1]
			wr := func(q int) *float32 { return &w[(j+min(q, c-1))*ldw] }
			dot4x4NEON(a0, a1, a2, a3, wr(0), wr(1), wr(2), wr(3), k4, &t[0])
			for q := range r {
				arow := a[(i+q)*lda+k4 : (i+q)*lda+k]
				o := out[(i+q)*ldo+j : (i+q)*ldo+j+c]
				for cc := range o {
					l := t[(4*q+cc)*4 : (4*q+cc)*4+4]
					s0, s1, s2, s3 := l[0], l[1], l[2], l[3]
					wrow := w[(j+cc)*ldw+k4 : (j+cc)*ldw+k]
					for p, av := range arow {
						s0 += av * wrow[p]
					}
					o[cc] = (s0 + s1) + (s2 + s3)
				}
			}
		}
	}
}

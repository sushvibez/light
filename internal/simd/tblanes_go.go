package simd

// tbLanesGo is TBLanes without AVX2: the summation of dotGo (the generic
// MatTB's), so TBLanes gives MatTB's bits there too. Four lane rows take
// the terms t ≡ l mod 4 over the first k &^ 3, the k % 4 tail goes into
// lane 0 in order, then (s0 + s1) + (s2 + s3). Both run the same
// s += a·b statements, so on arm64 the compiler fuses both or neither.
// The lane rows go through Axpy: axpyGo, or on arm64 axpyNEON, whose FMLA
// rounds as the fused generic loop does (and the NEON MatTB sums as dotGo).
// Terms with a[t] == 0 are skipped (the same sum for finite b).
func tbLanesGo(a, b []float32, ldb int, out []float32, n, k int, lanes []float32) {
	k4 := k &^ 3
	l := lanes[:4*n]
	clear(l)
	for t, av := range a[:k4] {
		if av != 0 {
			Axpy(av, b[t*ldb:t*ldb+n], l[(t&3)*n:(t&3)*n+n])
		}
	}
	for j := range n {
		s0, s1, s2, s3 := l[j], l[n+j], l[2*n+j], l[3*n+j]
		for q, av := range a[k4:k] {
			s0 += av * b[(k4+q)*ldb+j]
		}
		out[j] = (s0 + s1) + (s2 + s3)
	}
}

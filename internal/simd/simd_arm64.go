//go:build arm64 && !purego

package simd

// useNEON: every arm64 CPU has Advanced SIMD (ASIMD) with FMLA.
const useNEON = true

// dotNEON is Dot (simd_arm64.s): eight 4-lane FMLA accumulators over
// 32-term blocks, the k % 32 &^ 3 rest into the first, the accumulators
// summed ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)), then the
// last k % 4 terms fused into lane 0 and (s0 + s1) + (s2 + s3). Below 32
// terms that is dotGo's order exactly.
//
//go:noescape
func dotNEON(a, b *float32, n int) float32

// axpyNEON is Axpy: y[i] = fma(alpha, x[i], y[i]), axpyGo's arm64 bits.
//
//go:noescape
func axpyNEON(alpha float32, x, y *float32, n int)

// dot4x4NEON stores, for rows a0..a3 against w0..w3, the four FMLA lanes
// of each of the 16 outputs (out[(4q + c)·4 + l] = Σ over t ≡ l mod 4,
// t < k, of aq[t]·wc[t], in order); k a multiple of 4, > 0.
//
//go:noescape
func dot4x4NEON(a0, a1, a2, a3, w0, w1, w2, w3 *float32, k int, out *float32)

// actPolyNEON is actPolyAVX2 on 4 lanes (polyexp_arm64.s); n a multiple
// of 4, > 0.
//
//go:noescape
func actPolyNEON(dst, src *float32, n int, mode int)

// swooshNEON is swooshAVX2 on 4 lanes (polyexp_arm64.s): the scalar
// Swoosh's bits; n a multiple of 4, > 0.
//
//go:noescape
func swooshNEON(x *float32, n int, shift, c float32)

// The vector transcendentals (vmath_arm64.s): vmath_amd64.s's kernels on
// 4 lanes with the same operations, so the AVX2 bits (vmath_model.go); n a
// multiple of 4 (expSumNEON: of 8), > 0.

//go:noescape
func expNEON(dst, src *float32, n int)

//go:noescape
func expSumNEON(dst, src *float32, n int, sub float32) float32

//go:noescape
func sigmoidNEON(dst, src *float32, n int)

//go:noescape
func siluNEON(dst, src *float32, n int)

//go:noescape
func erfNEON(dst, src *float32, n int)

//go:noescape
func geluErfNEON(dst, src *float32, n int)

//go:noescape
func geluTanhNEON(dst, src *float32, n int)

// Row helpers and MulAdd (vmath_arm64.s); n a multiple of 4, > 0.

//go:noescape
func mulScalarNEON(x *float32, n int, s float32)

//go:noescape
func divScalarNEON(x *float32, n int, s float32)

//go:noescape
func addToNEON(x, y *float32, n int)

//go:noescape
func mulAddNEON(dst, a, b *float32, n int)

//go:noescape
func maxNEON(x *float32, n int) float32

//go:build amd64

package simd

//go:noescape
func dotAVX2(a, b *float32, n int) float32

//go:noescape
func axpyAVX2(alpha float32, x, y *float32, n int)

//go:noescape
func dot4x3AVX2(a *float32, lda int, w *float32, ldw int, k int, out *float32)

//go:noescape
func dot4x3AccAVX2(a *float32, lda int, w *float32, ldw int, k int, acc, out *float32, tiles, flags int)

//go:noescape
func dot3x3AVX2(a *float32, lda int, w *float32, ldw int, k int, out *float32)

//go:noescape
func dot2x3AVX2(a *float32, lda int, w *float32, ldw int, k int, out *float32)

//go:noescape
func dot1x3AVX2(a *float32, w *float32, ldw int, k int, out *float32)

func cpuid(leaf, sub uint32) (eax, ebx, ecx, edx uint32)
func xgetbv() (eax, edx uint32)

// useAVX2: the CPU has AVX2 and FMA, and the OS saves YMM state.
var useAVX2 = func() bool {
	max, _, _, _ := cpuid(0, 0)
	if max < 7 {
		return false
	}
	_, _, c1, _ := cpuid(1, 0)
	fma, osxsave, avx := c1&(1<<12) != 0, c1&(1<<27) != 0, c1&(1<<28) != 0
	if !fma || !osxsave || !avx {
		return false
	}
	if xcr0, _ := xgetbv(); xcr0&6 != 6 { // XMM and YMM state enabled
		return false
	}
	_, b7, _, _ := cpuid(7, 0)
	return b7&(1<<5) != 0 // AVX2
}()

// hasF16C: useAVX2 plus the F16C half-precision conversions.
var hasF16C = func() bool {
	if !useAVX2 {
		return false
	}
	_, _, c1, _ := cpuid(1, 0)
	return c1&(1<<29) != 0
}()

// Vector transcendentals (vmath_amd64.s); n a multiple of 8.

//go:noescape
func expAVX2(dst, src *float32, n int)

//go:noescape
func expSumAVX2(dst, src *float32, n int, sub float32) float32

//go:noescape
func eluAVX2(dst, src *float32, n int, alpha float32)

//go:noescape
func sigmoidAVX2(dst, src *float32, n int)

//go:noescape
func siluAVX2(dst, src *float32, n int)

//go:noescape
func erfAVX2(dst, src *float32, n int)

//go:noescape
func geluErfAVX2(dst, src *float32, n int)

//go:noescape
func geluTanhAVX2(dst, src *float32, n int)

// Row helpers (rowops_amd64.s); n a multiple of 8.

//go:noescape
func mulScalarAVX2(x *float32, n int, s float32)

//go:noescape
func divScalarAVX2(x *float32, n int, s float32)

//go:noescape
func addToAVX2(x, y *float32, n int)

//go:noescape
func addAVX2(dst, x, y *float32, n int)

//go:noescape
func maxAVX2(x *float32, n int) float32

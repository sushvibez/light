//go:build !amd64

package simd

const useAVX2 = false

const hasF16C = false

func dotAVX2(a, b *float32, n int) float32         { panic("unreachable") }
func axpyAVX2(alpha float32, x, y *float32, n int) { panic("unreachable") }
func dot4x3AVX2(a *float32, lda int, w *float32, ldw int, k int, out *float32) {
	panic("unreachable")
}
func dot4x3AccAVX2(a *float32, lda int, w *float32, ldw int, k int, acc, out *float32, tiles, flags int) {
	panic("unreachable")
}
func dot3x3AVX2(a *float32, lda int, w *float32, ldw int, k int, out *float32) {
	panic("unreachable")
}
func dot2x3AVX2(a *float32, lda int, w *float32, ldw int, k int, out *float32) {
	panic("unreachable")
}
func dot1x3AVX2(a *float32, w *float32, ldw int, k int, out *float32) { panic("unreachable") }

func expAVX2(dst, src *float32, n int)                         { panic("unreachable") }
func expSumAVX2(dst, src *float32, n int, sub float32) float32 { panic("unreachable") }
func eluAVX2(dst, src *float32, n int, alpha float32)          { panic("unreachable") }
func sigmoidAVX2(dst, src *float32, n int)                     { panic("unreachable") }
func siluAVX2(dst, src *float32, n int)                        { panic("unreachable") }
func erfAVX2(dst, src *float32, n int)                         { panic("unreachable") }
func geluErfAVX2(dst, src *float32, n int)                     { panic("unreachable") }
func geluTanhAVX2(dst, src *float32, n int)                    { panic("unreachable") }

func mulScalarAVX2(x *float32, n int, s float32) { panic("unreachable") }
func divScalarAVX2(x *float32, n int, s float32) { panic("unreachable") }
func addToAVX2(x, y *float32, n int)             { panic("unreachable") }
func addAVX2(dst, x, y *float32, n int)          { panic("unreachable") }
func maxAVX2(x *float32, n int) float32          { panic("unreachable") }

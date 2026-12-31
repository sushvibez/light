//go:build !arm64 || purego

package simd

import "unsafe"

const useNEON = false

// Without the NEON assembly the kernels are their Go models (neon_model.go),
// which the tests run on every architecture; the dispatch never picks them.

func dotNEON(a, b *float32, n int) float32 {
	return dotNEONGo(unsafe.Slice(a, n), unsafe.Slice(b, n))
}

func axpyNEON(alpha float32, x, y *float32, n int) {
	axpyGo(alpha, unsafe.Slice(x, n), unsafe.Slice(y, n))
}

func dot4x4NEON(a0, a1, a2, a3, w0, w1, w2, w3 *float32, k int, out *float32) {
	dot4x4Go(a0, a1, a2, a3, w0, w1, w2, w3, k, out)
}

func actPolyNEON(dst, src *float32, n int, mode int) {
	f := [...]func(float32) float32{ExpPoly, SigmoidPoly, TanhPoly}[mode]
	d, s := unsafe.Slice(dst, n), unsafe.Slice(src, n)
	for i, v := range s {
		d[i] = f(v)
	}
}

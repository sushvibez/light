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

func swooshNEON(x *float32, n int, shift, c float32) {
	xs := unsafe.Slice(x, n)
	for i, v := range xs {
		xs[i] = SoftplusPoly(v-shift) - float32(0.08*v) - c
	}
}

func expNEON(dst, src *float32, n int)      { laneModel(expM, dst, src, n) }
func sigmoidNEON(dst, src *float32, n int)  { laneModel(sigmoidM, dst, src, n) }
func siluNEON(dst, src *float32, n int)     { laneModel(siluM, dst, src, n) }
func erfNEON(dst, src *float32, n int)      { laneModel(erfM, dst, src, n) }
func geluErfNEON(dst, src *float32, n int)  { laneModel(geluErfM, dst, src, n) }
func geluTanhNEON(dst, src *float32, n int) { laneModel(geluTanhM, dst, src, n) }

func expSumNEON(dst, src *float32, n int, sub float32) float32 { return expSumM(dst, src, n, sub) }

func mulScalarNEON(x *float32, n int, s float32) {
	xs := unsafe.Slice(x, n)
	for i := range xs {
		xs[i] *= s
	}
}

func divScalarNEON(x *float32, n int, s float32) {
	xs := unsafe.Slice(x, n)
	for i := range xs {
		xs[i] /= s
	}
}

func addToNEON(x, y *float32, n int) {
	xs, ys := unsafe.Slice(x, n), unsafe.Slice(y, n)
	for i := range xs {
		xs[i] += ys[i]
	}
}

func mulAddNEON(dst, a, b *float32, n int) {
	d, as, bs := unsafe.Slice(dst, n), unsafe.Slice(a, n), unsafe.Slice(b, n)
	for i := range d {
		d[i] += float32(as[i] * bs[i])
	}
}

func maxNEON(x *float32, n int) float32 {
	xs := unsafe.Slice(x, n)
	m := xs[0]
	for _, v := range xs[1:] {
		m = max(m, v)
	}
	return m
}

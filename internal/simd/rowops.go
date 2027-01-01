package simd

// Row helpers of the fused attention kernel. Each is the plain loop's IEEE
// operation lane by lane (one rounding per element, no fused multiply-add),
// so the vector paths (AVX2, 8 lanes; NEON, 4) give the loop's bits.

// MulScalar sets x[i] *= s.
func MulScalar(x []float32, s float32) {
	n8 := 0
	if useAVX2 && len(x) >= 8 {
		n8 = len(x) &^ 7
		mulScalarAVX2(&x[0], n8, s)
	} else if useNEON && len(x) >= 4 {
		n8 = len(x) &^ 3
		mulScalarNEON(&x[0], n8, s)
	}
	for i := n8; i < len(x); i++ {
		x[i] *= s
	}
}

// DivScalar sets x[i] /= s.
func DivScalar(x []float32, s float32) {
	n8 := 0
	if useAVX2 && len(x) >= 8 {
		n8 = len(x) &^ 7
		divScalarAVX2(&x[0], n8, s)
	} else if useNEON && len(x) >= 4 {
		n8 = len(x) &^ 3
		divScalarNEON(&x[0], n8, s)
	}
	for i := n8; i < len(x); i++ {
		x[i] /= s
	}
}

// AddTo sets x[i] += y[i] over len(x) elements (y at least as long).
func AddTo(x, y []float32) {
	if len(x) == 0 {
		return
	}
	_ = y[len(x)-1]
	n8 := 0
	if useAVX2 && len(x) >= 8 {
		n8 = len(x) &^ 7
		addToAVX2(&x[0], &y[0], n8)
	} else if useNEON && len(x) >= 4 {
		n8 = len(x) &^ 3
		addToNEON(&x[0], &y[0], n8)
	}
	for i := n8; i < len(x); i++ {
		x[i] += y[i]
	}
}

// Add sets dst[i] = x[i] + y[i] over len(dst) elements (x and y at least
// as long; dst may be x or y). One IEEE add per element, as the loop.
func Add(dst, x, y []float32) {
	if len(dst) == 0 {
		return
	}
	_, _ = x[len(dst)-1], y[len(dst)-1]
	n8 := 0
	if useAVX2 && len(dst) >= 8 {
		n8 = len(dst) &^ 7
		addAVX2(&dst[0], &x[0], &y[0], n8)
	}
	for i := n8; i < len(dst); i++ {
		dst[i] = x[i] + y[i]
	}
}

// Max returns the largest element of a non-empty x without NaN (the value
// a loop keeping the first strict maximum finds; of equal zeros it may
// return either sign).
func Max(x []float32) float32 {
	m, i := x[0], 1
	if useAVX2 && len(x) >= 8 {
		i = len(x) &^ 7
		m = maxAVX2(&x[0], i)
	} else if useNEON && len(x) >= 4 {
		i = len(x) &^ 3
		m = maxNEON(&x[0], i)
	}
	for ; i < len(x); i++ {
		if x[i] > m {
			m = x[i]
		}
	}
	return m
}

package simd

import "math"

// Polynomial exp and ln as Telegram's TinyASR library computes them
// (kernels.rs), for ports that should follow its arithmetic: ExpPoly is
// 2^t = 2^i 2^f with the degree-5 Taylor polynomial of 2^f (relative error
// under 1e-4, x clamped to about ±87), LnPoly splits x = m 2^e with m in
// [sqrt(1/2), sqrt 2) and sums 2 atanh((m - 1) / (m + 1)) to s^11 (normal
// x > 0). Swoosh is softplus(v - shift) - 0.08 v - c in place (icefall's
// SwooshL / SwooshR) from those two; its AVX2 kernel does the same float32
// operations in the same order, so it gives the scalar form's bits (the
// NEON kernel too, on 4 lanes). Every
// product feeding a sum is rounded first (the float32() conversions: the
// release's Rust does not fuse, and arm64's Go compiler would), so every
// architecture computes the same bits, and the NEON kernel matches too.

// ExpPoly is e^x by the polynomial above.
func ExpPoly(x float32) float32 {
	t := min(max(x*math.Log2E, -126), 126)
	r := (t + 12582912) - 12582912 // t rounded to an integer
	if r > t {
		r--
	}
	f := t - r
	p := 1 + float32(f*(0.6931472+float32(f*(0.2402265+float32(f*(0.05550411+float32(f*(0.009618129+float32(f*0.001333355)))))))))
	return float32(math.Float32frombits((math.Float32bits(r+127+8388608)-0x4b000000)<<23) * p)
}

// LnPoly is ln x by the series above.
func LnPoly(x float32) float32 {
	b := math.Float32bits(x)
	e := int32(b-0x3f3504f3) >> 23
	m := math.Float32frombits(b - uint32(e)<<23)
	s := (m - 1) / (m + 1)
	z := s * s
	p := 2 + float32(z*(0.6666667+float32(z*(0.4+float32(z*(0.2857143+float32(z*(0.2222222+float32(z*0.1818182)))))))))
	return float32(float32(e)*math.Ln2) + float32(s*p)
}

// SoftplusPoly is log(1 + e^x) = max(x, 0) + ln(1 + e^-|x|).
func SoftplusPoly(x float32) float32 {
	return max(x, 0) + LnPoly(1+ExpPoly(-math.Float32frombits(math.Float32bits(x)&^(1<<31))))
}

// Swoosh sets x[i] = SoftplusPoly(x[i] - shift) - 0.08 x[i] - c.
func Swoosh(x []float32, shift, c float32) {
	n8 := 0
	switch {
	case useAVX2:
		n8 = len(x) &^ 7
		if n8 > 0 {
			swooshAVX2(&x[0], n8, shift, c)
		}
	case useNEON:
		n8 = len(x) &^ 3
		if n8 > 0 {
			swooshNEON(&x[0], n8, shift, c)
		}
	}
	for i := n8; i < len(x); i++ {
		v := x[i]
		x[i] = SoftplusPoly(v-shift) - float32(0.08*v) - c
	}
}

// swconst: the Swoosh kernel's constants, 8 lanes each (polyexp_amd64.s
// addresses them by index * 32).
var swconst = [...][8]float32{
	splatBits(0x7fffffff), // 0 ABS
	splat(math.Log2E),     // 1 LOG2E
	splat(-126),           // 2 N126
	splat(126),            // 3 P126
	splat(12582912),       // 4 RND
	splat(1),              // 5 ONE
	splat(0.001333355),    // 6 C5
	splat(0.009618129),    // 7 C4
	splat(0.05550411),     // 8 C3
	splat(0.2402265),      // 9 C2
	splat(0.6931472),      // 10 C1
	splat(127),            // 11 B127
	splat(8388608),        // 12 B23
	splatBits(0x4b000000), // 13 EXPOFF
	splatBits(0x3f3504f3), // 14 LNOFF
	splat(2),              // 15 TWO
	splat(0.1818182),      // 16 L5
	splat(0.2222222),      // 17 L4
	splat(0.2857143),      // 18 L3
	splat(0.4),            // 19 L2
	splat(0.6666667),      // 20 L1
	splat(math.Ln2),       // 21 LN2
	splat(0.08),           // 22 K008
}

// MulAdd sets dst[i] += a[i] * b[i] (a rounded product, then the sum: the
// plain loop's bits) for i < len(dst).
func MulAdd(dst, a, b []float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_, _ = a[n-1], b[n-1]
	n8 := 0
	if useAVX2 {
		n8 = n &^ 7
		if n8 > 0 {
			mulAddAVX2(&dst[0], &a[0], &b[0], n8)
		}
	} else if useNEON {
		n8 = n &^ 3
		if n8 > 0 {
			mulAddNEON(&dst[0], &a[0], &b[0], n8)
		}
	}
	for i := n8; i < n; i++ {
		dst[i] += float32(a[i] * b[i]) // unfused on arm64 too
	}
}

// SigmoidPoly is 1 / (1 + ExpPoly(-x)).
func SigmoidPoly(x float32) float32 { return 1 / (1 + ExpPoly(-x)) }

// TanhPoly is 1 - 2 / (ExpPoly(2x) + 1).
func TanhPoly(x float32) float32 { return 1 - 2/(ExpPoly(2*x)+1) }

// ExpPolyTo, SigmoidPolyTo and TanhPolyTo set dst[i] to ExpPoly,
// SigmoidPoly and TanhPoly of src[i] for i < len(src) (dst may be src);
// the AVX2 and NEON kernels give the scalar forms' bits.
func ExpPolyTo(dst, src []float32)     { actPoly(dst, src, 0, ExpPoly) }
func SigmoidPolyTo(dst, src []float32) { actPoly(dst, src, 1, SigmoidPoly) }
func TanhPolyTo(dst, src []float32)    { actPoly(dst, src, 2, TanhPoly) }

func actPoly(dst, src []float32, mode int, f func(float32) float32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n-1]
	n8 := 0
	switch {
	case useAVX2:
		n8 = n &^ 7
		if n8 > 0 {
			actPolyAVX2(&dst[0], &src[0], n8, mode)
		}
	case useNEON:
		n8 = n &^ 3
		if n8 > 0 {
			actPolyNEON(&dst[0], &src[0], n8, mode)
		}
	}
	for i := n8; i < n; i++ {
		dst[i] = f(src[i])
	}
}

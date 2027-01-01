package simd

import "math"

// Vector transcendentals on float32: Exp, ExpSum, Sigmoid, SiLU, Erf,
// GELUErf and GELUTanh. With AVX2 + FMA they run 8 lanes of Go assembly
// (Cephes-style range reduction and minimax polynomials), on arm64 the
// same operations on 4 NEON lanes (the same bits: vmath_model.go);
// otherwise they evaluate the float64 formulas below per element and
// round. dst and src
// may alias. Measured over float32 bit patterns against those formulas
// (vmath_test.go): exp 1.0 ulp, erf 2.4, sigmoid 2.3, SiLU 2.9, GELU-tanh
// 2.8, GELU-erf 5.0; GELU-tanh's far negative tail (output < |x|/10) is
// within ≈ |2y|·2⁻²³ relative, from rounding its float32 argument.
//
// exp(x) = 2ⁿ · e^r, n = round(x / ln 2), r = x − n ln 2 (two-part ln 2),
// e^r = 1 + r + r² P(r) (degree 5), 2ⁿ applied as two exponent scalings
// so results that round to subnormals come out right.
//
// erf(z) = z P(z²) (degree 6) for |z| < 1, else 1 − erfc(|z|) with
// erfc(z) = w · exp(−z² + F(w)), w = 1/(1 + z/2) (F degree 9, z ∈ [½, 10½]),
// z² carried as an exact hi + lo pair. GELU(x) = x/2 · (1 + erf(t)),
// t = x/√2, uses the erfc form directly outside −½ < t < 1, so the negative
// tail keeps its relative accuracy; GELU-tanh is x / (1 + e^{−2y}),
// y = √(2/π) (x + 0.044715 x³), the same function as x/2 (1 + tanh y)
// without the cancellation. The sigmoid and SiLU use e^{−|x|} (no overflow).

// vconst holds the kernels' constants, each splatted to 8 lanes; the
// assembly addresses them by index · 32 (see the #defines in
// vmath_amd64.s, which must follow this order).
var vconst = [...][8]float32{
	splat(1),                              // 0 ONE
	splat(1.44269504088896341),            // 1 LOG2E
	splat(0.693359375),                    // 2 EC1 (ln 2 = EC1 + EC2, EC1 exact in 9 bits)
	splat(-2.12194440e-4),                 // 3 EC2
	splat(1.9875691500e-4),                // 4 EP0 (e^r = 1 + r + r²(EP0 r⁵ … + EP5))
	splat(1.3981999507e-3),                // 5 EP1
	splat(8.3334519073e-3),                // 6 EP2
	splat(4.1665795894e-2),                // 7 EP3
	splat(1.6666665459e-1),                // 8 EP4
	splat(5.0000001201e-1),                // 9 EP5
	splatBits(127),                        // 10 BIAS
	splat(88.8),                           // 11 EXPHI (overflows to +Inf above)
	splat(-104),                           // 12 EXPLO (rounds to +0 below)
	splat(0.5),                            // 13 HALF
	splat(10),                             // 14 TEN (erf: erfc(10) rounds to 0 in 1 − erfc)
	splat(0.70710678118654752),            // 15 INVSQRT2
	splat(1.1283791),                      // 16 ES0 (erf(z)/z = Σ ESk z²ᵏ, |z| < 1)
	splat(-0.37612626),                    // 17 ES1
	splat(0.112835854),                    // 18 ES2
	splat(-0.026853813),                   // 19 ES3
	splat(0.0051883287),                   // 20 ES4
	splat(-0.0008010201),                  // 21 ES5
	splat(7.85388e-05),                    // 22 ES6
	splat(0.48),                           // 23 FW0 (F's expansion point in w)
	splat(-0.6986211),                     // 24 F0 (F(w) = Σ Fk (w − FW0)ᵏ, z ∈ [0.5, 10.5])
	splat(1.3372666),                      // 25 F1
	splat(0.21148151),                     // 26 F2
	splat(-0.36140898),                    // 27 F3
	splat(-0.18542771),                    // 28 F4
	splat(0.26591837),                     // 29 F5
	splat(0.1535305),                      // 30 F6
	splat(-0.2788784),                     // 31 F7
	splat(-0.0973212),                     // 32 F8
	splatBits(0x7fffffff),                 // 33 ABS
	splatBits(0x80000000),                 // 34 SIGN
	splat(-1.5957691216057308 * 0.044715), // 35 GT1 (−2y = x (GTM2C + GT1 x²))
	splat(-1.5957691216057308),            // 36 GTM2C (−2 √(2/π))
	splat(14.5),                           // 37 GCLAMP (GELU: |x| clamp, erfc(14.5/√2) → 0)
	splat(-0.5),                           // 38 NHALF
	splat(float32(math.Inf(-1))),          // 39 NINF (ExpSum tail padding)
	splatBits(0),                          // 40 ZERO
	splat(0.2529947),                      // 41 F9
}

func splat(v float32) (s [8]float32) {
	for i := range s {
		s[i] = v
	}
	return
}

func splatBits(b uint32) [8]float32 { return splat(math.Float32frombits(b)) }

// vec runs an 8-lane kernel over len(src) values: whole vectors in place,
// the tail through a padded copy, so every element gets the same lanes'
// arithmetic whatever its position.
func vec(dst, src []float32, avx, neon func(dst, src *float32, n int), ref func(float64) float64) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n-1]
	k := avx
	if useNEON {
		k = neon
	} else if !useAVX2 {
		for i, v := range src {
			dst[i] = float32(ref(float64(v)))
		}
		return
	}
	n8 := n &^ 7
	if n8 > 0 {
		k(&dst[0], &src[0], n8)
	}
	if n8 < n {
		var b [8]float32
		copy(b[:], src[n8:])
		k(&b[0], &b[0], 8)
		copy(dst[n8:n], b[:])
	}
}

// one evaluates a kernel at a single value (strided callers), with the
// same result the slice form gives at any position.
func one(x float32, avx, neon func(dst, src *float32, n int), ref func(float64) float64) float32 {
	k := avx
	if useNEON {
		k = neon
	} else if !useAVX2 {
		return float32(ref(float64(x)))
	}
	var b [8]float32
	b[0] = x
	k(&b[0], &b[0], 8)
	return b[0]
}

// Reference formulas (the fallback, and what the tests compare against),
// in forms without cancellation in the tails: 1 + erf(t) as erfc(−t),
// 1 + tanh(y) as 2 / (1 + e^{−2y}), the sigmoid from e^{−|x|}.
func expRef(x float64) float64 { return math.Exp(x) }
func sigmoidRef(x float64) float64 {
	if x < 0 {
		e := math.Exp(x)
		return e / (1 + e)
	}
	return 1 / (1 + math.Exp(-x))
}
func siluRef(x float64) float64    { return x * sigmoidRef(x) }
func erfRef(x float64) float64     { return math.Erf(x) }
func geluErfRef(x float64) float64 { return 0.5 * x * math.Erfc(-x/math.Sqrt2) }
func geluTanhRef(x float64) float64 {
	return x / (1 + math.Exp(-2*math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x)))
}

// Exp sets dst[i] = e^{src[i]}.
func Exp(dst, src []float32) { vec(dst, src, expAVX2, expNEON, expRef) }

// Sigmoid sets dst[i] = 1 / (1 + e^{−src[i]}).
func Sigmoid(dst, src []float32) { vec(dst, src, sigmoidAVX2, sigmoidNEON, sigmoidRef) }

// SiLU sets dst[i] = src[i] / (1 + e^{−src[i]}).
func SiLU(dst, src []float32) { vec(dst, src, siluAVX2, siluNEON, siluRef) }

// Erf sets dst[i] = erf(src[i]).
func Erf(dst, src []float32) { vec(dst, src, erfAVX2, erfNEON, erfRef) }

// GELUErf sets dst[i] = x/2 · (1 + erf(x/√2)), x = src[i] (exact GELU).
func GELUErf(dst, src []float32) { vec(dst, src, geluErfAVX2, geluErfNEON, geluErfRef) }

// GELUTanh sets dst[i] to the tanh-approximated GELU
// x/2 · (1 + tanh(√(2/π) (x + 0.044715 x³))).
func GELUTanh(dst, src []float32) { vec(dst, src, geluTanhAVX2, geluTanhNEON, geluTanhRef) }

// ELU sets dst[i] = x for x > 0, else alpha·(eˣ − 1), x = src[i], with
// Exp's eˣ; the subtraction is in float32, so near zero the result is
// within about alpha·6e-8 absolute (not relative) of alpha·expm1(x). AVX2
// runs it in one pass (eluAVX2); elsewhere Exp on chunks, with the same
// bits.
func ELU(dst, src []float32, alpha float32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n-1]
	if useAVX2 {
		n8 := n &^ 7
		if n8 > 0 {
			eluAVX2(&dst[0], &src[0], n8, alpha)
		}
		if n8 < n {
			var b [8]float32
			copy(b[:], src[n8:])
			eluAVX2(&b[0], &b[0], 8, alpha)
			copy(dst[n8:n], b[:])
		}
		return
	}
	eluGo(dst, src, alpha)
}

// eluGo: the sign bit splits x into a negative part (exp'd) and a
// non-negative part p, ELU = p + alpha·(e^{neg} − 1), branch-free.
func eluGo(dst, src []float32, alpha float32) {
	n := len(src)
	var buf [512]float32
	for i := 0; i < n; i += len(buf) {
		s := src[i:min(i+len(buf), n)]
		d := dst[i : i+len(s)]
		e := buf[:len(s)]
		for j, v := range s {
			b := math.Float32bits(v)
			e[j] = math.Float32frombits(b & uint32(int32(b)>>31))
		}
		Exp(e, e)
		for j, v := range s {
			b := math.Float32bits(v)
			d[j] = math.Float32frombits(b&^uint32(int32(b)>>31)) + alpha*(e[j]-1)
		}
	}
}

// Exp1, Sigmoid1, SiLU1, Erf1, GELUErf1 and GELUTanh1 are the one-value
// forms (bit-identical to the slice forms).
func Exp1(x float32) float32      { return one(x, expAVX2, expNEON, expRef) }
func Sigmoid1(x float32) float32  { return one(x, sigmoidAVX2, sigmoidNEON, sigmoidRef) }
func SiLU1(x float32) float32     { return one(x, siluAVX2, siluNEON, siluRef) }
func Erf1(x float32) float32      { return one(x, erfAVX2, erfNEON, erfRef) }
func GELUErf1(x float32) float32  { return one(x, geluErfAVX2, geluErfNEON, geluErfRef) }
func GELUTanh1(x float32) float32 { return one(x, geluTanhAVX2, geluTanhNEON, geluTanhRef) }

// ExpSum sets dst[i] = e^{src[i] − sub} and returns Σ dst[i] (the
// softmax numerator and denominator in one pass; the sum is accumulated
// in 8 float32 lanes).
func ExpSum(dst, src []float32, sub float32) float32 {
	n := len(src)
	if n == 0 {
		return 0
	}
	_ = dst[n-1]
	k := expSumAVX2
	if useNEON {
		k = expSumNEON
	} else if !useAVX2 {
		var s float32
		for i, v := range src {
			e := float32(math.Exp(float64(v - sub)))
			dst[i] = e
			s += e
		}
		return s
	}
	n8 := n &^ 7
	var s float32
	if n8 > 0 {
		s = k(&dst[0], &src[0], n8, sub)
	}
	if n8 < n {
		b := vconst[39]
		copy(b[:], src[n8:])
		s += k(&b[0], &b[0], 8, sub)
		copy(dst[n8:n], b[:])
	}
	return s
}

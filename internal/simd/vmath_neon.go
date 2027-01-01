package simd

// vc4 holds the NEON transcendentals' per-iteration constants as 4-lane
// rows (vmath_arm64.s loads them in order, several rows per VLD1): the
// vconst entries listed, in this order.
var vc4 = func() (t [26][4]float32) {
	for i, k := range [...]int{
		15, 38, 37, // 0 INVSQRT2, 1 NHALF, 2 GCLAMP
		22, 21, 20, 19, 18, 17, 16, // 3..9 ES6..ES0
		14, 13, 23, // 10 TEN, 11 HALF, 12 FW0
		41, 32, 31, 30, 29, 28, 27, 26, 25, 24, // 13..22 F9..F0
		34, 35, 36, // 23 SIGN, 24 GT1, 25 GTM2C
	} {
		copy(t[i][:], vconst[k][:4])
	}
	return
}()

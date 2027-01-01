//go:build arm64 && !purego

#include "textflag.h"

// The vector transcendentals of vmath_amd64.s on 4 NEON lanes, operation
// for operation (vmath_model.go is the lane-by-lane form both follow):
// VFMADD / VFNMADD become FMLA / FMLS (fused), VROUNDPS $0 FRINTN,
// VBLENDVPS a sign or compare mask and EOR / AND / EOR. So each lane gives
// the AVX2 kernel's bits. Plan 9 operand order: VFMLA Vm, Vn, Vd is
// Vd += Vn·Vm; VFSUB Vm, Vn, Vd and VFDIV Vm, Vn, Vd are Vn − Vm and
// Vn / Vm; VFCMGT Vm, Vn, Vd is Vn > Vm.
//
// Resident in every kernel: V16 EXPHI, V17 EXPLO, V18 LOG2E, V19 EC1,
// V20 EC2, V21..V26 EP0..EP5, V27 ONE, V28 BIAS (integer 127).

#define LOADC(idx, reg) \
	MOVD $·vconst+(idx*32)(SB), R5; \
	VLD1 (R5), [reg.S4]

#define EXPCONSTS \
	LOADC(11, V16); \
	LOADC(12, V17); \
	LOADC(1, V18); \
	LOADC(2, V19); \
	LOADC(3, V20); \
	LOADC(4, V21); \
	LOADC(5, V22); \
	LOADC(6, V23); \
	LOADC(7, V24); \
	LOADC(8, V25); \
	LOADC(9, V26); \
	LOADC(0, V27); \
	LOADC(10, V28)

// EXPPOLY: V0 = r, V1 = n (integral) → V0 = e^r · 2ⁿ, 2ⁿ as
// 2^{n>>1} · 2^{n − n>>1}. Clobbers V1..V5. p = EP0, then p = fma(p, r,
// EPk) with the constant as the FMLA accumulator, p = fma(p, r², r),
// p + 1.
#define EXPPOLY \
	VORR    V22.B16, V22.B16, V5.B16; \
	VFMLA   V0.S4, V21.S4, V5.S4; \
	VORR    V23.B16, V23.B16, V2.B16; \
	VFMLA   V0.S4, V5.S4, V2.S4; \
	VORR    V24.B16, V24.B16, V5.B16; \
	VFMLA   V0.S4, V2.S4, V5.S4; \
	VORR    V25.B16, V25.B16, V2.B16; \
	VFMLA   V0.S4, V5.S4, V2.S4; \
	VORR    V26.B16, V26.B16, V5.B16; \
	VFMLA   V0.S4, V2.S4, V5.S4; \
	WORD   $0x6e20dc03 /* VFMUL V0.S4, V0.S4, V3.S4 */; \
	VORR    V0.B16, V0.B16, V2.B16; \
	VFMLA   V3.S4, V5.S4, V2.S4; \
	WORD   $0x4e3bd442 /* VFADD V27.S4, V2.S4, V2.S4 */; \
	WORD   $0x4ea1b821 /* VFCVTZS V1.S4, V1.S4 */; \
	WORD   $0x4f3f0424 /* VSSHR $1, V1.S4, V4.S4 */; \
	VSUB    V4.S4, V1.S4, V1.S4; \
	VADD    V28.S4, V4.S4, V4.S4; \
	VSHL    $23, V4.S4, V4.S4; \
	VADD    V28.S4, V1.S4, V1.S4; \
	VSHL    $23, V1.S4, V1.S4; \
	WORD   $0x6e24dc42 /* VFMUL V4.S4, V2.S4, V2.S4 */; \
	WORD   $0x6e21dc40 /* VFMUL V1.S4, V2.S4, V0.S4 */

// EXPV0: V0 = e^{V0} (clamped to [EXPLO, EXPHI] first). Clobbers V1..V5.
#define EXPV0 \
	WORD   $0x4eb0f400 /* VFMIN V16.S4, V0.S4, V0.S4 */; \
	WORD   $0x4e31f400 /* VFMAX V17.S4, V0.S4, V0.S4 */; \
	WORD   $0x6e32dc01 /* VFMUL V18.S4, V0.S4, V1.S4 */; \
	WORD   $0x4e218821 /* VFRINTN V1.S4, V1.S4 */; \
	WORD   $0x4eb3cc20 /* VFMLS V19.S4, V1.S4, V0.S4 */; \
	WORD   $0x4eb4cc20 /* VFMLS V20.S4, V1.S4, V0.S4 */; \
	EXPPOLY

// EXP2V0: V0 = e^{a + b}, a = V0, b = V6 (vmath_amd64.s's EXP2Y0).
// Clobbers V1..V5.
#define EXP2V0 \
	WORD   $0x4e26d401 /* VFADD V6.S4, V0.S4, V1.S4 */; \
	WORD   $0x6e32dc21 /* VFMUL V18.S4, V1.S4, V1.S4 */; \
	WORD   $0x4e218821 /* VFRINTN V1.S4, V1.S4 */; \
	WORD   $0x4eb3cc20 /* VFMLS V19.S4, V1.S4, V0.S4 */; \
	WORD   $0x4e26d400 /* VFADD V6.S4, V0.S4, V0.S4 */; \
	WORD   $0x4eb4cc20 /* VFMLS V20.S4, V1.S4, V0.S4 */; \
	EXPPOLY

// FPOLY: V6 = F(w) for v = w − FW0 in vreg, the coefficients F9..F0 read
// from R6 onward (vc4 rows 13..22). Clobbers V0..V5.
#define FPOLY(vreg) \
	VLD1.P 64(R6), [V0.S4, V1.S4, V2.S4, V3.S4]; \
	VFMLA  vreg.S4, V0.S4, V1.S4; \
	VFMLA  vreg.S4, V1.S4, V2.S4; \
	VFMLA  vreg.S4, V2.S4, V3.S4; \
	VLD1.P 48(R6), [V0.S4, V1.S4, V2.S4]; \
	VFMLA  vreg.S4, V3.S4, V0.S4; \
	VFMLA  vreg.S4, V0.S4, V1.S4; \
	VFMLA  vreg.S4, V1.S4, V2.S4; \
	VLD1.P 48(R6), [V4.S4, V5.S4, V6.S4]; \
	VFMLA  vreg.S4, V2.S4, V4.S4; \
	VFMLA  vreg.S4, V4.S4, V5.S4; \
	VFMLA  vreg.S4, V5.S4, V6.S4

// ERFPOLY: V2 = P(s), s = V7 or V9 (sreg), the coefficients ES6..ES0
// read from R6 onward (vc4 rows 3..9); the caller multiplies by z.
// Clobbers V0, V1, V10..V13.
#define ERFPOLY(sreg) \
	VLD1.P 64(R6), [V10.S4, V11.S4, V12.S4, V13.S4]; \
	VFMLA  sreg.S4, V10.S4, V11.S4; \
	VFMLA  sreg.S4, V11.S4, V12.S4; \
	VFMLA  sreg.S4, V12.S4, V13.S4; \
	VLD1.P 48(R6), [V0.S4, V1.S4, V2.S4]; \
	VFMLA  sreg.S4, V13.S4, V0.S4; \
	VFMLA  sreg.S4, V0.S4, V1.S4; \
	VFMLA  sreg.S4, V1.S4, V2.S4

// SELECT(mask, a, b, tmp): b = mask ? a : b, bit by bit (the blend);
// clobbers tmp.
#define SELECT(mask, a, b, tmp) \
	VEOR a.B16, b.B16, tmp.B16; \
	VAND mask.B16, tmp.B16, tmp.B16; \
	VEOR tmp.B16, b.B16, b.B16

#define LOOPHEAD \
	MOVD dst+0(FP), R0; \
	MOVD src+8(FP), R1; \
	MOVD n+16(FP), R2; \
	EXPCONSTS

// func expNEON(dst, src *float32, n int); n a multiple of 4, > 0.
TEXT ·expNEON(SB), NOSPLIT, $0-24
	LOOPHEAD

exploop:
	VLD1.P 16(R1), [V0.S4]
	EXPV0
	VST1.P [V0.S4], 16(R0)
	SUBS   $4, R2
	BNE    exploop
	RET

// func expSumNEON(dst, src *float32, n int, sub float32) float32; n a
// multiple of 8, > 0. Element i is summed into lane i % 8 (V30 lanes 0..3,
// V31 lanes 4..7), then ((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7)):
// the AVX2 kernel's order.
TEXT ·expSumNEON(SB), NOSPLIT, $0-36
	LOOPHEAD
	FMOVS sub+24(FP), F7
	VDUP  V7.S[0], V7.S4
	VEOR  V30.B16, V30.B16, V30.B16
	VEOR  V31.B16, V31.B16, V31.B16

esloop:
	VLD1.P 16(R1), [V0.S4]
	WORD   $0x4ea7d400 /* VFSUB V7.S4, V0.S4, V0.S4 */
	EXPV0
	VST1.P [V0.S4], 16(R0)
	WORD   $0x4e20d7de /* VFADD V0.S4, V30.S4, V30.S4 */
	VLD1.P 16(R1), [V0.S4]
	WORD   $0x4ea7d400 /* VFSUB V7.S4, V0.S4, V0.S4 */
	EXPV0
	VST1.P [V0.S4], 16(R0)
	WORD   $0x4e20d7ff /* VFADD V0.S4, V31.S4, V31.S4 */
	SUBS   $8, R2
	BNE    esloop

	WORD   $0x4e3fd7de /* VFADD V31.S4, V30.S4, V30.S4 */
	WORD   $0x6e3ed7de /* VFADDP V30.S4, V30.S4, V30.S4 */
	WORD   $0x6e3ed7de /* VFADDP V30.S4, V30.S4, V30.S4 */
	FMOVS  F30, ret+32(FP)
	RET

// SIGNUM: V8 = x → V10 = num, V9 = 1 + e, e = e^{−|x|}, num = e for a set
// sign bit else 1. Clobbers V0..V5.
#define SIGNUM \
	WORD   $0x4ea0f900 /* VFABS V8.S4, V0.S4 */; \
	WORD   $0x6ea0f800 /* VFNEG V0.S4, V0.S4 */; \
	EXPV0; \
	WORD   $0x4e3bd409 /* VFADD V27.S4, V0.S4, V9.S4 */; \
	WORD   $0x4f210501 /* VSSHR $31, V8.S4, V1.S4 */; \
	VORR  V27.B16, V27.B16, V10.B16; \
	SELECT(V1, V0, V10, V2)

// func sigmoidNEON(dst, src *float32, n int); n a multiple of 4, > 0.
TEXT ·sigmoidNEON(SB), NOSPLIT, $0-24
	LOOPHEAD

sgloop:
	VLD1.P 16(R1), [V8.S4]
	SIGNUM
	WORD   $0x6e29fd40 /* VFDIV V9.S4, V10.S4, V0.S4 */
	VST1.P [V0.S4], 16(R0)
	SUBS   $4, R2
	BNE    sgloop
	RET

// func siluNEON(dst, src *float32, n int); n a multiple of 4, > 0.
TEXT ·siluNEON(SB), NOSPLIT, $0-24
	LOOPHEAD

slloop:
	VLD1.P 16(R1), [V8.S4]
	SIGNUM
	WORD   $0x6e28dd4a /* VFMUL V8.S4, V10.S4, V10.S4 */
	WORD   $0x6e29fd40 /* VFDIV V9.S4, V10.S4, V0.S4 */
	VST1.P [V0.S4], 16(R0)
	SUBS   $4, R2
	BNE    slloop
	RET

// func geluTanhNEON(dst, src *float32, n int); n a multiple of 4, > 0.
// x / (1 + e^{−2y}), −2y = x · fma(GT1, x², GTM2C).
TEXT ·geluTanhNEON(SB), NOSPLIT, $0-24
	LOOPHEAD
	MOVD $·vc4+(24*16)(SB), R6
	VLD1 (R6), [V11.S4, V12.S4] // GT1, GTM2C

gtloop:
	VLD1.P 16(R1), [V8.S4]
	WORD   $0x6e28dd00 /* VFMUL V8.S4, V8.S4, V0.S4 */
	VORR   V12.B16, V12.B16, V9.B16
	VFMLA  V0.S4, V11.S4, V9.S4
	WORD   $0x6e28dd20 /* VFMUL V8.S4, V9.S4, V0.S4 */
	EXPV0
	WORD   $0x4e3bd400 /* VFADD V27.S4, V0.S4, V0.S4 */
	WORD   $0x6e20fd00 /* VFDIV V0.S4, V8.S4, V0.S4 */
	VST1.P [V0.S4], 16(R0)
	SUBS   $4, R2
	BNE    gtloop
	RET

// func erfNEON(dst, src *float32, n int); n a multiple of 4, > 0.
// |x| < 1: x · P(x²); else ±(1 − erfc(z)), z = min(|x|, 10),
// erfc = w · e^{−hi + (F(w) − lo)}, z² = hi + lo exactly, w = 1/(1 + z/2).
TEXT ·erfNEON(SB), NOSPLIT, $0-24
	LOOPHEAD

erfloop:
	VLD1.P 16(R1), [V8.S4]
	MOVD   $·vc4+(3*16)(SB), R6
	WORD   $0x6e28dd09 /* VFMUL V8.S4, V8.S4, V9.S4 */
	ERFPOLY(V9)
	WORD   $0x6e28dc4a /* VFMUL V8.S4, V2.S4, V10.S4 */             // small = x P(x²)

	VLD1.P 48(R6), [V12.S4, V13.S4, V14.S4] // TEN, HALF, FW0
	WORD   $0x4ea0f90b /* VFABS V8.S4, V11.S4 */
	WORD   $0x4eacf56b /* VFMIN V12.S4, V11.S4, V11.S4 */           // z
	WORD   $0x6e2bdd67 /* VFMUL V11.S4, V11.S4, V7.S4 */            // hi
	WORD   $0x6ea0f8e9 /* VFNEG V7.S4, V9.S4 */
	VFMLA  V11.S4, V11.S4, V9.S4            // lo = fma(z, z, −hi)
	VORR   V27.B16, V27.B16, V15.B16
	VFMLA  V11.S4, V13.S4, V15.S4           // 1 + z/2
	WORD   $0x6e2fff6f /* VFDIV V15.S4, V27.S4, V15.S4 */           // w
	WORD   $0x4eaed5ee /* VFSUB V14.S4, V15.S4, V14.S4 */           // w − FW0
	FPOLY(V14)
	WORD   $0x4ea9d4c6 /* VFSUB V9.S4, V6.S4, V6.S4 */              // b = F − lo
	WORD   $0x6ea0f8e0 /* VFNEG V7.S4, V0.S4 */                     // a = −hi
	EXP2V0
	WORD   $0x6e2fdc00 /* VFMUL V15.S4, V0.S4, V0.S4 */
	WORD   $0x4ea0d760 /* VFSUB V0.S4, V27.S4, V0.S4 */             // 1 − erfc
	VLD1   (R6), [V1.S4]                    // SIGN
	VAND   V8.B16, V1.B16, V1.B16
	VORR   V1.B16, V0.B16, V0.B16
	WORD   $0x6eabe762 /* VFCMGT V11.S4, V27.S4, V2.S4 */            // z < 1
	SELECT(V2, V10, V0, V3)
	VST1.P [V0.S4], 16(R0)
	SUBS   $4, R2
	BNE    erfloop
	RET

// func geluErfNEON(dst, src *float32, n int); n a multiple of 4, > 0.
// x · f, f = (1 + erf(t))/2 for −1/2 < t < 1 (t = x/√2), else erfc(|t|)/2
// for a set sign bit and 1 − erfc(t)/2 otherwise, x clamped to ±GCLAMP.
TEXT ·geluErfNEON(SB), NOSPLIT, $0-24
	LOOPHEAD

geloop:
	VLD1.P 16(R1), [V8.S4]
	MOVD   $·vc4(SB), R6
	VLD1.P 48(R6), [V29.S4, V30.S4, V31.S4] // INVSQRT2, NHALF, GCLAMP
	WORD   $0x6e3ddd09 /* VFMUL V29.S4, V8.S4, V9.S4 */             // t
	WORD   $0x6e29dd27 /* VFMUL V9.S4, V9.S4, V7.S4 */
	ERFPOLY(V7)
	WORD   $0x6e29dc4a /* VFMUL V9.S4, V2.S4, V10.S4 */             // t P(t²)
	VLD1.P 48(R6), [V12.S4, V13.S4, V14.S4] // TEN (unused), HALF, FW0
	VORR   V13.B16, V13.B16, V11.B16
	VFMLA  V10.S4, V13.S4, V11.S4           // small = fma(HALF, t P, HALF)
	WORD   $0x6ea9e76c /* VFCMGT V9.S4, V27.S4, V12.S4 */            // t < 1
	WORD   $0x6ebee52a /* VFCMGT V30.S4, V9.S4, V10.S4 */            // t > −1/2
	VAND   V10.B16, V12.B16, V12.B16

	WORD   $0x4ebff50a /* VFMIN V31.S4, V8.S4, V10.S4 */
	WORD   $0x6ea0fbe9 /* VFNEG V31.S4, V9.S4 */
	WORD   $0x4e29f54a /* VFMAX V9.S4, V10.S4, V10.S4 */            // xc
	WORD   $0x6e2add47 /* VFMUL V10.S4, V10.S4, V7.S4 */            // hi
	WORD   $0x6ea0f8e9 /* VFNEG V7.S4, V9.S4 */
	VFMLA  V10.S4, V10.S4, V9.S4            // lo
	WORD   $0x4ea0f94a /* VFABS V10.S4, V10.S4 */
	WORD   $0x6e3ddd4a /* VFMUL V29.S4, V10.S4, V10.S4 */           // z
	VORR   V27.B16, V27.B16, V15.B16
	VFMLA  V10.S4, V13.S4, V15.S4
	WORD   $0x6e2fff6f /* VFDIV V15.S4, V27.S4, V15.S4 */           // w
	WORD   $0x4eaed5ee /* VFSUB V14.S4, V15.S4, V14.S4 */
	FPOLY(V14)
	WORD   $0x4eadcd26 /* VFMLS V13.S4, V9.S4, V6.S4 */             // b = F − lo/2
	WORD   $0x6e3edce0 /* VFMUL V30.S4, V7.S4, V0.S4 */             // a = −hi/2
	EXP2V0
	WORD   $0x6e2fdc00 /* VFMUL V15.S4, V0.S4, V0.S4 */             // erfc
	WORD   $0x6e2ddc01 /* VFMUL V13.S4, V0.S4, V1.S4 */             // c/2
	WORD   $0x4ea1d762 /* VFSUB V1.S4, V27.S4, V2.S4 */             // 1 − c/2
	WORD   $0x4f210503 /* VSSHR $31, V8.S4, V3.S4 */
	SELECT(V3, V1, V2, V4)
	SELECT(V12, V11, V2, V4)
	WORD   $0x6e28dc40 /* VFMUL V8.S4, V2.S4, V0.S4 */
	VST1.P [V0.S4], 16(R0)
	SUBS   $4, R2
	BNE    geloop
	RET

// Row helpers (rowops.go) and MulAdd: the plain loops' IEEE operations
// lane by lane; n a multiple of 4, > 0.

// func mulScalarNEON(x *float32, n int, s float32)
TEXT ·mulScalarNEON(SB), NOSPLIT, $0-20
	MOVD  x+0(FP), R0
	MOVD  n+8(FP), R2
	FMOVS s+16(FP), F1
	VDUP  V1.S[0], V1.S4

mulloop:
	VLD1   (R0), [V0.S4]
	WORD   $0x6e21dc00 /* VFMUL V1.S4, V0.S4, V0.S4 */
	VST1.P [V0.S4], 16(R0)
	SUBS   $4, R2
	BNE    mulloop
	RET

// func divScalarNEON(x *float32, n int, s float32)
TEXT ·divScalarNEON(SB), NOSPLIT, $0-20
	MOVD  x+0(FP), R0
	MOVD  n+8(FP), R2
	FMOVS s+16(FP), F1
	VDUP  V1.S[0], V1.S4

divloop:
	VLD1   (R0), [V0.S4]
	WORD   $0x6e21fc00 /* VFDIV V1.S4, V0.S4, V0.S4 */
	VST1.P [V0.S4], 16(R0)
	SUBS   $4, R2
	BNE    divloop
	RET

// func addToNEON(x, y *float32, n int)
TEXT ·addToNEON(SB), NOSPLIT, $0-24
	MOVD x+0(FP), R0
	MOVD y+8(FP), R1
	MOVD n+16(FP), R2

addloop:
	VLD1   (R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	WORD   $0x4e21d400 /* VFADD V1.S4, V0.S4, V0.S4 */
	VST1.P [V0.S4], 16(R0)
	SUBS   $4, R2
	BNE    addloop
	RET

// func mulAddNEON(dst, a, b *float32, n int)
// dst[i] += a[i]·b[i], the product rounded first (FMUL, then FADD).
TEXT ·mulAddNEON(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R3
	MOVD n+24(FP), R2

maloop:
	VLD1   (R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	VLD1.P 16(R3), [V2.S4]
	WORD   $0x6e22dc21 /* VFMUL V2.S4, V1.S4, V1.S4 */
	WORD   $0x4e21d400 /* VFADD V1.S4, V0.S4, V0.S4 */
	VST1.P [V0.S4], 16(R0)
	SUBS   $4, R2
	BNE    maloop
	RET

// func maxNEON(x *float32, n int) float32; no NaN in x.
TEXT ·maxNEON(SB), NOSPLIT, $0-20
	MOVD   x+0(FP), R0
	MOVD   n+8(FP), R2
	VLD1.P 16(R0), [V0.S4]
	SUBS   $4, R2
	BEQ    maxreduce

maxloop:
	VLD1.P 16(R0), [V1.S4]
	WORD   $0x4e21f400 /* VFMAX V1.S4, V0.S4, V0.S4 */
	SUBS   $4, R2
	BNE    maxloop

maxreduce:
	WORD   $0x6e30f800 /* VFMAXV V0.S4, V0 */
	FMOVS  F0, ret+16(FP)
	RET

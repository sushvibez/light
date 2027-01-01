//go:build amd64

#include "textflag.h"

// Constants: rows of ·vconst (vmath.go), 32 bytes each.
#define ONE ·vconst+0(SB)
#define LOG2E ·vconst+32(SB)
#define EC1 ·vconst+64(SB)
#define EC2 ·vconst+96(SB)
#define EP0 ·vconst+128(SB)
#define EP1 ·vconst+160(SB)
#define EP2 ·vconst+192(SB)
#define EP3 ·vconst+224(SB)
#define EP4 ·vconst+256(SB)
#define EP5 ·vconst+288(SB)
#define BIAS ·vconst+320(SB)
#define EXPHI ·vconst+352(SB)
#define EXPLO ·vconst+384(SB)
#define HALF ·vconst+416(SB)
#define TEN ·vconst+448(SB)
#define INVSQRT2 ·vconst+480(SB)
#define ES0 ·vconst+512(SB)
#define ES1 ·vconst+544(SB)
#define ES2 ·vconst+576(SB)
#define ES3 ·vconst+608(SB)
#define ES4 ·vconst+640(SB)
#define ES5 ·vconst+672(SB)
#define ES6 ·vconst+704(SB)
#define FW0 ·vconst+736(SB)
#define F0 ·vconst+768(SB)
#define F1 ·vconst+800(SB)
#define F2 ·vconst+832(SB)
#define F3 ·vconst+864(SB)
#define F4 ·vconst+896(SB)
#define F5 ·vconst+928(SB)
#define F6 ·vconst+960(SB)
#define F7 ·vconst+992(SB)
#define F8 ·vconst+1024(SB)
#define ABS ·vconst+1056(SB)
#define SIGN ·vconst+1088(SB)
#define GT1 ·vconst+1120(SB)
#define GTM2C ·vconst+1152(SB)
#define GCLAMP ·vconst+1184(SB)
#define NHALF ·vconst+1216(SB)
#define F9 ·vconst+1312(SB)

// EXPPOLY: Y0 = r, Y1 = n (float, integral) → Y0 = e^r · 2ⁿ. Clobbers Y1–Y4.
// 2ⁿ is applied as 2^{n>>1} · 2^{n − n>>1}, both normal for n ∈ [−150, 128].
#define EXPPOLY \
	VMOVUPS     EP0, Y2; \
	VFMADD213PS EP1, Y0, Y2; \
	VFMADD213PS EP2, Y0, Y2; \
	VFMADD213PS EP3, Y0, Y2; \
	VFMADD213PS EP4, Y0, Y2; \
	VFMADD213PS EP5, Y0, Y2; \
	VMULPS      Y0, Y0, Y3; \
	VFMADD213PS Y0, Y3, Y2; \
	VADDPS      ONE, Y2, Y2; \
	VCVTPS2DQ   Y1, Y1; \
	VPSRAD      $1, Y1, Y4; \
	VPSUBD      Y4, Y1, Y1; \
	VPADDD      BIAS, Y4, Y4; \
	VPSLLD      $23, Y4, Y4; \
	VPADDD      BIAS, Y1, Y1; \
	VPSLLD      $23, Y1, Y1; \
	VMULPS      Y4, Y2, Y2; \
	VMULPS      Y1, Y2, Y0

// EXPY0: Y0 = e^{Y0}. Clobbers Y1–Y4. The clamps keep x as the NaN-
// propagating operand.
#define EXPY0 \
	VMOVUPS      EXPHI, Y1; \
	VMINPS       Y0, Y1, Y0; \
	VMOVUPS      EXPLO, Y1; \
	VMAXPS       Y0, Y1, Y0; \
	VMULPS       LOG2E, Y0, Y1; \
	VROUNDPS     $0, Y1, Y1; \
	VFNMADD231PS EC1, Y1, Y0; \
	VFNMADD231PS EC2, Y1, Y0; \
	EXPPOLY

// EXP2Y0: Y0 = e^{a + b}, a = Y0, b = Y5 small (|b| ≲ 2). For |a| ≥ 1,
// a − n·EC1 is exact (Sterbenz), so a's full precision survives a large
// argument (below that it rounds once, ≤ ½ ulp). No clamping (callers
// bound a + b to [−110, 0]). Clobbers Y1–Y4.
#define EXP2Y0 \
	VADDPS       Y5, Y0, Y1; \
	VMULPS       LOG2E, Y1, Y1; \
	VROUNDPS     $0, Y1, Y1; \
	VFNMADD231PS EC1, Y1, Y0; \
	VADDPS       Y5, Y0, Y0; \
	VFNMADD231PS EC2, Y1, Y0; \
	EXPPOLY

// ERFSMALL(s, z, out): out = z · P(s), s = z² (erf for |z| < 1).
#define ERFSMALL(s, z, out) \
	VMOVUPS     ES6, out; \
	VFMADD213PS ES5, s, out; \
	VFMADD213PS ES4, s, out; \
	VFMADD213PS ES3, s, out; \
	VFMADD213PS ES2, s, out; \
	VFMADD213PS ES1, s, out; \
	VFMADD213PS ES0, s, out; \
	VMULPS      z, out, out

// FPOLY(v, out): out = F(w), v = w − FW0.
#define FPOLY(v, out) \
	VMOVUPS     F9, out; \
	VFMADD213PS F8, v, out; \
	VFMADD213PS F7, v, out; \
	VFMADD213PS F6, v, out; \
	VFMADD213PS F5, v, out; \
	VFMADD213PS F4, v, out; \
	VFMADD213PS F3, v, out; \
	VFMADD213PS F2, v, out; \
	VFMADD213PS F1, v, out; \
	VFMADD213PS F0, v, out

#define LOOPHEAD \
	MOVQ dst+0(FP), DI; \
	MOVQ src+8(FP), SI; \
	MOVQ n+16(FP), CX

#define LOOPTAIL(label) \
	VMOVUPS Y0, (DI); \
	ADDQ    $32, SI; \
	ADDQ    $32, DI; \
	SUBQ    $8, CX; \
	JMP     label

// func expAVX2(dst, src *float32, n int)
TEXT ·expAVX2(SB), NOSPLIT, $0-24
	LOOPHEAD
exploop:
	CMPQ    CX, $8
	JL      expdone
	VMOVUPS (SI), Y0
	EXPY0
	LOOPTAIL(exploop)
expdone:
	VZEROUPPER
	RET

// func eluAVX2(dst, src *float32, n int, alpha float32)
// dst = max(x, 0) + alpha·(e^{min(x, 0)} − 1): x itself above zero
// (e⁰ − 1 = 0 exactly), alpha·(eˣ − 1) below; NaN stays NaN (x is the
// operand MINPS / MAXPS return on NaN).
TEXT ·eluAVX2(SB), NOSPLIT, $0-28
	LOOPHEAD
	VBROADCASTSS alpha+24(FP), Y6
	VXORPS       Y7, Y7, Y7
eluloop:
	CMPQ    CX, $8
	JL      eludone
	VMOVUPS (SI), Y5
	VMINPS  Y5, Y7, Y0
	EXPY0
	VSUBPS  ONE, Y0, Y0
	VMULPS  Y6, Y0, Y0
	VMAXPS  Y5, Y7, Y1
	VADDPS  Y0, Y1, Y0
	LOOPTAIL(eluloop)
eludone:
	VZEROUPPER
	RET

// func expSumAVX2(dst, src *float32, n int, sub float32) float32
TEXT ·expSumAVX2(SB), NOSPLIT, $0-36
	LOOPHEAD
	VBROADCASTSS sub+24(FP), Y7
	VXORPS       Y6, Y6, Y6
esloop:
	CMPQ    CX, $8
	JL      esdone
	VMOVUPS (SI), Y0
	VSUBPS  Y7, Y0, Y0
	EXPY0
	VADDPS  Y0, Y6, Y6
	LOOPTAIL(esloop)
esdone:
	VEXTRACTF128 $1, Y6, X1
	VADDPS       X1, X6, X6
	VHADDPS      X6, X6, X6
	VHADDPS      X6, X6, X6
	VZEROUPPER
	MOVSS        X6, ret+32(FP)
	RET

// SIGNUM: Y8 = x → Y0 = num / (1 + e), e = e^{−|x|}, num = e for x < 0
// else 1: the sigmoid without overflow in either tail.
#define SIGNUM \
	VANDPS    ABS, Y8, Y0; \
	VXORPS    SIGN, Y0, Y0; \
	EXPY0; \
	VMOVUPS   ONE, Y1; \
	VADDPS    Y1, Y0, Y2; \
	VBLENDVPS Y8, Y0, Y1, Y1; \
	VDIVPS    Y2, Y1, Y0

// func sigmoidAVX2(dst, src *float32, n int)
TEXT ·sigmoidAVX2(SB), NOSPLIT, $0-24
	LOOPHEAD
sgloop:
	CMPQ    CX, $8
	JL      sgdone
	VMOVUPS (SI), Y8
	SIGNUM
	LOOPTAIL(sgloop)
sgdone:
	VZEROUPPER
	RET

// func siluAVX2(dst, src *float32, n int)
TEXT ·siluAVX2(SB), NOSPLIT, $0-24
	LOOPHEAD
slloop:
	CMPQ    CX, $8
	JL      sldone
	VMOVUPS (SI), Y8
	VANDPS    ABS, Y8, Y0
	VXORPS    SIGN, Y0, Y0
	EXPY0
	VMOVUPS   ONE, Y1
	VADDPS    Y1, Y0, Y2
	VBLENDVPS Y8, Y0, Y1, Y1
	VMULPS    Y8, Y1, Y1
	VDIVPS    Y2, Y1, Y0
	LOOPTAIL(slloop)
sldone:
	VZEROUPPER
	RET

// func geluTanhAVX2(dst, src *float32, n int)
// x / (1 + e^{−2y}), −2y = x · (GTM2C + GT1 · x²).
TEXT ·geluTanhAVX2(SB), NOSPLIT, $0-24
	LOOPHEAD
gtloop:
	CMPQ        CX, $8
	JL          gtdone
	VMOVUPS     (SI), Y8
	VMULPS      Y8, Y8, Y0
	VMOVUPS     GT1, Y1
	VFMADD213PS GTM2C, Y1, Y0
	VMULPS      Y8, Y0, Y0
	EXPY0
	VADDPS      ONE, Y0, Y0
	VDIVPS      Y0, Y8, Y0
	LOOPTAIL(gtloop)
gtdone:
	VZEROUPPER
	RET

// func erfAVX2(dst, src *float32, n int)
TEXT ·erfAVX2(SB), NOSPLIT, $0-24
	LOOPHEAD
erfloop:
	CMPQ    CX, $8
	JL      erfdone
	VMOVUPS (SI), Y8

	// |x| < 1: x · P(x²) → Y10.
	VMULPS Y8, Y8, Y9
	ERFSMALL(Y9, Y8, Y10)

	// z = min(|x|, 10) (Y11), z² = hi (Y12) + lo (Y13).
	VANDPS       ABS, Y8, Y11
	VMOVUPS      TEN, Y1
	VMINPS       Y11, Y1, Y11
	VMULPS       Y11, Y11, Y12
	VMOVAPS      Y12, Y13
	VFMSUB231PS  Y11, Y11, Y13
	// w = 1 / (1 + z/2) (Y14), F(w) (Y5), erfc = w · e^{−hi + (F − lo)}.
	VMOVUPS      HALF, Y14
	VFMADD213PS  ONE, Y11, Y14
	VMOVUPS      ONE, Y1
	VDIVPS       Y14, Y1, Y14
	VSUBPS       FW0, Y14, Y15
	FPOLY(Y15, Y5)
	VSUBPS       Y13, Y5, Y5
	VXORPS       SIGN, Y12, Y0
	EXP2Y0
	VMULPS       Y14, Y0, Y0
	// ±(1 − erfc).
	VMOVUPS      ONE, Y1
	VSUBPS       Y0, Y1, Y0
	VANDPS       SIGN, Y8, Y1
	VORPS        Y1, Y0, Y0

	VCMPPS    $1, ONE, Y11, Y1
	VBLENDVPS Y1, Y10, Y0, Y0
	LOOPTAIL(erfloop)
erfdone:
	VZEROUPPER
	RET

// func geluErfAVX2(dst, src *float32, n int)
// x · f, f = (1 + erf(t))/2 for |t| < 1 (t = x/√2), else erfc(|t|)/2 for
// x < 0 and 1 − erfc(t)/2 for x ≥ 0.
TEXT ·geluErfAVX2(SB), NOSPLIT, $0-24
	LOOPHEAD
geloop:
	CMPQ        CX, $8
	JL          gedone
	VMOVUPS     (SI), Y8

	// Small: Y11 = (1 + t P(t²))/2, mask Y7 = −1/2 < t < 1 (below −1/2
	// 1 + erf cancels: the erfc form takes over).
	VMULPS      INVSQRT2, Y8, Y9
	VMULPS      Y9, Y9, Y10
	ERFSMALL(Y10, Y9, Y11)
	VMOVUPS     HALF, Y1
	VFMADD213PS HALF, Y1, Y11
	VCMPPS      $1, ONE, Y9, Y7
	VCMPPS      $14, NHALF, Y9, Y6
	VANDPS      Y6, Y7, Y7

	// xc = clamp(x, ±GCLAMP) (Y12); xc² = Y13 + Y15 exactly.
	VMOVUPS     GCLAMP, Y1
	VMINPS      Y8, Y1, Y12
	VXORPS      SIGN, Y1, Y1
	VMAXPS      Y12, Y1, Y12
	VMULPS      Y12, Y12, Y13
	VMOVAPS     Y13, Y15
	VFMSUB231PS Y12, Y12, Y15
	// z = |xc|/√2, w = 1/(1 + z/2) (Y14), F(w) − lo/2 (Y5).
	VANDPS       ABS, Y12, Y12
	VMULPS       INVSQRT2, Y12, Y12
	VMOVUPS      HALF, Y14
	VFMADD213PS  ONE, Y12, Y14
	VMOVUPS      ONE, Y1
	VDIVPS       Y14, Y1, Y14
	VSUBPS       FW0, Y14, Y9
	FPOLY(Y9, Y5)
	VFNMADD231PS HALF, Y15, Y5
	// erfc = w · e^{−hi/2 + b} (Y0); c/2 (Y1), 1 − c/2 (Y2).
	VMULPS       NHALF, Y13, Y0
	EXP2Y0
	VMULPS       Y14, Y0, Y0
	VMULPS       HALF, Y0, Y1
	VMOVUPS      ONE, Y2
	VSUBPS       Y1, Y2, Y2
	VBLENDVPS    Y8, Y1, Y2, Y3
	VBLENDVPS    Y7, Y11, Y3, Y3
	VMULPS       Y8, Y3, Y0
	LOOPTAIL(geloop)
gedone:
	VZEROUPPER
	RET

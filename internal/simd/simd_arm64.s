//go:build arm64 && !purego

#include "textflag.h"

// Plan 9 operand order: VFMLA Vm, Vn, Vd is Vd += Vn·Vm; VFADD Vm, Vn, Vd
// is Vd = Vn + Vm; FMADDS Fm, Fa, Fn, Fd is Fd = Fn·Fm + Fa (one rounding).

// func dotNEON(a, b *float32, n int) float32
// Eight accumulators V0..V7 over 32-term blocks (vector j of a block into
// Vj), the 4-term blocks after them into V0, the sum
// ((V0 + V1) + (V2 + V3)) + ((V4 + V5) + (V6 + V7)), then the n % 4 tail
// fused into lane 0 and (s0 + s1) + (s2 + s3) (dotGo's order below 32).
TEXT ·dotNEON(SB), NOSPLIT, $0-28
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD n+16(FP), R2
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16

dot32:
	CMP    $32, R2
	BLT    dot4
	VLD1.P 64(R0), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1.P 64(R0), [V12.S4, V13.S4, V14.S4, V15.S4]
	VLD1.P 64(R1), [V16.S4, V17.S4, V18.S4, V19.S4]
	VLD1.P 64(R1), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA  V16.S4, V8.S4, V0.S4
	VFMLA  V17.S4, V9.S4, V1.S4
	VFMLA  V18.S4, V10.S4, V2.S4
	VFMLA  V19.S4, V11.S4, V3.S4
	VFMLA  V20.S4, V12.S4, V4.S4
	VFMLA  V21.S4, V13.S4, V5.S4
	VFMLA  V22.S4, V14.S4, V6.S4
	VFMLA  V23.S4, V15.S4, V7.S4
	SUB    $32, R2
	B      dot32

dot4:
	CMP    $4, R2
	BLT    dotreduce
	VLD1.P 16(R0), [V8.S4]
	VLD1.P 16(R1), [V16.S4]
	VFMLA  V16.S4, V8.S4, V0.S4
	SUB    $4, R2
	B      dot4

dotreduce:
	WORD $0x4e21d400 /* VFADD V1.S4, V0.S4, V0.S4 */// V0 + V1
	WORD $0x4e23d442 /* VFADD V3.S4, V2.S4, V2.S4 */// V2 + V3
	WORD $0x4e22d400 /* VFADD V2.S4, V0.S4, V0.S4 */
	WORD $0x4e25d484 /* VFADD V5.S4, V4.S4, V4.S4 */// V4 + V5
	WORD $0x4e27d4c6 /* VFADD V7.S4, V6.S4, V6.S4 */// V6 + V7
	WORD $0x4e26d484 /* VFADD V6.S4, V4.S4, V4.S4 */
	WORD $0x4e24d400 /* VFADD V4.S4, V0.S4, V0.S4 */
	VDUP  V0.S[1], V1.S4      // F1 = s1
	VDUP  V0.S[2], V2.S4      // F2 = s2
	VDUP  V0.S[3], V3.S4      // F3 = s3 (F0 is s0)

dottail:
	CBZ     R2, dotdone
	FMOVS.P 4(R0), F4
	FMOVS.P 4(R1), F5
	FMADDS  F5, F0, F4, F0 // s0 = fma(a, b, s0)
	SUB     $1, R2
	B       dottail

dotdone:
	FADDS F1, F0, F0 // s0 + s1
	FADDS F3, F2, F2 // s2 + s3
	FADDS F2, F0, F0
	FMOVS F0, ret+24(FP)
	RET

// func axpyNEON(alpha float32, x, y *float32, n int)
// y[i] = fma(alpha, x[i], y[i]) lane by lane (axpyGo's fused arm64 bits).
TEXT ·axpyNEON(SB), NOSPLIT, $0-32
	FMOVS alpha+0(FP), F0
	VDUP  V0.S[0], V0.S4
	MOVD  x+8(FP), R0
	MOVD  y+16(FP), R1
	MOVD  n+24(FP), R2

axpy16:
	CMP    $16, R2
	BLT    axpy4
	VLD1.P 64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1   (R1), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V0.S4, V4.S4, V8.S4
	VFMLA  V0.S4, V5.S4, V9.S4
	VFMLA  V0.S4, V6.S4, V10.S4
	VFMLA  V0.S4, V7.S4, V11.S4
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R1)
	SUB    $16, R2
	B      axpy16

axpy4:
	CMP    $4, R2
	BLT    axpytail
	VLD1.P 16(R0), [V4.S4]
	VLD1   (R1), [V8.S4]
	VFMLA  V0.S4, V4.S4, V8.S4
	VST1.P [V8.S4], 16(R1)
	SUB    $4, R2
	B      axpy4

axpytail:
	CBZ    R2, axpydone
	FMOVS  (R0), F4
	FMOVS  (R1), F5
	FMADDS F0, F5, F4, F5 // y = fma(x, alpha, y)
	FMOVS  F5, (R1)
	ADD    $4, R0
	ADD    $4, R1
	SUB    $1, R2
	B      axpytail

axpydone:
	RET

// func dot4x4NEON(a0, a1, a2, a3, w0, w1, w2, w3 *float32, k int, out *float32)
// Accumulator V(16 + 4q + c) for row q, column c; stored unreduced in that
// order (out[(4q + c)·4 + lane]). k a multiple of 4, > 0.
TEXT ·dot4x4NEON(SB), NOSPLIT, $0-80
	MOVD a0+0(FP), R0
	MOVD a1+8(FP), R1
	MOVD a2+16(FP), R2
	MOVD a3+24(FP), R3
	MOVD w0+32(FP), R4
	MOVD w1+40(FP), R5
	MOVD w2+48(FP), R6
	MOVD w3+56(FP), R7
	MOVD k+64(FP), R8
	MOVD out+72(FP), R9
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16
	VEOR V24.B16, V24.B16, V24.B16
	VEOR V25.B16, V25.B16, V25.B16
	VEOR V26.B16, V26.B16, V26.B16
	VEOR V27.B16, V27.B16, V27.B16
	VEOR V28.B16, V28.B16, V28.B16
	VEOR V29.B16, V29.B16, V29.B16
	VEOR V30.B16, V30.B16, V30.B16
	VEOR V31.B16, V31.B16, V31.B16

tile:
	VLD1.P 16(R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	VLD1.P 16(R2), [V2.S4]
	VLD1.P 16(R3), [V3.S4]
	VLD1.P 16(R4), [V4.S4]
	VLD1.P 16(R5), [V5.S4]
	VLD1.P 16(R6), [V6.S4]
	VLD1.P 16(R7), [V7.S4]
	VFMLA  V4.S4, V0.S4, V16.S4
	VFMLA  V5.S4, V0.S4, V17.S4
	VFMLA  V6.S4, V0.S4, V18.S4
	VFMLA  V7.S4, V0.S4, V19.S4
	VFMLA  V4.S4, V1.S4, V20.S4
	VFMLA  V5.S4, V1.S4, V21.S4
	VFMLA  V6.S4, V1.S4, V22.S4
	VFMLA  V7.S4, V1.S4, V23.S4
	VFMLA  V4.S4, V2.S4, V24.S4
	VFMLA  V5.S4, V2.S4, V25.S4
	VFMLA  V6.S4, V2.S4, V26.S4
	VFMLA  V7.S4, V2.S4, V27.S4
	VFMLA  V4.S4, V3.S4, V28.S4
	VFMLA  V5.S4, V3.S4, V29.S4
	VFMLA  V6.S4, V3.S4, V30.S4
	VFMLA  V7.S4, V3.S4, V31.S4
	SUBS   $4, R8
	BNE    tile

	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R9)
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R9)
	VST1.P [V24.S4, V25.S4, V26.S4, V27.S4], 64(R9)
	VST1   [V28.S4, V29.S4, V30.S4, V31.S4], (R9)
	RET

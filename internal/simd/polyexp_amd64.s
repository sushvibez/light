//go:build amd64

#include "textflag.h"

#define S_ABS ·swconst+0(SB)
#define S_LOG2E ·swconst+32(SB)
#define S_N126 ·swconst+64(SB)
#define S_P126 ·swconst+96(SB)
#define S_RND ·swconst+128(SB)
#define S_ONE ·swconst+160(SB)
#define S_C5 ·swconst+192(SB)
#define S_C4 ·swconst+224(SB)
#define S_C3 ·swconst+256(SB)
#define S_C2 ·swconst+288(SB)
#define S_C1 ·swconst+320(SB)
#define S_B127 ·swconst+352(SB)
#define S_B23 ·swconst+384(SB)
#define S_EXPOFF ·swconst+416(SB)
#define S_LNOFF ·swconst+448(SB)
#define S_TWO ·swconst+480(SB)
#define S_L5 ·swconst+512(SB)
#define S_L4 ·swconst+544(SB)
#define S_L3 ·swconst+576(SB)
#define S_L2 ·swconst+608(SB)
#define S_L1 ·swconst+640(SB)
#define S_LN2 ·swconst+672(SB)
#define S_K008 ·swconst+704(SB)

// func swooshAVX2(x *float32, n int, shift, c float32); n a multiple of 8, > 0.
// The scalar Swoosh's operations lane by lane (no fused multiply-adds).
TEXT ·swooshAVX2(SB), NOSPLIT, $0-24
	MOVQ         x+0(FP), DI
	MOVQ         n+8(FP), CX
	VBROADCASTSS shift+16(FP), Y15
	VBROADCASTSS c+20(FP), Y14
	VXORPS       Y13, Y13, Y13

loop:
	VMOVUPS (DI), Y0          // v
	VSUBPS  Y15, Y0, Y1       // y = v - shift
	VANDPS  S_ABS, Y1, Y2     // |y|
	VMULPS  S_LOG2E, Y2, Y3
	VSUBPS  Y3, Y13, Y3       // t = -|y| log2 e
	VMAXPS  S_N126, Y3, Y3
	VMINPS  S_P126, Y3, Y3
	VADDPS  S_RND, Y3, Y4
	VSUBPS  S_RND, Y4, Y4     // r = t rounded
	VCMPPS  $14, Y3, Y4, Y5   // r > t
	VANDPS  S_ONE, Y5, Y5
	VSUBPS  Y5, Y4, Y4        // floor
	VSUBPS  Y4, Y3, Y6        // f = t - r
	VMULPS  S_C5, Y6, Y7
	VADDPS  S_C4, Y7, Y7
	VMULPS  Y6, Y7, Y7
	VADDPS  S_C3, Y7, Y7
	VMULPS  Y6, Y7, Y7
	VADDPS  S_C2, Y7, Y7
	VMULPS  Y6, Y7, Y7
	VADDPS  S_C1, Y7, Y7
	VMULPS  Y6, Y7, Y7
	VADDPS  S_ONE, Y7, Y7     // p
	VADDPS  S_B127, Y4, Y8
	VADDPS  S_B23, Y8, Y8
	VPSUBD  S_EXPOFF, Y8, Y8
	VPSLLD  $23, Y8, Y8       // 2^r
	VMULPS  Y7, Y8, Y8        // e = e^-|y|
	VADDPS  S_ONE, Y8, Y9     // u = 1 + e
	VPSUBD  S_LNOFF, Y9, Y10
	VPSRAD  $23, Y10, Y10     // exponent k
	VPSLLD  $23, Y10, Y11
	VPSUBD  Y11, Y9, Y11      // m = u 2^-k
	VSUBPS  S_ONE, Y11, Y12
	VADDPS  S_ONE, Y11, Y11
	VDIVPS  Y11, Y12, Y12     // s = (m - 1) / (m + 1)
	VMULPS  Y12, Y12, Y11     // z = s^2
	VMULPS  S_L5, Y11, Y9
	VADDPS  S_L4, Y9, Y9
	VMULPS  Y11, Y9, Y9
	VADDPS  S_L3, Y9, Y9
	VMULPS  Y11, Y9, Y9
	VADDPS  S_L2, Y9, Y9
	VMULPS  Y11, Y9, Y9
	VADDPS  S_L1, Y9, Y9
	VMULPS  Y11, Y9, Y9
	VADDPS  S_TWO, Y9, Y9
	VMULPS  Y12, Y9, Y9       // s p
	VCVTDQ2PS Y10, Y10
	VMULPS  S_LN2, Y10, Y10
	VADDPS  Y9, Y10, Y10      // ln u
	VMAXPS  Y13, Y1, Y1       // max(y, 0)
	VADDPS  Y10, Y1, Y1       // softplus(y)
	VMULPS  S_K008, Y0, Y2
	VSUBPS  Y2, Y1, Y1
	VSUBPS  Y14, Y1, Y1
	VMOVUPS Y1, (DI)
	ADDQ    $32, DI
	SUBQ    $8, CX
	JNZ     loop
	VZEROUPPER
	RET

// func mulAddAVX2(dst, a, b *float32, n int); n a multiple of 8, > 0.
TEXT ·mulAddAVX2(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ n+24(FP), CX
	CMPQ CX, $32
	JLT  tail

loop4:
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VMOVUPS 64(SI), Y2
	VMOVUPS 96(SI), Y3
	VMULPS  (DX), Y0, Y0
	VMULPS  32(DX), Y1, Y1
	VMULPS  64(DX), Y2, Y2
	VMULPS  96(DX), Y3, Y3
	VADDPS  (DI), Y0, Y0
	VADDPS  32(DI), Y1, Y1
	VADDPS  64(DI), Y2, Y2
	VADDPS  96(DI), Y3, Y3
	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	VMOVUPS Y2, 64(DI)
	VMOVUPS Y3, 96(DI)
	ADDQ    $128, SI
	ADDQ    $128, DX
	ADDQ    $128, DI
	SUBQ    $32, CX
	CMPQ    CX, $32
	JGE     loop4

tail:
	TESTQ CX, CX
	JZ    done

loop1:
	VMOVUPS (SI), Y0
	VMULPS  (DX), Y0, Y0
	VADDPS  (DI), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ    $32, SI
	ADDQ    $32, DX
	ADDQ    $32, DI
	SUBQ    $8, CX
	JNZ     loop1

done:
	VZEROUPPER
	RET

// EXPPOLY: Y8 = 2^Y3 by ExpPoly's steps (Y3 = x log2 e on entry; clobbers
// Y3..Y8).
#define EXPPOLY \
	VMAXPS  S_N126, Y3, Y3; \
	VMINPS  S_P126, Y3, Y3; \
	VADDPS  S_RND, Y3, Y4; \
	VSUBPS  S_RND, Y4, Y4; \
	VCMPPS  $14, Y3, Y4, Y5; \
	VANDPS  S_ONE, Y5, Y5; \
	VSUBPS  Y5, Y4, Y4; \
	VSUBPS  Y4, Y3, Y6; \
	VMULPS  S_C5, Y6, Y7; \
	VADDPS  S_C4, Y7, Y7; \
	VMULPS  Y6, Y7, Y7; \
	VADDPS  S_C3, Y7, Y7; \
	VMULPS  Y6, Y7, Y7; \
	VADDPS  S_C2, Y7, Y7; \
	VMULPS  Y6, Y7, Y7; \
	VADDPS  S_C1, Y7, Y7; \
	VMULPS  Y6, Y7, Y7; \
	VADDPS  S_ONE, Y7, Y7; \
	VADDPS  S_B127, Y4, Y8; \
	VADDPS  S_B23, Y8, Y8; \
	VPSUBD  S_EXPOFF, Y8, Y8; \
	VPSLLD  $23, Y8, Y8; \
	VMULPS  Y7, Y8, Y8

// func actPolyAVX2(dst, src *float32, n int, mode int); n a multiple of 8,
// > 0. mode 0: ExpPoly(x); 1: SigmoidPoly, 1 / (1 + ExpPoly(-x)); 2:
// TanhPoly, 1 - 2 / (ExpPoly(2x) + 1). The scalar forms' operations lane
// by lane.
TEXT ·actPolyAVX2(SB), NOSPLIT, $0-32
	MOVQ    dst+0(FP), DI
	MOVQ    src+8(FP), SI
	MOVQ    n+16(FP), CX
	MOVQ    mode+24(FP), DX
	VXORPS  Y13, Y13, Y13
	VMOVUPS S_ONE, Y14
	VMOVUPS S_TWO, Y15

loop:
	VMOVUPS (SI), Y0
	CMPQ    DX, $1
	JEQ     sig
	JGT     tanh
	VMULPS  S_LOG2E, Y0, Y3
	EXPPOLY
	JMP     store

sig:
	VSUBPS  Y0, Y13, Y0       // -x
	VMULPS  S_LOG2E, Y0, Y3
	EXPPOLY
	VADDPS  Y14, Y8, Y8       // 1 + e
	VDIVPS  Y8, Y14, Y8       // 1 / (1 + e)
	JMP     store

tanh:
	VMULPS  Y15, Y0, Y0       // 2x
	VMULPS  S_LOG2E, Y0, Y3
	EXPPOLY
	VADDPS  Y14, Y8, Y8       // e + 1
	VDIVPS  Y8, Y15, Y8       // 2 / (e + 1)
	VSUBPS  Y8, Y14, Y8       // 1 - that

store:
	VMOVUPS Y8, (DI)
	ADDQ    $32, SI
	ADDQ    $32, DI
	SUBQ    $8, CX
	JNZ     loop
	VZEROUPPER
	RET

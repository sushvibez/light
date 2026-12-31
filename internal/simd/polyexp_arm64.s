//go:build arm64 && !purego

#include "textflag.h"

// The first 4 lanes of swconst's entries (polyexp.go), loaded into V16..V29.
#define LOADC(idx, reg) \
	MOVD $·swconst+(idx*32)(SB), R5; \
	VLD1 (R5), [reg.S4]

// ExpPoly of V3 = x·log2 e into V8, the scalar form's operations in order
// (rounded products, no FMLA); clobbers V3..V7. Plan 9 order: VFSUB Vm,
// Vn, Vd is Vd = Vn - Vm.
#define EXPPOLY \
	WORD $0x4e31f463 /* VFMAX V17.S4, V3.S4, V3.S4 */; \
	WORD $0x4eb2f463 /* VFMIN V18.S4, V3.S4, V3.S4 */; \
	WORD $0x4e33d464 /* VFADD V19.S4, V3.S4, V4.S4 */; \
	WORD $0x4eb3d484 /* VFSUB V19.S4, V4.S4, V4.S4 */; \
	WORD $0x6ea3e485 /* VFCMGT V3.S4, V4.S4, V5.S4 */; \
	VAND   V20.B16, V5.B16, V5.B16; \
	WORD $0x4ea5d484 /* VFSUB V5.S4, V4.S4, V4.S4 */; \
	WORD $0x4ea4d466 /* VFSUB V4.S4, V3.S4, V6.S4 */; \
	WORD $0x6e35dcc7 /* VFMUL V21.S4, V6.S4, V7.S4 */; \
	WORD $0x4e36d4e7 /* VFADD V22.S4, V7.S4, V7.S4 */; \
	WORD $0x6e26dce7 /* VFMUL V6.S4, V7.S4, V7.S4 */; \
	WORD $0x4e37d4e7 /* VFADD V23.S4, V7.S4, V7.S4 */; \
	WORD $0x6e26dce7 /* VFMUL V6.S4, V7.S4, V7.S4 */; \
	WORD $0x4e38d4e7 /* VFADD V24.S4, V7.S4, V7.S4 */; \
	WORD $0x6e26dce7 /* VFMUL V6.S4, V7.S4, V7.S4 */; \
	WORD $0x4e39d4e7 /* VFADD V25.S4, V7.S4, V7.S4 */; \
	WORD $0x6e26dce7 /* VFMUL V6.S4, V7.S4, V7.S4 */; \
	WORD $0x4e34d4e7 /* VFADD V20.S4, V7.S4, V7.S4 */; \
	WORD $0x4e3ad488 /* VFADD V26.S4, V4.S4, V8.S4 */; \
	WORD $0x4e3bd508 /* VFADD V27.S4, V8.S4, V8.S4 */; \
	VSUB   V28.S4, V8.S4, V8.S4; \
	VSHL   $23, V8.S4, V8.S4; \
	WORD $0x6e27dd08 /* VFMUL V7.S4, V8.S4, V8.S4 */

// func actPolyNEON(dst, src *float32, n int, mode int); n a multiple of 4,
// > 0. mode 0: ExpPoly(x); 1: SigmoidPoly, 1 / (1 + ExpPoly(-x)); 2:
// TanhPoly, 1 - 2 / (ExpPoly(2x) + 1). Steps of EXPPOLY: t = min(max(t,
// -126), 126); r = (t + RND) - RND; r -= 1 where r > t; f = t - r;
// p = 1 + f (C1 + f (C2 + f (C3 + f (C4 + f C5)))); scale = bits((r + 127 +
// 2^23) - 0x4b000000) << 23; scale · p.
TEXT ·actPolyNEON(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD n+16(FP), R2
	MOVD mode+24(FP), R3
	LOADC(1, V16)  // LOG2E
	LOADC(2, V17)  // -126
	LOADC(3, V18)  // 126
	LOADC(4, V19)  // RND
	LOADC(5, V20)  // 1
	LOADC(6, V21)  // C5
	LOADC(7, V22)  // C4
	LOADC(8, V23)  // C3
	LOADC(9, V24)  // C2
	LOADC(10, V25) // C1
	LOADC(11, V26) // 127
	LOADC(12, V27) // 2^23
	LOADC(13, V28) // 0x4b000000
	LOADC(15, V29) // 2

loop:
	VLD1.P 16(R1), [V0.S4]
	CMP    $1, R3
	BEQ    sig
	BGT    tanh
	WORD $0x6e30dc03 /* VFMUL V16.S4, V0.S4, V3.S4 */
	EXPPOLY
	B      store

sig:
	WORD $0x6ea0f800 /* VFNEG V0.S4, V0.S4 */// -x
	WORD $0x6e30dc03 /* VFMUL V16.S4, V0.S4, V3.S4 */
	EXPPOLY
	WORD $0x4e34d508 /* VFADD V20.S4, V8.S4, V8.S4 */// 1 + e
	WORD $0x6e28fe88 /* VFDIV V8.S4, V20.S4, V8.S4 */// 1 / (1 + e)
	B     store

tanh:
	WORD $0x6e3ddc00 /* VFMUL V29.S4, V0.S4, V0.S4 */// 2x
	WORD $0x6e30dc03 /* VFMUL V16.S4, V0.S4, V3.S4 */
	EXPPOLY
	WORD $0x4e34d508 /* VFADD V20.S4, V8.S4, V8.S4 */// e + 1
	WORD $0x6e28ffa8 /* VFDIV V8.S4, V29.S4, V8.S4 */// 2 / (e + 1)
	WORD $0x4ea8d688 /* VFSUB V8.S4, V20.S4, V8.S4 */// 1 - that

store:
	VST1.P [V8.S4], 16(R0)
	SUBS   $4, R2
	BNE    loop
	RET

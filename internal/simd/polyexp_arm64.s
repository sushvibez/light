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

// func swooshNEON(x *float32, n int, shift, c float32); n a multiple of 4,
// > 0. The scalar Swoosh's float32 operations lane by lane, in its order
// (swooshAVX2's too; no fused multiply-adds): y = v − shift; e =
// ExpPoly(−|y|) (EXPPOLY); u = 1 + e; LnPoly(u): k = int32(bits(u) −
// LNOFF) >> 23, m = bits(u) − k << 23, s = (m − 1) / (m + 1), z = s², p =
// 2 + z (L1 + z (L2 + z (L3 + z (L4 + z L5)))), ln = k·ln 2 + s·p; then
// (max(y, 0) + ln) − 0.08 v − c.
TEXT ·swooshNEON(SB), NOSPLIT, $0-24
	MOVD  x+0(FP), R0
	MOVD  n+8(FP), R2
	FMOVS shift+16(FP), F30
	VDUP  V30.S[0], V30.S4
	FMOVS c+20(FP), F31
	VDUP  V31.S[0], V31.S4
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
	LOADC(14, V9)  // LNOFF
	LOADC(15, V10) // 2
	LOADC(16, V11) // L5
	LOADC(17, V12) // L4
	LOADC(18, V13) // L3
	LOADC(19, V14) // L2
	LOADC(20, V15) // L1
	LOADC(22, V29) // 0.08
	MOVD $·swconst+(21*32)(SB), R6 // LN2, loaded per vector

swloop:
	VLD1   (R0), [V0.S4]             // v
	WORD   $0x4ebed401 /* VFSUB V30.S4, V0.S4, V1.S4 */      // y = v - shift
	WORD   $0x4ea0f822 /* VFABS V1.S4, V2.S4 */
	WORD   $0x6ea0f842 /* VFNEG V2.S4, V2.S4 */              // -|y|
	WORD   $0x6e30dc43 /* VFMUL V16.S4, V2.S4, V3.S4 */
	EXPPOLY
	WORD   $0x4e34d504 /* VFADD V20.S4, V8.S4, V4.S4 */      // u = 1 + e
	VSUB   V9.S4, V4.S4, V5.S4
	WORD   $0x4f2904a5 /* VSSHR $23, V5.S4, V5.S4 */         // k
	VSHL   $23, V5.S4, V6.S4
	VSUB   V6.S4, V4.S4, V6.S4       // m
	WORD   $0x4eb4d4c7 /* VFSUB V20.S4, V6.S4, V7.S4 */      // m - 1
	WORD   $0x4e34d4c6 /* VFADD V20.S4, V6.S4, V6.S4 */      // m + 1
	WORD   $0x6e26fce7 /* VFDIV V6.S4, V7.S4, V7.S4 */       // s
	WORD   $0x6e27dce6 /* VFMUL V7.S4, V7.S4, V6.S4 */       // z
	WORD   $0x6e2bdcc3 /* VFMUL V11.S4, V6.S4, V3.S4 */
	WORD   $0x4e2cd463 /* VFADD V12.S4, V3.S4, V3.S4 */
	WORD   $0x6e26dc63 /* VFMUL V6.S4, V3.S4, V3.S4 */
	WORD   $0x4e2dd463 /* VFADD V13.S4, V3.S4, V3.S4 */
	WORD   $0x6e26dc63 /* VFMUL V6.S4, V3.S4, V3.S4 */
	WORD   $0x4e2ed463 /* VFADD V14.S4, V3.S4, V3.S4 */
	WORD   $0x6e26dc63 /* VFMUL V6.S4, V3.S4, V3.S4 */
	WORD   $0x4e2fd463 /* VFADD V15.S4, V3.S4, V3.S4 */
	WORD   $0x6e26dc63 /* VFMUL V6.S4, V3.S4, V3.S4 */
	WORD   $0x4e2ad463 /* VFADD V10.S4, V3.S4, V3.S4 */      // p
	WORD   $0x6e27dc63 /* VFMUL V7.S4, V3.S4, V3.S4 */       // s p
	WORD   $0x4e21d8a5 /* VSCVTF V5.S4, V5.S4 */
	VLD1   (R6), [V2.S4]
	WORD   $0x6e22dca5 /* VFMUL V2.S4, V5.S4, V5.S4 */       // k ln 2
	WORD   $0x4e23d4a5 /* VFADD V3.S4, V5.S4, V5.S4 */       // ln u
	VEOR   V2.B16, V2.B16, V2.B16
	WORD   $0x4e22f421 /* VFMAX V2.S4, V1.S4, V1.S4 */       // max(y, 0)
	WORD   $0x4e25d421 /* VFADD V5.S4, V1.S4, V1.S4 */       // softplus(y)
	WORD   $0x6e3ddc02 /* VFMUL V29.S4, V0.S4, V2.S4 */      // 0.08 v
	WORD   $0x4ea2d421 /* VFSUB V2.S4, V1.S4, V1.S4 */
	WORD   $0x4ebfd421 /* VFSUB V31.S4, V1.S4, V1.S4 */
	VST1.P [V1.S4], 16(R0)
	SUBS   $4, R2
	BNE    swloop
	RET

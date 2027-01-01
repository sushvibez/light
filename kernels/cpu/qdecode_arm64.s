//go:build arm64 && !purego

#include "textflag.h"

// NEON decoders for quantized weight rows (qdecode_arm64.go): the integer
// code of each element built per byte lane, widened and converted exactly,
// then the Go decoders' float32 operations in their order (quant_matmul.go;
// qdecode_noneon.go is the per-element form). Plan 9 operand order: VSUB
// Vm, Vn, Vd is Vn − Vm, VFSUB likewise; VZIP1 Vm, Vn, Vd interleaves
// Vn's and Vm's low halves starting with Vn.

#define QCONST(idx, reg) \
	MOVD $·qNEONConst+(idx*16)(SB), R9; \
	VLD1 (R9), [reg.B16]

// Fixed registers of the macros below (they take no register arguments,
// so each instruction has one text for its WORD encoding): V23 the 16
// input bytes, V20 / V21 scratch, V4..V7 the 16 floats, V22 the
// multiplier, V15 the subtrahend.

// SWIDEN: the 16 signed bytes of V23 → float32 in V4..V7 (exact).
#define SWIDEN \
	WORD   $0x0f08a6f4 /* VSXTL V23.B8, V20.H8 */; \
	WORD   $0x4f08a6f5 /* VSXTL2 V23.B16, V21.H8 */; \
	WORD   $0x0f10a684 /* VSXTL V20.H4, V4.S4 */; \
	WORD   $0x4f10a685 /* VSXTL2 V20.H8, V5.S4 */; \
	WORD   $0x0f10a6a6 /* VSXTL V21.H4, V6.S4 */; \
	WORD   $0x4f10a6a7 /* VSXTL2 V21.H8, V7.S4 */; \
	WORD   $0x4e21d884 /* VSCVTF V4.S4, V4.S4 */; \
	WORD   $0x4e21d8a5 /* VSCVTF V5.S4, V5.S4 */; \
	WORD   $0x4e21d8c6 /* VSCVTF V6.S4, V6.S4 */; \
	WORD   $0x4e21d8e7 /* VSCVTF V7.S4, V7.S4 */

// UWIDEN: the 16 unsigned bytes of V23 → float32 in V4..V7 (exact).
#define UWIDEN \
	WORD   $0x2f08a6f4 /* VUXTL V23.B8, V20.H8 */; \
	WORD   $0x6f08a6f5 /* VUXTL2 V23.B16, V21.H8 */; \
	WORD   $0x2f10a684 /* VUXTL V20.H4, V4.S4 */; \
	WORD   $0x6f10a685 /* VUXTL2 V20.H8, V5.S4 */; \
	WORD   $0x2f10a6a6 /* VUXTL V21.H4, V6.S4 */; \
	WORD   $0x6f10a6a7 /* VUXTL2 V21.H8, V7.S4 */; \
	WORD   $0x6e21d884 /* VUCVTF V4.S4, V4.S4 */; \
	WORD   $0x6e21d8a5 /* VUCVTF V5.S4, V5.S4 */; \
	WORD   $0x6e21d8c6 /* VUCVTF V6.S4, V6.S4 */; \
	WORD   $0x6e21d8e7 /* VUCVTF V7.S4, V7.S4 */

// MUL4 / SUB4: V4..V7 times V22 / minus V15.
#define MUL4 \
	WORD   $0x6e36dc84 /* VFMUL V22.S4, V4.S4, V4.S4 */; \
	WORD   $0x6e36dca5 /* VFMUL V22.S4, V5.S4, V5.S4 */; \
	WORD   $0x6e36dcc6 /* VFMUL V22.S4, V6.S4, V6.S4 */; \
	WORD   $0x6e36dce7 /* VFMUL V22.S4, V7.S4, V7.S4 */

#define SUB4 \
	WORD   $0x4eafd484 /* VFSUB V15.S4, V4.S4, V4.S4 */; \
	WORD   $0x4eafd4a5 /* VFSUB V15.S4, V5.S4, V5.S4 */; \
	WORD   $0x4eafd4c6 /* VFSUB V15.S4, V6.S4, V6.S4 */; \
	WORD   $0x4eafd4e7 /* VFSUB V15.S4, V7.S4, V7.S4 */

// SPLAT(ptr, f, v): the next float32 at ptr (post-incremented) into all
// lanes of v (f is v's scalar name).
#define SPLAT(ptr, f, v) \
	FMOVS.P 4(ptr), f; \
	VDUP    v.S[0], v.S4

#define OUT4(ptr) \
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(ptr)

// STORE32: d (V22) times the signed codes in V0 (elements 0..15) and V1
// (16..31), stored at R2.
#define STORE32 \
	VORR V0.B16, V0.B16, V23.B16; \
	SWIDEN; \
	MUL4; \
	OUT4(R2); \
	VORR V1.B16, V1.B16, V23.B16; \
	SWIDEN; \
	MUL4; \
	OUT4(R2)

#define LOADD SPLAT(R1, F22, V22)

#define ROWARGS \
	MOVD raw+0(FP), R0; \
	MOVD d+8(FP), R1; \
	MOVD dst+16(FP), R2; \
	MOVD nb+24(FP), R3

// func q8_0RowNEON(raw *byte, d *float32, dst *float32, nb int)
// 34-byte blocks: f16 d (in d[]), 32 × int8; d·q. nb > 0.
TEXT ·q8_0RowNEON(SB), NOSPLIT, $0-32
	ROWARGS

q8loop:
	LOADD
	ADD    $2, R0
	VLD1.P 32(R0), [V0.B16, V1.B16]
	STORE32
	SUBS   $1, R3
	BNE    q8loop
	RET

// func q4_0RowNEON(raw *byte, d *float32, dst *float32, nb int)
// 18-byte blocks: f16 d, 16 bytes of nibbles (low: elements 0..15, high:
// 16..31); d·(q − 8). nb > 0.
TEXT ·q4_0RowNEON(SB), NOSPLIT, $0-32
	ROWARGS
	QCONST(0, V24) // 0x0f
	QCONST(3, V27) // 8

q4loop:
	LOADD
	ADD    $2, R0
	VLD1.P 16(R0), [V0.B16]
	VUSHR  $4, V0.B16, V1.B16
	VAND   V24.B16, V0.B16, V0.B16
	VSUB   V27.B16, V0.B16, V0.B16
	VSUB   V27.B16, V1.B16, V1.B16
	STORE32
	SUBS   $1, R3
	BNE    q4loop
	RET

// func q5_0RowNEON(raw *byte, d *float32, dst *float32, nb int)
// 22-byte blocks: f16 d, u32 qh, 16 bytes of nibbles; element j's fifth
// bit is bit j of qh (low nibbles) or bit 16 + j (high); d·(q − 16).
// Lane j takes qh byte j/8 (TBL) and tests bit j % 8 (CMTST). nb > 0.
TEXT ·q5_0RowNEON(SB), NOSPLIT, $0-32
	ROWARGS
	QCONST(0, V24) // 0x0f
	QCONST(4, V28) // 0x10
	QCONST(9, V29) // bit j % 8
	QCONST(8, V30) // qh bytes 2, 3
	QCONST(7, V31) // qh bytes 0, 1

q5loop:
	LOADD
	ADD    $2, R0, R4
	VLD1   (R4), [V5.B16]            // qh in bytes 0..3
	VTBL   V31.B16, [V5.B16], V6.B16
	VTBL   V30.B16, [V5.B16], V7.B16
	WORD   $0x4e3d8cc6 /* VCMTST V29.B16, V6.B16, V6.B16 */
	WORD   $0x4e3d8ce7 /* VCMTST V29.B16, V7.B16, V7.B16 */
	VAND   V28.B16, V6.B16, V6.B16
	VAND   V28.B16, V7.B16, V7.B16
	ADD    $6, R0
	VLD1.P 16(R0), [V0.B16]
	VUSHR  $4, V0.B16, V1.B16
	VAND   V24.B16, V0.B16, V0.B16
	VORR   V6.B16, V0.B16, V0.B16
	VORR   V7.B16, V1.B16, V1.B16
	VSUB   V28.B16, V0.B16, V0.B16
	VSUB   V28.B16, V1.B16, V1.B16
	STORE32
	SUBS   $1, R3
	BNE    q5loop
	RET

// KSTORE: sc (V22) · q − mn (V15), the product rounded, for the 16
// unsigned codes in b, stored at ptr (post-incremented).
#define KSTORE(b, ptr) \
	VORR b.B16, b.B16, V23.B16; \
	UWIDEN; \
	MUL4; \
	SUB4; \
	OUT4(ptr)

// KSUB: the next sub-block's sc and mn from scp and mnp into V22, V15.
#define KSUB(scp, mnp) \
	SPLAT(scp, F22, V22); \
	SPLAT(mnp, F15, V15)

// func q4KBlockNEON(qs *byte, sc *float32, mn *float32, dst *float32)
// Four 64-element groups p: qs[32p + l] low nibble → element 64p + l
// (sub-block 2p), high → 64p + 32 + l (sub-block 2p + 1).
TEXT ·q4KBlockNEON(SB), NOSPLIT, $0-32
	MOVD qs+0(FP), R0
	MOVD sc+8(FP), R1
	MOVD mn+16(FP), R2
	MOVD dst+24(FP), R3
	QCONST(0, V24)
	MOVD $4, R4

q4kloop:
	VLD1.P 32(R0), [V0.B16, V1.B16]
	VUSHR  $4, V0.B16, V2.B16
	VUSHR  $4, V1.B16, V3.B16
	VAND   V24.B16, V0.B16, V0.B16
	VAND   V24.B16, V1.B16, V1.B16
	KSUB(R1, R2)
	KSTORE(V0, R3)
	KSTORE(V1, R3)
	KSUB(R1, R2)
	KSTORE(V2, R3)
	KSTORE(V3, R3)
	SUBS   $1, R4
	BNE    q4kloop
	RET

// func q5KBlockNEON(qh *byte, qs *byte, sc *float32, mn *float32, dst *float32)
// As Q4_K, with fifth bits (qh[l] >> 2p) & 1 (low) and & 2 (high): qh is
// shifted right by 2 after each group.
TEXT ·q5KBlockNEON(SB), NOSPLIT, $0-40
	MOVD qh+0(FP), R0
	MOVD qs+8(FP), R1
	MOVD sc+16(FP), R2
	MOVD mn+24(FP), R3
	MOVD dst+32(FP), R4
	QCONST(0, V24)             // 0x0f
	QCONST(5, V25)             // 1
	QCONST(6, V26)             // 2
	VLD1 (R0), [V12.B16, V13.B16] // qh[0..31]
	MOVD $4, R5

q5kloop:
	VLD1.P 32(R1), [V0.B16, V1.B16]
	VUSHR  $4, V0.B16, V2.B16
	VUSHR  $4, V1.B16, V3.B16
	VAND   V24.B16, V0.B16, V0.B16
	VAND   V24.B16, V1.B16, V1.B16
	VAND   V25.B16, V12.B16, V8.B16
	VAND   V25.B16, V13.B16, V9.B16
	VAND   V26.B16, V12.B16, V10.B16
	VAND   V26.B16, V13.B16, V11.B16
	VSHL   $4, V8.B16, V8.B16
	VSHL   $4, V9.B16, V9.B16
	VSHL   $3, V10.B16, V10.B16
	VSHL   $3, V11.B16, V11.B16
	VORR   V8.B16, V0.B16, V0.B16
	VORR   V9.B16, V1.B16, V1.B16
	VORR   V10.B16, V2.B16, V2.B16
	VORR   V11.B16, V3.B16, V3.B16
	KSUB(R2, R3)
	KSTORE(V0, R4)
	KSTORE(V1, R4)
	KSUB(R2, R3)
	KSTORE(V2, R4)
	KSTORE(V3, R4)
	VUSHR  $2, V12.B16, V12.B16
	VUSHR  $2, V13.B16, V13.B16
	SUBS   $1, R5
	BNE    q5kloop
	RET

// Q6STORE: sc·q for the 16 signed codes in q, the scale lane `lane` of
// scv, stored at R3 + off.
#define Q6STORE(q, scv, lane, off) \
	VORR q.B16, q.B16, V23.B16; \
	SWIDEN; \
	VDUP scv.S[lane], V22.S4; \
	MUL4; \
	ADD  $off, R3, R5; \
	VST1 [V4.S4, V5.S4, V6.S4, V7.S4], (R5)

// Q6CHUNK: the four codes of 16 l-positions (chunk c: a = ql[l], b =
// ql[l + 32], h = qh[l]) minus 32: q1 = a & 15 | (h & 3) << 4, q2 = b & 15 |
// (h >> 2 & 3) << 4, q3 = a >> 4 | (h >> 4 & 3) << 4, q4 = b >> 4 |
// (h >> 6) << 4, scales sc[c], sc[2 + c], sc[4 + c], sc[6 + c] (V16 lanes
// 0..3, V17 lanes 0..3), outputs at y + 16c + {0, 32, 64, 96}.
#define Q6CHUNK(a, b, h, c, l2, o1, o2, o3, o4) \
	VAND  V24.B16, a.B16, V10.B16; \
	VAND  V25.B16, h.B16, V11.B16; \
	VSHL  $4, V11.B16, V11.B16; \
	VORR  V11.B16, V10.B16, V10.B16; \
	VSUB  V26.B16, V10.B16, V10.B16; \
	VAND  V24.B16, b.B16, V12.B16; \
	VUSHR $2, h.B16, V11.B16; \
	VAND  V25.B16, V11.B16, V11.B16; \
	VSHL  $4, V11.B16, V11.B16; \
	VORR  V11.B16, V12.B16, V12.B16; \
	VSUB  V26.B16, V12.B16, V12.B16; \
	VUSHR $4, a.B16, V13.B16; \
	VUSHR $4, h.B16, V11.B16; \
	VAND  V25.B16, V11.B16, V11.B16; \
	VSHL  $4, V11.B16, V11.B16; \
	VORR  V11.B16, V13.B16, V13.B16; \
	VSUB  V26.B16, V13.B16, V13.B16; \
	VUSHR $4, b.B16, V14.B16; \
	VUSHR $6, h.B16, V11.B16; \
	VSHL  $4, V11.B16, V11.B16; \
	VORR  V11.B16, V14.B16, V14.B16; \
	VSUB  V26.B16, V14.B16, V14.B16; \
	Q6STORE(V10, V16, c, o1); \
	Q6STORE(V12, V16, l2, o2); \
	Q6STORE(V13, V17, c, o3); \
	Q6STORE(V14, V17, l2, o4)

// func q6KBlockNEON(ql *byte, qh *byte, sc *float32, dst *float32)
// Two 128-element halves: ql[64h..], qh[32h..], sc[8h..] (sc[j] =
// d·int8(scale_j), set in Go), outputs y = 128h.
TEXT ·q6KBlockNEON(SB), NOSPLIT, $0-32
	MOVD ql+0(FP), R0
	MOVD qh+8(FP), R1
	MOVD sc+16(FP), R2
	MOVD dst+24(FP), R3
	QCONST(0, V24) // 0x0f
	QCONST(1, V25) // 3
	QCONST(2, V26) // 32
	MOVD $2, R4

q6kloop:
	VLD1.P 64(R0), [V0.B16, V1.B16, V2.B16, V3.B16] // ql[l], l < 64
	VLD1.P 32(R1), [V8.B16, V9.B16]                 // qh[l], l < 32
	VLD1.P 32(R2), [V16.S4, V17.S4]                 // sc[0..7] of the half
	Q6CHUNK(V0, V2, V8, 0, 2, 0, 128, 256, 384)
	Q6CHUNK(V1, V3, V9, 1, 3, 64, 192, 320, 448)
	ADD    $512, R3
	SUBS   $1, R4
	BNE    q6kloop
	RET

// INT4GO: s (V22) · (q − z (V15)) for the 16 unsigned codes in b, stored
// at R3 (post-incremented).
#define INT4GO(b) \
	VORR b.B16, b.B16, V23.B16; \
	UWIDEN; \
	SUB4; \
	MUL4; \
	OUT4(R3)

// func int4RowNEON(codes *uint32, s *float32, z *float32, dst *float32, groups, wpg int)
// GPTQ / AWQ rows: word w holds elements 8w..8w+7 (nibble j = element
// 8w + j, so byte i's low nibble is element 2i and its high 2i + 1: ZIP);
// value s_g·(q − z_g), wpg words per group. groups, wpg > 0.
TEXT ·int4RowNEON(SB), NOSPLIT, $0-48
	MOVD codes+0(FP), R0
	MOVD s+8(FP), R1
	MOVD z+16(FP), R2
	MOVD dst+24(FP), R3
	MOVD groups+32(FP), R4
	MOVD wpg+40(FP), R5
	QCONST(0, V24)

i4group:
	SPLAT(R1, F22, V22)
	SPLAT(R2, F15, V15)
	MOVD R5, R6

i4words4:
	CMP    $4, R6
	BLT    i4words1
	VLD1.P 16(R0), [V0.B16]
	VUSHR  $4, V0.B16, V1.B16
	VAND   V24.B16, V0.B16, V0.B16
	VZIP1  V1.B16, V0.B16, V2.B16
	VZIP2  V1.B16, V0.B16, V3.B16
	INT4GO(V2)
	INT4GO(V3)
	SUB    $4, R6
	B      i4words4

i4words1:
	CBZ     R6, i4next
	FMOVS.P 4(R0), F0
	VUSHR   $4, V0.B16, V1.B16
	VAND    V24.B16, V0.B16, V0.B16
	VZIP1   V1.B16, V0.B16, V2.B16 // elements 0..7 in bytes 0..7
	WORD   $0x2f08a454 /* VUXTL V2.B8, V20.H8 */
	WORD   $0x2f10a684 /* VUXTL V20.H4, V4.S4 */
	WORD   $0x6f10a685 /* VUXTL2 V20.H8, V5.S4 */
	WORD   $0x6e21d884 /* VUCVTF V4.S4, V4.S4 */
	WORD   $0x6e21d8a5 /* VUCVTF V5.S4, V5.S4 */
	WORD   $0x4eafd484 /* VFSUB V15.S4, V4.S4, V4.S4 */
	WORD   $0x4eafd4a5 /* VFSUB V15.S4, V5.S4, V5.S4 */
	WORD   $0x6e36dc84 /* VFMUL V22.S4, V4.S4, V4.S4 */
	WORD   $0x6e36dca5 /* VFMUL V22.S4, V5.S4, V5.S4 */
	VST1.P  [V4.S4, V5.S4], 32(R3)
	SUB     $1, R6
	B       i4words1

i4next:
	SUBS $1, R4
	BNE  i4group
	RET

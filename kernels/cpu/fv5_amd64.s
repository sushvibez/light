//go:build amd64

#include "textflag.h"

// AVX2 decoder for FV5 rows (Fermion five-value ternary; see light/quant).
// Bit-identical to quant.DecodeFV5Block: per element the magnitude bits
// select s_hi or s_lo, are kept where exactly one of bp / bn is set, and a
// set bn flips the sign bit.

DATA fv5bit<>+0(SB)/4, $1
DATA fv5bit<>+4(SB)/4, $2
DATA fv5bit<>+8(SB)/4, $4
DATA fv5bit<>+12(SB)/4, $8
DATA fv5bit<>+16(SB)/4, $16
DATA fv5bit<>+20(SB)/4, $32
DATA fv5bit<>+24(SB)/4, $64
DATA fv5bit<>+28(SB)/4, $128
GLOBL fv5bit<>(SB), RODATA, $32

DATA fv5sign<>+0(SB)/4, $0x80000000
GLOBL fv5sign<>(SB), RODATA, $4

// func fv5RowAVX2(raw *byte, dst *float32, nb int)
// 104-byte blocks: f32 s_lo, f32 s_hi, bp[32], bn[32], br[32].
TEXT ·fv5RowAVX2(SB), NOSPLIT, $0-24
	MOVQ raw+0(FP), SI
	MOVQ dst+8(FP), DI
	MOVQ nb+16(FP), CX
	VMOVDQU      fv5bit<>(SB), Y10
	VPBROADCASTD fv5sign<>(SB), Y14
fv5blk:
	TESTQ CX, CX
	JZ    fv5done
	VPBROADCASTD 0(SI), Y11 // s_lo bits
	VPBROADCASTD 4(SI), Y12 // s_hi bits
	VPXOR        Y11, Y12, Y13
	LEAQ         8(SI), BX
	MOVQ         $32, DX
fv5byte:
	VPBROADCASTB 0(BX), Y0  // bp
	VPBROADCASTB 32(BX), Y1 // bn
	VPBROADCASTB 64(BX), Y2 // br
	VPAND        Y10, Y0, Y0
	VPAND        Y10, Y1, Y1
	VPAND        Y10, Y2, Y2
	VPCMPEQD     Y10, Y0, Y0
	VPCMPEQD     Y10, Y1, Y1
	VPCMPEQD     Y10, Y2, Y2
	VPAND        Y13, Y2, Y3
	VPXOR        Y11, Y3, Y3 // magnitude
	VPXOR        Y0, Y1, Y4  // nonzero
	VPAND        Y4, Y3, Y3
	VPAND        Y14, Y1, Y5 // sign
	VPXOR        Y5, Y3, Y3
	VMOVDQU      Y3, (DI)
	INCQ         BX
	ADDQ         $32, DI
	DECQ         DX
	JNZ          fv5byte
	ADDQ         $104, SI
	DECQ         CX
	JMP          fv5blk
fv5done:
	VZEROUPPER
	RET

// func fv5DotAVX2(raw *byte, x *float32, nb int) float32
// One FV5 row (nb blocks) dotted with x: the row decode above, fused with
// an FMA into one accumulator instead of a store (decode-shaped matmuls).
TEXT ·fv5DotAVX2(SB), NOSPLIT, $0-28
	MOVQ raw+0(FP), SI
	MOVQ x+8(FP), R8
	MOVQ nb+16(FP), CX
	VMOVDQU      fv5bit<>(SB), Y10
	VPBROADCASTD fv5sign<>(SB), Y14
	VXORPS       Y15, Y15, Y15
	VXORPS       Y9, Y9, Y9
fv5dblk:
	TESTQ CX, CX
	JZ    fv5ddone
	VPBROADCASTD 0(SI), Y11
	VPBROADCASTD 4(SI), Y12
	VPXOR        Y11, Y12, Y13
	LEAQ         8(SI), BX
	MOVQ         $16, DX
fv5dbyte:
	VPBROADCASTB 0(BX), Y0
	VPBROADCASTB 32(BX), Y1
	VPBROADCASTB 64(BX), Y2
	VPAND        Y10, Y0, Y0
	VPAND        Y10, Y1, Y1
	VPAND        Y10, Y2, Y2
	VPCMPEQD     Y10, Y0, Y0
	VPCMPEQD     Y10, Y1, Y1
	VPCMPEQD     Y10, Y2, Y2
	VPAND        Y13, Y2, Y3
	VPXOR        Y11, Y3, Y3
	VPXOR        Y0, Y1, Y4
	VPAND        Y4, Y3, Y3
	VPAND        Y14, Y1, Y5
	VPXOR        Y5, Y3, Y3
	VFMADD231PS  (R8), Y3, Y15
	VPBROADCASTB 1(BX), Y0
	VPBROADCASTB 33(BX), Y1
	VPBROADCASTB 65(BX), Y2
	VPAND        Y10, Y0, Y0
	VPAND        Y10, Y1, Y1
	VPAND        Y10, Y2, Y2
	VPCMPEQD     Y10, Y0, Y0
	VPCMPEQD     Y10, Y1, Y1
	VPCMPEQD     Y10, Y2, Y2
	VPAND        Y13, Y2, Y3
	VPXOR        Y11, Y3, Y3
	VPXOR        Y0, Y1, Y4
	VPAND        Y4, Y3, Y3
	VPAND        Y14, Y1, Y5
	VPXOR        Y5, Y3, Y3
	VFMADD231PS  32(R8), Y3, Y9
	ADDQ         $2, BX
	ADDQ         $64, R8
	DECQ         DX
	JNZ          fv5dbyte
	ADDQ         $104, SI
	DECQ         CX
	JMP          fv5dblk
fv5ddone:
	VADDPS       Y9, Y15, Y15
	VEXTRACTF128 $1, Y15, X1
	VADDPS       X1, X15, X0
	VHADDPS      X0, X0, X0
	VHADDPS      X0, X0, X0
	VZEROUPPER
	MOVSS        X0, ret+24(FP)
	RET

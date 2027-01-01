//go:build amd64

#include "textflag.h"

// func mulScalarAVX2(x *float32, n int, s float32)
// x[i] *= s for i < n, n a multiple of 8.
TEXT ·mulScalarAVX2(SB), NOSPLIT, $0-20
	MOVQ x+0(FP), DI
	MOVQ n+8(FP), CX
	VBROADCASTSS s+16(FP), Y0
mul8:
	CMPQ CX, $8
	JL   muldone
	VMULPS (DI), Y0, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, DI
	SUBQ $8, CX
	JMP  mul8
muldone:
	VZEROUPPER
	RET

// func divScalarAVX2(x *float32, n int, s float32)
// x[i] /= s for i < n, n a multiple of 8.
TEXT ·divScalarAVX2(SB), NOSPLIT, $0-20
	MOVQ x+0(FP), DI
	MOVQ n+8(FP), CX
	VBROADCASTSS s+16(FP), Y0
div8:
	CMPQ CX, $8
	JL   divdone
	VMOVUPS (DI), Y1
	VDIVPS Y0, Y1, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, DI
	SUBQ $8, CX
	JMP  div8
divdone:
	VZEROUPPER
	RET

// func addToAVX2(x, y *float32, n int)
// x[i] += y[i] for i < n, n a multiple of 8.
TEXT ·addToAVX2(SB), NOSPLIT, $0-24
	MOVQ x+0(FP), DI
	MOVQ y+8(FP), SI
	MOVQ n+16(FP), CX
add8:
	CMPQ CX, $8
	JL   adddone
	VMOVUPS (DI), Y1
	VADDPS (SI), Y1, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	SUBQ $8, CX
	JMP  add8
adddone:
	VZEROUPPER
	RET

// func addAVX2(dst, x, y *float32, n int)
// dst[i] = x[i] + y[i] for i < n, n a multiple of 8 (dst may be x or y).
TEXT ·addAVX2(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ y+16(FP), DX
	MOVQ n+24(FP), CX
add32:
	CMPQ CX, $32
	JL   add8v
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VMOVUPS 64(SI), Y2
	VMOVUPS 96(SI), Y3
	VADDPS (DX), Y0, Y0
	VADDPS 32(DX), Y1, Y1
	VADDPS 64(DX), Y2, Y2
	VADDPS 96(DX), Y3, Y3
	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	VMOVUPS Y2, 64(DI)
	VMOVUPS Y3, 96(DI)
	ADDQ $128, SI
	ADDQ $128, DX
	ADDQ $128, DI
	SUBQ $32, CX
	JMP  add32
add8v:
	CMPQ CX, $8
	JL   add3done
	VMOVUPS (SI), Y0
	VADDPS (DX), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	SUBQ $8, CX
	JMP  add8v
add3done:
	VZEROUPPER
	RET

// func maxAVX2(x *float32, n int) float32
// max(x[:n]) for n a positive multiple of 8 (no NaN in x).
TEXT ·maxAVX2(SB), NOSPLIT, $0-20
	MOVQ x+0(FP), DI
	MOVQ n+8(FP), CX
	VMOVUPS (DI), Y0
	ADDQ $32, DI
	SUBQ $8, CX
max8:
	CMPQ CX, $8
	JL   maxreduce
	VMAXPS (DI), Y0, Y0
	ADDQ $32, DI
	SUBQ $8, CX
	JMP  max8
maxreduce:
	VEXTRACTF128 $1, Y0, X1
	VMAXPS X1, X0, X0
	VPERMILPS $0x4E, X0, X1
	VMAXPS X1, X0, X0
	VPERMILPS $0xB1, X0, X1
	VMAXPS X1, X0, X0
	VZEROUPPER
	MOVSS X0, ret+16(FP)
	RET

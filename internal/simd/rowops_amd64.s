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

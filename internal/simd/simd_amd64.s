//go:build amd64

#include "textflag.h"

// func dotAVX2(a, b *float32, n int) float32
TEXT ·dotAVX2(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), SI
	MOVQ b+8(FP), DI
	MOVQ n+16(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
dot32:
	CMPQ CX, $32
	JL   dot8
	VMOVUPS (SI), Y4
	VMOVUPS 32(SI), Y5
	VMOVUPS 64(SI), Y6
	VMOVUPS 96(SI), Y7
	VFMADD231PS (DI), Y4, Y0
	VFMADD231PS 32(DI), Y5, Y1
	VFMADD231PS 64(DI), Y6, Y2
	VFMADD231PS 96(DI), Y7, Y3
	ADDQ $128, SI
	ADDQ $128, DI
	SUBQ $32, CX
	JMP  dot32
dot8:
	CMPQ CX, $8
	JL   dotreduce
	VMOVUPS (SI), Y4
	VFMADD231PS (DI), Y4, Y0
	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, CX
	JMP  dot8
dotreduce:
	VADDPS Y1, Y0, Y0
	VADDPS Y3, Y2, Y2
	VADDPS Y2, Y0, Y0
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
dottail:
	CMPQ CX, $0
	JE   dotdone
	VMOVSS (SI), X1
	VFMADD231SS (DI), X1, X0
	ADDQ $4, SI
	ADDQ $4, DI
	DECQ CX
	JMP  dottail
dotdone:
	VZEROUPPER
	MOVSS X0, ret+24(FP)
	RET

// func axpyAVX2(alpha float32, x, y *float32, n int)
TEXT ·axpyAVX2(SB), NOSPLIT, $0-32
	VBROADCASTSS alpha+0(FP), Y0
	MOVQ x+8(FP), SI
	MOVQ y+16(FP), DI
	MOVQ n+24(FP), CX
axpy32:
	CMPQ CX, $32
	JL   axpy8
	VMOVUPS (DI), Y1
	VMOVUPS 32(DI), Y2
	VMOVUPS 64(DI), Y3
	VMOVUPS 96(DI), Y4
	VFMADD231PS (SI), Y0, Y1
	VFMADD231PS 32(SI), Y0, Y2
	VFMADD231PS 64(SI), Y0, Y3
	VFMADD231PS 96(SI), Y0, Y4
	VMOVUPS Y1, (DI)
	VMOVUPS Y2, 32(DI)
	VMOVUPS Y3, 64(DI)
	VMOVUPS Y4, 96(DI)
	ADDQ $128, SI
	ADDQ $128, DI
	SUBQ $32, CX
	JMP  axpy32
axpy8:
	CMPQ CX, $8
	JL   axpytail
	VMOVUPS (DI), Y1
	VFMADD231PS (SI), Y0, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, CX
	JMP  axpy8
axpytail:
	CMPQ CX, $0
	JE   axpydone
	VMOVSS (DI), X1
	VFMADD231SS (SI), X0, X1
	VMOVSS X1, (DI)
	ADDQ $4, SI
	ADDQ $4, DI
	DECQ CX
	JMP  axpytail
axpydone:
	VZEROUPPER
	RET

// func cpuid(leaf, sub uint32) (eax, ebx, ecx, edx uint32)
TEXT ·cpuid(SB), NOSPLIT, $0-24
	MOVL leaf+0(FP), AX
	MOVL sub+4(FP), CX
	CPUID
	MOVL AX, eax+8(FP)
	MOVL BX, ebx+12(FP)
	MOVL CX, ecx+16(FP)
	MOVL DX, edx+20(FP)
	RET

// func xgetbv() (eax, edx uint32)
TEXT ·xgetbv(SB), NOSPLIT, $0-8
	MOVL $0, CX
	XGETBV
	MOVL AX, eax+0(FP)
	MOVL DX, edx+4(FP)
	RET

// Horizontal sum of Y(acc) into the float32 at off(BX); clobbers Y15.
#define HSUM(acc, xacc, off) \
	VEXTRACTF128 $1, acc, X15; \
	VADDPS X15, xacc, xacc; \
	VHADDPS xacc, xacc, xacc; \
	VHADDPS xacc, xacc, xacc; \
	VMOVSS xacc, off(BX)

// Horizontal sums of four accumulators into the four float32 at off(BX),
// each in HSUM's order (high half onto low, then two pairwise adds);
// clobbers Y12..Y15.
#define HSUM4(ya, xa, yb, xb, yc, xc, yd, xd, off) \
	VEXTRACTF128 $1, ya, X12; \
	VADDPS X12, xa, xa; \
	VEXTRACTF128 $1, yb, X13; \
	VADDPS X13, xb, xb; \
	VEXTRACTF128 $1, yc, X14; \
	VADDPS X14, xc, xc; \
	VEXTRACTF128 $1, yd, X15; \
	VADDPS X15, xd, xd; \
	VHADDPS xb, xa, xa; \
	VHADDPS xd, xc, xc; \
	VHADDPS xc, xa, xa; \
	VMOVUPS xa, off(BX)

// One A row (base reg) at byte offset off + R13 against Y12..Y14.
#define ROW3I(areg, off, c0, c1, c2) \
	VMOVUPS off(areg)(R13*1), Y15; \
	VFMADD231PS Y12, Y15, c0; \
	VFMADD231PS Y13, Y15, c1; \
	VFMADD231PS Y14, Y15, c2

// The three W vectors at byte offset off + R13.
#define W3I(off) \
	VMOVUPS off(DI)(R13*1), Y12; \
	VMOVUPS off(R11)(R13*1), Y13; \
	VMOVUPS off(R12)(R13*1), Y14

// func dot4x3AVX2(a *float32, lda int, w *float32, ldw int, k int, out *float32)
// out[3·i + j] = Σ_t a[i·lda + t] · w[j·ldw + t] for i < 4, j < 3, t < k;
// k a multiple of 8, strides in elements. One byte offset (R13) indexes all
// seven rows and the loop runs two vectors per row per pass, so the loop
// overhead stays below the 12 multiply-adds per vector.
TEXT ·dot4x3AVX2(SB), NOSPLIT, $0-48
	MOVQ a+0(FP), SI
	MOVQ lda+8(FP), AX
	SHLQ $2, AX
	MOVQ w+16(FP), DI
	MOVQ ldw+24(FP), DX
	SHLQ $2, DX
	MOVQ k+32(FP), CX
	SHLQ $2, CX
	MOVQ out+40(FP), BX
	LEAQ (SI)(AX*1), R8
	LEAQ (R8)(AX*1), R9
	LEAQ (R9)(AX*1), R10
	LEAQ (DI)(DX*1), R11
	LEAQ (R11)(DX*1), R12
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	VXORPS Y8, Y8, Y8
	VXORPS Y9, Y9, Y9
	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11
	XORQ R13, R13
	MOVQ CX, R14
	ANDQ $-64, R14
	CMPQ R13, R14
	JGE  tile1
tile2:
	W3I(0)
	ROW3I(SI, 0, Y0, Y1, Y2)
	ROW3I(R8, 0, Y3, Y4, Y5)
	ROW3I(R9, 0, Y6, Y7, Y8)
	ROW3I(R10, 0, Y9, Y10, Y11)
	W3I(32)
	ROW3I(SI, 32, Y0, Y1, Y2)
	ROW3I(R8, 32, Y3, Y4, Y5)
	ROW3I(R9, 32, Y6, Y7, Y8)
	ROW3I(R10, 32, Y9, Y10, Y11)
	ADDQ $64, R13
	CMPQ R13, R14
	JLT  tile2
tile1:
	CMPQ R13, CX
	JGE  tiledone
	W3I(0)
	ROW3I(SI, 0, Y0, Y1, Y2)
	ROW3I(R8, 0, Y3, Y4, Y5)
	ROW3I(R9, 0, Y6, Y7, Y8)
	ROW3I(R10, 0, Y9, Y10, Y11)
tiledone:
	HSUM4(Y0, X0, Y1, X1, Y2, X2, Y3, X3, 0)
	HSUM4(Y4, X4, Y5, X5, Y6, X6, Y7, X7, 16)
	HSUM4(Y8, X8, Y9, X9, Y10, X10, Y11, X11, 32)
	VZEROUPPER
	RET

// func dot4x3AccAVX2(a *float32, lda int, w *float32, ldw int, k int, acc, out *float32, tiles, flags int)
// dot4x3AVX2 over one k block (k a multiple of 8) for tiles consecutive
// 4 × 3 tiles: tile q takes W rows 3q..3q+2 (from w + 3q·ldw) and keeps
// its twelve eight-lane accumulators at acc + 96q. Flag 1: start them at
// zero (else load them); flag 2: reduce them as dot4x3AVX2 does into
// out + 12q (else store them back). Each lane sums its terms in order
// whichever way k is split, so the blocks of one output, chained, give
// dot4x3AVX2's bits. ldw 0 repeats one W row (MatTB's edge column).
TEXT ·dot4x3AccAVX2(SB), NOSPLIT, $0-72
	MOVQ a+0(FP), SI
	MOVQ lda+8(FP), AX
	SHLQ $2, AX
	MOVQ w+16(FP), DI
	MOVQ ldw+24(FP), DX
	SHLQ $2, DX
	MOVQ k+32(FP), CX
	SHLQ $2, CX
	LEAQ (SI)(AX*1), R8
	LEAQ (R8)(AX*1), R9
	LEAQ (R9)(AX*1), R10
	MOVQ acc+40(FP), AX
	MOVQ out+48(FP), BX
	LEAQ (DX)(DX*2), R15
	MOVQ CX, R14
	ANDQ $-64, R14
acctile:
	LEAQ (DI)(DX*1), R11
	LEAQ (R11)(DX*1), R12
	TESTQ $1, flags+64(FP)
	JNZ  acczero
	VMOVUPS 0(AX), Y0
	VMOVUPS 32(AX), Y1
	VMOVUPS 64(AX), Y2
	VMOVUPS 96(AX), Y3
	VMOVUPS 128(AX), Y4
	VMOVUPS 160(AX), Y5
	VMOVUPS 192(AX), Y6
	VMOVUPS 224(AX), Y7
	VMOVUPS 256(AX), Y8
	VMOVUPS 288(AX), Y9
	VMOVUPS 320(AX), Y10
	VMOVUPS 352(AX), Y11
	JMP  accrun
acczero:
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	VXORPS Y8, Y8, Y8
	VXORPS Y9, Y9, Y9
	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11
accrun:
	XORQ R13, R13
	CMPQ R13, R14
	JGE  acc1
acc2:
	W3I(0)
	ROW3I(SI, 0, Y0, Y1, Y2)
	ROW3I(R8, 0, Y3, Y4, Y5)
	ROW3I(R9, 0, Y6, Y7, Y8)
	ROW3I(R10, 0, Y9, Y10, Y11)
	W3I(32)
	ROW3I(SI, 32, Y0, Y1, Y2)
	ROW3I(R8, 32, Y3, Y4, Y5)
	ROW3I(R9, 32, Y6, Y7, Y8)
	ROW3I(R10, 32, Y9, Y10, Y11)
	ADDQ $64, R13
	CMPQ R13, R14
	JLT  acc2
acc1:
	CMPQ R13, CX
	JGE  accend
	W3I(0)
	ROW3I(SI, 0, Y0, Y1, Y2)
	ROW3I(R8, 0, Y3, Y4, Y5)
	ROW3I(R9, 0, Y6, Y7, Y8)
	ROW3I(R10, 0, Y9, Y10, Y11)
accend:
	TESTQ $2, flags+64(FP)
	JNZ  accfin
	VMOVUPS Y0, 0(AX)
	VMOVUPS Y1, 32(AX)
	VMOVUPS Y2, 64(AX)
	VMOVUPS Y3, 96(AX)
	VMOVUPS Y4, 128(AX)
	VMOVUPS Y5, 160(AX)
	VMOVUPS Y6, 192(AX)
	VMOVUPS Y7, 224(AX)
	VMOVUPS Y8, 256(AX)
	VMOVUPS Y9, 288(AX)
	VMOVUPS Y10, 320(AX)
	VMOVUPS Y11, 352(AX)
	JMP  accnext
accfin:
	HSUM4(Y0, X0, Y1, X1, Y2, X2, Y3, X3, 0)
	HSUM4(Y4, X4, Y5, X5, Y6, X6, Y7, X7, 16)
	HSUM4(Y8, X8, Y9, X9, Y10, X10, Y11, X11, 32)
accnext:
	ADDQ $384, AX
	ADDQ $48, BX
	ADDQ R15, DI
	DECQ tiles+56(FP)
	JNZ  acctile
	VZEROUPPER
	RET

// func dot3x3AVX2(a *float32, lda int, w *float32, ldw int, k int, out *float32)
// Three rows of dot4x3AVX2 (out[3·i + j], i < 3), with the same lane order
// and reduction: MatTB's 3-row edge, each W vector loaded once for them.
TEXT ·dot3x3AVX2(SB), NOSPLIT, $0-48
	MOVQ a+0(FP), SI
	MOVQ lda+8(FP), AX
	SHLQ $2, AX
	MOVQ w+16(FP), DI
	MOVQ ldw+24(FP), DX
	SHLQ $2, DX
	MOVQ k+32(FP), CX
	SHLQ $2, CX
	MOVQ out+40(FP), BX
	LEAQ (SI)(AX*1), R8
	LEAQ (R8)(AX*1), R9
	LEAQ (DI)(DX*1), R11
	LEAQ (R11)(DX*1), R12
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	VXORPS Y8, Y8, Y8
	XORQ R13, R13
	CMPQ R13, CX
	JGE  row3done
row3:
	W3I(0)
	ROW3I(SI, 0, Y0, Y1, Y2)
	ROW3I(R8, 0, Y3, Y4, Y5)
	ROW3I(R9, 0, Y6, Y7, Y8)
	ADDQ $32, R13
	CMPQ R13, CX
	JLT  row3
row3done:
	HSUM4(Y0, X0, Y1, X1, Y2, X2, Y3, X3, 0)
	HSUM4(Y4, X4, Y5, X5, Y6, X6, Y7, X7, 16)
	HSUM(Y8, X8, 32)
	VZEROUPPER
	RET

// func dot2x3AVX2(a *float32, lda int, w *float32, ldw int, k int, out *float32)
// Two rows of dot4x3AVX2 (out[3·i + j], i < 2): MatTB's 2-row edge.
TEXT ·dot2x3AVX2(SB), NOSPLIT, $0-48
	MOVQ a+0(FP), SI
	MOVQ lda+8(FP), AX
	SHLQ $2, AX
	MOVQ w+16(FP), DI
	MOVQ ldw+24(FP), DX
	SHLQ $2, DX
	MOVQ k+32(FP), CX
	SHLQ $2, CX
	MOVQ out+40(FP), BX
	LEAQ (SI)(AX*1), R8
	LEAQ (DI)(DX*1), R11
	LEAQ (R11)(DX*1), R12
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	XORQ R13, R13
	CMPQ R13, CX
	JGE  row2done
row2:
	W3I(0)
	ROW3I(SI, 0, Y0, Y1, Y2)
	ROW3I(R8, 0, Y3, Y4, Y5)
	ADDQ $32, R13
	CMPQ R13, CX
	JLT  row2
row2done:
	HSUM4(Y0, X0, Y1, X1, Y2, X2, Y3, X3, 0)
	HSUM(Y4, X4, 16)
	HSUM(Y5, X5, 20)
	VZEROUPPER
	RET

// func dot1x3AVX2(a *float32, w *float32, ldw int, k int, out *float32)
// out[j] =Σ_t a[t] · w[j·ldw + t] for j < 3, t < k (a multiple of 8): one
// row of dot4x3AVX2, with the same lane order and reduction, so an output
// does not depend on the rows computed with it.
TEXT ·dot1x3AVX2(SB), NOSPLIT, $0-40
	MOVQ a+0(FP), SI
	MOVQ w+8(FP), DI
	MOVQ ldw+16(FP), DX
	SHLQ $2, DX
	MOVQ k+24(FP), CX
	SHLQ $2, CX
	MOVQ out+32(FP), BX
	LEAQ (DI)(DX*1), R11
	LEAQ (R11)(DX*1), R12
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	XORQ R13, R13
	CMPQ R13, CX
	JGE  row1done
row1:
	W3I(0)
	ROW3I(SI, 0, Y0, Y1, Y2)
	ADDQ $32, R13
	CMPQ R13, CX
	JLT  row1
row1done:
	HSUM(Y0, X0, 0)
	HSUM(Y1, X1, 4)
	HSUM(Y2, X2, 8)
	VZEROUPPER
	RET

//go:build amd64

#include "textflag.h"

// func mambaStep4AVX2(h, a *float64, bc *float32, n int, cn int, dtu, y, c, tbl *float64)
//
// One time step of four Mamba channels (one per float64 lane) over n
// states, the scalar loop of mambaScan lane by lane with the same IEEE
// operations in the same order (no fused multiply-add):
//
//	d    = decayExp(a[s]·dt)            (its polynomial path: a·dt in [-700, 0])
//	h[s] = d·h[s] + u·B[s]
//	y   += h[s]·C[s]                    (y from +0, s in order)
//
// h and a are (n, 4) lane-major; bc holds B at [0, n) and C at [cn, cn+n);
// dtu is dt[4] then u[4]; y receives the four sums; c the constants as
// 4-lane rows (log2e8, 0.5, ln2hi8, ln2lo8, 1, 1/6, 1/24, 1/120), then
// int32 rows 7 and 1023; tbl is exp2Eighths.
TEXT ·mambaStep4AVX2(SB), NOSPLIT, $0-72
	MOVQ h+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ bc+16(FP), BX
	MOVQ n+24(FP), CX
	MOVQ cn+32(FP), R10
	LEAQ (BX)(R10*4), R10
	MOVQ dtu+40(FP), AX
	MOVQ c+56(FP), R8
	MOVQ tbl+64(FP), R9
	VMOVUPD (AX), Y0
	VMOVUPD 32(AX), Y1
	VXORPD Y2, Y2, Y2
step:
	CMPQ CX, $0
	JE   stepdone
	VMOVUPD (SI), Y11
	VMULPD Y0, Y11, Y11          // x = a·dt
	VMULPD 0(R8), Y11, Y12       // x·log2e8
	VSUBPD 32(R8), Y12, Y12      // - 0.5
	VCVTTPD2DQY Y12, X12         // k (toward zero)
	VCVTDQ2PD X12, Y13           // fk
	VMULPD 64(R8), Y13, Y14      // fk·ln2hi8
	VSUBPD Y14, Y11, Y14         // r = x - fk·ln2hi8
	VMULPD 96(R8), Y13, Y15      // fk·ln2lo8
	VSUBPD Y15, Y14, Y14         // r -= fk·ln2lo8
	VMULPD Y14, Y14, Y15         // r2
	VMULPD 160(R8), Y14, Y11     // r·(1/6)
	VADDPD 32(R8), Y11, Y11      // 0.5 + r/6
	VMULPD 224(R8), Y14, Y13     // r·(1/120)
	VADDPD 192(R8), Y13, Y13     // 1/24 + r/120
	VMULPD Y13, Y15, Y13         // r2·(...)
	VADDPD Y13, Y11, Y11         // (0.5 + r/6) + r2·(...)
	VMULPD Y11, Y15, Y11         // r2·(...)
	VADDPD 128(R8), Y14, Y14     // 1 + r
	VADDPD Y11, Y14, Y14         // p
	VPAND 256(R8), X12, X13      // k & 7
	VPCMPEQD Y15, Y15, Y15
	VGATHERDPD Y15, (R9)(X13*8), Y11
	VMULPD Y11, Y14, Y14         // p·2^((k&7)/8)
	VPSRAD $3, X12, X12          // k >> 3
	VPADDD 272(R8), X12, X12     // + 1023
	VPMOVSXDQ X12, Y12
	VPSLLQ $52, Y12, Y12
	VMULPD Y12, Y14, Y14         // d
	VMULPD (DI), Y14, Y14        // d·h
	VBROADCASTSS (BX), X11
	VCVTPS2PD X11, Y11           // B
	VMULPD Y11, Y1, Y11          // u·B
	VADDPD Y11, Y14, Y14         // h
	VMOVUPD Y14, (DI)
	VBROADCASTSS (R10), X11
	VCVTPS2PD X11, Y11           // C
	VMULPD Y11, Y14, Y11         // h·C
	VADDPD Y11, Y2, Y2           // y +=
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $4, BX
	ADDQ $4, R10
	DECQ CX
	JMP  step
stepdone:
	MOVQ y+48(FP), AX
	VMOVUPD Y2, (AX)
	VZEROUPPER
	RET

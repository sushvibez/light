//go:build arm64 && !purego

#include "textflag.h"

// func mambaStep4NEON(h, a *float64, bc *float32, n int, cn int, dtu, y, c *float64)
//
// One time step of four Mamba channels over n states, as two float64
// lane pairs (channels 0, 1 then 2, 3): mambaStep4Fused (mamba_fused.go),
// the scalar scan as arm64's Go compiler builds it, FMLA / FMLS where it
// fuses (one rounding), plain FMUL / FADD where it does not:
//
//	x = a·dt; k = int64(fma(x, log2e8, −0.5)); r = x − fk·hi − fk·lo (fused)
//	p = fma(r2, fma(r2, fma(r, 1/120, 1/24), fma(r, 1/6, 0.5)), 1 + r)
//	d = p·2^((k&7)/8)·2^(k>>3); h = fma(u, B, d·h); y = fma(h, C, y)
//
// Layouts as mambaStep4AVX2's (h, a (n, 4) lane-major; B at bc[0..n), C at
// bc[cn..cn+n); dtu dt[4] then u[4]); c is mambaNEONConst. 2^((k&7)/8)
// comes from the table in V19..V22 by TBL: (k&7)·8 copied to each byte of
// its lane, plus byte offsets 0..7. Plan 9 order: VFMLA Vm, Vn, Vd is
// Vd += Vn·Vm, VFMLS Vd −= Vn·Vm.
TEXT ·mambaStep4NEON(SB), NOSPLIT, $0-64
	MOVD   h+0(FP), R0
	MOVD   a+8(FP), R1
	MOVD   bc+16(FP), R2
	MOVD   n+24(FP), R3
	MOVD   cn+32(FP), R4
	MOVD   dtu+40(FP), R5
	MOVD   y+48(FP), R6
	MOVD   c+56(FP), R9
	VLD1.P 64(R9), [V6.D2, V7.D2, V8.D2, V9.D2]     // log2e8, -0.5, hi, lo
	VLD1.P 64(R9), [V10.D2, V11.D2, V12.D2, V13.D2] // 0.5, 1/6, 1/24, 1/120
	VLD1.P 64(R9), [V14.D2, V15.D2, V16.D2, V17.D2] // 1, int 7, int 1023, TBL index
	VLD1.P 16(R9), [V18.D2]                         // byte offsets
	VLD1   (R9), [V19.D2, V20.D2, V21.D2, V22.D2]   // exp2Eighths
	ADD    R4<<2, R2, R4                            // C
	MOVD   $2, R7

pair:
	VLD1 (R5), [V0.D2] // dt
	ADD  $32, R5, R8
	VLD1 (R8), [V2.D2] // u
	VEOR V4.B16, V4.B16, V4.B16
	MOVD R0, R10
	MOVD R1, R11
	MOVD R2, R12
	MOVD R4, R13
	MOVD R3, R14
	CBZ  R14, pairdone

step:
	VLD1    (R11), [V25.D2]
	ADD     $32, R11
	WORD   $0x6e60df39 /* VFMUL V0.D2, V25.D2, V25.D2 */   // x = a dt
	VORR    V7.B16, V7.B16, V26.B16
	VFMLA   V6.D2, V25.D2, V26.D2   // x log2e8 - 0.5
	WORD   $0x4ee1bb5a /* VFCVTZS V26.D2, V26.D2 */          // k
	WORD   $0x4e61db5b /* VSCVTF V26.D2, V27.D2 */          // fk
	WORD   $0x4ee8cf79 /* VFMLS V8.D2, V27.D2, V25.D2 */   // r = x - fk hi
	WORD   $0x4ee9cf79 /* VFMLS V9.D2, V27.D2, V25.D2 */   // r -= fk lo
	WORD   $0x6e79df3c /* VFMUL V25.D2, V25.D2, V28.D2 */  // r2
	VORR    V10.B16, V10.B16, V29.B16
	VFMLA   V11.D2, V25.D2, V29.D2  // 0.5 + r/6
	VORR    V12.B16, V12.B16, V30.B16
	VFMLA   V13.D2, V25.D2, V30.D2  // 1/24 + r/120
	VFMLA   V30.D2, V28.D2, V29.D2  // (0.5 + r/6) + r2 (...)
	WORD   $0x4e6ed73b /* VFADD V14.D2, V25.D2, V27.D2 */  // 1 + r
	VFMLA   V29.D2, V28.D2, V27.D2  // p
	VAND    V15.B16, V26.B16, V30.B16
	VSHL    $3, V30.D2, V30.D2      // (k & 7) 8
	VTBL    V17.B16, [V30.B16], V30.B16
	VADD    V18.B16, V30.B16, V30.B16
	VTBL    V30.B16, [V19.B16, V20.B16, V21.B16, V22.B16], V30.B16
	WORD   $0x6e7edf7b /* VFMUL V30.D2, V27.D2, V27.D2 */  // p 2^((k&7)/8)
	WORD   $0x4f7d075d /* VSSHR $3, V26.D2, V29.D2 */
	VADD    V16.D2, V29.D2, V29.D2
	VSHL    $52, V29.D2, V29.D2     // 2^(k>>3)
	WORD   $0x6e7ddf7b /* VFMUL V29.D2, V27.D2, V27.D2 */  // d
	VLD1    (R10), [V28.D2]
	WORD   $0x6e7cdf7c /* VFMUL V28.D2, V27.D2, V28.D2 */  // d h
	FMOVS.P 4(R12), F23
	FCVTSD  F23, F23
	VDUP    V23.D[0], V23.D2        // B
	VFMLA   V23.D2, V2.D2, V28.D2   // h = d h + u B
	VST1    [V28.D2], (R10)
	ADD     $32, R10
	FMOVS.P 4(R13), F24
	FCVTSD  F24, F24
	VDUP    V24.D[0], V24.D2        // C
	VFMLA   V24.D2, V28.D2, V4.D2   // y += h C
	SUBS    $1, R14
	BNE     step

pairdone:
	VST1.P [V4.D2], 16(R6)
	ADD    $16, R5
	ADD    $16, R0
	ADD    $16, R1
	SUBS   $1, R7
	BNE    pair
	RET

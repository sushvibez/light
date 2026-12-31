//go:build arm64 && !purego

#include "textflag.h"

// func bf16RowNEON(src *uint16, dst *float32, n int)
// Each 32-bit lane is (src << 16): ZIP of a zero vector (low halves) with
// the BF16 values (high halves). n a multiple of 8, > 0.
TEXT ·bf16RowNEON(SB), NOSPLIT, $0-24
	MOVD src+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD n+16(FP), R2
	VEOR V31.B16, V31.B16, V31.B16

bf16loop:
	VLD1.P 16(R0), [V0.H8]
	VZIP1  V0.H8, V31.H8, V1.H8 // lanes 0..3: (0, src) pairs
	VZIP2  V0.H8, V31.H8, V2.H8 // lanes 4..7
	VST1.P [V1.S4, V2.S4], 32(R1)
	SUBS   $8, R2
	BNE    bf16loop
	RET

// func f16RowNEON(src *uint16, dst *float32, n int)
// FCVTL / FCVTL2 (half to single, exact); the Go assembler has no mnemonic
// for them, so they are WORD encodings: FCVTL Vd.4S, Vn.4H is
// 0x0E217800 | n<<5 | d, FCVTL2 Vd.4S, Vn.8H is 0x4E217800 | n<<5 | d.
TEXT ·f16RowNEON(SB), NOSPLIT, $0-24
	MOVD src+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD n+16(FP), R2

f16loop:
	VLD1.P 16(R0), [V0.H8]
	WORD   $0x0E217801 // FCVTL  V1.4S, V0.4H
	WORD   $0x4E217802 // FCVTL2 V2.4S, V0.8H
	VST1.P [V1.S4, V2.S4], 32(R1)
	SUBS   $8, R2
	BNE    f16loop
	RET

//go:build amd64

#include "textflag.h"

// AVX2 decoders for quantized weight rows (see qdecode_amd64.go). Each
// produces exactly the floats of the Go decoders in quant_matmul.go: the
// integer code is built per lane, converted to float32, then scaled with
// the same operations in the same order.

DATA lanes0<>+0(SB)/4, $0
DATA lanes0<>+4(SB)/4, $1
DATA lanes0<>+8(SB)/4, $2
DATA lanes0<>+12(SB)/4, $3
DATA lanes0<>+16(SB)/4, $4
DATA lanes0<>+20(SB)/4, $5
DATA lanes0<>+24(SB)/4, $6
DATA lanes0<>+28(SB)/4, $7
GLOBL lanes0<>(SB), RODATA, $32

DATA nib4<>+0(SB)/4, $0
DATA nib4<>+4(SB)/4, $4
DATA nib4<>+8(SB)/4, $8
DATA nib4<>+12(SB)/4, $12
DATA nib4<>+16(SB)/4, $16
DATA nib4<>+20(SB)/4, $20
DATA nib4<>+24(SB)/4, $24
DATA nib4<>+28(SB)/4, $28
GLOBL nib4<>(SB), RODATA, $32

#define BCAST(val, reg) MOVL $val, AX; VMOVD AX, X0; VPBROADCASTD X0, reg

// func q8_0RowAVX2(raw *byte, d *float32, dst *float32, nb int)
// 34-byte blocks: f16 d (pre-converted into d[]), 32 × int8.
TEXT ·q8_0RowAVX2(SB), NOSPLIT, $0-32
	MOVQ raw+0(FP), SI
	MOVQ d+8(FP), DX
	MOVQ dst+16(FP), DI
	MOVQ nb+24(FP), CX
q8loop:
	TESTQ CX, CX
	JZ    q8done
	VBROADCASTSS (DX), Y13
	VPMOVSXBD 2(SI), Y1
	VPMOVSXBD 10(SI), Y2
	VPMOVSXBD 18(SI), Y3
	VPMOVSXBD 26(SI), Y4
	VCVTDQ2PS Y1, Y1
	VCVTDQ2PS Y2, Y2
	VCVTDQ2PS Y3, Y3
	VCVTDQ2PS Y4, Y4
	VMULPS Y1, Y13, Y1
	VMULPS Y2, Y13, Y2
	VMULPS Y3, Y13, Y3
	VMULPS Y4, Y13, Y4
	VMOVUPS Y1, (DI)
	VMOVUPS Y2, 32(DI)
	VMOVUPS Y3, 64(DI)
	VMOVUPS Y4, 96(DI)
	ADDQ $34, SI
	ADDQ $4, DX
	ADDQ $128, DI
	DECQ CX
	JMP  q8loop
q8done:
	VZEROUPPER
	RET

// Q4_0 / Q5_0 half: nibbles of 8 bytes at off(SI) → lanes lo (elements
// j0..j0+7) and hi (16+j0..), minus the offset in Y14, times d (Y13).
#define Q4HALF(off, dstlo, dsthi) \
	VPMOVZXBD off(SI), Y1; \
	VPAND     Y15, Y1, Y2; \
	VPSRLD    $4, Y1, Y3; \
	VPSUBD    Y14, Y2, Y2; \
	VPSUBD    Y14, Y3, Y3; \
	VCVTDQ2PS Y2, Y2; \
	VCVTDQ2PS Y3, Y3; \
	VMULPS    Y2, Y13, Y2; \
	VMULPS    Y3, Y13, Y3; \
	VMOVUPS   Y2, dstlo(DI); \
	VMOVUPS   Y3, dsthi(DI)

// func q4_0RowAVX2(raw *byte, d *float32, dst *float32, nb int)
// 18-byte blocks: f16 d, 16 bytes of nibbles (low: 0..15, high: 16..31), offset 8.
TEXT ·q4_0RowAVX2(SB), NOSPLIT, $0-32
	MOVQ raw+0(FP), SI
	MOVQ d+8(FP), DX
	MOVQ dst+16(FP), DI
	MOVQ nb+24(FP), CX
	BCAST(15, Y15)
	BCAST(8, Y14)
q4loop:
	TESTQ CX, CX
	JZ    q4done
	VBROADCASTSS (DX), Y13
	Q4HALF(2, 0, 64)
	Q4HALF(10, 32, 96)
	ADDQ $18, SI
	ADDQ $4, DX
	ADDQ $128, DI
	DECQ CX
	JMP  q4loop
q4done:
	VZEROUPPER
	RET

// Q5_0 half: as Q4HALF, with the fifth bit of each element from qh (Y4):
// bit (j0 + lane) for lo, (16 + j0 + lane) for hi; shift vectors in shlo / shhi.
#define Q5HALF(off, shlo, shhi, dstlo, dsthi) \
	VPMOVZXBD off(SI), Y1; \
	VPAND     Y15, Y1, Y2; \
	VPSRLD    $4, Y1, Y3; \
	VPSRLVD   shlo, Y4, Y5; \
	VPSRLVD   shhi, Y4, Y6; \
	VPAND     Y12, Y5, Y5; \
	VPAND     Y12, Y6, Y6; \
	VPSLLD    $4, Y5, Y5; \
	VPSLLD    $4, Y6, Y6; \
	VPOR      Y5, Y2, Y2; \
	VPOR      Y6, Y3, Y3; \
	VPSUBD    Y14, Y2, Y2; \
	VPSUBD    Y14, Y3, Y3; \
	VCVTDQ2PS Y2, Y2; \
	VCVTDQ2PS Y3, Y3; \
	VMULPS    Y2, Y13, Y2; \
	VMULPS    Y3, Y13, Y3; \
	VMOVUPS   Y2, dstlo(DI); \
	VMOVUPS   Y3, dsthi(DI)

// func q5_0RowAVX2(raw *byte, d *float32, dst *float32, nb int)
// 22-byte blocks: f16 d, u32 qh, 16 bytes of nibbles, offset 16.
TEXT ·q5_0RowAVX2(SB), NOSPLIT, $0-32
	MOVQ raw+0(FP), SI
	MOVQ d+8(FP), DX
	MOVQ dst+16(FP), DI
	MOVQ nb+24(FP), CX
	BCAST(15, Y15)
	BCAST(16, Y14)
	BCAST(1, Y12)
	VMOVDQU lanes0<>(SB), Y8 // shifts 0..7
	BCAST(8, Y0)
	VPADDD  Y0, Y8, Y9       // 8..15
	BCAST(16, Y0)
	VPADDD  Y0, Y8, Y10      // 16..23
	BCAST(24, Y0)
	VPADDD  Y0, Y8, Y11      // 24..31
q5loop:
	TESTQ CX, CX
	JZ    q5done
	VBROADCASTSS (DX), Y13
	VPBROADCASTD 2(SI), Y4
	Q5HALF(6, Y8, Y10, 0, 64)
	Q5HALF(14, Y9, Y11, 32, 96)
	ADDQ $22, SI
	ADDQ $4, DX
	ADDQ $128, DI
	DECQ CX
	JMP  q5loop
q5done:
	VZEROUPPER
	RET

// Q4_K chunk: nibbles of 8 bytes at off(SI); lo = q·Y13 − Y12 at dlo,
// hi = q·Y11 − Y10 at dhi.
#define Q4KCHUNK(off, dlo, dhi) \
	VPMOVZXBD off(SI), Y1; \
	VPAND     Y15, Y1, Y2; \
	VPSRLD    $4, Y1, Y3; \
	VCVTDQ2PS Y2, Y2; \
	VCVTDQ2PS Y3, Y3; \
	VMULPS    Y2, Y13, Y2; \
	VMULPS    Y3, Y11, Y3; \
	VSUBPS    Y12, Y2, Y2; \
	VSUBPS    Y10, Y3, Y3; \
	VMOVUPS   Y2, dlo(DI); \
	VMOVUPS   Y3, dhi(DI)

// func q4KBlockAVX2(qs *byte, sc *float32, mn *float32, dst *float32)
// One 256-element super-block: qs[128] nibbles; sc[j] = d·scale_j and
// mn[j] = dmin·min_j for the 8 sub-blocks (unpacked in Go).
TEXT ·q4KBlockAVX2(SB), NOSPLIT, $0-32
	MOVQ qs+0(FP), SI
	MOVQ sc+8(FP), DX
	MOVQ mn+16(FP), BX
	MOVQ dst+24(FP), DI
	BCAST(15, Y15)
	MOVQ $4, CX
q4kloop:
	VBROADCASTSS (DX), Y13
	VBROADCASTSS (BX), Y12
	VBROADCASTSS 4(DX), Y11
	VBROADCASTSS 4(BX), Y10
	Q4KCHUNK(0, 0, 128)
	Q4KCHUNK(8, 32, 160)
	Q4KCHUNK(16, 64, 192)
	Q4KCHUNK(24, 96, 224)
	ADDQ $32, SI
	ADDQ $8, DX
	ADDQ $8, BX
	ADDQ $256, DI
	DECQ CX
	JNZ  q4kloop
	VZEROUPPER
	RET

// Q5_K chunk: nibbles of 8 bytes at qo(SI) with fifth bits (qh[l] >> sl) & 1
// and (qh[l] >> sh) & 1 from 8 bytes at ho(BX); lo = q·Y13 − Y12 at dlo,
// hi = q·Y11 − Y10 at dhi.
#define Q5KCHUNK(qo, ho, sl, sh, dlo, dhi) \
	VPMOVZXBD qo(SI), Y1; \
	VPMOVZXBD ho(BX), Y4; \
	VPAND     Y15, Y1, Y2; \
	VPSRLD    $4, Y1, Y3; \
	VPSRLD    $sl, Y4, Y5; \
	VPSRLD    $sh, Y4, Y6; \
	VPAND     Y14, Y5, Y5; \
	VPAND     Y14, Y6, Y6; \
	VPSLLD    $4, Y5, Y5; \
	VPSLLD    $4, Y6, Y6; \
	VPOR      Y5, Y2, Y2; \
	VPOR      Y6, Y3, Y3; \
	VCVTDQ2PS Y2, Y2; \
	VCVTDQ2PS Y3, Y3; \
	VMULPS    Y2, Y13, Y2; \
	VMULPS    Y3, Y11, Y3; \
	VSUBPS    Y12, Y2, Y2; \
	VSUBPS    Y10, Y3, Y3; \
	VMOVUPS   Y2, dlo(DI); \
	VMOVUPS   Y3, dhi(DI)

// func q5KBlockAVX2(qh *byte, qs *byte, sc *float32, mn *float32, dst *float32)
// One 256-element super-block: qh[32] fifth bits (bit 2p / 2p+1 of qh[l]
// for elements 64p+l / 64p+32+l), qs[128] nibbles; sc[j] = d·scale_j and
// mn[j] = dmin·min_j (unpacked in Go).
TEXT ·q5KBlockAVX2(SB), NOSPLIT, $0-40
	MOVQ qh+0(FP), BX
	MOVQ qs+8(FP), SI
	MOVQ sc+16(FP), DX
	MOVQ mn+24(FP), R8
	MOVQ dst+32(FP), DI
	BCAST(15, Y15)
	BCAST(1, Y14)
	VBROADCASTSS 0(DX), Y13
	VBROADCASTSS 0(R8), Y12
	VBROADCASTSS 4(DX), Y11
	VBROADCASTSS 4(R8), Y10
	Q5KCHUNK(0, 0, 0, 1, 0, 128)
	Q5KCHUNK(8, 8, 0, 1, 32, 160)
	Q5KCHUNK(16, 16, 0, 1, 64, 192)
	Q5KCHUNK(24, 24, 0, 1, 96, 224)
	VBROADCASTSS 8(DX), Y13
	VBROADCASTSS 8(R8), Y12
	VBROADCASTSS 12(DX), Y11
	VBROADCASTSS 12(R8), Y10
	Q5KCHUNK(32, 0, 2, 3, 256, 384)
	Q5KCHUNK(40, 8, 2, 3, 288, 416)
	Q5KCHUNK(48, 16, 2, 3, 320, 448)
	Q5KCHUNK(56, 24, 2, 3, 352, 480)
	VBROADCASTSS 16(DX), Y13
	VBROADCASTSS 16(R8), Y12
	VBROADCASTSS 20(DX), Y11
	VBROADCASTSS 20(R8), Y10
	Q5KCHUNK(64, 0, 4, 5, 512, 640)
	Q5KCHUNK(72, 8, 4, 5, 544, 672)
	Q5KCHUNK(80, 16, 4, 5, 576, 704)
	Q5KCHUNK(88, 24, 4, 5, 608, 736)
	VBROADCASTSS 24(DX), Y13
	VBROADCASTSS 24(R8), Y12
	VBROADCASTSS 28(DX), Y11
	VBROADCASTSS 28(R8), Y10
	Q5KCHUNK(96, 0, 6, 7, 768, 896)
	Q5KCHUNK(104, 8, 6, 7, 800, 928)
	Q5KCHUNK(112, 16, 6, 7, 832, 960)
	Q5KCHUNK(120, 24, 6, 7, 864, 992)
	VZEROUPPER
	RET

// Q2_K chunk: 8 two-bit codes (qs[qo..] >> sh) & 3, times dl[s] at so(DX)
// minus ml[s] at so(R8), stored at do(DI).
#define Q2KCHUNK(qo, sh, so, do) \
	VPMOVZXBD    qo(SI), Y1; \
	VPSRLD       $sh, Y1, Y1; \
	VPAND        Y14, Y1, Y1; \
	VCVTDQ2PS    Y1, Y1; \
	VBROADCASTSS so(DX), Y2; \
	VBROADCASTSS so(R8), Y3; \
	VMULPS       Y1, Y2, Y1; \
	VSUBPS       Y3, Y1, Y1; \
	VMOVUPS      Y1, do(DI)

// func q2KBlockAVX2(qs *byte, dl *float32, ml *float32, dst *float32)
// One 256-element super-block: qs[64]; sub-block s (16 elements) takes
// bits 2j of qs[32h + 16t + l] (s = 8h + 2j + t); dl[s] = d·(scale & 15),
// ml[s] = dmin·(scale >> 4) (unpacked in Go).
TEXT ·q2KBlockAVX2(SB), NOSPLIT, $0-32
	MOVQ qs+0(FP), SI
	MOVQ dl+8(FP), DX
	MOVQ ml+16(FP), R8
	MOVQ dst+24(FP), DI
	BCAST(3, Y14)
	Q2KCHUNK(0, 0, 0, 0)
	Q2KCHUNK(8, 0, 0, 32)
	Q2KCHUNK(16, 0, 4, 64)
	Q2KCHUNK(24, 0, 4, 96)
	Q2KCHUNK(0, 2, 8, 128)
	Q2KCHUNK(8, 2, 8, 160)
	Q2KCHUNK(16, 2, 12, 192)
	Q2KCHUNK(24, 2, 12, 224)
	Q2KCHUNK(0, 4, 16, 256)
	Q2KCHUNK(8, 4, 16, 288)
	Q2KCHUNK(16, 4, 20, 320)
	Q2KCHUNK(24, 4, 20, 352)
	Q2KCHUNK(0, 6, 24, 384)
	Q2KCHUNK(8, 6, 24, 416)
	Q2KCHUNK(16, 6, 28, 448)
	Q2KCHUNK(24, 6, 28, 480)
	Q2KCHUNK(32, 0, 32, 512)
	Q2KCHUNK(40, 0, 32, 544)
	Q2KCHUNK(48, 0, 36, 576)
	Q2KCHUNK(56, 0, 36, 608)
	Q2KCHUNK(32, 2, 40, 640)
	Q2KCHUNK(40, 2, 40, 672)
	Q2KCHUNK(48, 2, 44, 704)
	Q2KCHUNK(56, 2, 44, 736)
	Q2KCHUNK(32, 4, 48, 768)
	Q2KCHUNK(40, 4, 48, 800)
	Q2KCHUNK(48, 4, 52, 832)
	Q2KCHUNK(56, 4, 52, 864)
	Q2KCHUNK(32, 6, 56, 896)
	Q2KCHUNK(40, 6, 56, 928)
	Q2KCHUNK(48, 6, 60, 960)
	Q2KCHUNK(56, 6, 60, 992)
	VZEROUPPER
	RET

// Q3_K chunk: 8 codes ((qs[qo..] >> sh) & 3 | ((hm[ho..] >> hs) & 1) << 2)
// − 4, times dl[s] at so(DX), stored at do(DI).
#define Q3KCHUNK(qo, sh, ho, hs, so, do) \
	VPMOVZXBD    qo(SI), Y1; \
	VPMOVZXBD    ho(BX), Y2; \
	VPSRLD       $sh, Y1, Y1; \
	VPSRLD       $hs, Y2, Y2; \
	VPAND        Y14, Y1, Y1; \
	VPAND        Y13, Y2, Y2; \
	VPSLLD       $2, Y2, Y2; \
	VPOR         Y2, Y1, Y1; \
	VPSUBD       Y12, Y1, Y1; \
	VCVTDQ2PS    Y1, Y1; \
	VBROADCASTSS so(DX), Y3; \
	VMULPS       Y1, Y3, Y1; \
	VMOVUPS      Y1, do(DI)

// func q3KBlockAVX2(qs *byte, hm *byte, dl *float32, dst *float32)
// One 256-element super-block: qs[64] low bits as Q2_K, hm[32] high bits
// (bit i/32 of hm[i%32] for element i); dl[s] = d·(scale_s − 32).
TEXT ·q3KBlockAVX2(SB), NOSPLIT, $0-32
	MOVQ qs+0(FP), SI
	MOVQ hm+8(FP), BX
	MOVQ dl+16(FP), DX
	MOVQ dst+24(FP), DI
	BCAST(3, Y14)
	BCAST(1, Y13)
	BCAST(4, Y12)
	Q3KCHUNK(0, 0, 0, 0, 0, 0)
	Q3KCHUNK(8, 0, 8, 0, 0, 32)
	Q3KCHUNK(16, 0, 16, 0, 4, 64)
	Q3KCHUNK(24, 0, 24, 0, 4, 96)
	Q3KCHUNK(0, 2, 0, 1, 8, 128)
	Q3KCHUNK(8, 2, 8, 1, 8, 160)
	Q3KCHUNK(16, 2, 16, 1, 12, 192)
	Q3KCHUNK(24, 2, 24, 1, 12, 224)
	Q3KCHUNK(0, 4, 0, 2, 16, 256)
	Q3KCHUNK(8, 4, 8, 2, 16, 288)
	Q3KCHUNK(16, 4, 16, 2, 20, 320)
	Q3KCHUNK(24, 4, 24, 2, 20, 352)
	Q3KCHUNK(0, 6, 0, 3, 24, 384)
	Q3KCHUNK(8, 6, 8, 3, 24, 416)
	Q3KCHUNK(16, 6, 16, 3, 28, 448)
	Q3KCHUNK(24, 6, 24, 3, 28, 480)
	Q3KCHUNK(32, 0, 0, 4, 32, 512)
	Q3KCHUNK(40, 0, 8, 4, 32, 544)
	Q3KCHUNK(48, 0, 16, 4, 36, 576)
	Q3KCHUNK(56, 0, 24, 4, 36, 608)
	Q3KCHUNK(32, 2, 0, 5, 40, 640)
	Q3KCHUNK(40, 2, 8, 5, 40, 672)
	Q3KCHUNK(48, 2, 16, 5, 44, 704)
	Q3KCHUNK(56, 2, 24, 5, 44, 736)
	Q3KCHUNK(32, 4, 0, 6, 48, 768)
	Q3KCHUNK(40, 4, 8, 6, 48, 800)
	Q3KCHUNK(48, 4, 16, 6, 52, 832)
	Q3KCHUNK(56, 4, 24, 6, 52, 864)
	Q3KCHUNK(32, 6, 0, 7, 56, 896)
	Q3KCHUNK(40, 6, 8, 7, 56, 928)
	Q3KCHUNK(48, 6, 16, 7, 60, 960)
	Q3KCHUNK(56, 6, 24, 7, 60, 992)
	VZEROUPPER
	RET

// Q6_K quarter: q = (nib) | (((H >> hs) & 3) << 4) − 32, times the scale at
// soff(R8), stored at doff(DI). nib is in Y2 on entry.
#define Q6Q(hs, soff, doff) \
	VPSRLD    $hs, Y7, Y5; \
	VPAND     Y14, Y5, Y5; \
	VPSLLD    $4, Y5, Y5; \
	VPOR      Y5, Y2, Y2; \
	VPSUBD    Y13, Y2, Y2; \
	VCVTDQ2PS Y2, Y2; \
	VBROADCASTSS soff(R8), Y6; \
	VMULPS    Y2, Y6, Y2; \
	VMOVUPS   Y2, doff(DI)

// Q6_K chunk of 8 l-positions: byte offsets of ql[l0], ql[l0+32], qh[l0];
// scale byte offsets for the four quarters; output byte offsets.
#define Q6CHUNK(qa, qb, hq, s0, s1, s2, s3, d0, d1, d2, d3) 	VPMOVZXBD qa(SI), Y3; 	VPMOVZXBD qb(SI), Y4; 	VPMOVZXBD hq(BX), Y7; 	VPAND     Y15, Y3, Y2; 	Q6Q(0, s0, d0); 	VPAND     Y15, Y4, Y2; 	Q6Q(2, s1, d1); 	VPSRLD    $4, Y3, Y2; 	Q6Q(4, s2, d2); 	VPSRLD    $4, Y4, Y2; 	Q6Q(6, s3, d3)

// func q6KBlockAVX2(ql *byte, qh *byte, sc *float32, dst *float32)
// One 256-element super-block: ql[128], qh[64]; sc[16] = d·int8(scale).
TEXT ·q6KBlockAVX2(SB), NOSPLIT, $0-32
	MOVQ ql+0(FP), SI
	MOVQ qh+8(FP), BX
	MOVQ sc+16(FP), R8
	MOVQ dst+24(FP), DI
	BCAST(15, Y15)
	BCAST(3, Y14)
	BCAST(32, Y13)
	MOVQ $2, CX
q6kloop:
	Q6CHUNK(0, 32, 0, 0, 8, 16, 24, 0, 128, 256, 384)
	Q6CHUNK(8, 40, 8, 0, 8, 16, 24, 32, 160, 288, 416)
	Q6CHUNK(16, 48, 16, 4, 12, 20, 28, 64, 192, 320, 448)
	Q6CHUNK(24, 56, 24, 4, 12, 20, 28, 96, 224, 352, 480)
	ADDQ $64, SI
	ADDQ $32, BX
	ADDQ $32, R8
	ADDQ $512, DI
	DECQ CX
	JNZ  q6kloop
	VZEROUPPER
	RET

// func int4RowAVX2(codes *uint32, s *float32, z *float32, dst *float32, groups, wpg int)
// GPTQ / AWQ canonical rows: word w holds elements 8w..8w+7 (nibble j =
// element 8w+j); value s_g · (q − z_g); wpg words per group.
TEXT ·int4RowAVX2(SB), NOSPLIT, $0-48
	MOVQ codes+0(FP), SI
	MOVQ s+8(FP), DX
	MOVQ z+16(FP), BX
	MOVQ dst+24(FP), DI
	MOVQ groups+32(FP), CX
	MOVQ wpg+40(FP), R9
	BCAST(15, Y15)
	VMOVDQU nib4<>(SB), Y14
i4group:
	TESTQ CX, CX
	JZ    i4done
	VBROADCASTSS (DX), Y13
	VBROADCASTSS (BX), Y12
	MOVQ R9, R10
i4word:
	VPBROADCASTD (SI), Y1
	VPSRLVD   Y14, Y1, Y1
	VPAND     Y15, Y1, Y1
	VCVTDQ2PS Y1, Y1
	VSUBPS    Y12, Y1, Y1
	VMULPS    Y1, Y13, Y1
	VMOVUPS   Y1, (DI)
	ADDQ $4, SI
	ADDQ $32, DI
	DECQ R10
	JNZ  i4word
	ADDQ $4, DX
	ADDQ $4, BX
	DECQ CX
	JMP  i4group
i4done:
	VZEROUPPER
	RET

// func bf16RowAVX2(src *uint16, dst *float32, n int)
// BF16 → F32 (the bits shifted into the high half); n a multiple of 8.
TEXT ·bf16RowAVX2(SB), NOSPLIT, $0-24
	MOVQ src+0(FP), SI
	MOVQ dst+8(FP), DI
	MOVQ n+16(FP), CX
bf16loop:
	CMPQ CX, $16
	JL   bf16tail
	VPMOVZXWD (SI), Y1
	VPMOVZXWD 16(SI), Y2
	VPSLLD    $16, Y1, Y1
	VPSLLD    $16, Y2, Y2
	VMOVUPS   Y1, (DI)
	VMOVUPS   Y2, 32(DI)
	ADDQ $32, SI
	ADDQ $64, DI
	SUBQ $16, CX
	JMP  bf16loop
bf16tail:
	CMPQ CX, $8
	JL   bf16done
	VPMOVZXWD (SI), Y1
	VPSLLD    $16, Y1, Y1
	VMOVUPS   Y1, (DI)
bf16done:
	VZEROUPPER
	RET

// func f16RowF16C(src *uint16, dst *float32, n int)
// F16 → F32 (exact) with VCVTPH2PS; n a multiple of 8.
TEXT ·f16RowF16C(SB), NOSPLIT, $0-24
	MOVQ src+0(FP), SI
	MOVQ dst+8(FP), DI
	MOVQ n+16(FP), CX
f16loop:
	CMPQ CX, $16
	JL   f16tail
	VCVTPH2PS (SI), Y1
	VCVTPH2PS 16(SI), Y2
	VMOVUPS   Y1, (DI)
	VMOVUPS   Y2, 32(DI)
	ADDQ $32, SI
	ADDQ $64, DI
	SUBQ $16, CX
	JMP  f16loop
f16tail:
	CMPQ CX, $8
	JL   f16done
	VCVTPH2PS (SI), Y1
	VMOVUPS   Y1, (DI)
f16done:
	VZEROUPPER
	RET

// func f32RowF16C(src *float32, dst *uint16, n int)
// F32 → F16 with VCVTPS2PH, round to nearest even; n a multiple of 8.
TEXT ·f32RowF16C(SB), NOSPLIT, $0-24
	MOVQ src+0(FP), SI
	MOVQ dst+8(FP), DI
	MOVQ n+16(FP), CX
f32h_loop:
	CMPQ CX, $8
	JL   f32h_done
	VMOVUPS   (SI), Y1
	VCVTPS2PH $0, Y1, (DI)
	ADDQ $32, SI
	ADDQ $16, DI
	SUBQ $8, CX
	JMP  f32h_loop
f32h_done:
	VZEROUPPER
	RET

// func f8RowF16C(src *byte, dst *float32, n int, scale float32)
// F8E4M3 → F32 times scale, n a multiple of 8. A code's low 7 bits
// shifted left by 7 (sign by 8) are the F16 bit pattern of its value · 2⁻⁸,
// subnormals included (the NaN codes 0x7F / 0xFF come out finite); the
// caller folds the 2⁸ into scale, so each output is one F32 product.
TEXT ·f8RowF16C(SB), NOSPLIT, $0-28
	MOVQ src+0(FP), SI
	MOVQ dst+8(FP), DI
	MOVQ n+16(FP), CX
	VBROADCASTSS scale+24(FP), Y0
	MOVL $0x007f007f, AX
	VMOVD AX, X4
	VPBROADCASTD X4, X4
	MOVL $0x00800080, AX
	VMOVD AX, X5
	VPBROADCASTD X5, X5
f8loop:
	CMPQ CX, $16
	JL   f8tail
	VPMOVZXBW (SI), X1
	VPMOVZXBW 8(SI), X6
	VPAND     X4, X1, X2
	VPSLLW    $7, X2, X2
	VPAND     X5, X1, X3
	VPSLLW    $8, X3, X3
	VPOR      X3, X2, X2
	VPAND     X4, X6, X7
	VPSLLW    $7, X7, X7
	VPAND     X5, X6, X8
	VPSLLW    $8, X8, X8
	VPOR      X8, X7, X7
	VCVTPH2PS X2, Y2
	VCVTPH2PS X7, Y7
	VMULPS    Y0, Y2, Y2
	VMULPS    Y0, Y7, Y7
	VMOVUPS   Y2, (DI)
	VMOVUPS   Y7, 32(DI)
	ADDQ $16, SI
	ADDQ $64, DI
	SUBQ $16, CX
	JMP  f8loop
f8tail:
	CMPQ CX, $8
	JL   f8done
	VPMOVZXBW (SI), X1
	VPAND     X4, X1, X2
	VPSLLW    $7, X2, X2
	VPAND     X5, X1, X3
	VPSLLW    $8, X3, X3
	VPOR      X3, X2, X2
	VCVTPH2PS X2, Y2
	VMULPS    Y0, Y2, Y2
	VMOVUPS   Y2, (DI)
f8done:
	VZEROUPPER
	RET

// func bf16DotAVX2(w *uint16, x *float32, n int) float32
// Σ widen(w[i])·x[i] for a BF16 row against F32 x (the matmul_w16 M = 1
// path: no widened copy of the row); n a multiple of 32.
TEXT ·bf16DotAVX2(SB), NOSPLIT, $0-28
	MOVQ w+0(FP), SI
	MOVQ x+8(FP), DI
	MOVQ n+16(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
bdot32:
	CMPQ CX, $32
	JL   bdotreduce
	VPMOVZXWD (SI), Y4
	VPMOVZXWD 16(SI), Y5
	VPMOVZXWD 32(SI), Y6
	VPMOVZXWD 48(SI), Y7
	VPSLLD    $16, Y4, Y4
	VPSLLD    $16, Y5, Y5
	VPSLLD    $16, Y6, Y6
	VPSLLD    $16, Y7, Y7
	VFMADD231PS (DI), Y4, Y0
	VFMADD231PS 32(DI), Y5, Y1
	VFMADD231PS 64(DI), Y6, Y2
	VFMADD231PS 96(DI), Y7, Y3
	ADDQ $64, SI
	ADDQ $128, DI
	SUBQ $32, CX
	JMP  bdot32
bdotreduce:
	VADDPS Y1, Y0, Y0
	VADDPS Y3, Y2, Y2
	VADDPS Y2, Y0, Y0
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

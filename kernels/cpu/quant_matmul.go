package cpu

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/simd"
	"github.com/sushvibez/light/quant"
)

// Quantized matmuls on the CPU without expanding the weight: each worker
// decodes one weight row at a time into a K-float buffer and takes SIMD
// dot products with every activation row. The weight is read once per
// call, and the decode cost is shared by all M rows (prefill).

// blockDecoder decodes one block of raw bytes into dst (len = block elems).
type blockDecoder struct {
	elems, bytes int
	decode       func(blk []byte, dst []float32)
}

func f16(b []byte) float32 { return dtype.Half(binary.LittleEndian.Uint16(b)).ToF32() }

var ggufDecoders = map[dtype.DType]blockDecoder{
	dtype.Q8_0: {32, 34, func(b []byte, dst []float32) {
		d := f16(b)
		for i := range 32 {
			dst[i] = d * float32(int8(b[2+i]))
		}
	}},
	dtype.Q4_0: {32, 18, func(b []byte, dst []float32) {
		d := f16(b)
		for j := range 16 {
			q := b[2+j]
			dst[j] = d * float32(int(q&15)-8)
			dst[j+16] = d * float32(int(q>>4)-8)
		}
	}},
	dtype.Q5_0: {32, 22, func(b []byte, dst []float32) {
		d := f16(b)
		qh := binary.LittleEndian.Uint32(b[2:6])
		for j := range 16 {
			q := b[6+j]
			lo := int(q&15) | int((qh>>j)&1)<<4
			hi := int(q>>4) | int((qh>>(j+16))&1)<<4
			dst[j] = d * float32(lo-16)
			dst[j+16] = d * float32(hi-16)
		}
	}},
	dtype.Q4_1: {32, 20, func(b []byte, dst []float32) {
		d, m := f16(b), f16(b[2:4])
		for j := range 16 {
			q := b[4+j]
			dst[j] = float32(d*float32(q&15)) + m
			dst[j+16] = float32(d*float32(q>>4)) + m
		}
	}},
	dtype.Q5_1: {32, 24, func(b []byte, dst []float32) {
		d, m := f16(b), f16(b[2:4])
		qh := binary.LittleEndian.Uint32(b[4:8])
		for j := range 16 {
			q := b[8+j]
			lo := int(q&15) | int((qh>>j)&1)<<4
			hi := int(q>>4) | int((qh>>(j+16))&1)<<4
			dst[j] = float32(d*float32(lo)) + m
			dst[j+16] = float32(d*float32(hi)) + m
		}
	}},
	dtype.Q8_1: {32, 36, func(b []byte, dst []float32) {
		d := f16(b) // b[2:4] is the block sum, unused here
		for i := range 32 {
			dst[i] = d * float32(int8(b[4+i]))
		}
	}},
	dtype.Q2_K: {256, 84, func(b []byte, dst []float32) {
		scales, qs := b[0:16], b[16:80]
		d, dmin := f16(b[80:82]), f16(b[82:84])
		for half := range 2 {
			for j := range 4 {
				shift := 2 * j
				sc0, sc1 := scales[half*8+2*j], scales[half*8+2*j+1]
				dl0, ml0 := d*float32(sc0&15), float32(dmin*float32(sc0>>4))
				dl1, ml1 := d*float32(sc1&15), float32(dmin*float32(sc1>>4))
				y := dst[half*128+j*32:]
				for l := range 16 {
					y[l] = float32(dl0*float32((qs[half*32+l]>>shift)&3)) - ml0
					y[16+l] = float32(dl1*float32((qs[half*32+16+l]>>shift)&3)) - ml1
				}
			}
		}
	}},
	dtype.Q3_K: {256, 110, func(b []byte, dst []float32) {
		hm, qs := b[0:32], b[32:96]
		d := f16(b[108:110])
		var sc [16]int8
		unpackQ3K(b[96:108], &sc)
		for half := range 2 {
			for j := range 4 {
				shift, bit := 2*j, byte(1)<<(4*half+j)
				dl0, dl1 := d*float32(sc[half*8+2*j]), d*float32(sc[half*8+2*j+1])
				y := dst[half*128+j*32:]
				for l := range 16 {
					q0 := int((qs[half*32+l]>>shift)&3) - 4
					if hm[l]&bit != 0 {
						q0 += 4
					}
					q1 := int((qs[half*32+16+l]>>shift)&3) - 4
					if hm[16+l]&bit != 0 {
						q1 += 4
					}
					y[l] = dl0 * float32(q0)
					y[16+l] = dl1 * float32(q1)
				}
			}
		}
	}},
	dtype.Q4_K: {256, 144, func(b []byte, dst []float32) {
		d, dmin := f16(b[0:2]), f16(b[2:4])
		scales, qs := b[4:16], b[16:144]
		for p := range 4 {
			sc0, m0 := scaleMinK4(2*p, scales)
			sc1, m1 := scaleMinK4(2*p+1, scales)
			d1, mo1 := d*float32(sc0), float32(dmin*float32(m0))
			d2, mo2 := d*float32(sc1), float32(dmin*float32(m1))
			for l := range 32 {
				q := qs[p*32+l]
				// float32(): no FMA on arm64, as quant.Dequantize rounds.
				dst[p*64+l] = float32(d1*float32(q&15)) - mo1
				dst[p*64+32+l] = float32(d2*float32(q>>4)) - mo2
			}
		}
	}},
	dtype.Q5_K: {256, 176, func(b []byte, dst []float32) {
		d, dmin := f16(b[0:2]), f16(b[2:4])
		scales, qh, qs := b[4:16], b[16:48], b[48:176]
		for p := range 4 {
			sc0, m0 := scaleMinK4(2*p, scales)
			sc1, m1 := scaleMinK4(2*p+1, scales)
			d1, mo1 := d*float32(sc0), float32(dmin*float32(m0))
			d2, mo2 := d*float32(sc1), float32(dmin*float32(m1))
			for l := range 32 {
				q, h := qs[p*32+l], qh[l]>>(2*p)
				lo := q&15 | (h&1)<<4
				hi := q>>4 | (h&2)<<3
				dst[p*64+l] = float32(d1*float32(lo)) - mo1
				dst[p*64+32+l] = float32(d2*float32(hi)) - mo2
			}
		}
	}},
	dtype.Q8_K: {256, 292, func(b []byte, dst []float32) {
		d := math.Float32frombits(binary.LittleEndian.Uint32(b)) // F32 scale; bsums unused
		for i := range 256 {
			dst[i] = d * float32(int8(b[4+i]))
		}
	}},
	dtype.Q6_K: {256, 210, func(b []byte, dst []float32) {
		ql, qh, sc := b[0:128], b[128:192], b[192:208]
		d := f16(b[208:210])
		for half := range 2 {
			qlB, qhB, scB, y := half*64, half*32, half*8, half*128
			for l := range 32 {
				is := l >> 4
				h := qh[qhB+l]
				q1 := int(ql[qlB+l]&15) | int(h&3)<<4 - 32
				q2 := int(ql[qlB+l+32]&15) | int((h>>2)&3)<<4 - 32
				q3 := int(ql[qlB+l]>>4) | int((h>>4)&3)<<4 - 32
				q4 := int(ql[qlB+l+32]>>4) | int((h>>6)&3)<<4 - 32
				dst[y+l] = d * float32(int8(sc[scB+is])) * float32(q1)
				dst[y+l+32] = d * float32(int8(sc[scB+2+is])) * float32(q2)
				dst[y+l+64] = d * float32(int8(sc[scB+4+is])) * float32(q3)
				dst[y+l+96] = d * float32(int8(sc[scB+6+is])) * float32(q4)
			}
		}
	}},
	// Fermion five-value ternary (bit-planes) and its int8 rows.
	dtype.FV5:  {256, quant.FV5BlockBytes, quant.DecodeFV5Block},
	dtype.FV5B: {256, quant.FV5BBlockBytes, quant.DecodeFV5BBlock},
}

// scaleMinK4 unpacks Q4_K's 6-bit (scale, min) pair j (light/quant's
// getScaleMinK4).
func scaleMinK4(j int, q []byte) (uint8, uint8) {
	if j < 4 {
		return q[j] & 63, q[j+4] & 63
	}
	return (q[j+4] & 0x0F) | ((q[j-4] >> 6) << 4), (q[j+4] >> 4) | ((q[j] >> 6) << 4)
}

// unpackQ3K unpacks Q3_K's 16 signed 6-bit scales (light/quant's
// unpackQ3KScales, the ggml shuffle), minus 32.
func unpackQ3K(p []byte, out *[16]int8) {
	const m1, m2 = uint32(0x03030303), uint32(0x0f0f0f0f)
	a0, a1, t := binary.LittleEndian.Uint32(p[0:]), binary.LittleEndian.Uint32(p[4:]), binary.LittleEndian.Uint32(p[8:])
	aux := [4]uint32{
		a0&m2 | (t&m1)<<4,
		a1&m2 | ((t>>2)&m1)<<4,
		(a0>>4)&m2 | ((t>>4)&m1)<<4,
		(a1>>4)&m2 | ((t>>6)&m1)<<4,
	}
	for i := range 16 {
		out[i] = int8(byte(aux[i/4]>>(8*(i%4)))) - 32
	}
}

func init() {
	for dt := range ggufDecoders {
		registry.Register(registry.Key{Op: "matmul_q", Dev: device.KindCPU, DType: dt}, matmulQCPU)
	}
	registry.Register(registry.Key{Op: "int4_gemv", Dev: device.KindCPU, DType: dtype.F32}, int4MatMulCPU)
}

// rowBufs hands each worker a reusable K-float row buffer.
var rowBufs = sync.Pool{New: func() any { return new([]float32) }}

func rowBuf(k int) *[]float32 {
	p := rowBufs.Get().(*[]float32)
	if cap(*p) < k {
		*p = make([]float32, k)
	}
	*p = (*p)[:k]
	return p
}

// rowsTimesX computes out[i, n] = x_i · row_n for n in [0, N), decoding the
// weight rows with decodeRow; parallel over n. Each worker decodes
// tileRows rows into a buffer, then multiplies all M activation rows by
// them with 4 × 3 register tiles (simd.MatTB), so prefill shares both the
// decode and every weight load across rows.
func rowsTimesX(x, out []float32, M, K, N int, decodeRow func(n int, dst []float32)) {
	grain := max(1, 16384/(K+1))
	parallel.For(N, grain, func(lo, hi int) {
		bp := rowBuf(tileRows * K)
		defer rowBufs.Put(bp)
		rows := *bp
		for n0 := lo; n0 < hi; n0 += tileRows {
			n1 := min(n0+tileRows, hi)
			for n := n0; n < n1; n++ {
				decodeRow(n, rows[(n-n0)*K:(n-n0+1)*K])
			}
			simd.MatTB(x, K, rows, K, out[n0:], N, M, n1-n0, K)
		}
	})
}

// matmulQCPU is ops.MatMulQ on the CPU: x (M, K) F32 contiguous times the
// GGUF-quantized weight (N, K) transposed.
func matmulQCPU(ctx *registry.Context) error {
	x, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	dec, ok := ggufDecoders[w.DType()]
	if !ok {
		return fmt.Errorf("cpu matmul_q: no decoder for %v", w.DType())
	}
	M, K, N := x.Dim(0), x.Dim(1), w.Dim(0)
	if !w.IsContiguous() {
		return fmt.Errorf("cpu matmul_q: weight %v must be contiguous", w.Shape())
	}
	raw := w.Storage().CPUBytes()[w.DType().ByteSize(w.Offset()):]
	rowBytes := w.DType().ByteSize(K)
	xs := asSlice[float32](x)[x.Offset():]
	fast := ggufFast(w.DType())
	if fast && decodeAVX2 && M == 1 && w.DType() == dtype.FV5 {
		// Decode-shaped: dot each packed row with x, nothing stored.
		o := asSlice[float32](out)
		parallel.For(N, max(1, 16384/(K+1)), func(lo, hi int) {
			for n := lo; n < hi; n++ {
				o[n] = fv5DotAVX2(&raw[n*rowBytes], &xs[0], K/256)
			}
		})
		return nil
	}
	rowsTimesX(xs, asSlice[float32](out), M, K, N, func(n int, dst []float32) {
		r := raw[n*rowBytes:]
		if fast {
			var ds [2048]float32 // block scales (K ≤ 65536)
			if K/32 <= len(ds) && decodeRowFast(w.DType(), r, K, dst, ds[:]) {
				return
			}
		}
		for b := 0; b < K/dec.elems; b++ {
			dec.decode(r[b*dec.bytes:], dst[b*dec.elems:])
		}
	})
	return nil
}

// ggufAVX2 lists the formats decodeRowAVX2 handles.
var ggufAVX2 = map[dtype.DType]bool{dtype.Q8_0: true, dtype.Q4_0: true, dtype.Q5_0: true, dtype.Q2_K: true, dtype.Q3_K: true, dtype.Q4_K: true, dtype.Q5_K: true, dtype.Q6_K: true, dtype.FV5: true}

// int4MatMulCPU is ops.MatMulInt4's kernel on the CPU for any M: x (M, K)
// F32 times quant.Int4 (codes U32 (N, K/8), scales / zeros F32 (N, K/G))
// transposed.
func int4MatMulCPU(ctx *registry.Context) error {
	x, codes, sc, zr, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Output
	M, K, N := x.Dim(0), x.Dim(1), codes.Dim(0)
	G := ctx.Attrs["group"].(int)
	cs := asSlice[uint32](codes)[codes.Offset():]
	ss, zs := asSlice[float32](sc)[sc.Offset():], asSlice[float32](zr)[zr.Offset():]
	xs := asSlice[float32](x)[x.Offset():]
	ng := K / G
	rowsTimesX(xs, asSlice[float32](out), M, K, N, func(n int, dst []float32) {
		if G%8 == 0 && int4RowFast(&cs[n*(K/8)], &ss[n*ng], &zs[n*ng], &dst[0], ng, G/8) {
			return
		}
		words := cs[n*(K/8):]
		for g := range ng {
			s, z := ss[n*ng+g], zs[n*ng+g]
			for k := g * G; k < (g+1)*G; k += 8 {
				w := words[k/8]
				for j := range 8 {
					dst[k+j] = s * (float32((w>>(4*j))&15) - z)
				}
			}
		}
	})
	return nil
}

// rowKernels are one instruction set's row and block decoders (nil where
// it has none), each giving the Go decoders' floats exactly.
type rowKernels struct {
	q8_0, q4_0, q5_0 func(raw *byte, d *float32, dst *float32, nb int)
	q4K              func(qs *byte, sc *float32, mn *float32, dst *float32)
	q2K              func(qs *byte, dl *float32, ml *float32, dst *float32)
	q3K              func(qs *byte, hm *byte, dl *float32, dst *float32)
	q5K              func(qh *byte, qs *byte, sc *float32, mn *float32, dst *float32)
	q6K              func(ql *byte, qh *byte, sc *float32, dst *float32)
	fv5              func(raw *byte, dst *float32, nb int)
}

var avx2Kernels = rowKernels{q8_0RowAVX2, q4_0RowAVX2, q5_0RowAVX2, q4KBlockAVX2, q2KBlockAVX2, q3KBlockAVX2, q5KBlockAVX2, q6KBlockAVX2, fv5RowAVX2}

// neonKernels: Q2_K, Q3_K and FV5 have no NEON decoder yet.
var neonKernels = rowKernels{q8_0: q8_0RowNEON, q4_0: q4_0RowNEON, q5_0: q5_0RowNEON, q4K: q4KBlockNEON, q5K: q5KBlockNEON, q6K: q6KBlockNEON}

// ggufNEON lists the formats decodeRowNEON handles.
var ggufNEON = map[dtype.DType]bool{dtype.Q8_0: true, dtype.Q4_0: true, dtype.Q5_0: true, dtype.Q4_K: true, dtype.Q5_K: true, dtype.Q6_K: true}

// ggufFast reports whether decodeRowFast has a vector decoder for dt on
// this CPU.
func ggufFast(dt dtype.DType) bool { return decodeAVX2 && ggufAVX2[dt] || decodeNEON && ggufNEON[dt] }

// decodeRowFast is decodeRowAVX2 or decodeRowNEON, whichever this CPU
// runs (false: neither, or no decoder for dt).
func decodeRowFast(dt dtype.DType, raw []byte, K int, dst, ds []float32) bool {
	switch {
	case decodeAVX2:
		return decodeRowAVX2(dt, raw, K, dst, ds)
	case decodeNEON:
		return decodeRowNEON(dt, raw, K, dst, ds)
	}
	return false
}

// decodeRowAVX2 decodes a GGUF weight row of K elements with the AVX2
// decoders (bit-identical to the Go ones); ds needs K/32 floats of scratch.
// It reports false for formats without one.
func decodeRowAVX2(dt dtype.DType, raw []byte, K int, dst, ds []float32) bool {
	return decodeRowWith(&avx2Kernels, dt, raw, K, dst, ds)
}

// decodeRowNEON is decodeRowAVX2 with the NEON decoders (their Go models
// where the assembly is not built).
func decodeRowNEON(dt dtype.DType, raw []byte, K int, dst, ds []float32) bool {
	return decodeRowWith(&neonKernels, dt, raw, K, dst, ds)
}

// int4RowFast is int4RowAVX2 or int4RowNEON (GPTQ / AWQ rows, G % 8 == 0),
// false where neither runs.
func int4RowFast(codes *uint32, s *float32, z *float32, dst *float32, groups, wpg int) bool {
	switch {
	case decodeAVX2:
		int4RowAVX2(codes, s, z, dst, groups, wpg)
	case decodeNEON:
		int4RowNEON(codes, s, z, dst, groups, wpg)
	default:
		return false
	}
	return true
}

func decodeRowWith(k *rowKernels, dt dtype.DType, raw []byte, K int, dst, ds []float32) bool {
	switch dt {
	case dtype.Q8_0, dtype.Q4_0, dtype.Q5_0:
		f, bb := k.q8_0, 34
		switch dt {
		case dtype.Q4_0:
			f, bb = k.q4_0, 18
		case dtype.Q5_0:
			f, bb = k.q5_0, 22
		}
		if f == nil {
			return false
		}
		nb := K / 32
		for b := range nb {
			ds[b] = f16(raw[b*bb:])
		}
		f(&raw[0], &ds[0], &dst[0], nb)
		return true
	case dtype.Q4_K:
		if k.q4K == nil {
			return false
		}
		var sc, mn [8]float32
		for b := 0; b < K/256; b++ {
			blk := raw[b*144:]
			d, dmin := f16(blk[0:2]), f16(blk[2:4])
			for j := range 8 {
				s, m := scaleMinK4(j, blk[4:16])
				sc[j], mn[j] = d*float32(s), dmin*float32(m)
			}
			k.q4K(&blk[16], &sc[0], &mn[0], &dst[b*256])
		}
		return true
	case dtype.Q2_K:
		if k.q2K == nil {
			return false
		}
		var dl, ml [16]float32
		for b := 0; b < K/256; b++ {
			blk := raw[b*84:]
			d, dmin := f16(blk[80:82]), f16(blk[82:84])
			for s := range 16 {
				dl[s], ml[s] = d*float32(blk[s]&15), dmin*float32(blk[s]>>4)
			}
			k.q2K(&blk[16], &dl[0], &ml[0], &dst[b*256])
		}
		return true
	case dtype.Q3_K:
		if k.q3K == nil {
			return false
		}
		var dl [16]float32
		var sc [16]int8
		for b := 0; b < K/256; b++ {
			blk := raw[b*110:]
			d := f16(blk[108:110])
			unpackQ3K(blk[96:108], &sc)
			for s := range 16 {
				dl[s] = d * float32(sc[s])
			}
			k.q3K(&blk[32], &blk[0], &dl[0], &dst[b*256])
		}
		return true
	case dtype.Q5_K:
		if k.q5K == nil {
			return false
		}
		var sc, mn [8]float32
		for b := 0; b < K/256; b++ {
			blk := raw[b*176:]
			d, dmin := f16(blk[0:2]), f16(blk[2:4])
			for j := range 8 {
				s, m := scaleMinK4(j, blk[4:16])
				sc[j], mn[j] = d*float32(s), dmin*float32(m)
			}
			k.q5K(&blk[16], &blk[48], &sc[0], &mn[0], &dst[b*256])
		}
		return true
	case dtype.Q6_K:
		if k.q6K == nil {
			return false
		}
		var sc [16]float32
		for b := 0; b < K/256; b++ {
			blk := raw[b*210:]
			d := f16(blk[208:210])
			for j := range 16 {
				sc[j] = d * float32(int8(blk[192+j]))
			}
			k.q6K(&blk[0], &blk[128], &sc[0], &dst[b*256])
		}
		return true
	case dtype.FV5:
		if k.fv5 == nil {
			return false
		}
		k.fv5(&raw[0], &dst[0], K/256)
		return true
	}
	return false
}

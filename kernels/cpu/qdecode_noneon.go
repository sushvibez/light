//go:build !arm64 || purego

package cpu

import (
	"encoding/binary"
	"math"
	"unsafe"
)

// Without the NEON assembly the NEON row decoders are these Go forms of
// what each computes, per element, so their glue (decodeRowNEON) and the
// tests run on every architecture; the dispatch never picks them
// (decodeNEON is false).

func q8_0RowNEON(raw *byte, d *float32, dst *float32, nb int) {
	r, ds, o := unsafe.Slice(raw, nb*34), unsafe.Slice(d, nb), unsafe.Slice(dst, nb*32)
	for b := range nb {
		for i := range 32 {
			o[b*32+i] = ds[b] * float32(int8(r[b*34+2+i]))
		}
	}
}

func q4_0RowNEON(raw *byte, d *float32, dst *float32, nb int) {
	r, ds, o := unsafe.Slice(raw, nb*18), unsafe.Slice(d, nb), unsafe.Slice(dst, nb*32)
	for b := range nb {
		for j := range 16 {
			q := r[b*18+2+j]
			o[b*32+j] = ds[b] * float32(int(q&15)-8)
			o[b*32+16+j] = ds[b] * float32(int(q>>4)-8)
		}
	}
}

func q5_0RowNEON(raw *byte, d *float32, dst *float32, nb int) {
	r, ds, o := unsafe.Slice(raw, nb*22), unsafe.Slice(d, nb), unsafe.Slice(dst, nb*32)
	for b := range nb {
		blk := r[b*22:]
		qh := binary.LittleEndian.Uint32(blk[2:6])
		for j := range 16 {
			q := blk[6+j]
			lo := int(q&15) | int((qh>>j)&1)<<4
			hi := int(q>>4) | int((qh>>(j+16))&1)<<4
			o[b*32+j] = ds[b] * float32(lo-16)
			o[b*32+16+j] = ds[b] * float32(hi-16)
		}
	}
}

func q4KBlockNEON(qs *byte, sc *float32, mn *float32, dst *float32) {
	q, s, m, o := unsafe.Slice(qs, 128), unsafe.Slice(sc, 8), unsafe.Slice(mn, 8), unsafe.Slice(dst, 256)
	for p := range 4 {
		for l := range 32 {
			v := q[p*32+l]
			o[p*64+l] = float32(s[2*p]*float32(v&15)) - m[2*p]
			o[p*64+32+l] = float32(s[2*p+1]*float32(v>>4)) - m[2*p+1]
		}
	}
}

func q2KBlockNEON(qs *byte, dl *float32, ml *float32, dst *float32) {
	q, d, m, o := unsafe.Slice(qs, 64), unsafe.Slice(dl, 16), unsafe.Slice(ml, 16), unsafe.Slice(dst, 256)
	for i := range o {
		h, j, t, l := i/128, i/32%4, i/16%2, i%16
		s := 8*h + 2*j + t
		o[i] = float32(d[s]*float32((q[32*h+16*t+l]>>(2*j))&3)) - m[s]
	}
}

func q3KBlockNEON(qs *byte, hm *byte, dl *float32, dst *float32) {
	q, hb, d, o := unsafe.Slice(qs, 64), unsafe.Slice(hm, 32), unsafe.Slice(dl, 16), unsafe.Slice(dst, 256)
	for i := range o {
		h, j, t, l := i/128, i/32%4, i/16%2, i%16
		c := int((q[32*h+16*t+l]>>(2*j))&3) | int((hb[16*t+l]>>(4*h+j))&1)<<2
		o[i] = d[8*h+2*j+t] * float32(c-4)
	}
}

func fv5RowNEON(raw *byte, dst *float32, nb int) {
	r, o := unsafe.Slice(raw, nb*104), unsafe.Slice(dst, nb*256)
	for b := range nb {
		blk := r[b*104:]
		lo, hi := binary.LittleEndian.Uint32(blk[0:4]), binary.LittleEndian.Uint32(blk[4:8])
		for k := range 256 {
			bit := func(p int) uint32 { return -(uint32(blk[8+32*p+k/8]>>(k%8)) & 1) }
			mp, mn, mr := bit(0), bit(1), bit(2)
			mag := lo ^ ((lo ^ hi) & mr)
			o[b*256+k] = math.Float32frombits(mag&(mp^mn) ^ (mn & 0x80000000))
		}
	}
}

func q5KBlockNEON(qh *byte, qs *byte, sc *float32, mn *float32, dst *float32) {
	h, q, s, m, o := unsafe.Slice(qh, 32), unsafe.Slice(qs, 128), unsafe.Slice(sc, 8), unsafe.Slice(mn, 8), unsafe.Slice(dst, 256)
	for p := range 4 {
		for l := range 32 {
			v, hb := q[p*32+l], h[l]>>(2*p)
			o[p*64+l] = float32(s[2*p]*float32(v&15|(hb&1)<<4)) - m[2*p]
			o[p*64+32+l] = float32(s[2*p+1]*float32(v>>4|(hb&2)<<3)) - m[2*p+1]
		}
	}
}

func q6KBlockNEON(ql *byte, qh *byte, sc *float32, dst *float32) {
	L, H, s, o := unsafe.Slice(ql, 128), unsafe.Slice(qh, 64), unsafe.Slice(sc, 16), unsafe.Slice(dst, 256)
	for half := range 2 {
		qlB, qhB, scB, y := half*64, half*32, half*8, half*128
		for l := range 32 {
			is, h := l>>4, H[qhB+l]
			o[y+l] = s[scB+is] * float32(int(L[qlB+l]&15)|int(h&3)<<4-32)
			o[y+l+32] = s[scB+2+is] * float32(int(L[qlB+l+32]&15)|int((h>>2)&3)<<4-32)
			o[y+l+64] = s[scB+4+is] * float32(int(L[qlB+l]>>4)|int((h>>4)&3)<<4-32)
			o[y+l+96] = s[scB+6+is] * float32(int(L[qlB+l+32]>>4)|int((h>>6)&3)<<4-32)
		}
	}
}

func int4RowNEON(codes *uint32, s *float32, z *float32, dst *float32, groups, wpg int) {
	c, ss, zs, o := unsafe.Slice(codes, groups*wpg), unsafe.Slice(s, groups), unsafe.Slice(z, groups), unsafe.Slice(dst, groups*wpg*8)
	for k := range o {
		g := k / (wpg * 8)
		o[k] = ss[g] * (float32((c[k/8]>>(4*(k%8)))&15) - zs[g])
	}
}

//go:build arm64 && !purego

package cpu

// NEON row decoders (qdecode_arm64.s), the AVX2 decoders' signatures and
// contracts (qdecode_amd64.go): each gives the Go decoders' floats (the
// integer code built per lane, converted exactly, then the same float32
// operations: d·q; sc·q − mn with the product rounded; s·(q − z)).

// qNEONConst: the decoders' byte constants, one 16-byte vector per row
// (qdecode_arm64.s loads row i from offset 16·i).
var qNEONConst = [11][16]byte{
	splat16(0x0f), splat16(0x03), splat16(0x20), splat16(0x08), splat16(0x10), splat16(0x01), splat16(0x02),
	{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},           // 7: Q5_0 qh bytes 0, 1 per lane
	{2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},           // 8: qh bytes 2, 3
	{1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128}, // 9: lane j's bit j % 8
	splat16(0x04), // 10: Q3_K's offset
}

// fv5NEONConst: fv5RowNEON's 32-bit lanes: bits 0..3, bits 4..7, the
// sign bit, and bytes of 1 (the TBL index step).
var fv5NEONConst = [4][4]uint32{
	{1, 2, 4, 8}, {16, 32, 64, 128},
	{0x80000000, 0x80000000, 0x80000000, 0x80000000},
	{0x01010101, 0x01010101, 0x01010101, 0x01010101},
}

func splat16(b byte) (v [16]byte) {
	for i := range v {
		v[i] = b
	}
	return
}

//go:noescape
func q8_0RowNEON(raw *byte, d *float32, dst *float32, nb int)

//go:noescape
func q4_0RowNEON(raw *byte, d *float32, dst *float32, nb int)

//go:noescape
func q5_0RowNEON(raw *byte, d *float32, dst *float32, nb int)

//go:noescape
func q4KBlockNEON(qs *byte, sc *float32, mn *float32, dst *float32)

//go:noescape
func q2KBlockNEON(qs *byte, dl *float32, ml *float32, dst *float32)

//go:noescape
func q3KBlockNEON(qs *byte, hm *byte, dl *float32, dst *float32)

//go:noescape
func fv5RowNEON(raw *byte, dst *float32, nb int)

//go:noescape
func q5KBlockNEON(qh *byte, qs *byte, sc *float32, mn *float32, dst *float32)

//go:noescape
func q6KBlockNEON(ql *byte, qh *byte, sc *float32, dst *float32)

//go:noescape
func int4RowNEON(codes *uint32, s *float32, z *float32, dst *float32, groups, wpg int)

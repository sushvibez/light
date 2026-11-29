package cpu

import (
	"encoding/binary"
	"testing"

	"light/dtype"
)

// The 16-bit ↔ 16-bit fast casts equal the generic F64 path on every bit
// pattern (NaNs included).
func TestCastFloatFastHalfPairs(t *testing.T) {
	const n = 1 << 16
	in := make([]byte, 2*n)
	for i := range n {
		binary.LittleEndian.PutUint16(in[2*i:], uint16(i))
	}
	for _, p := range [][2]dtype.DType{{dtype.BF16, dtype.F16}, {dtype.F16, dtype.BF16}} {
		fast := make([]byte, 2*n)
		if !castFloatFast(p[0], p[1], in, fast, n) {
			t.Fatalf("%v→%v: no fast path", p[0], p[1])
		}
		slow := make([]byte, 2*n)
		for i := range n {
			if err := writeFromF64Buf(p[1], slow, i, readF64Buf(p[0], in, i)); err != nil {
				t.Fatal(err)
			}
		}
		for i := range n {
			if fast[2*i] != slow[2*i] || fast[2*i+1] != slow[2*i+1] {
				t.Fatalf("%v→%v: pattern %#04x gives %#04x, generic %#04x", p[0], p[1], i,
					binary.LittleEndian.Uint16(fast[2*i:]), binary.LittleEndian.Uint16(slow[2*i:]))
			}
		}
	}
}

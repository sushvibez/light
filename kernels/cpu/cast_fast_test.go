package cpu

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/sushvibez/light/dtype"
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

// F32 → F16 through VCVTPS2PH equals dtype.HalfFromF32 (round to nearest
// even, subnormals, overflow, NaN) on every exponent with sampled
// mantissas and the rounding edges; LIGHT_F16_EXHAUSTIVE=1 checks all 2^32.
func TestF32RowF16CMatchesHalfFromF32(t *testing.T) {
	if !decodeF16C {
		t.Skip("no F16C")
	}
	check := func(bits []uint32) {
		t.Helper()
		in := make([]float32, len(bits))
		for i, b := range bits {
			in[i] = math.Float32frombits(b)
		}
		out := make([]uint16, len(in))
		f32RowF16C(&in[0], &out[0], len(in)&^7)
		for i := range len(in) &^ 7 {
			if want := uint16(dtype.HalfFromF32(in[i])); out[i] != want {
				t.Fatalf("%#08x (%g): F16C %#04x, HalfFromF32 %#04x", bits[i], in[i], out[i], want)
			}
		}
	}
	if os.Getenv("LIGHT_F16_EXHAUSTIVE") == "1" {
		const chunk = 1 << 20
		bits := make([]uint32, chunk)
		for base := uint64(0); base < 1<<32; base += chunk {
			for i := range bits {
				bits[i] = uint32(base) + uint32(i)
			}
			check(bits)
		}
		return
	}
	r := rand.New(rand.NewPCG(1, 2))
	var bits []uint32
	for sign := range uint32(2) {
		for exp := range uint32(256) {
			hi := sign<<31 | exp<<23
			for _, m := range []uint32{0, 1, 0x1000, 0xfff, 0x1001, 0x3000, 0x2000, 0x7fffff, 0x400000, 0x7fe000, 0x7ff000} {
				bits = append(bits, hi|m)
			}
			for range 512 {
				bits = append(bits, hi|r.Uint32()&0x7fffff)
			}
		}
	}
	for len(bits)%8 != 0 {
		bits = append(bits, 0)
	}
	check(bits)
}

package cpu

import (
	"math"
	"testing"
)

// f8Row (F16C path for whole groups of 8, scalar tail) equals f8Table · sc
// for every code but the NaN pair, at scales with and without rounding.
func TestF8RowAllCodes(t *testing.T) {
	codes := make([]byte, 256+5)
	for i := range codes {
		codes[i] = byte(i)
	}
	for _, sc := range []float32{1, 0.0123, 3.7e-5, 1.5e10, -2} {
		dst := make([]float32, len(codes))
		f8Row(codes, dst, sc)
		for i, c := range codes {
			want := f8Table[c] * sc
			if c&0x7f == 0x7f {
				if !decodeF16C && !math.IsNaN(float64(dst[i])) {
					t.Errorf("scale %g code %#x: %g, want NaN", sc, c, dst[i])
				}
				continue
			}
			if math.Float32bits(dst[i]) != math.Float32bits(want) {
				t.Fatalf("scale %g code %#x (index %d): %g, want %g", sc, c, i, dst[i], want)
			}
		}
	}
}

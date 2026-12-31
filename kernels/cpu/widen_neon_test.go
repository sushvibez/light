//go:build arm64 && !purego

package cpu

import (
	"math"
	"testing"

	"github.com/sushvibez/light/dtype"
)

// The NEON widening rows on every 16-bit pattern: BF16 bit for bit
// (bits << 16), F16 as dtype.Half.ToF32 (NaNs compared by NaN-ness, as
// TestF16RowF16C does).
func TestNEONWidenRows(t *testing.T) {
	src := make([]uint16, 1<<16)
	for i := range src {
		src[i] = uint16(i)
	}
	dst := make([]float32, len(src))
	bf16RowNEON(&src[0], &dst[0], len(src))
	for i, h := range src {
		if got, want := math.Float32bits(dst[i]), uint32(h)<<16; got != want {
			t.Fatalf("bf16 %#04x: got %#08x, want %#08x", h, got, want)
		}
	}
	f16RowNEON(&src[0], &dst[0], len(src))
	for i, h := range src {
		want, got := dtype.Half(h).ToF32(), dst[i]
		if math.IsNaN(float64(want)) {
			if !math.IsNaN(float64(got)) {
				t.Fatalf("f16 %#04x: got %v, want NaN", h, got)
			}
			continue
		}
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("f16 %#04x: got %v (%#08x), want %v (%#08x)", h, got, math.Float32bits(got), want, math.Float32bits(want))
		}
	}
	// A short row (one 8-lane step) leaves the rest alone.
	clear(dst)
	bf16RowNEON(&src[0x3f80], &dst[0], 8)
	if dst[0] != 1 || dst[8] != 0 {
		t.Fatalf("bf16 8-row: dst[0] %v (want 1), dst[8] %v (want 0)", dst[0], dst[8])
	}
}

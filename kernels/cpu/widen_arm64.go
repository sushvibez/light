//go:build arm64 && !purego

package cpu

// decodeNEON gates the NEON widening rows (every arm64 CPU has them).
const decodeNEON = true

// bf16RowNEON sets dst[i] = the BF16 src[i] widened (bits << 16), exactly;
// n a multiple of 8, > 0 (widen_arm64.s).
//
//go:noescape
func bf16RowNEON(src *uint16, dst *float32, n int)

// f16RowNEON sets dst[i] = the F16 src[i] widened by FCVTL (exact; NaNs
// come out quiet, as F16C's); n a multiple of 8, > 0.
//
//go:noescape
func f16RowNEON(src *uint16, dst *float32, n int)

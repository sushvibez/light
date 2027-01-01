//go:build amd64

package cpu

import (
	"unsafe"

	"github.com/sushvibez/light/internal/simd"
)

var mambaStep4OK = simd.Accelerated()

// mambaConsts holds decayExp's constants as 4-lane float64 rows, then the
// int32 rows 7 and 1023 (mambaStep4AVX2's layout).
var mambaConsts = func() (c [36]float64) {
	for l := range 4 {
		for i, v := range []float64{log2e8, 0.5, ln2hi8, ln2lo8, 1, 1.0 / 6, 1.0 / 24, 1.0 / 120} {
			c[4*i+l] = v
		}
	}
	for l := range 4 {
		ints := (*[8]int32)(unsafe.Pointer(&c[32]))
		ints[l], ints[4+l] = 7, 1023
	}
	return c
}()

func mambaStep4(h, a *float64, bc *float32, n int, cn int, dtu, y *float64) {
	mambaStep4AVX2(h, a, bc, n, cn, dtu, y, &mambaConsts[0], &exp2Eighths[0])
}

//go:noescape
func mambaStep4AVX2(h, a *float64, bc *float32, n int, cn int, dtu, y, c, tbl *float64)

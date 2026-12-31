//go:build !amd64

package cpu

import "unsafe"

const mambaStep4OK = false

func unsafePointer(p *float64) unsafe.Pointer { return unsafe.Pointer(p) }

func mambaStep4AVX2(h, a *float64, bc *float32, n int, cn int, dtu, y, c, tbl *float64) {
	panic("unreachable")
}

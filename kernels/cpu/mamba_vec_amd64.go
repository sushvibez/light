//go:build amd64

package cpu

import (
	"unsafe"

	"github.com/sushvibez/light/internal/simd"
)

var mambaStep4OK = simd.Accelerated()

func unsafePointer(p *float64) unsafe.Pointer { return unsafe.Pointer(p) }

//go:noescape
func mambaStep4AVX2(h, a *float64, bc *float32, n int, cn int, dtu, y, c, tbl *float64)

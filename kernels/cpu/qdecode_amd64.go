//go:build amd64

package cpu

import "github.com/sushvibez/light/internal/simd"

//go:noescape
func q8_0RowAVX2(raw *byte, d *float32, dst *float32, nb int)

//go:noescape
func q4_0RowAVX2(raw *byte, d *float32, dst *float32, nb int)

//go:noescape
func q5_0RowAVX2(raw *byte, d *float32, dst *float32, nb int)

//go:noescape
func q4KBlockAVX2(qs *byte, sc *float32, mn *float32, dst *float32)

//go:noescape
func q2KBlockAVX2(qs *byte, dl *float32, ml *float32, dst *float32)

//go:noescape
func q3KBlockAVX2(qs *byte, hm *byte, dl *float32, dst *float32)

//go:noescape
func q5KBlockAVX2(qh *byte, qs *byte, sc *float32, mn *float32, dst *float32)

//go:noescape
func q6KBlockAVX2(ql *byte, qh *byte, sc *float32, dst *float32)

//go:noescape
func int4RowAVX2(codes *uint32, s *float32, z *float32, dst *float32, groups, wpg int)

//go:noescape
func bf16RowAVX2(src *uint16, dst *float32, n int)

//go:noescape
func bf16DotAVX2(w *uint16, x *float32, n int) float32

//go:noescape
func f16RowF16C(src *uint16, dst *float32, n int)

//go:noescape
func f32RowF16C(src *float32, dst *uint16, n int)

//go:noescape
func f8RowF16C(src *byte, dst *float32, n int, scale float32)

// decodeF16C gates f16RowF16C.
var decodeF16C = simd.F16C()

// The AVX2 decoders use AVX2 integer ops and the same CPU check as simd.
var decodeAVX2 = simd.Accelerated()

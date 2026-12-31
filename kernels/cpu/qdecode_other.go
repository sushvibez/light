//go:build !amd64

package cpu

const decodeAVX2 = false

const decodeF16C = false

func q8_0RowAVX2(raw *byte, d *float32, dst *float32, nb int)       { panic("unreachable") }
func q4_0RowAVX2(raw *byte, d *float32, dst *float32, nb int)       { panic("unreachable") }
func q5_0RowAVX2(raw *byte, d *float32, dst *float32, nb int)       { panic("unreachable") }
func q4KBlockAVX2(qs *byte, sc *float32, mn *float32, dst *float32) { panic("unreachable") }
func q6KBlockAVX2(ql *byte, qh *byte, sc *float32, dst *float32)    { panic("unreachable") }
func q2KBlockAVX2(qs *byte, dl *float32, ml *float32, dst *float32) { panic("unreachable") }
func q3KBlockAVX2(qs *byte, hm *byte, dl *float32, dst *float32)    { panic("unreachable") }
func q5KBlockAVX2(qh *byte, qs *byte, sc *float32, mn *float32, dst *float32) {
	panic("unreachable")
}
func bf16RowAVX2(src *uint16, dst *float32, n int)            { panic("unreachable") }
func bf16DotAVX2(w *uint16, x *float32, n int) float32        { panic("unreachable") }
func f16RowF16C(src *uint16, dst *float32, n int)             { panic("unreachable") }
func f32RowF16C(src *float32, dst *uint16, n int)             { panic("unreachable") }
func f8RowF16C(src *byte, dst *float32, n int, scale float32) { panic("unreachable") }
func int4RowAVX2(codes *uint32, s *float32, z *float32, dst *float32, groups, wpg int) {
	panic("unreachable")
}

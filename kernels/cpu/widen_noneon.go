//go:build !arm64 || purego

package cpu

const decodeNEON = false

func bf16RowNEON(src *uint16, dst *float32, n int) { panic("unreachable") }
func f16RowNEON(src *uint16, dst *float32, n int)  { panic("unreachable") }

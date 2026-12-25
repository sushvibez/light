//go:build !amd64

package cpu

func fv5RowAVX2(raw *byte, dst *float32, nb int) { panic("unreachable") }

func fv5DotAVX2(raw *byte, x *float32, nb int) float32 { panic("unreachable") }

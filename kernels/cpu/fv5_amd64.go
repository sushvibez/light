//go:build amd64

package cpu

//go:noescape
func fv5RowAVX2(raw *byte, dst *float32, nb int)

//go:noescape
func fv5DotAVX2(raw *byte, x *float32, nb int) float32

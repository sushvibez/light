//go:build amd64

package simd

//go:noescape
func swooshAVX2(x *float32, n int, shift, c float32)

//go:noescape
func mulAddAVX2(dst, a, b *float32, n int)

//go:noescape
func actPolyAVX2(dst, src *float32, n int, mode int)

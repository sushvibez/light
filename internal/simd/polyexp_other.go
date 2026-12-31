//go:build !amd64

package simd

func swooshAVX2(x *float32, n int, shift, c float32) { panic("unreachable") }

func mulAddAVX2(dst, a, b *float32, n int) { panic("unreachable") }

func actPolyAVX2(dst, src *float32, n int, mode int) { panic("unreachable") }

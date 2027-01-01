//go:build !amd64 && (!arm64 || purego)

package cpu

const mambaStep4OK = false

func mambaStep4(h, a *float64, bc *float32, n int, cn int, dtu, y *float64) { panic("unreachable") }

//go:build arm64 && !purego

package cpu

// Every arm64 CPU has the float64 NEON lanes mambaStep4NEON uses.
const mambaStep4OK = true

func mambaStep4(h, a *float64, bc *float32, n int, cn int, dtu, y *float64) {
	mambaStep4NEON(h, a, bc, n, cn, dtu, y, &mambaNEONConst[0])
}

// mambaStep4NEON is mambaStep4Fused (mamba_fused.go) in two float64
// lane pairs (mamba_arm64.s): the arm64-compiled scalar scan's bits.
//
//go:noescape
func mambaStep4NEON(h, a *float64, bc *float32, n int, cn int, dtu, y, c *float64)

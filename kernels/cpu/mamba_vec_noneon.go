//go:build !arm64 || purego

package cpu

// Without the NEON assembly mambaStep4NEON is its Go model, so its tests
// run on every architecture; the dispatch never picks it there.
func mambaStep4NEON(h, a *float64, bc *float32, n int, cn int, dtu, y, c *float64) {
	mambaStep4Fused(h, a, bc, n, cn, dtu, y)
}

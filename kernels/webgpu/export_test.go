//go:build !nowebgpu

package webgpu

// SetAttnBudget sets the multiply-adds per attention dispatch of the row
// kernel and of the tiled kernel (tests force the split with small values)
// and returns a function restoring the previous ones.
func SetAttnBudget(row, tiled int) (restore func()) {
	r, t := attnDispatchMAC, attnTiledDispatchMAC
	attnDispatchMAC, attnTiledDispatchMAC = row, tiled
	return func() { attnDispatchMAC, attnTiledDispatchMAC = r, t }
}

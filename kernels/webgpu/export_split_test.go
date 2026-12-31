//go:build !nowebgpu

package webgpu

// AttnSplitState returns the dispatch budget (multiply-adds) of the tiled
// or the row attention kernel and whether it has settled.
func AttnSplitState(tiled bool) (budget int, settled bool) {
	if tiled {
		return attnTiledSplit.state()
	}
	return attnRowSplit.state()
}

// AttnSplitStart returns the starting budget of the tiled or row kernel.
func AttnSplitStart(tiled bool) int {
	if tiled {
		return attnTiledStart
	}
	return attnRowStart
}

// ResetAttnSplit forgets both kernels' measurements.
func ResetAttnSplit() {
	attnRowSplit.reset()
	attnTiledSplit.reset()
	attnH16Split.reset()
}

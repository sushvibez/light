//go:build !nowebgpu

package webgpu_test

import (
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// ops.ReflectionPad2d, ops.PReLU and ops.PixelShuffle: WebGPU against the
// CPU kernels (the real-time upscalers and style networks).
func TestRealtimeOpsParity(t *testing.T) {
	cpu := device.CPU()
	x := mustNew(t, randF32(2*3*5*7, 91), []int{2, 3, 5, 7}, cpu)
	for _, p := range [][4]int{{1, 1, 1, 1}, {4, 2, 0, 3}, {0, 6, 4, 0}} {
		parity1(t, "reflection_pad2d", x, func(a *tensor.Tensor) (*tensor.Tensor, error) {
			return ops.ReflectionPad2d(a, p[0], p[1], p[2], p[3])
		}, 0)
	}
	w := mustNew(t, randF32(3, 92), []int{3}, cpu)
	parity2(t, "prelu", x, w, ops.PReLU, 0)
	w1 := mustNew(t, randF32(1, 93), []int{1}, cpu)
	parity2(t, "prelu shared", x, w1, ops.PReLU, 0)
	s := mustNew(t, randF32(2*12*3*4, 94), []int{2, 12, 3, 4}, cpu)
	parity1(t, "pixel_shuffle", s, func(a *tensor.Tensor) (*tensor.Tensor, error) { return ops.PixelShuffle(a, 2) }, 0)
}

// ops.WarpBilinear (the temporal upscaler's reprojection): WebGPU against
// the CPU kernel, with motion of several pixels that runs off every edge.
func TestWarpBilinearParity(t *testing.T) {
	cpu := device.CPU()
	x := mustNew(t, randF32(2*3*9*13, 95), []int{2, 3, 9, 13}, cpu)
	fv := randF32(2*2*9*13, 96)
	for i := range fv {
		fv[i] *= 6
	}
	flow := mustNew(t, fv, []int{2, 2, 9, 13}, cpu)
	parity2(t, "warp_bilinear", x, flow, ops.WarpBilinear, 1e-6)
	zero := mustNew(t, make([]float32, 2*2*9*13), []int{2, 2, 9, 13}, cpu)
	parity2(t, "warp_bilinear identity", x, zero, ops.WarpBilinear, 0)
}

//go:build !nowebgpu

package webgpu

import "github.com/sushvibez/light/internal/wgpudev"

// Shaders that write every element of their read-write output (one
// invocation per element, workgroup size wgSize, launched over the output's
// element count) without reading it: a recorded plan (wgpudev.BeginRecord)
// drops the zero fill of a fresh output buffer one of them overwrites.
func init() {
	wgpudev.MarkFullWrite(wgSize,
		"conv2d", "unary", "binary", "binary_strided", "copy_strided",
		"pool2d", "batchnorm", "upsample_nearest", "upsample_bilinear",
		"adaptive_avgpool2d", "convt_phase_weights")
}

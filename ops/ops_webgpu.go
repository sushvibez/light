//go:build !nowebgpu

package ops

// Blank-import the WebGPU kernels so their init() registers with the op
// dispatcher and installs the tensor Contiguous / CopyFrom hooks for
// device.KindWebGPU.
import _ "github.com/sushvibez/light/kernels/webgpu"

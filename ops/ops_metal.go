//go:build darwin && arm64 && !nometal

package ops

// Blank-import the native Metal kernels so their init() registers them
// (and the CPU fallback for ops without one) and installs the tensor
// Contiguous / CopyFrom hooks for device.KindMetal.
import _ "github.com/sushvibez/light/kernels/metal"

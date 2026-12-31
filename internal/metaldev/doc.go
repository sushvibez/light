// Package metaldev owns the process-wide Metal device, command queue,
// buffer pool and pipeline cache shared by every Metal kernel. It is the
// Metal analogue of internal/wgpudev: storage, tensor and kernels/metal
// talk to the GPU through this package only.
//
// There is no cgo. Metal is an Objective-C API, so the package loads
// libobjc and Metal.framework at run time (internal/ffi, as WebGPU loads
// wgpu-native) and sends messages through objc_msgSend called with the
// exact prototype of each method (see objc.go). Shaders are Metal Shading
// Language source compiled at run time (newLibraryWithSource), so nothing
// needs Apple's offline compiler.
//
// The code is compiled only on darwin/arm64 (Apple Silicon), and not with
// -tags nometal; elsewhere this package is empty.
//
// Phase 1 status: written and cross-compiled, never run on a Mac.
package metaldev

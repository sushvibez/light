// Package metal registers native Metal (MSL) kernels with internal/registry
// under device.KindMetal. It is compiled only on darwin/arm64 without
// -tags nometal; elsewhere the package is empty.
//
// Coverage is F32 activations (plus 16-bit weights for matmul_w16 and the
// F32 <-> F16 / BF16 casts). An op with no Metal kernel runs its CPU kernel
// in place on the shared buffers (registry fallback, see fallback.go):
// Apple Silicon memory is unified, so that costs a GPU sync, not a copy.
//
// Phase 1 status: written and cross-compiled, never run on a Mac.
package metal

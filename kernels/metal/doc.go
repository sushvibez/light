// Package metal registers native Metal (MSL) kernels with internal/registry
// under device.KindMetal. It is compiled only on darwin/arm64 without
// -tags nometal; elsewhere the package is empty.
//
// Coverage is F32 activations, BF16 / F16 activations for the elementwise,
// norm, RoPE, softmax, reduction, matmul (incl. matmul_mixed) and conv3d
// kernels (computed in F32, rounded once, as the CPU's 16-bit kernels),
// 16-bit weights for matmul_w16, F8E4M3 weights (block dequantize,
// matmul_w8, the decode GEMV, the widening cast), the F32 <-> F16 / BF16
// casts, and the raw-element layout ops of gather.go for every dtype
// width. An op with no Metal kernel runs its CPU kernel in place on the
// shared buffers (registry fallback, see fallback.go): Apple Silicon
// memory is unified, so that costs a GPU sync, not a copy. Each fallback
// call is counted (registry.FallbackCounts).
//
// The 16-bit and FP8 kernels live in shader libraries of their own
// (ew16, norm16, mmx, conv16, fp8; see libDeps in shaders.go).
package metal

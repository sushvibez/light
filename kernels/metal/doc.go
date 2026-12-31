// Package metal registers native Metal (MSL) kernels with internal/registry
// under device.KindMetal. It is compiled only on darwin/arm64 without
// -tags nometal; elsewhere the package is empty.
//
// Coverage is F32 activations (plus 16-bit weights for matmul_w16, the
// F32 <-> F16 / BF16 casts, and the raw-element layout ops of gather.go for
// every dtype width). An op with no Metal kernel runs its CPU kernel in
// place on the shared buffers (registry fallback, see fallback.go): Apple
// Silicon memory is unified, so that costs a GPU sync, not a copy. Each
// fallback call is counted (registry.FallbackCounts).
//
// Status: phase 1's parity tests pass on GitHub's macOS arm64 runner;
// phase 2 (gather.go, conv1d / conv3d / delta rule) awaits its first run.
package metal

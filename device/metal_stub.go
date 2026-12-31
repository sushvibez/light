//go:build !darwin || !arm64 || nometal

package device

const metalCompiledIn = false

// Metal returns ErrMetalNotBuilt: the native Metal backend exists only on
// darwin/arm64 builds without -tags nometal.
func Metal(ordinal int) (Device, error) {
	_ = ordinal
	return nil, ErrMetalNotBuilt
}

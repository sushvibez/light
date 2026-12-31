//go:build darwin && arm64 && !nometal

package device

import (
	"fmt"

	"github.com/sushvibez/light/internal/metaldev"
)

const metalCompiledIn = true

// metalDevice is the native Metal target (Apple Silicon). Only ordinal 0
// exists: the system default device.
type metalDevice struct {
	ordinal int
}

func (d metalDevice) Kind() Kind     { return KindMetal }
func (d metalDevice) Ordinal() int   { return d.ordinal }
func (d metalDevice) String() string { return fmt.Sprintf("Metal(%d)", d.ordinal) }
func (d metalDevice) SameAs(other Device) bool {
	return other != nil && other.Kind() == KindMetal && other.Ordinal() == d.ordinal
}

// Metal returns the native Metal device (MTLCreateSystemDefaultDevice),
// opening it on the first call. Only ordinal 0 is supported. Phase 1: the
// backend has not been run on a Mac yet, so Auto does not pick it.
func Metal(ordinal int) (Device, error) {
	if ordinal != 0 {
		return nil, fmt.Errorf("device: Metal ordinal %d out of range (have 1 device)", ordinal)
	}
	if _, err := metaldev.Get(); err != nil {
		return nil, fmt.Errorf("device: %w", err)
	}
	return metalDevice{ordinal: ordinal}, nil
}

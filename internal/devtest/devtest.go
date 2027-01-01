// Package devtest holds test helpers for running model tests on the native
// Metal backend next to the CPU / CUDA / WebGPU runs.
package devtest

import (
	"fmt"
	"maps"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/registry"
)

// Metal returns Metal(0) when a device opens, else nil (other platforms,
// a VM without GPU access, LIGHT_METAL=off).
func Metal() device.Device {
	g, err := device.Metal(0)
	if err != nil {
		return nil
	}
	return g
}

// AddMetal appends Metal(0) to devs when a device opens.
func AddMetal(devs []device.Device) []device.Device {
	if g := Metal(); g != nil {
		return append(devs, g)
	}
	return devs
}

// TraceFallbacks, called at the start of a (sub)test on dev, clears
// Metal's CPU-fallback tally and logs it when the test ends: the device,
// then every op that ran on the CPU instead of a Metal kernel, with its
// call count. Off Metal it does nothing.
func TraceFallbacks(t testing.TB, dev device.Device) {
	t.Helper()
	if !device.IsMetal(dev) {
		return
	}
	registry.FallbackCounts(device.KindMetal, true)
	t.Cleanup(func() {
		t.Logf("%s: %s", dev, FallbackSummary(registry.FallbackCounts(device.KindMetal, true)))
	})
}

// NoFallbacks fails t when Metal's CPU-fallback tally (since the last
// TraceFallbacks or reset) is not empty. It leaves the tally for
// TraceFallbacks's log.
func NoFallbacks(t testing.TB) {
	t.Helper()
	if c := registry.FallbackCounts(device.KindMetal, false); len(c) > 0 {
		t.Errorf("want every op on Metal, got %s", FallbackSummary(c))
	}
}

// FallbackSummary renders a fallback tally, most calls first.
func FallbackSummary(counts map[string]int) string {
	if len(counts) == 0 {
		return "no CPU-fallback ops"
	}
	keys := slices.Collect(maps.Keys(counts))
	slices.SortFunc(keys, func(a, b string) int {
		if counts[a] != counts[b] {
			return counts[b] - counts[a]
		}
		return strings.Compare(a, b)
	})
	total := 0
	parts := make([]string, len(keys))
	for i, k := range keys {
		total += counts[k]
		parts[i] = fmt.Sprintf("%s x%d", k, counts[k])
	}
	return fmt.Sprintf("%d CPU-fallback calls: %s", total, strings.Join(parts, ", "))
}

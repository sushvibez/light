package models

import (
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
)

// LIGHT_PROFILE_DECODE=N times the parts of a decode step on CUDA with
// events (cudart.GPURegion): the N-th single-token step a model runs eagerly
// (LIGHT_CUDA_GRAPHS=0, or the steps before a graph) and the N-th replay of
// each decode graph, which is captured with the events in it (and captured
// again without them after that replay). It prints to stderr, per part: how
// often it ran, the kernels and GEMMs it launched and its GPU time. Eager,
// a part's time includes the gaps in which the GPU waited for the host's
// launches; in a graph it is the kernels' and the gaps between graph nodes.
// Parts named "a.b" lie within part "a" and are left out of the total.

// profileDecodeStep is LIGHT_PROFILE_DECODE: the step to time, 0 for none
// (any value that is not a number: the 32nd).
var profileDecodeStep = sync.OnceValue(func() int {
	v := os.Getenv("LIGHT_PROFILE_DECODE")
	if v == "" || v == "0" {
		return 0
	}
	if n, err := strconv.Atoi(v); err == nil && n > 0 {
		return n
	}
	return 32
})

// region opens a timed part of a step; the returned function closes it.
func region(name string) func() { return cudart.GPURegion(name) }

// profileEager counts a model's eager single-token steps on dev and, at the
// one LIGHT_PROFILE_DECODE names, starts recording: the returned function
// (nil for other steps) prints the regions once the step is queued.
func profileEager(count *int, dev device.Device, cache *KVCache) func() {
	n := profileDecodeStep()
	if n == 0 || cache == nil || cache.capturing || !device.IsCUDA(dev) {
		return nil
	}
	*count++
	if *count != n {
		return nil
	}
	pos := cache.Len
	cudart.StartGPURegions()
	return func() { printRegions(fmt.Sprintf("eager step %d, position %d", n, pos)) }
}

// profilePrefill times the parts of a prompt's forwards when
// LIGHT_PROFILE_PREFILL is set; the returned function prints them.
func profilePrefill(tokens int, cache *KVCache, dev device.Device) func() {
	if os.Getenv("LIGHT_PROFILE_PREFILL") == "" || !device.IsCUDA(dev) {
		return func() {}
	}
	cudart.StartGPURegions()
	return func() { printRegions(fmt.Sprintf("prompt of %d tokens", tokens)) }
}

// regionOut gets the reports (a variable for the tests).
var regionOut io.Writer = os.Stderr

// printRegions waits for the device and prints the regions recorded.
func printRegions(what string) {
	t, err := cudart.StopGPURegions()
	if err != nil {
		fmt.Fprintf(os.Stderr, "decode profile: %v\n", err)
		return
	}
	fmt.Fprint(regionOut, formatRegions(what, t))
}

// formatRegions is the report of a traced step: its parts by GPU time.
func formatRegions(what string, t map[string]cudart.RegionTime) string {
	names := make([]string, 0, len(t))
	total, launches := 0.0, 0
	for k, v := range t {
		names = append(names, k)
		if k != "step" && !strings.Contains(k, ".") {
			total += v.Micros
			launches += v.Launches
		}
	}
	slices.SortFunc(names, func(a, b string) int {
		if d := t[b].Micros - t[a].Micros; d != 0 {
			if d > 0 {
				return 1
			}
			return -1
		}
		return strings.Compare(a, b)
	})
	var sb strings.Builder
	fmt.Fprintf(&sb, "decode profile, %s: parts %.0f µs, %d launches", what, total, launches)
	if s, ok := t["step"]; ok {
		fmt.Fprintf(&sb, "; whole step %.0f µs, %d launches", s.Micros, s.Launches)
	}
	fmt.Fprintf(&sb, "\n  %-22s %6s %9s %9s %8s %6s\n", "part", "count", "launches", "µs", "avg µs", "share")
	for _, k := range names {
		if k == "step" {
			continue
		}
		v := t[k]
		share := 0.0
		if total > 0 {
			share = 100 * v.Micros / total
		}
		fmt.Fprintf(&sb, "  %-22s %6d %9d %9.0f %8.1f %5.1f%%\n", k, v.Count, v.Launches, v.Micros, v.Micros/float64(max(v.Count, 1)), share)
	}
	return sb.String()
}

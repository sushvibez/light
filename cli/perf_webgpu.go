//go:build !nowebgpu

package cli

import "github.com/sushvibez/light/internal/wgpudev"

// webgpuMemMB is the memory in Light's WebGPU buffers, in MB.
func webgpuMemMB() float64 {
	if d, err := wgpudev.Get(); err == nil {
		return float64(d.AllocatedBytes()) / (1 << 20)
	}
	return 0
}

// webgpuName is the WebGPU adapter and backend, if one is up.
func webgpuName() string {
	if d, err := wgpudev.Get(); err == nil {
		return d.AdapterName + " (" + d.BackendName + ")"
	}
	return ""
}

// webgpuSync waits for every queued WebGPU command; it fails once the
// device is lost (a driver reset).
func webgpuSync() error {
	d, err := wgpudev.Get()
	if err != nil {
		return err
	}
	d.Synchronize()
	return d.Err()
}

// webgpuCounters are the WebGPU device's submits, dispatches and clears so
// far.
func webgpuCounters() (submits, dispatches, clears uint64) {
	if d, err := wgpudev.Get(); err == nil {
		return d.Counters()
	}
	return 0, 0, 0
}

//go:build nowebgpu

package cli

func webgpuMemMB() float64 { return 0 }

func webgpuName() string { return "" }

func webgpuSync() error { return nil }

func webgpuCounters() (submits, dispatches, clears uint64) { return 0, 0, 0 }

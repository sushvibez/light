//go:build nowebgpu

package cli

func webgpuMemMB() float64 { return 0 }

func webgpuName() string { return "" }

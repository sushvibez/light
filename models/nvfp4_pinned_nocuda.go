//go:build nocuda || !cgo

package models

import (
	"fmt"

	"light/device"
	"light/ops"
)

func pinnedNVFP4(ops.NVFP4Weight, device.Device) (ops.NVFP4Weight, error) {
	return ops.NVFP4Weight{}, fmt.Errorf("pinned host experts need CUDA")
}

func cudaFreeBytes(device.Device) (int64, bool) { return 0, false }

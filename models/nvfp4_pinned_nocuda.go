//go:build nocuda || !cgo

package models

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

func pinnedNVFP4(ops.NVFP4Weight, device.Device) (ops.NVFP4Weight, error) {
	return ops.NVFP4Weight{}, fmt.Errorf("pinned host experts need CUDA")
}

func cudaFreeBytes(device.Device) (int64, bool) { return 0, false }

func pinnedTensor(*tensor.Tensor, device.Device) (*tensor.Tensor, error) {
	return nil, fmt.Errorf("pinned host tables need CUDA")
}

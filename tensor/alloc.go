package tensor

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/storage"
)

// allocStorage builds a backing Storage for the given device. Dispatches to
// CPU, CUDA or WebGPU based on the device kind; CUDA is the default and is
// excluded only when building with `-tags nocuda`; WebGPU likewise unless
// building with `-tags nowebgpu`.
func allocStorage(dt dtype.DType, nelems int, dev device.Device) (*storage.Storage, error) {
	switch dev.Kind() {
	case device.KindCPU:
		return storage.NewCPU(dt, nelems), nil
	case device.KindCUDA:
		return allocCUDAStorage(dt, nelems, dev)
	case device.KindWebGPU:
		return allocWebGPUStorage(dt, nelems, dev)
	case device.KindMetal:
		return allocMetalStorage(dt, nelems, dev)
	default:
		return nil, fmt.Errorf("tensor.allocStorage: unsupported device %v", dev)
	}
}

// allocStorageUninit is allocStorage without the zero fill where the backend
// supports that (CUDA); other backends zero as usual.
func allocStorageUninit(dt dtype.DType, nelems int, dev device.Device) (*storage.Storage, error) {
	if dev.Kind() == device.KindCUDA {
		return allocCUDAStorageUninit(dt, nelems, dev)
	}
	return allocStorage(dt, nelems, dev)
}

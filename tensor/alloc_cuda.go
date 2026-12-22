//go:build !nocuda && cgo

package tensor

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/storage"
)

func allocCUDAStorage(dt dtype.DType, nelems int, dev device.Device) (*storage.Storage, error) {
	return storage.NewCUDA(dev, dt, nelems)
}

func allocCUDAStorageUninit(dt dtype.DType, nelems int, dev device.Device) (*storage.Storage, error) {
	return storage.NewCUDAUninit(dev, dt, nelems)
}

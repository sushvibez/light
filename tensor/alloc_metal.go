//go:build darwin && arm64 && !nometal

package tensor

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/storage"
)

func allocMetalStorage(dt dtype.DType, nelems int, dev device.Device) (*storage.Storage, error) {
	return storage.NewMetal(dev, dt, nelems)
}

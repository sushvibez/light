//go:build darwin && arm64 && !nometal

package storage

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
)

// NewMetal allocates a zero-filled shared-memory Metal buffer for nelems
// elements of dt. The buffer returns to the metaldev pool when the
// refcount reaches zero (once the GPU is done with it).
func NewMetal(dev device.Device, dt dtype.DType, nelems int) (*Storage, error) {
	return newMetal(dev, dt, nelems, nil)
}

// NewMetalFromBytes allocates a Metal buffer holding a copy of data.
// len(data) must equal dt.ByteSize(nelems).
func NewMetalFromBytes(dev device.Device, dt dtype.DType, nelems int, data []byte) (*Storage, error) {
	if want := dt.ByteSize(nelems); len(data) != want {
		return nil, fmt.Errorf("storage.NewMetalFromBytes: got %d bytes, want %d", len(data), want)
	}
	return newMetal(dev, dt, nelems, data)
}

func newMetal(dev device.Device, dt dtype.DType, nelems int, data []byte) (*Storage, error) {
	if dev.Kind() != device.KindMetal {
		panic("storage.NewMetal: device is not Metal")
	}
	d, err := metaldev.Get()
	if err != nil {
		return nil, err
	}
	bytes := dt.ByteSize(nelems)
	buf, err := d.Alloc(uint64(bytes), data == nil)
	if err != nil {
		return nil, err
	}
	if len(data) > 0 {
		if err := d.Write(buf, 0, data); err != nil {
			d.Free(buf)
			return nil, err
		}
	}
	return &Storage{
		device:    dev,
		dtype:     dt,
		nelems:    nelems,
		bytes:     bytes,
		gpuHandle: buf,
		release:   func() { d.Free(buf) },
	}, nil
}

// MetalBuffer returns the Metal buffer backing this Storage. Panics if the
// storage is not Metal-backed.
func (s *Storage) MetalBuffer() *metaldev.Buffer {
	if s.device.Kind() != device.KindMetal {
		panic("storage.MetalBuffer: not a Metal storage")
	}
	return s.gpuHandle.(*metaldev.Buffer)
}

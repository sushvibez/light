//go:build darwin && arm64 && !nometal

package tensor

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/shape"
	"github.com/sushvibez/light/storage"
)

// toMetal copies a CPU tensor into a new shared-memory Metal buffer.
func (t *Tensor) toMetal(dev device.Device) (*Tensor, error) {
	src := t
	if !src.IsContiguous() || src.offset != 0 {
		c, err := src.Contiguous()
		if err != nil {
			return nil, err
		}
		src = c
	}
	nbytes := src.DType().ByteSize(src.NumElements())
	srcBytes := src.Storage().CPUBytes()
	if nbytes > len(srcBytes) {
		nbytes = len(srcBytes)
	}
	s, err := storage.NewMetalFromBytes(dev, src.DType(), src.NumElements(), srcBytes[:nbytes])
	if err != nil {
		return nil, err
	}
	return newTensor(s, src.shape, shape.DefaultStrides(src.shape), 0), nil
}

// metalToCPU copies a Metal tensor out once the GPU work writing it is
// done. Strided sources are made contiguous on the device first.
func (t *Tensor) metalToCPU(_ device.Device) (*Tensor, error) {
	src := t
	if !src.IsContiguous() || src.offset != 0 {
		c, err := src.Contiguous()
		if err != nil {
			return nil, err
		}
		src = c
	}
	d, err := metaldev.Get()
	if err != nil {
		return nil, err
	}
	s := storage.NewCPU(src.DType(), src.NumElements())
	if len(s.CPUBytes()) > 0 {
		if err := d.ReadInto(src.Storage().MetalBuffer(), 0, s.CPUBytes()); err != nil {
			return nil, err
		}
	}
	return newTensor(s, src.shape, shape.DefaultStrides(src.shape), 0), nil
}

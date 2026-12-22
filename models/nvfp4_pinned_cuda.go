//go:build !nocuda && cgo

package models

import (
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// pinnedNVFP4 copies a host stack into page-locked host memory and wraps it
// as dev tensors: with unified addressing the kernels read it over the bus.
func pinnedNVFP4(w ops.NVFP4Weight, dev device.Device) (ops.NVFP4Weight, error) {
	var out ops.NVFP4Weight
	for _, p := range []struct{ src, dst **tensor.Tensor }{{&w.Codes, &out.Codes}, {&w.Scales, &out.Scales}, {&w.Global, &out.Global}} {
		t := *p.src
		src := hostBytes(t)
		buf, err := cudart.MallocHostBytes(len(src))
		if err != nil {
			return out, err
		}
		copy(buf, src)
		st := storage.NewCUDAFromPointer(dev, t.DType(), t.NumElements(), len(buf), uintptr(unsafe.Pointer(&buf[0])),
			func() { _ = cudart.FreeHostBytes(buf) })
		if *p.dst, err = tensor.FromStorage(st, t.Shape().Dims()); err != nil {
			return out, err
		}
	}
	return out, nil
}

// pinnedTensor copies a host tensor into page-locked host memory and wraps
// it as a dev tensor that kernels read over the bus.
func pinnedTensor(t *tensor.Tensor, dev device.Device) (*tensor.Tensor, error) {
	src := hostBytes(t)
	buf, err := cudart.MallocHostBytes(len(src))
	if err != nil {
		return nil, err
	}
	copy(buf, src)
	st := storage.NewCUDAFromPointer(dev, t.DType(), t.NumElements(), len(buf), uintptr(unsafe.Pointer(&buf[0])),
		func() { _ = cudart.FreeHostBytes(buf) })
	return tensor.FromStorage(st, t.Shape().Dims())
}

// cudaFreeBytes is dev's free memory as the driver reports it.
func cudaFreeBytes(dev device.Device) (int64, bool) {
	if err := cudart.SetDevice(dev.Ordinal()); err != nil {
		return 0, false
	}
	free, _, err := cudart.MemInfo()
	return int64(free), err == nil
}

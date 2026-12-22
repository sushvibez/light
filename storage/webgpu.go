//go:build !nowebgpu

package storage

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/gpu"
	"github.com/sushvibez/light/internal/wgpudev"
)

// NewWebGPU allocates a zero-filled device buffer for nelems elements of
// dtype dt on the given WebGPU device. The buffer is returned to the
// wgpudev pool when the refcount reaches zero.
func NewWebGPU(dev device.Device, dt dtype.DType, nelems int) (*Storage, error) {
	return newWebGPU(dev, dt, nelems, nil)
}

// NewWebGPUFromBytes allocates a device buffer and uploads data into it
// (no zero-fill pass). len(data) must equal dt.ByteSize(nelems).
func NewWebGPUFromBytes(dev device.Device, dt dtype.DType, nelems int, data []byte) (*Storage, error) {
	if want := dt.ByteSize(nelems); len(data) != want {
		return nil, fmt.Errorf("storage.NewWebGPUFromBytes: got %d bytes, want %d", len(data), want)
	}
	return newWebGPU(dev, dt, nelems, data)
}

func newWebGPU(dev device.Device, dt dtype.DType, nelems int, data []byte) (*Storage, error) {
	if dev.Kind() != device.KindWebGPU {
		panic("storage.NewWebGPU: device is not WebGPU")
	}
	d, err := wgpudev.Get()
	if err != nil {
		return nil, err
	}
	bytes := dt.ByteSize(nelems)
	buf, err := d.Alloc(uint64(bytes), data == nil)
	if err != nil {
		return nil, err
	}
	if len(data) > 0 {
		if err := writeWebGPU(d, buf.Buf, data); err != nil {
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

// NewWebGPUExternal wraps a device buffer Light does not own (an engine's,
// from wgpudev.Device.WrapBuffer) as the storage of nelems elements of dt.
// Nothing is copied and nothing is released: the owner keeps the buffer
// alive while tensors use it.
func NewWebGPUExternal(dev device.Device, dt dtype.DType, nelems int, buf *wgpudev.Buffer) (*Storage, error) {
	if dev.Kind() != device.KindWebGPU {
		return nil, fmt.Errorf("storage.NewWebGPUExternal: device %v is not WebGPU", dev)
	}
	bytes := dt.ByteSize(nelems)
	if uint64(bytes) > buf.Size {
		return nil, fmt.Errorf("storage.NewWebGPUExternal: %d elements of %v need %d bytes, the buffer has %d", nelems, dt, bytes, buf.Size)
	}
	return &Storage{device: dev, dtype: dt, nelems: nelems, bytes: bytes, gpuHandle: buf}, nil
}

// uploadPiece is the span writeWebGPU hands to one queue write while the
// next span's pages are faulted in.
const uploadPiece = 8 << 20

// writeWebGPU uploads data into buf. Large sources (a mapped checkpoint
// tensor) go in uploadPiece spans whose pages are faulted in on several
// goroutines one span ahead of the copy: wgpu's single-threaded memcpy into
// its staging memory otherwise takes every page fault itself, which made
// uploads from mapped files several times slower than from the heap.
func writeWebGPU(d *wgpudev.Device, buf *gpu.Buffer, data []byte) error {
	if len(data) <= uploadPiece {
		return d.Write(buf, 0, data)
	}
	next := make(chan struct{})
	go func() { PrefetchChunked(1<<20, data[:uploadPiece]); close(next) }()
	for off := 0; off < len(data); off += uploadPiece {
		<-next
		end := min(off+uploadPiece, len(data))
		if end < len(data) {
			next = make(chan struct{})
			span := data[end:min(end+uploadPiece, len(data))]
			go func() { PrefetchChunked(1<<20, span); close(next) }()
		}
		if err := d.Write(buf, uint64(off), data[off:end]); err != nil {
			if end < len(data) {
				<-next
			}
			return err
		}
	}
	return nil
}

// WebGPUBuffer returns the pooled device buffer backing this Storage.
// Panics if the storage is not WebGPU-backed.
func (s *Storage) WebGPUBuffer() *wgpudev.Buffer {
	if s.device.Kind() != device.KindWebGPU {
		panic("storage.WebGPUBuffer: not a WebGPU storage")
	}
	return s.gpuHandle.(*wgpudev.Buffer)
}

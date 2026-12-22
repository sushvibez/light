//go:build !nocuda && cgo

package tensor

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/shape"
	"github.com/sushvibez/light/storage"
)

// toCUDA copies a CPU tensor to a CUDA device.
func (t *Tensor) toCUDA(dev device.Device) (*Tensor, error) {
	src := t
	if !src.IsContiguous() || src.offset != 0 {
		c, err := src.Contiguous()
		if err != nil {
			return nil, err
		}
		src = c
	}
	// Slice CPUBytes to exactly the tensor's logical byte length — a
	// `Narrow(0, 0, n)` view shares the parent storage, so the underlying
	// byte slice can be much larger than what the destination CUDA buffer
	// holds.
	nbytes := src.DType().ByteSize(src.NumElements())
	srcBytes := src.Storage().CPUBytes()
	if nbytes > len(srcBytes) {
		nbytes = len(srcBytes)
	}
	// The copy overwrites every byte, so the buffer needs no memset first.
	alloc := storage.NewCUDAUninit
	if nbytes < src.DType().ByteSize(src.NumElements()) {
		alloc = storage.NewCUDA
	}
	s, err := alloc(dev, src.DType(), src.NumElements())
	if err != nil {
		return nil, err
	}
	if err := cudart.SetDevice(dev.Ordinal()); err != nil {
		return nil, err
	}
	if err := UploadHtoD(s.CUDAPtr(), srcBytes[:nbytes]); err != nil {
		return nil, err
	}
	return newTensor(s, src.shape, shape.DefaultStrides(src.shape), 0), nil
}

// uploadPiece is the span uploadPaged copies while the next span's pages
// are faulted in.
const uploadPiece = 8 << 20

// UploadHtoD copies data to the device at dst; toCUDA and the CUDA
// CopyFrom-from-host kernel (every checkpoint loader's path) use it. Data
// already in pinned memory (AllocPinnedHost: a host-cached checkpoint) is
// one direct copy; a large pageable range goes through the pinned staging
// buffers (uploadStaged), else through uploadPaged.
func UploadHtoD(dst uintptr, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	if isPinned(data) {
		return cudart.MemcpyHtoD(dst, data)
	}
	if len(data) >= stagedMin {
		if done, err := uploadStaged(dst, data); done {
			return err
		}
	}
	return uploadPaged(dst, data)
}

// uploadPaged is the fallback when no pinned staging memory could be
// allocated: uploadPiece spans whose pages are faulted in on several
// goroutines one span ahead of the copy (the driver's single-threaded read
// of pageable memory otherwise takes every page fault itself: ~0.3 GB/s
// from a mapped FLUX.2 checkpoint on a desktop RTX 5060 Ti).
func uploadPaged(dst uintptr, data []byte) error {
	if len(data) <= uploadPiece {
		return cudart.MemcpyHtoD(dst, data)
	}
	next := make(chan struct{})
	go func() { storage.PrefetchChunked(1<<20, data[:uploadPiece]); close(next) }()
	for off := 0; off < len(data); off += uploadPiece {
		<-next
		end := min(off+uploadPiece, len(data))
		if end < len(data) {
			next = make(chan struct{})
			span := data[end:min(end+uploadPiece, len(data))]
			go func() { storage.PrefetchChunked(1<<20, span); close(next) }()
		}
		if err := cudart.MemcpyHtoD(dst+uintptr(off), data[off:end]); err != nil {
			if end < len(data) {
				<-next
			}
			return err
		}
	}
	return nil
}

// toCPU copies a CUDA tensor down to the CPU. If the source has strides that
// differ from default row-major, it's first Contiguous()-ified on the device
// (via the CUDA strided-copy kernel), then memcpy'd to host.
func (t *Tensor) toCPU(_ device.Device) (*Tensor, error) {
	src := t
	if !src.IsContiguous() || src.offset != 0 {
		c, err := src.Contiguous()
		if err != nil {
			return nil, err
		}
		src = c
	}
	s := storage.NewCPU(src.DType(), src.NumElements())
	if err := cudart.SetDevice(src.Device().Ordinal()); err != nil {
		return nil, err
	}
	if err := cudart.MemcpyDtoH(s.CPUBytes(), src.Storage().CUDAPtr()); err != nil {
		return nil, err
	}
	return newTensor(s, src.shape, shape.DefaultStrides(src.shape), 0), nil
}

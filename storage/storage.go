package storage

import (
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
)

// Storage is a refcounted buffer on a specific device. A single Storage may be
// shared by multiple Tensors (views); the buffer is released when the refcount
// hits zero. The release callback is nil for CPU (Go GC reclaims the backing
// slice automatically) and typically a cudaFree wrapper for CUDA.
type Storage struct {
	device device.Device
	dtype  dtype.DType
	nelems int
	bytes  int

	// CPU-only: the Go-managed backing slice. Nil on CUDA. Holding this keeps
	// the underlying array alive as long as Storage is alive.
	cpu []byte

	// raw, for WrapCPUUnaligned, holds bytes not aligned for dtype (a file
	// mapping); cpu is filled with an aligned copy on the first CPUBytes.
	raw     []byte
	rawOnce sync.Once
	aligned atomic.Bool

	// cudaPtr is set by the cuda-tagged constructor. Kept on the struct so
	// CUDA support can land without changing Storage's layout; unused in
	// CPU-only builds.
	cudaPtr uintptr //nolint:unused // used by cuda build

	// gpuHandle is an opaque backend handle for non-CUDA accelerators (set by
	// the webgpu-tagged constructor to a *wgpu.Buffer wrapper). Kept untyped
	// so the struct layout is identical across build tags.
	gpuHandle any //nolint:unused // used by webgpu build

	refcount atomic.Int32
	release  func()

	// version counts in-place writes through the tensor API (CopyFrom,
	// Assign). It lives on the storage so every view of the buffer sees the
	// same count; autograd snapshots it to detect saved inputs mutated
	// between forward and backward.
	version atomic.Uint64
}

// NewCPU allocates a new CPU-backed Storage. The backing byte slice is
// allocated to dtype.ByteSize(nelems) bytes (block-rounded for quantized).
func NewCPU(dt dtype.DType, nelems int) *Storage {
	n := dt.ByteSize(nelems)
	return &Storage{
		device: device.CPU(),
		dtype:  dt,
		nelems: nelems,
		bytes:  n,
		cpu:    make([]byte, n),
	}
}

// WrapCPU wraps an existing []byte as a Storage without copying. The caller
// is responsible for ensuring the slice outlives all users of the Storage.
// nelems is the logical element count.
func WrapCPU(dt dtype.DType, nelems int, buf []byte) *Storage {
	return &Storage{
		device: device.CPU(),
		dtype:  dt,
		nelems: nelems,
		bytes:  len(buf),
		cpu:    buf,
	}
}

// WrapCPUOwned is WrapCPU for bytes owned elsewhere (a file mapping):
// release runs once when the last tensor using the storage is collected.
func WrapCPUOwned(dt dtype.DType, nelems int, buf []byte, release func()) *Storage {
	s := WrapCPU(dt, nelems, buf)
	s.release = release
	return s
}

// WrapCPUUnaligned is WrapCPUOwned for bytes that may not be aligned for
// dt (a tensor at an odd offset of a mapped file, as mlx's safetensors
// writer leaves them). Nothing is copied up front: the first CPUBytes call
// copies the bytes into an aligned Go buffer, and RawCPUBytes reads them in
// place meanwhile, so a loader taking slices of a large tensor (one expert
// of a stacked MoE weight) copies only those.
func WrapCPUUnaligned(dt dtype.DType, nelems int, buf []byte, release func()) *Storage {
	return &Storage{device: device.CPU(), dtype: dt, nelems: nelems, bytes: len(buf), raw: buf, release: release}
}

// Unaligned reports whether s is a WrapCPUUnaligned storage that has not
// been copied to an aligned buffer yet.
func (s *Storage) Unaligned() bool { return s.raw != nil && !s.aligned.Load() }

// RawCPUBytes returns the bytes of a CPU storage for byte-wise reads,
// without forcing an unaligned storage's aligned copy.
func (s *Storage) RawCPUBytes() []byte {
	if s.Unaligned() {
		return s.raw
	}
	return s.CPUBytes()
}

// Device returns the device this storage lives on.
func (s *Storage) Device() device.Device { return s.device }

// DType returns the element type.
func (s *Storage) DType() dtype.DType { return s.dtype }

// Len returns the logical element count.
func (s *Storage) Len() int { return s.nelems }

// Bytes returns the raw byte count of the buffer (block-rounded for quantized).
func (s *Storage) Bytes() int { return s.bytes }

// CPUBytes returns the underlying byte slice. Panics if the storage is not
// CPU-backed. Callers must not keep references to the returned slice past the
// lifetime of the Storage unless they also hold a Track'd reference.
func (s *Storage) CPUBytes() []byte {
	if s.device.Kind() != device.KindCPU {
		panic("storage.CPUBytes: not a CPU storage")
	}
	if s.raw != nil {
		s.rawOnce.Do(func() {
			s.cpu = append([]byte(nil), s.raw...)
			s.aligned.Store(true)
		})
	}
	return s.cpu
}

// Version returns the in-place write counter (see Storage.version).
func (s *Storage) Version() uint64 { return s.version.Load() }

// BumpVersion records an in-place write to the buffer.
func (s *Storage) BumpVersion() { s.version.Add(1) }

// RefCount returns the current refcount value (for tests/diagnostics).
func (s *Storage) RefCount() int32 { return s.refcount.Load() }

// Acquire increments the refcount. Callers should pair with Release.
func (s *Storage) Acquire() { s.refcount.Add(1) }

// Release decrements the refcount. When it reaches zero, the release callback
// (if any) is invoked. Must be paired with an earlier Acquire (directly or
// via Track).
func (s *Storage) Release() {
	if s.refcount.Add(-1) == 0 && s.release != nil {
		s.release()
	}
}

// Track attaches this Storage to obj such that obj's GC will Release it. It
// also Acquires once upfront, so Storage lifetime is bound to obj's.
//
// obj must be a typed pointer (e.g., *Tensor). runtime.AddCleanup requires
// a concrete pointer type, which is why Track is a free generic function and
// not a method on *Storage.
//
// Typical use: constructors of Tensor and its views.
//
// A storage without a release callback (plain Go memory) is not tracked:
// the cleanup's argument would keep its bytes alive until the cleanup ran,
// one collection after obj died, so a model's freed activations and
// weights would survive a runtime.GC.
func Track[T any](s *Storage, obj *T) {
	if s.release == nil {
		return
	}
	s.Acquire()
	runtime.AddCleanup(obj, storageReleaseCleanup, s)
}

// storageReleaseCleanup is the cleanup entry point. It must take a non-obj
// argument so that obj can be collected; that argument retains Storage until
// the cleanup runs.
func storageReleaseCleanup(s *Storage) {
	s.Release()
}

// PoolStats are the CUDA caching allocator's slow paths (CUDAPoolStats).
type PoolStats struct {
	ForcedGCs, OOMRetries, Evictions, BestFits int64
	GCTime, EvictTime                          time.Duration
	// Mallocs counts fresh cudaMalloc calls (pool misses) and MallocTime
	// the host time spent in them.
	Mallocs    int64
	MallocTime time.Duration
}

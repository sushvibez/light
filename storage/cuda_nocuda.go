//go:build nocuda || !cgo

package storage

// DrainCUDAPool is a no-op without CUDA.
func DrainCUDAPool() {}

// SetCUDAAllocObserver is a no-op without CUDA (no CUDA storage is ever
// allocated); it returns nil.
func SetCUDAAllocObserver(fn func(*Storage)) func(*Storage) { return nil }

// CUDAArena does nothing without CUDA.
type CUDAArena struct{}

func (a *CUDAArena) Open()      {}
func (a *CUDAArena) Seal()      {}
func (a *CUDAArena) Bytes() int { return 0 }
func (a *CUDAArena) Close()     {}

// CUDAPtr panics without CUDA: no storage lives on a CUDA device.
func (s *Storage) CUDAPtr() uintptr { panic("storage.CUDAPtr: CUDA support not compiled in") }

// CUDAPoolStats reports zeros without CUDA.
func CUDAPoolStats() PoolStats { return PoolStats{} }

// PoolCapBytes and FreshBytesPerGC tune the CUDA caching allocator (see
// storage/cuda.go); without CUDA they do nothing.
var (
	PoolCapBytes          = 0
	FreshBytesPerGC int64 = 1 << 30
)

// CUDAPoolCachedBytes is 0 without CUDA.
func CUDAPoolCachedBytes() int64 { return 0 }

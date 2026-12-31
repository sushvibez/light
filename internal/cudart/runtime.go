//go:build !nocuda && cgo

package cudart

/*
#cgo CFLAGS: -I/usr/local/cuda/include
#cgo LDFLAGS: -L/usr/local/cuda/lib64 -lcudart -L/usr/lib/x86_64-linux-gnu -lcuda

#include <cuda_runtime.h>
#include <cuda.h>
#include <stdlib.h>
#include <stdint.h>
static void light_store_i64(uintptr_t p, int64_t v) { *(int64_t *)p = v; }
*/
import "C"

import (
	"fmt"
	"sync"
	"unsafe"
)

// DeviceCount returns the number of CUDA-capable devices visible to the
// process.
func DeviceCount() (int, error) {
	deviceCountOnce.Do(func() {
		var count C.int
		if rc := C.cudaGetDeviceCount(&count); rc != C.cudaSuccess {
			deviceCountErr = runtimeError(rc, "cudaGetDeviceCount")
			return
		}
		deviceCount = int(count)
	})
	return deviceCount, deviceCountErr
}

// The device count never changes while the process runs, and every
// allocation and launch asks for it (through SetDevice), so it is read once.
var (
	deviceCountOnce sync.Once
	deviceCount     int
	deviceCountErr  error
)

// SetDevice switches the calling thread's CUDA context to the given ordinal.
// Every cuda-using goroutine should pin itself with runtime.LockOSThread()
// and call SetDevice at startup; that pairing is handled at the higher layer.
//
// With a single GPU the call is skipped: every thread's current device is
// already 0, and cudaSetDevice was the most expensive host call on a decode
// step (one per allocation and per launch, ~2 µs each).
func SetDevice(ordinal int) error {
	if ordinal == 0 {
		if n, err := DeviceCount(); err == nil && n == 1 {
			return nil
		}
	}
	if rc := C.cudaSetDevice(C.int(ordinal)); rc != C.cudaSuccess {
		return runtimeError(rc, "cudaSetDevice")
	}
	return nil
}

// CurrentDevice is the calling thread's current CUDA device ordinal.
func CurrentDevice() (int, error) {
	var ordinal C.int
	if rc := C.cudaGetDevice(&ordinal); rc != C.cudaSuccess {
		return 0, runtimeError(rc, "cudaGetDevice")
	}
	return int(ordinal), nil
}

// Malloc allocates `bytes` of device memory and returns the opaque pointer.
func Malloc(bytes uintptr) (uintptr, error) {
	tally(&counters.Mallocs)
	if bytes == 0 {
		return 0, nil
	}
	var ptr unsafe.Pointer
	if rc := C.cudaMalloc(&ptr, C.size_t(bytes)); rc != C.cudaSuccess {
		return 0, runtimeError(rc, "cudaMalloc")
	}
	return uintptr(ptr), nil
}

// OOMHook, when set (package storage sets it), frees cached and dead device
// memory — a GC, a wait for the storage cleanups, a pool drain — so that a
// failed allocation can be retried.
var OOMHook func()

// MallocRetry is Malloc that, on failure, runs OOMHook once and retries.
func MallocRetry(bytes uintptr) (uintptr, error) {
	p, err := Malloc(bytes)
	if err != nil && OOMHook != nil {
		OOMHook()
		p, err = Malloc(bytes)
	}
	return p, err
}

// Free releases a device pointer. Safe on 0.
func Free(ptr uintptr) error {
	tally(&counters.Frees)
	if ptr == 0 {
		return nil
	}
	if rc := C.cudaFree(unsafe.Pointer(ptr)); rc != C.cudaSuccess {
		return runtimeError(rc, "cudaFree")
	}
	return nil
}

// MallocHost allocates page-locked host memory, the only kind a host→device
// copy can leave in flight without blocking the caller.
func MallocHost(bytes uintptr) (uintptr, error) {
	var ptr unsafe.Pointer
	if rc := C.cudaMallocHost(&ptr, C.size_t(bytes)); rc != C.cudaSuccess {
		return 0, runtimeError(rc, "cudaMallocHost")
	}
	return uintptr(ptr), nil
}

// StoreHostInt64 writes v to pinned host memory at p (from MallocHost),
// done in C so no Go code turns an integer address into a pointer.
func StoreHostInt64(p uintptr, v int64) { C.light_store_i64(C.uintptr_t(p), C.int64_t(v)) }

// FreeHost releases pinned host memory from MallocHost.
func FreeHost(ptr uintptr) error {
	if rc := C.cudaFreeHost(unsafe.Pointer(ptr)); rc != C.cudaSuccess {
		return runtimeError(rc, "cudaFreeHost")
	}
	return nil
}

// MemcpyHtoDAsync queues a copy from pinned host memory on the default
// stream: it returns at once, ordered after the kernels already queued, and
// the source must stay untouched until the copy has run.
func MemcpyHtoDAsync(dst, src, bytes uintptr) error {
	tally(&counters.HtoD)
	if tracing.Load() {
		traceCaller("HtoD async")
	}
	if bytes == 0 {
		return nil
	}
	rc := C.cudaMemcpyAsync(unsafe.Pointer(dst), unsafe.Pointer(src), C.size_t(bytes), C.cudaMemcpyHostToDevice, C.cudaStream_t(unsafe.Pointer(current.Load())))
	if rc != C.cudaSuccess {
		return runtimeError(rc, "cudaMemcpyAsync HtoD")
	}
	return nil
}

// MemcpyHtoD copies from host slice src to device pointer dst.
func MemcpyHtoD(dst uintptr, src []byte) error {
	tally(&counters.HtoD)
	if tracing.Load() {
		traceCaller("HtoD")
	}
	if len(src) == 0 {
		return nil
	}
	if cur := current.Load(); cur != 0 {
		// Queued on the current stream so it orders after the work there;
		// a pageable source is staged before cudaMemcpyAsync returns, so
		// src may be reused by the caller. Not capturable (graph capture
		// rejects it), which is the behaviour a decode graph relies on
		// to notice a step that uploads per token.
		rc := C.cudaMemcpyAsync(unsafe.Pointer(dst), unsafe.Pointer(&src[0]), C.size_t(len(src)), C.cudaMemcpyHostToDevice, C.cudaStream_t(unsafe.Pointer(cur)))
		if rc != C.cudaSuccess {
			return runtimeError(rc, "cudaMemcpyAsync HtoD")
		}
		return StreamSynchronize(cur)
	}
	rc := C.cudaMemcpy(
		unsafe.Pointer(dst),
		unsafe.Pointer(&src[0]),
		C.size_t(len(src)),
		C.cudaMemcpyHostToDevice,
	)
	if rc != C.cudaSuccess {
		return runtimeError(rc, "cudaMemcpy HtoD")
	}
	return nil
}

// MemcpyDtoH copies from device pointer src to host slice dst. Having
// waited for the device it also reports an out-of-range index seen by an
// earlier index kernel (CheckIndexError); dst is filled either way.
func MemcpyDtoH(dst []byte, src uintptr) error {
	tally(&counters.DtoH)
	if len(dst) == 0 {
		return nil
	}
	if cur := current.Load(); cur != 0 {
		rc := C.cudaMemcpyAsync(unsafe.Pointer(&dst[0]), unsafe.Pointer(src), C.size_t(len(dst)), C.cudaMemcpyDeviceToHost, C.cudaStream_t(unsafe.Pointer(cur)))
		if rc != C.cudaSuccess {
			return runtimeError(rc, "cudaMemcpyAsync DtoH")
		}
		if err := StreamSynchronize(cur); err != nil {
			return err
		}
		return CheckIndexError()
	}
	rc := C.cudaMemcpy(
		unsafe.Pointer(&dst[0]),
		unsafe.Pointer(src),
		C.size_t(len(dst)),
		C.cudaMemcpyDeviceToHost,
	)
	if rc != C.cudaSuccess {
		return runtimeError(rc, "cudaMemcpy DtoH")
	}
	return CheckIndexError() // the copy waited for the kernels before it
}

// MemcpyDtoD copies between two device pointers (same or different devices
// with peer access enabled).
func MemcpyDtoD(dst, src uintptr, bytes uintptr) error {
	tally(&counters.DtoD)
	if tracing.Load() {
		traceCaller("DtoD")
	}
	if bytes == 0 {
		return nil
	}
	if cur := current.Load(); cur != 0 {
		rc := C.cudaMemcpyAsync(unsafe.Pointer(dst), unsafe.Pointer(src), C.size_t(bytes), C.cudaMemcpyDeviceToDevice, C.cudaStream_t(unsafe.Pointer(cur)))
		if rc != C.cudaSuccess {
			return runtimeError(rc, "cudaMemcpyAsync DtoD")
		}
		return nil
	}
	rc := C.cudaMemcpy(
		unsafe.Pointer(dst),
		unsafe.Pointer(src),
		C.size_t(bytes),
		C.cudaMemcpyDeviceToDevice,
	)
	if rc != C.cudaSuccess {
		return runtimeError(rc, "cudaMemcpy DtoD")
	}
	return nil
}

// Memcpy2DDtoD copies `height` rows of `width` bytes between device
// buffers whose rows are `spitch` / `dpitch` bytes apart: one call for a
// whole strided block (concat along an axis, KV-cache appends).
func Memcpy2DDtoD(dst, dpitch, src, spitch, width, height uintptr) error {
	tally(&counters.DtoD)
	if width == 0 || height == 0 {
		return nil
	}
	if cur := current.Load(); cur != 0 {
		rc := C.cudaMemcpy2DAsync(
			unsafe.Pointer(dst), C.size_t(dpitch),
			unsafe.Pointer(src), C.size_t(spitch),
			C.size_t(width), C.size_t(height),
			C.cudaMemcpyDeviceToDevice, C.cudaStream_t(unsafe.Pointer(cur)),
		)
		if rc != C.cudaSuccess {
			return runtimeError(rc, "cudaMemcpy2DAsync DtoD")
		}
		return nil
	}
	rc := C.cudaMemcpy2D(
		unsafe.Pointer(dst), C.size_t(dpitch),
		unsafe.Pointer(src), C.size_t(spitch),
		C.size_t(width), C.size_t(height),
		C.cudaMemcpyDeviceToDevice,
	)
	if rc != C.cudaSuccess {
		return runtimeError(rc, "cudaMemcpy2D DtoD")
	}
	return nil
}

// Memset fills device memory with the given byte.
func Memset(ptr uintptr, value byte, bytes uintptr) error {
	tally(&counters.Memsets)
	if tracing.Load() {
		traceCaller("memset")
	}
	if bytes == 0 {
		return nil
	}
	if cur := current.Load(); cur != 0 {
		rc := C.cudaMemsetAsync(unsafe.Pointer(ptr), C.int(value), C.size_t(bytes), C.cudaStream_t(unsafe.Pointer(cur)))
		if rc != C.cudaSuccess {
			return runtimeError(rc, "cudaMemsetAsync")
		}
		return nil
	}
	rc := C.cudaMemset(unsafe.Pointer(ptr), C.int(value), C.size_t(bytes))
	if rc != C.cudaSuccess {
		return runtimeError(rc, "cudaMemset")
	}
	return nil
}

// DeviceSynchronize blocks until all work on the current device's default
// stream has completed. Use after launches for correctness during testing.
// It also reports an out-of-range index seen by an index kernel
// (CheckIndexError).
func DeviceSynchronize() error {
	tally(&counters.Syncs)
	if rc := C.cudaDeviceSynchronize(); rc != C.cudaSuccess {
		return runtimeError(rc, "cudaDeviceSynchronize")
	}
	return CheckIndexError()
}

// MemInfo returns (free, total) device-memory bytes on the current device.
func MemInfo() (free, total uintptr, err error) {
	var f, t C.size_t
	if rc := C.cudaMemGetInfo(&f, &t); rc != C.cudaSuccess {
		return 0, 0, runtimeError(rc, "cudaMemGetInfo")
	}
	return uintptr(f), uintptr(t), nil
}

// DeviceProperties is a small subset of cudaDeviceProp we actually need.
type DeviceProperties struct {
	Name           string
	ComputeMajor   int
	ComputeMinor   int
	TotalGlobalMem uintptr
	MultiProcCount int
	// SharedMemPerBlock is the static shared-memory budget per block in
	// bytes (cudaDeviceProp.sharedMemPerBlock); kernels that tile through
	// shared memory size their tiles from it.
	SharedMemPerBlock uintptr
	// SharedMemPerBlockOptin is the most dynamic shared memory a block can
	// opt in to with SetMaxDynamicSharedMemory
	// (cudaDeviceProp.sharedMemPerBlockOptin: 64 KiB on Turing, 163 KiB on
	// the A100).
	SharedMemPerBlockOptin uintptr
}

// GetDeviceProperties fetches a (subset) of cudaDeviceProp for ordinal.
func GetDeviceProperties(ordinal int) (DeviceProperties, error) {
	var prop C.struct_cudaDeviceProp
	if rc := C.cudaGetDeviceProperties(&prop, C.int(ordinal)); rc != C.cudaSuccess {
		return DeviceProperties{}, runtimeError(rc, "cudaGetDeviceProperties")
	}
	name := C.GoString(&prop.name[0])
	return DeviceProperties{
		Name:                   name,
		ComputeMajor:           int(prop.major),
		ComputeMinor:           int(prop.minor),
		TotalGlobalMem:         uintptr(prop.totalGlobalMem),
		MultiProcCount:         int(prop.multiProcessorCount),
		SharedMemPerBlock:      uintptr(prop.sharedMemPerBlock),
		SharedMemPerBlockOptin: uintptr(prop.sharedMemPerBlockOptin),
	}, nil
}

func runtimeError(rc C.cudaError_t, op string) error {
	return fmt.Errorf("cudart: %s: %s (code %d)", op, C.GoString(C.cudaGetErrorString(rc)), int(rc))
}

// One-time driver init. cuInit must be called before any driver-API function.
var driverInitOnce sync.Once
var driverInitErr error

// EnsureDriver initializes the CUDA driver API exactly once. Returns any
// error from cuInit (stored and returned on subsequent calls).
func EnsureDriver() error {
	driverInitOnce.Do(func() {
		rc := C.cuInit(0)
		if rc != C.CUDA_SUCCESS {
			driverInitErr = driverError(rc, "cuInit")
		}
	})
	return driverInitErr
}

func driverError(rc C.CUresult, op string) error {
	var str *C.char
	C.cuGetErrorString(rc, &str)
	name := "?"
	if str != nil {
		name = C.GoString(str)
	}
	return fmt.Errorf("cudart: %s: %s (code %d)", op, name, int(rc))
}

// DeviceName reports device ordinal's name (e.g. "NVIDIA L4").
func DeviceName(ordinal int) (string, error) {
	p, err := GetDeviceProperties(ordinal)
	return p.Name, err
}

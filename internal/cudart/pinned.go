//go:build !nocuda && cgo

package cudart

/*
#include <cuda_runtime.h>
*/
import "C"

import "unsafe"

// MallocHostBytes allocates n bytes of page-locked host memory as a byte
// slice (cudaMallocHost): a host→device copy from it runs at the bus's
// speed and may be left in flight (MemcpyHtoDAsyncOn). Free it with
// FreeHostBytes; the slice must not be used afterwards.
func MallocHostBytes(n int) ([]byte, error) {
	if n <= 0 {
		return nil, nil
	}
	var p unsafe.Pointer
	if rc := C.cudaMallocHost(&p, C.size_t(n)); rc != C.cudaSuccess {
		return nil, runtimeError(rc, "cudaMallocHost")
	}
	return unsafe.Slice((*byte)(p), n), nil
}

// FreeHostBytes releases memory from MallocHostBytes.
func FreeHostBytes(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	if rc := C.cudaFreeHost(unsafe.Pointer(&b[0])); rc != C.cudaSuccess {
		return runtimeError(rc, "cudaFreeHost")
	}
	return nil
}

// EventCreate creates an event without timing (the cheapest kind), for
// ordering host work after queued device work.
func EventCreate() (uintptr, error) {
	var e C.cudaEvent_t
	if rc := C.cudaEventCreateWithFlags(&e, C.cudaEventDisableTiming); rc != C.cudaSuccess {
		return 0, runtimeError(rc, "cudaEventCreateWithFlags")
	}
	return uintptr(unsafe.Pointer(e)), nil
}

// EventRecord marks the point in stream s's queue that EventSynchronize
// waits for.
func EventRecord(e, s uintptr) error {
	if rc := C.cudaEventRecord(C.cudaEvent_t(unsafe.Pointer(e)), C.cudaStream_t(unsafe.Pointer(s))); rc != C.cudaSuccess {
		return runtimeError(rc, "cudaEventRecord")
	}
	return nil
}

// EventSynchronize waits until the work queued before the event's last
// record has run.
func EventSynchronize(e uintptr) error {
	if rc := C.cudaEventSynchronize(C.cudaEvent_t(unsafe.Pointer(e))); rc != C.cudaSuccess {
		return runtimeError(rc, "cudaEventSynchronize")
	}
	return nil
}

// EventDestroy releases an event from EventCreate.
func EventDestroy(e uintptr) error {
	if rc := C.cudaEventDestroy(C.cudaEvent_t(unsafe.Pointer(e))); rc != C.cudaSuccess {
		return runtimeError(rc, "cudaEventDestroy")
	}
	return nil
}

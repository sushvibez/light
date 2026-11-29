//go:build !nocuda && cgo

package cudart

/*
#include <cuda_runtime.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"unsafe"
)

// Out-of-range indices in the CUDA index kernels (gather, scatter,
// scatter_add, index_add, index_select; review R23).
//
// Every such kernel checks 0 <= idx < axis before forming an address: a
// gather / index_select writes 0 for a bad index, a scatter-style op skips
// the write, so device memory outside the indexed rows is never touched.
// The kernel also records the fault in a small record in mapped pinned host
// memory (written only on a fault, so a valid launch costs no bus traffic):
//
//	[0] 1 once a fault is recorded   [1] the bad index
//	[2] the axis size                [3] the op (indexOpNames)
//
// Indices are not read back on the host. The record is read (a host load,
// no CUDA call) at the next point that already waits for the device: a
// device→host copy (MemcpyDtoH, so every Tensor.To(CPU)) and
// DeviceSynchronize. A recorded fault is returned there as an error
// wrapping ErrIndexOutOfRange and the record is cleared, so later valid ops
// run and report normally. With LIGHT_CUDA_CHECK_INDICES=1 the launchers
// synchronise after every index kernel instead (debugging; not under graph
// capture), which pins the error on the op that caused it.

// ErrIndexOutOfRange is wrapped by the error a synchronising call returns
// after a CUDA index kernel saw an index outside its axis.
var ErrIndexOutOfRange = errors.New("cuda: an index op saw an out-of-range index")

var indexOpNames = [...]string{1: "gather", 2: "scatter", 3: "scatter_add", 4: "index_add", 5: "index_select"}

var (
	indexErrOnce sync.Once
	indexErrHost unsafe.Pointer // the mapped record, nil when reporting is off
	indexErrDev  uintptr        // what kernels get: the record's device address (or a device scratch)
	indexErrUsed atomic.Bool    // set once a kernel was handed the record
	indexErrSync = os.Getenv("LIGHT_CUDA_CHECK_INDICES") == "1"
)

// IndexErrorPtr returns the device address of the fault record that index
// kernels take as their last argument. It is allocated once per process
// (portable, so every device can write it). If mapped host memory is not
// available a device scratch buffer is used: kernels stay bounds-checked,
// only the report is lost.
func IndexErrorPtr() uintptr {
	indexErrOnce.Do(func() {
		var p unsafe.Pointer
		if C.cudaHostAlloc(&p, 32, C.cudaHostAllocMapped|C.cudaHostAllocPortable) == C.cudaSuccess {
			var d unsafe.Pointer
			if C.cudaHostGetDevicePointer(&d, p, 0) == C.cudaSuccess {
				rec := (*[4]int64)(p)
				for i := range rec {
					atomic.StoreInt64(&rec[i], 0)
				}
				indexErrHost, indexErrDev = p, uintptr(d)
				return
			}
			C.cudaFreeHost(p)
		}
		C.cudaGetLastError()
		if d, err := Malloc(32); err == nil && Memset(d, 0, 32) == nil {
			indexErrDev = d
		}
	})
	indexErrUsed.Store(true)
	return indexErrDev
}

// IndexCheckSync reports whether LIGHT_CUDA_CHECK_INDICES=1 asks the index
// launchers to synchronise (and check) after every launch.
func IndexCheckSync() bool { return indexErrSync }

// CheckIndexError returns (and clears) a fault recorded by an index kernel
// that has completed. It reads host memory only; call it after the device
// work in question has been waited for.
func CheckIndexError() error {
	if !indexErrUsed.Load() || indexErrHost == nil {
		return nil
	}
	rec := (*[4]int64)(indexErrHost)
	if atomic.LoadInt64(&rec[0]) == 0 {
		return nil
	}
	bad, axis, op := atomic.LoadInt64(&rec[1]), atomic.LoadInt64(&rec[2]), atomic.LoadInt64(&rec[3])
	for i := range rec {
		atomic.StoreInt64(&rec[i], 0)
	}
	name := "index op"
	if op > 0 && int(op) < len(indexOpNames) {
		name = indexOpNames[op]
	}
	return fmt.Errorf("%w (e.g. %s: index %d on an axis of size %d; that op wrote zeros / skipped the writes)", ErrIndexOutOfRange, name, bad, axis)
}

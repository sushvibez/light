//go:build !nocuda && cgo

package tensor

import (
	"sort"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/internal/cudart"
)

// Pinned staging for host→device uploads. A copy from pageable memory makes
// the driver stage it through its own small pinned buffer on one thread,
// taking every page fault of a mapped checkpoint itself; here the host
// side is split instead: span k+1 is copied into one of stageBufs reusable
// pinned buffers by stageCopiers goroutines (which also take the mapped
// file's page faults in parallel) while the cudaMemcpyAsync of span k from
// another buffer runs, and the caller waits once at the end.
const (
	stagePiece   = 16 << 20 // bytes per staging buffer
	stageBufs    = 4
	stageCopiers = 8
	// stagedMin is the smallest upload worth staging; smaller ones are one
	// cudaMemcpy.
	stagedMin = 4 << 20
)

type stager struct {
	bufs [stageBufs][]byte
	ev   [stageBufs]uintptr
}

var stage struct {
	mu     sync.Mutex
	s      *stager
	failed bool // pinned memory unavailable: use uploadPaged
}

// newStager allocates the staging buffers and their events.
func newStager() (*stager, error) {
	s := &stager{}
	for i := range s.bufs {
		b, err := cudart.MallocHostBytes(stagePiece)
		if err != nil {
			s.free()
			return nil, err
		}
		s.bufs[i] = b
		if s.ev[i], err = cudart.EventCreate(); err != nil {
			s.free()
			return nil, err
		}
	}
	return s, nil
}

func (s *stager) free() {
	for i := range s.bufs {
		if s.bufs[i] != nil {
			_ = cudart.FreeHostBytes(s.bufs[i])
		}
		if s.ev[i] != 0 {
			_ = cudart.EventDestroy(s.ev[i])
		}
	}
}

// uploadStaged copies data to dst through the pinned staging buffers on the
// current stream (so the copies order after work queued there, as a
// synchronous copy would) and waits for them. done is false when no
// pinned memory could be had (nothing was copied).
func uploadStaged(dst uintptr, data []byte) (done bool, err error) {
	stage.mu.Lock()
	defer stage.mu.Unlock()
	if stage.failed {
		return false, nil
	}
	if stage.s == nil {
		s, err := newStager()
		if err != nil {
			stage.failed = true
			return false, nil
		}
		stage.s = s
	}
	st := stage.s
	stream := cudart.Stream()
	k := 0
	for off := 0; off < len(data); off, k = off+stagePiece, k+1 {
		i := k % stageBufs
		if k >= stageBufs {
			// The buffer's previous copy must have run before it is refilled.
			if err = cudart.EventSynchronize(st.ev[i]); err != nil {
				break
			}
		}
		end := min(off+stagePiece, len(data))
		buf := st.bufs[i][:end-off]
		parallelCopy(buf, data[off:end])
		if err = cudart.MemcpyHtoDAsyncOn(dst+uintptr(off), uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)), stream); err != nil {
			break
		}
		if err = cudart.EventRecord(st.ev[i], stream); err != nil {
			break
		}
	}
	// Wait for the queued copies even after an error: the buffers are reused.
	if serr := cudart.StreamSynchronize(stream); err == nil {
		err = serr
	}
	return true, err
}

// parallelCopy is copy(dst, src) on up to stageCopiers goroutines.
func parallelCopy(dst, src []byte) {
	n := len(src)
	chunk := (n + stageCopiers - 1) / stageCopiers
	chunk = (chunk + 64<<10 - 1) &^ (64<<10 - 1)
	if chunk >= n {
		copy(dst, src)
		return
	}
	var wg sync.WaitGroup
	for off := 0; off < n; off += chunk {
		end := min(off+chunk, n)
		wg.Add(1)
		go func() {
			defer wg.Done()
			copy(dst[off:end], src[off:end])
		}()
	}
	wg.Wait()
}

// pinnedRange is one AllocPinnedHost allocation [lo, hi).
type pinnedRange struct{ lo, hi uintptr }

var pinnedSet struct {
	mu sync.RWMutex
	rs []pinnedRange // sorted by lo
}

// isPinned reports whether b lies inside one AllocPinnedHost allocation.
func isPinned(b []byte) bool {
	if len(b) == 0 {
		return false
	}
	lo := uintptr(unsafe.Pointer(&b[0]))
	hi := lo + uintptr(len(b))
	pinnedSet.mu.RLock()
	defer pinnedSet.mu.RUnlock()
	rs := pinnedSet.rs
	i := sort.Search(len(rs), func(i int) bool { return rs[i].lo > lo }) - 1
	return i >= 0 && hi <= rs[i].hi
}

// AllocPinnedHost allocates n bytes of page-locked host memory (a host
// cache of checkpoint bytes): UploadHtoD copies from it directly, at the
// bus's speed. free releases it; neither the slice nor tensors over it may
// be used afterwards.
func AllocPinnedHost(n int) (b []byte, free func(), err error) {
	if b, err = cudart.MallocHostBytes(n); err != nil || len(b) == 0 {
		return nil, nil, err
	}
	r := pinnedRange{uintptr(unsafe.Pointer(&b[0])), uintptr(unsafe.Pointer(&b[0])) + uintptr(n)}
	pinnedSet.mu.Lock()
	i := sort.Search(len(pinnedSet.rs), func(i int) bool { return pinnedSet.rs[i].lo > r.lo })
	pinnedSet.rs = append(pinnedSet.rs, pinnedRange{})
	copy(pinnedSet.rs[i+1:], pinnedSet.rs[i:])
	pinnedSet.rs[i] = r
	pinnedSet.mu.Unlock()
	var once sync.Once
	return b, func() {
		once.Do(func() {
			pinnedSet.mu.Lock()
			for j, x := range pinnedSet.rs {
				if x == r {
					pinnedSet.rs = append(pinnedSet.rs[:j], pinnedSet.rs[j+1:]...)
					break
				}
			}
			pinnedSet.mu.Unlock()
			_ = cudart.FreeHostBytes(b)
		})
	}, nil
}

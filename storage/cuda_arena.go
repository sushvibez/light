//go:build !nocuda && cgo

package storage

import (
	"runtime"
	"slices"
	"sync/atomic"
	"time"
)

// CUDAArena owns the device memory allocated while graphs are captured,
// cuDNN's workspaces included. A captured graph replays over its addresses, so
// none may go back to the shared pool while it lives. Within the capture they
// are reused as the pool's are (a graph replays its stream's order), so a
// graph holds about one pass's peak, not the sum of its buffers. Graphs that
// never run at the same time, and whose results are copied out before another
// runs, can share an arena: it then holds the largest one's peak.
//
// Buffers are cut from large segments and merged again when they die: unlike
// the pool's blocks, a convolution's workspace can become many activations.
type CUDAArena struct {
	segs  []*arenaSegment
	bytes int
	fresh int // handed out from fresh memory since the last collection
}

// arenaSegment is one block of the pool. It returns there once its arena is
// closed and its last buffer dropped.
type arenaSegment struct {
	arena *CUDAArena // nil: closed
	ord   int
	base  uintptr
	class int
	free  []arenaSpan // by address, never adjacent
	live  int         // buffers in use
}

type arenaSpan struct {
	ptr   uintptr
	bytes int
}

const (
	arenaAlign   = 512
	arenaSegMin  = 32 << 20
	arenaGCFresh = 64 << 20 // growth between collections, which return dead buffers
)

// openArena takes the allocations while a capture runs.
var openArena atomic.Pointer[CUDAArena]

// Open starts a capture: until Seal, all CUDA allocations are the arena's.
func (a *CUDAArena) Open() { openArena.Store(a) }

// Seal ends the arena's allocations. Its memory stays its own until Close.
func (a *CUDAArena) Seal() { openArena.CompareAndSwap(a, nil) }

// Bytes is the device memory the arena holds.
func (a *CUDAArena) Bytes() int { return a.bytes }

// Close returns the memory to the pool, that of tensors still in use once
// these are dropped. The graphs must have finished and be gone.
func (a *CUDAArena) Close() {
	a.Seal()
	p := cudaPool
	p.mu.Lock()
	var idle []*arenaSegment
	for _, s := range a.segs {
		s.arena = nil
		if s.live == 0 {
			idle = append(idle, s)
		}
	}
	a.segs, a.bytes, a.fresh = nil, 0, 0
	p.mu.Unlock()
	for _, s := range idle {
		p.release(s.ord, s.base, s.class)
	}
}

// take cuts bytes from the smallest free span that holds them. p.mu is held.
func (a *CUDAArena) take(ord, bytes int) uintptr {
	var seg *arenaSegment
	at, size := 0, 0
	for _, s := range a.segs {
		for i, f := range s.free {
			if s.ord == ord && f.bytes >= bytes && (seg == nil || f.bytes < size) {
				seg, at, size = s, i, f.bytes
			}
		}
	}
	if seg == nil {
		return 0
	}
	f := &seg.free[at]
	ptr := f.ptr
	f.ptr += uintptr(bytes)
	f.bytes -= bytes
	if f.bytes == 0 {
		seg.free = slices.Delete(seg.free, at, at+1)
	}
	seg.live++
	cudaPool.arenas[ptr] = seg
	return ptr
}

// put takes a buffer back, merged with its free neighbours. p.mu is held.
func (s *arenaSegment) put(ptr uintptr, bytes int) {
	s.live--
	i, _ := slices.BinarySearchFunc(s.free, ptr, func(f arenaSpan, p uintptr) int {
		if f.ptr < p {
			return -1
		}
		return 1
	})
	s.free = slices.Insert(s.free, i, arenaSpan{ptr, bytes})
	if i+1 < len(s.free) && ptr+uintptr(bytes) == s.free[i+1].ptr {
		s.free[i].bytes += s.free[i+1].bytes
		s.free = slices.Delete(s.free, i+1, i+2)
	}
	if i > 0 && s.free[i-1].ptr+uintptr(s.free[i-1].bytes) == ptr {
		s.free[i-1].bytes += s.free[i].bytes
		s.free = slices.Delete(s.free, i, i+1)
	}
}

// alloc is cudaCachingPool.alloc for an open arena.
func (a *CUDAArena) alloc(ord, bytes int) (uintptr, int, error) {
	p := cudaPool
	bytes = (bytes + arenaAlign - 1) &^ (arenaAlign - 1)
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.arenas == nil {
		p.arenas = map[uintptr]*arenaSegment{}
	}
	if ptr := a.take(ord, bytes); ptr != 0 {
		return ptr, bytes, nil
	}
	if a.fresh+bytes > arenaGCFresh {
		// The dead tensors' cleanups run on their own goroutine.
		a.fresh = 0
		for range 2 {
			p.mu.Unlock()
			runtime.GC()
			time.Sleep(5 * time.Millisecond)
			p.mu.Lock()
			if ptr := a.take(ord, bytes); ptr != 0 {
				return ptr, bytes, nil
			}
		}
	}
	p.mu.Unlock()
	base, class, err := p.allocShared(ord, max(bytes, arenaSegMin))
	p.mu.Lock()
	if err != nil {
		return 0, 0, err
	}
	a.segs = append(a.segs, &arenaSegment{arena: a, ord: ord, base: base, class: class, free: []arenaSpan{{base, class}}})
	a.bytes += class
	a.fresh += class
	return a.take(ord, bytes), bytes, nil
}

//go:build !nocuda && cgo

package storage

import (
	"math/rand/v2"
	"testing"
)

// TestArenaSpans cuts and returns random buffers of a pretend segment: they
// never overlap, and once all are back the segment is one span again.
func TestArenaSpans(t *testing.T) {
	const base, size = uintptr(1 << 30), 1 << 20
	a := &CUDAArena{}
	s := &arenaSegment{arena: a, base: base, class: size, free: []arenaSpan{{base, size}}}
	a.segs = []*arenaSegment{s}
	p := cudaPool
	p.mu.Lock()
	defer p.mu.Unlock()
	saved := p.arenas
	p.arenas = map[uintptr]*arenaSegment{}
	defer func() { p.arenas = saved }()
	rng := rand.New(rand.NewPCG(1, 2))
	live := map[uintptr]int{}
	used, refused := 0, 0
	for range 20000 {
		if rng.IntN(2) == 0 {
			n := (1 + rng.IntN(200)) * arenaAlign
			ptr := a.take(0, n)
			if ptr == 0 {
				refused++
				continue
			}
			if ptr < base || ptr+uintptr(n) > base+size {
				t.Fatalf("buffer [%d, +%d) outside the segment", ptr-base, n)
			}
			for q, m := range live {
				if ptr < q+uintptr(m) && q < ptr+uintptr(n) {
					t.Fatalf("buffers overlap: %d +%d and %d +%d", ptr-base, n, q-base, m)
				}
			}
			live[ptr] = n
			used += n
		} else {
			for q, m := range live {
				delete(live, q)
				delete(p.arenas, q)
				s.put(q, m)
				used -= m
				break
			}
		}
		free := 0
		for _, f := range s.free {
			free += f.bytes
		}
		if free+used != size || s.live != len(live) {
			t.Fatalf("%d free and %d used of %d, %d live of %d", free, used, size, s.live, len(live))
		}
	}
	for q, m := range live {
		delete(p.arenas, q)
		s.put(q, m)
	}
	if refused == 0 || len(s.free) != 1 || s.free[0] != (arenaSpan{base, size}) || len(p.arenas) != 0 {
		t.Fatalf("%d refused; left %v", refused, s.free)
	}
}

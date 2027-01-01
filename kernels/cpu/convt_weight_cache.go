package cpu

import (
	"hash/maphash"
	"slices"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/internal/parallel"
)

// convTCacheBytes bounds the transposed conv-transpose weights kept
// between calls; the oldest entries go first (kyutai/mimi's decoder keeps about
// 41 MB of them, in F32).
const convTCacheBytes = 128 << 20

// convTEntry is one cached weight: wt holds, group after group, the
// (ncol, CinG) transpose of the weight's (CinG, ncol) block, made from a
// weight whose chunks hashed to sums. Never changed once published.
type convTEntry struct {
	ptr                uintptr // not a pointer: the cache keeps no weight alive
	CinG, ncol, groups int
	sums               []uint64
	wt                 []float32
}

type convTCacheT struct {
	mu      sync.Mutex
	entries []*convTEntry
	bytes   int
}

var (
	convTCache convTCacheT
	convTSeed  = maphash.MakeSeed()
)

// convTransposedWeight returns the per-group transposes convTranspose1dF32
// multiplies by, from a cache when the same weight comes again (a codec
// decoder runs the same conv-transpose layers call after call). An entry
// is found by the weight's address and shape and used only if every
// 256 KB chunk of the weight still hashes (maphash, a per-process random
// seed, 64 bits a chunk) to what it did when the entry was made, so a
// weight written in place, or a new one at a reused address, is
// transposed afresh (a stale reuse needs every changed chunk to collide:
// odds about 2^-64). Hashing reads the weight once, sequentially, where
// the tiled transpose read and wrote it. Nothing depends on tensor version
// counters, which direct writes to storage bytes do not bump.
func convTransposedWeight(wS []float32, CinG, ncol, groups int) []float32 {
	n := groups * CinG * ncol
	w := wS[:n]
	if 4*n > convTCacheBytes/2 {
		return transposeConvTWeight(w, CinG, ncol, groups)
	}
	key := uintptr(unsafe.Pointer(&w[0]))
	find := func() *convTEntry {
		for _, e := range convTCache.entries {
			if e.ptr == key && e.CinG == CinG && e.ncol == ncol && e.groups == groups {
				return e
			}
		}
		return nil
	}
	sums := chunkSumsF32(w)
	convTCache.mu.Lock()
	e := find()
	convTCache.mu.Unlock()
	if e != nil && slices.Equal(e.sums, sums) {
		return e.wt
	}
	e = &convTEntry{ptr: key, CinG: CinG, ncol: ncol, groups: groups, sums: sums,
		wt: transposeConvTWeight(w, CinG, ncol, groups)}
	convTCache.mu.Lock()
	defer convTCache.mu.Unlock()
	if old := find(); old != nil {
		convTCache.removeLocked(old)
	}
	convTCache.entries = append(convTCache.entries, e)
	convTCache.bytes += 4 * n
	for convTCache.bytes > convTCacheBytes {
		convTCache.removeLocked(convTCache.entries[0])
	}
	return e.wt
}

func transposeConvTWeight(w []float32, CinG, ncol, groups int) []float32 {
	wt := make([]float32, len(w))
	for g := range groups {
		o := g * CinG * ncol
		transposeF32(wt[o:o+CinG*ncol], w[o:o+CinG*ncol], CinG, ncol)
	}
	return wt
}

func (c *convTCacheT) removeLocked(e *convTEntry) {
	for i, x := range c.entries {
		if x == e {
			c.entries = append(c.entries[:i], c.entries[i+1:]...)
			c.bytes -= 4 * len(e.wt)
			return
		}
	}
}

// chunkSumsF32 hashes w's bits (NaN payloads and signed zeros included)
// in 256 KB chunks, chunks in parallel.
func chunkSumsF32(w []float32) []uint64 {
	if len(w) == 0 {
		return nil
	}
	b := unsafe.Slice((*byte)(unsafe.Pointer(&w[0])), 4*len(w))
	const chunk = 1 << 18
	sums := make([]uint64, (len(b)+chunk-1)/chunk)
	parallel.For(len(sums), 1, func(lo, hi int) {
		for c := lo; c < hi; c++ {
			sums[c] = maphash.Bytes(convTSeed, b[c*chunk:min(len(b), (c+1)*chunk)])
		}
	})
	return sums
}

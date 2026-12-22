//go:build !nocuda && cgo

package storage

import (
	"os"
	"runtime"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
)

// NewCUDAFromPointer installs a CUDA-backed Storage wrapping an existing
// device pointer. The release fn is called when refcount reaches zero (and
// is responsible for cudaFree).
func NewCUDAFromPointer(dev device.Device, dt dtype.DType, nelems int, bytes int, ptr uintptr, release func()) *Storage {
	return &Storage{
		device:  dev,
		dtype:   dt,
		nelems:  nelems,
		bytes:   bytes,
		cudaPtr: ptr,
		release: release,
	}
}

// NewCUDA allocates a device buffer for nelems elements of dtype dt on the
// given CUDA device. The release callback (invoked when refcount reaches
// zero) re-selects the right device and calls cudaFree.
func NewCUDA(dev device.Device, dt dtype.DType, nelems int) (*Storage, error) {
	return newCUDA(dev, dt, nelems, true)
}

// NewCUDAUninit allocates device memory without zeroing it, for op outputs
// that every kernel writes completely. On a decode step of a small model the
// cudaMemset of each fresh output was the single largest group of driver
// calls (454 of ~1100 per token on Llama-3.2-1B), each a tiny kernel of its
// own.
func NewCUDAUninit(dev device.Device, dt dtype.DType, nelems int) (*Storage, error) {
	return newCUDA(dev, dt, nelems, false)
}

func newCUDA(dev device.Device, dt dtype.DType, nelems int, zero bool) (*Storage, error) {
	if dev.Kind() != device.KindCUDA {
		panic("storage.NewCUDA: device is not CUDA")
	}
	bytes := dt.ByteSize(nelems)
	ord := dev.Ordinal()
	if err := cudart.SetDevice(ord); err != nil {
		return nil, err
	}
	ptr, class, err := cudaPool.alloc(ord, bytes)
	if err != nil {
		return nil, err
	}
	// Zero-initialize to match NewCPU semantics.
	if zero && bytes > 0 {
		if err := cudart.Memset(ptr, 0, uintptr(bytes)); err != nil {
			cudaPool.release(ord, ptr, class)
			return nil, err
		}
	}
	st := NewCUDAFromPointer(dev, dt, nelems, bytes, ptr, func() {
		// Re-select the device because the cleanup may fire on a different
		// goroutine. Ignore errors — best-effort release.
		_ = cudart.SetDevice(ord)
		cudaPool.release(ord, ptr, class)
	})
	if obs := allocObserver.Load(); obs != nil {
		(*obs)(st)
	}
	return st, nil
}

// allocObserver, when set, sees every CUDA storage as it is allocated. A
// decode-graph capture installs one to retain the step's transients: the
// captured graph refers to their addresses, so they must outlive it.
var allocObserver atomic.Pointer[func(*Storage)]

// SetCUDAAllocObserver installs fn (nil removes it) and returns the
// previous observer.
func SetCUDAAllocObserver(fn func(*Storage)) func(*Storage) {
	var prev *func(*Storage)
	if fn == nil {
		prev = allocObserver.Swap(nil)
	} else {
		prev = allocObserver.Swap(&fn)
	}
	if prev == nil {
		return nil
	}
	return *prev
}

func init() {
	cudart.OOMHook = func() {
		for range 2 {
			runtime.GC()
			time.Sleep(30 * time.Millisecond) // the storage cleanups run on their own goroutine
		}
		cudaPool.Drain()
	}
	// cuDNN workspaces come from the pool and go straight back to it.
	cudart.ScratchAlloc = func(ord int, bytes uintptr) (uintptr, func(), error) {
		ptr, class, err := cudaPool.alloc(ord, int(bytes))
		if err != nil {
			return 0, nil, err
		}
		return ptr, func() {
			cudaPool.release(ord, ptr, class)
			cudaPool.handed.Add(-int64(class)) // back already: not garbage for a collection to return
		}, nil
	}
}

// cudaPool is a caching device allocator. cudaMalloc is slow and cudaFree
// synchronises the whole device, and inference allocates thousands of
// short-lived buffers per step, so freed blocks are kept per size class and
// reused; the cache is capped and the oldest blocks are freed beyond it.
// Reuse is safe with asynchronous kernels because everything runs on one
// stream in order: whatever still reads a block was queued before the
// kernel that will overwrite it.
var cudaPool = &cudaCachingPool{free: map[poolKey][]uintptr{}}

type poolKey struct {
	ord   int
	class int
}

type cudaCachingPool struct {
	mu     sync.Mutex
	free   map[poolKey][]uintptr
	cached int // bytes held in free lists
	order  []poolKey
	arenas map[uintptr]*arenaSegment // captured graphs' buffers
	fresh  atomic.Int64              // bytes of cudaMalloc since the last forced GC
	handed atomic.Int64              // bytes handed out (cache hits too) since the last forced GC
}

// PoolCapBytes is the most device memory the allocator keeps cached; 0
// (the default) means a quarter of the device's memory, at least
// poolCapMin. Past the cap every release is a cudaFree, which waits for the
// device: a fixed 2 GB cap evicted ~860 blocks per Z-Image 1024² step on
// the L4 (each step cycles tens of GB of activations through the pool) and
// left the GPU idle about a third of the time. A cudaMalloc that fails
// frees cached blocks (the oldest, then all) before retrying, so cached
// blocks never starve a load. LIGHT_CUDA_POOL_CAP_GB sets it from the
// environment (a 480x832 Wan VAE decode with BF16 convolutions is ~8%
// faster at 10-14 GB on the L4; F32 is compute bound either way).
var PoolCapBytes = 0

const poolCapMin = 2 << 30

var autoPoolCap = sync.OnceValue(func() int {
	if gb, err := strconv.ParseFloat(os.Getenv("LIGHT_CUDA_POOL_CAP_GB"), 64); err == nil && gb > 0 {
		return int(gb * (1 << 30))
	}
	_, total, err := cudart.MemInfo()
	if err != nil || int(total)/4 < poolCapMin {
		return poolCapMin
	}
	return int(total) / 4
})

// poolCap is the cache cap in force.
func poolCap() int {
	if PoolCapBytes > 0 {
		return PoolCapBytes
	}
	return autoPoolCap()
}

// FreshBytesPerGC is how much device memory may be cudaMalloc'd between
// forced garbage collections (0 disables them, including the one after
// every half pool cap handed out); see cudaCachingPool.alloc.
var FreshBytesPerGC int64 = 1 << 30

// sizeClass rounds a byte count to its class: 512-byte steps below 1 MB,
// 1 MB steps above, so nearly-equal activations share blocks.
func sizeClass(bytes int) int {
	if bytes < 1<<20 {
		return (bytes + 511) &^ 511
	}
	return (bytes + (1<<20 - 1)) &^ (1<<20 - 1)
}

func (p *cudaCachingPool) alloc(ord, bytes int) (uintptr, int, error) {
	if bytes == 0 {
		return 0, 0, nil
	}
	if a := openArena.Load(); a != nil {
		return a.alloc(ord, bytes)
	}
	return p.allocShared(ord, bytes)
}

func (p *cudaCachingPool) allocShared(ord, bytes int) (uintptr, int, error) {
	class := sizeClass(bytes)
	key := poolKey{ord, class}
	// Dead tensors come back only through GC cleanups. Collecting after every
	// half cap handed out returns them while the cache still has room for
	// them: waiting for misses instead (FreshBytesPerGC alone) lets a
	// step drain the whole cache, malloc more, then get it all back at once,
	// past the cap, as cudaFree evictions every cycle.
	if FreshBytesPerGC > 0 && p.handed.Add(int64(class)) >= int64(poolCap()/2) {
		p.handed.Store(0)
		p.fresh.Store(0)
		forcedGC()
	}
	p.mu.Lock()
	if l := p.free[key]; len(l) > 0 {
		ptr := l[len(l)-1]
		p.free[key] = l[:len(l)-1]
		p.cached -= class
		p.mu.Unlock()
		return ptr, class, nil
	}
	// No block of this class is back yet (dead tensors return only at a
	// GC): take the smallest cached block of up to twice the size rather
	// than malloc one, which would later overflow the cap and be evicted
	// (a cudaFree, which waits for the device). The block keeps its class.
	if class >= 1<<20 {
		best := 0
		for k, l := range p.free {
			if k.ord == ord && len(l) > 0 && k.class > class && k.class <= 2*class && (best == 0 || k.class < best) {
				best = k.class
			}
		}
		if best > 0 {
			bk := poolKey{ord, best}
			l := p.free[bk]
			ptr := l[len(l)-1]
			p.free[bk] = l[:len(l)-1]
			p.cached -= best
			p.mu.Unlock()
			poolStats.bestFits.Add(1)
			return ptr, best, nil
		}
	}
	p.mu.Unlock()
	// Fresh device memory. Buffers come back to the pool only through GC
	// cleanups, and a long prefill allocates gigabytes of short-lived
	// activations without growing the Go heap enough to trigger one, so
	// every FreshBytesPerGC of misses forces a collection: it bounds the
	// peak at roughly the live set plus that budget (a 543-token Ministral
	// prefill held 5 GB of dead activations otherwise).
	if FreshBytesPerGC > 0 && p.fresh.Add(int64(class)) >= FreshBytesPerGC {
		p.fresh.Store(0)
		p.handed.Store(0)
		forcedGC()
	}
	tm := time.Now()
	ptr, err := cudart.Malloc(uintptr(class))
	poolStats.mallocs.Add(1)
	poolStats.mallocNanos.Add(int64(time.Since(tm)))
	// Out of memory: first free the queued evictions and the oldest cached
	// blocks, about twice the request (dropping the whole cache made a
	// working set that nearly fills the device re-malloc everything); then
	// drop the cache and retry; then collect, since the device blocks of
	// dead tensors are freed only by GC cleanups (which run on their own
	// goroutine, hence the short waits) and the GC cannot see device memory
	// pressure.
	if err != nil {
		poolStats.oomRetries.Add(1)
		flushEvictions()
		p.trim(ord, 2*class)
		ptr, err = cudart.Malloc(uintptr(class))
	}
	for attempt := 0; err != nil && attempt < 4; attempt++ {
		poolStats.oomRetries.Add(1)
		if attempt > 0 {
			runtime.GC()
			time.Sleep(time.Duration(10<<attempt) * time.Millisecond)
		}
		p.Drain()
		ptr, err = cudart.Malloc(uintptr(class))
	}
	return ptr, class, err
}

func (p *cudaCachingPool) release(ord int, ptr uintptr, class int) {
	if ptr == 0 {
		return
	}
	p.mu.Lock()
	if s := p.arenas[ptr]; s != nil {
		delete(p.arenas, ptr)
		s.put(ptr, class)
		done := s.arena == nil && s.live == 0
		p.mu.Unlock()
		if done {
			p.release(s.ord, s.base, s.class)
		}
		return
	}
	key := poolKey{ord, class}
	p.free[key] = append(p.free[key], ptr)
	p.order = append(p.order, key)
	p.cached += class
	var evict []uintptr
	limit := poolCap()
	for p.cached > limit && len(p.order) > 0 {
		k := p.order[0]
		p.order = p.order[1:]
		l := p.free[k]
		if len(l) == 0 {
			continue
		}
		evict = append(evict, l[0])
		p.free[k] = l[1:]
		p.cached -= k.class
	}
	p.mu.Unlock()
	if len(evict) > 0 {
		queueEvictions(evict)
	}
}

// Evicted blocks are freed on their own goroutine. A cudaFree waits for
// the device, and release runs on the GC's cleanup goroutine: freeing
// there held up every other dead tensor's return to the cache behind ~30 ms
// waits, so allocations missed, malloc'd afresh and overflowed the cap
// again (hundreds of evictions per Z-Image step).
var evictQ struct {
	mu      sync.Mutex
	pending []uintptr
	wake    chan struct{}
	once    sync.Once
}

func queueEvictions(ptrs []uintptr) {
	evictQ.once.Do(func() {
		evictQ.wake = make(chan struct{}, 1)
		go func() {
			for range evictQ.wake {
				flushEvictions()
			}
		}()
	})
	evictQ.mu.Lock()
	evictQ.pending = append(evictQ.pending, ptrs...)
	evictQ.mu.Unlock()
	select {
	case evictQ.wake <- struct{}{}:
	default:
	}
}

// flushEvictions frees the queued evictions now.
func flushEvictions() {
	evictQ.mu.Lock()
	ptrs := evictQ.pending
	evictQ.pending = nil
	evictQ.mu.Unlock()
	if len(ptrs) == 0 {
		return
	}
	t0 := time.Now()
	for _, e := range ptrs {
		_ = cudart.Free(e)
	}
	poolStats.evictions.Add(int64(len(ptrs)))
	poolStats.evictNanos.Add(int64(time.Since(t0)))
}

// trim frees cached blocks of device ord, oldest first, until at least
// bytes are freed or none are left.
func (p *cudaCachingPool) trim(ord, bytes int) {
	var free []uintptr
	p.mu.Lock()
	got := 0
	keep := p.order[:0:0]
	i := 0
	for ; i < len(p.order) && got < bytes; i++ {
		k := p.order[i]
		l := p.free[k]
		if k.ord != ord {
			keep = append(keep, k)
			continue
		}
		if len(l) == 0 {
			continue
		}
		free = append(free, l[0])
		p.free[k] = l[1:]
		p.cached -= k.class
		got += k.class
	}
	p.order = append(keep, p.order[i:]...)
	p.mu.Unlock()
	for _, e := range free {
		_ = cudart.Free(e)
	}
	poolStats.evictions.Add(int64(len(free)))
}

// Drain returns every cached block to the driver (used when a model is
// unloaded or an allocation fails).
func (p *cudaCachingPool) Drain() {
	p.mu.Lock()
	var all []uintptr
	for k, l := range p.free {
		all = append(all, l...)
		delete(p.free, k)
	}
	p.order = nil
	p.cached = 0
	p.mu.Unlock()
	for _, e := range all {
		_ = cudart.Free(e)
	}
	flushEvictions() // blocks still queued for the eviction goroutine
}

// poolStats counts the caching allocator's slow paths (CUDAPoolStats).
var poolStats struct {
	forcedGCs, oomRetries, evictions, bestFits atomic.Int64
	gcNanos, evictNanos                        atomic.Int64
	mallocs, mallocNanos                       atomic.Int64
}

// forcedGC is the allocator's collection, timed.
func forcedGC() {
	t0 := time.Now()
	runtime.GC()
	poolStats.forcedGCs.Add(1)
	poolStats.gcNanos.Add(int64(time.Since(t0)))
}

// CUDAPoolStats reports the caching allocator's slow paths since the
// process started: forced collections, retries of a failed cudaMalloc
// (each drains the cache; later ones also collect and wait), blocks
// evicted past the cap (a cudaFree each), misses served by a larger cached
// block, with the wall time of the forced collections and of the
// evictions' cudaFree calls. Evictions are freed on their own goroutine
// and each cudaFree waits for the device's queued work, so EvictTime
// mostly overlaps GPU work rather than stalling it (a 480x832x17 Wan VAE
// decode at F32 logs ~12.5 s of it in 14.5 s, 89% of which the GPU was
// busy computing; with no evictions at all the decode took as long).
func CUDAPoolStats() PoolStats {
	return PoolStats{
		ForcedGCs: poolStats.forcedGCs.Load(), OOMRetries: poolStats.oomRetries.Load(), Evictions: poolStats.evictions.Load(),
		BestFits: poolStats.bestFits.Load(), Mallocs: poolStats.mallocs.Load(), MallocTime: time.Duration(poolStats.mallocNanos.Load()),
		GCTime: time.Duration(poolStats.gcNanos.Load()), EvictTime: time.Duration(poolStats.evictNanos.Load()),
	}
}

// DrainCUDAPool frees the allocator's cached device blocks.
func DrainCUDAPool() { cudaPool.Drain() }

// CUDAPoolCachedBytes is the device memory the allocator holds in its free
// lists (reusable by any allocation, and freed before a cudaMalloc fails).
func CUDAPoolCachedBytes() int64 {
	cudaPool.mu.Lock()
	defer cudaPool.mu.Unlock()
	return int64(cudaPool.cached)
}

// CUDAPtr returns the device pointer stored alongside this Storage. Panics
// if the storage is not CUDA-backed.
func (s *Storage) CUDAPtr() uintptr {
	if s.device.Kind() != device.KindCUDA {
		panic("storage.CUDAPtr: not a CUDA storage")
	}
	return s.cudaPtr
}

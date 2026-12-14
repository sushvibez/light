package cudart

import (
	"sync"
	"sync/atomic"
)

// Counters are process-wide tallies of the driver / runtime calls Light makes,
// for finding launch-bound hot paths (one decode step of a small model is a
// few thousand launches). They are always on: one atomic add per call.
type Counters struct {
	Launches      uint64 // cuLaunchKernel
	Gemms         uint64 // cuBLAS / cuBLASLt GEMMs
	Mallocs       uint64 // cudaMalloc (misses of the caching allocator)
	Frees         uint64 // cudaFree
	HtoD          uint64 // host → device copies (sync + async)
	DtoH          uint64 // device → host copies (each one syncs)
	DtoD          uint64 // device → device copies
	Memsets       uint64
	Syncs         uint64 // cudaDeviceSynchronize
	CastCopies    uint64 // same-dtype casts served by a DtoD copy
	GraphLaunches uint64 // cudaGraphLaunch
	Dependent     uint64 // the launches that need not wait for the one before
}

var counters Counters

func tally(p *uint64) { atomic.AddUint64(p, 1) }

// ReadCounters returns a snapshot of the tallies.
func ReadCounters() Counters {
	return Counters{
		Launches:      atomic.LoadUint64(&counters.Launches),
		Gemms:         atomic.LoadUint64(&counters.Gemms),
		Mallocs:       atomic.LoadUint64(&counters.Mallocs),
		Frees:         atomic.LoadUint64(&counters.Frees),
		HtoD:          atomic.LoadUint64(&counters.HtoD),
		DtoH:          atomic.LoadUint64(&counters.DtoH),
		DtoD:          atomic.LoadUint64(&counters.DtoD),
		Memsets:       atomic.LoadUint64(&counters.Memsets),
		Syncs:         atomic.LoadUint64(&counters.Syncs),
		CastCopies:    atomic.LoadUint64(&counters.CastCopies),
		GraphLaunches: atomic.LoadUint64(&counters.GraphLaunches),
		Dependent:     atomic.LoadUint64(&counters.Dependent),
	}
}

// Sub returns c − o field by field.
func (c Counters) Sub(o Counters) Counters {
	return Counters{
		Launches: c.Launches - o.Launches, Gemms: c.Gemms - o.Gemms,
		Mallocs: c.Mallocs - o.Mallocs, Frees: c.Frees - o.Frees,
		HtoD: c.HtoD - o.HtoD, DtoH: c.DtoH - o.DtoH, DtoD: c.DtoD - o.DtoD,
		Memsets: c.Memsets - o.Memsets, Syncs: c.Syncs - o.Syncs, CastCopies: c.CastCopies - o.CastCopies,
		GraphLaunches: c.GraphLaunches - o.GraphLaunches, Dependent: c.Dependent - o.Dependent,
	}
}

// TallyCastCopy records a same-dtype cast served by a device copy.
func TallyCastCopy() { tally(&counters.CastCopies) }

// events counts event records and the starts and ends of captures: work on
// the stream that the tallies leave out.
var events uint64

// lastDependent is what the tallies were after the latest dependent launch.
var lastDependent struct {
	sync.Mutex
	set bool
	c   Counters
	ev  uint64
}

// queued is the tallies of the work that goes on a stream.
func queued() Counters {
	c := ReadCounters()
	c.Mallocs, c.Frees, c.Syncs, c.CastCopies, c.Dependent = 0, 0, 0, 0, 0
	return c
}

// streamUntouched reports whether the latest work queued was a dependent
// launch.
func streamUntouched() bool {
	lastDependent.Lock()
	defer lastDependent.Unlock()
	return lastDependent.set && lastDependent.c == queued() && lastDependent.ev == atomic.LoadUint64(&events)
}

func markDependent() {
	lastDependent.Lock()
	lastDependent.set, lastDependent.c, lastDependent.ev = true, queued(), atomic.LoadUint64(&events)
	lastDependent.Unlock()
}

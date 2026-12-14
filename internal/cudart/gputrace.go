//go:build !nocuda && cgo

package cudart

/*
#include <cuda_runtime.h>
*/
import "C"

import (
	"fmt"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"
)

// GPU-time attribution: with StartGPUTrace on, every kernel launch and GEMM
// is bracketed by a pair of events on the current stream. Recorded during
// stream capture the pairs become event nodes of the graph, so after a
// replay StopGPUTrace reads the time each node took inside the graph
// (its kernel plus the gap before it), which no host-side timer sees.
var (
	gpuTracing atomic.Bool
	gpuMu      sync.Mutex
	gpuSpans   []gpuSpan
)

type gpuSpan struct {
	name string
	a, b C.cudaEvent_t
}

// GPUTime is one kernel's share of a traced run.
type GPUTime struct {
	Count  int
	Micros float64
}

// StartGPUTrace begins bracketing launches with events.
func StartGPUTrace() {
	gpuMu.Lock()
	gpuSpans = nil
	gpuMu.Unlock()
	gpuTracing.Store(true)
}

// StopGPUTrace waits for the device, reads every span and returns the
// time per kernel name. Spans recorded under capture reflect the last
// replay of the graph.
func StopGPUTrace() (map[string]GPUTime, error) {
	gpuTracing.Store(false)
	if err := DeviceSynchronize(); err != nil {
		return nil, err
	}
	gpuMu.Lock()
	spans := gpuSpans
	gpuSpans = nil
	gpuMu.Unlock()
	out := map[string]GPUTime{}
	for _, s := range spans {
		var ms C.float
		rc := C.cudaEventElapsedTime(&ms, s.a, s.b)
		C.cudaEventDestroy(s.a)
		C.cudaEventDestroy(s.b)
		if rc != C.cudaSuccess {
			C.cudaGetLastError()
			continue
		}
		t := out[s.name]
		t.Count++
		t.Micros += float64(ms) * 1000
		out[s.name] = t
	}
	return out, nil
}

// recordEvent records ev on the current stream. Under stream capture it is an
// event node of the graph, which a replay records: a plain cudaEventRecord
// there only orders the capture's streams, and the event is never recorded.
func recordEvent(ev C.cudaEvent_t) {
	tally(&events)
	s := C.cudaStream_t(unsafe.Pointer(current.Load()))
	if capturing.Load() {
		C.cudaEventRecordWithFlags(ev, s, C.cudaEventRecordExternal)
		return
	}
	C.cudaEventRecord(ev, s)
}

// gpuSpanBegin records the opening event of a span on the current stream
// (nil when not tracing).
func gpuSpanBegin(name string) *gpuSpan {
	if !gpuTracing.Load() {
		return nil
	}
	s := &gpuSpan{name: name}
	if C.cudaEventCreate(&s.a) != C.cudaSuccess || C.cudaEventCreate(&s.b) != C.cudaSuccess {
		return nil
	}
	recordEvent(s.a)
	return s
}

func (s *gpuSpan) end() {
	if s == nil {
		return
	}
	recordEvent(s.b)
	gpuMu.Lock()
	gpuSpans = append(gpuSpans, *s)
	gpuMu.Unlock()
}

// GPUTraceTop formats the n largest entries by total time.
func GPUTraceTop(t map[string]GPUTime, n int) string {
	type kv struct {
		k string
		v GPUTime
	}
	var all []kv
	total := 0.0
	for k, v := range t {
		all = append(all, kv{k, v})
		total += v.Micros
	}
	sort.Slice(all, func(i, j int) bool { return all[i].v.Micros > all[j].v.Micros })
	var sb strings.Builder
	fmt.Fprintf(&sb, "\n        %6s %6s %8s %8s  %s", "pct", "count", "avg µs", "total µs", "kernel")
	for i, e := range all {
		if i == n {
			break
		}
		fmt.Fprintf(&sb, "\n        %5.1f%% %6d %8.1f %8.0f  %s", 100*e.v.Micros/total, e.v.Count, e.v.Micros/float64(e.v.Count), e.v.Micros, e.k)
	}
	fmt.Fprintf(&sb, "\n        total %.0f µs over %d spans", total, len(gpuSpansCount(t)))
	return sb.String()
}

func gpuSpansCount(t map[string]GPUTime) []int {
	n := 0
	for _, v := range t {
		n += v.Count
	}
	return make([]int, n)
}

// Regions: the GPU time of named parts of a model's step (a layer's mixer,
// its MoE, the LM head), whatever kernels they launch. GPURegion brackets a
// part with a pair of events while recording is on; under stream capture the
// events become nodes of the graph, read after a replay. A region's time is
// from its first event to its second: its kernels and the gaps between them
// (in an eager step, the host's launch time where the GPU waits for it).
var (
	regionRec   atomic.Bool
	regionMu    sync.Mutex
	regionSpans []regionSpan
)

type regionSpan struct {
	gpuSpan
	launches uint64
}

// RegionTime is one region's share of a traced step: how often it ran, its
// GPU time and the kernels and GEMMs it launched (counted on the host, so a
// captured step's at the capture).
type RegionTime struct {
	Count, Launches int
	Micros          float64
}

// StartGPURegions drops the spans of an earlier trace and starts recording.
func StartGPURegions() {
	regionMu.Lock()
	for _, s := range regionSpans {
		C.cudaEventDestroy(s.a)
		C.cudaEventDestroy(s.b)
	}
	regionSpans = nil
	regionMu.Unlock()
	regionRec.Store(true)
}

// PauseGPURegions stops recording and keeps the spans recorded so far (a
// captured graph replays into them).
func PauseGPURegions() { regionRec.Store(false) }

// GPURegion opens a region on the current stream and returns the function
// that closes it (a no-op when not recording).
func GPURegion(name string) func() {
	if !regionRec.Load() {
		return func() {}
	}
	s := regionSpan{gpuSpan: gpuSpan{name: name}}
	if C.cudaEventCreate(&s.a) != C.cudaSuccess || C.cudaEventCreate(&s.b) != C.cudaSuccess {
		return func() {}
	}
	n0 := atomic.LoadUint64(&counters.Launches) + atomic.LoadUint64(&counters.Gemms)
	recordEvent(s.a)
	return func() {
		recordEvent(s.b)
		s.launches = atomic.LoadUint64(&counters.Launches) + atomic.LoadUint64(&counters.Gemms) - n0
		regionMu.Lock()
		regionSpans = append(regionSpans, s)
		regionMu.Unlock()
	}
}

// StopGPURegions stops recording, waits for the device and returns the time
// per region name. The events are destroyed: a graph captured with them must
// not be launched again.
func StopGPURegions() (map[string]RegionTime, error) {
	regionRec.Store(false)
	if err := DeviceSynchronize(); err != nil {
		return nil, err
	}
	regionMu.Lock()
	spans := regionSpans
	regionSpans = nil
	regionMu.Unlock()
	out := map[string]RegionTime{}
	for _, s := range spans {
		var ms C.float
		rc := C.cudaEventElapsedTime(&ms, s.a, s.b)
		C.cudaEventDestroy(s.a)
		C.cudaEventDestroy(s.b)
		if rc != C.cudaSuccess {
			C.cudaGetLastError()
			continue
		}
		t := out[s.name]
		t.Count++
		t.Launches += int(s.launches)
		t.Micros += float64(ms) * 1000
		out[s.name] = t
	}
	return out, nil
}

package models

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// streamReader feeds a streamed model's blocks from its checkpoint files
// with large positioned reads (safetensors.RangeReader) into reusable host
// buffers (pinned on CUDA, so the upload is one copy at the bus's speed),
// reading the next blocks ahead on the disk side while the current ones
// upload and run. Without it a streamed block is built over the mapped
// file and its pages are faulted in by the upload itself. The bytes are
// the same either way.
//
// LIGHT_STREAM_READ picks the reader: off (or mmap) keeps the mapped
// pages; buffered reads through the page cache; direct keeps the bytes out
// of it (Linux O_DIRECT, else pages dropped after each read); auto (the
// default) is direct when the streamed bytes take more than half the free
// host memory (the cache would evict what comes after, or itself),
// buffered when they do not, and
// off on the CPU (the mapped pages need no upload). LIGHT_STREAM_READ_AHEAD
// is the blocks read ahead (default 2), LIGHT_STREAM_READERS the parallel
// reads (default 4), LIGHT_STREAM_READ_LOG=1 prints each pass's reads.
type streamReader struct {
	rd      *safetensors.RangeReader
	batches map[int]*safetensors.Batch
	order   []int       // blocks in the order each pass uses them
	pos     map[int]int // index in order
	ahead   int
	maxBufs int
	recycle bool // reuse buffers (the blocks copy their weights off them)
	once    bool // passes do not follow each other: no read-ahead wraps past the last block
	pinned  bool
	log     bool

	mu    sync.Mutex
	cond  *sync.Cond
	jobs  map[int]*streamRead
	free  []*hostBuf
	nbufs int
	wait  time.Duration // time take waited for reads this pass
	last  [2]int64      // Stats at the pass start
}

type hostBuf struct {
	b       []byte
	release func()
}

type streamRead struct {
	done chan struct{}
	buf  *hostBuf
	ts   map[string]*tensor.Tensor
	err  error
}

// streamReadMode is LIGHT_STREAM_READ.
func streamReadMode() string {
	return strings.ToLower(strings.TrimSpace(os.Getenv("LIGHT_STREAM_READ")))
}

func envInt(name string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil && v >= 0 {
		return v
	}
	return def
}

// newStreamReader returns the reader for blocks order of the safetensors
// folder dir (block i's tensors: names(i)), or nil when the mapped pages
// are kept (LIGHT_STREAM_READ, no local safetensors files, host copies).
// slots is the caller's loads in flight.
func newStreamReader(dir string, dev device.Device, order []int, names func(i int, all map[string]safetensors.Extent) []string, slots int) (*streamReader, error) {
	mode := streamReadMode()
	switch mode {
	case "off", "mmap", "0", "false":
		return nil, nil
	case "", "auto", "buffered", "direct":
	default:
		return nil, fmt.Errorf("LIGHT_STREAM_READ=%q: want off, auto, buffered or direct", mode)
	}
	if (mode == "" || mode == "auto") && dev.Kind() == device.KindCPU {
		return nil, nil
	}
	st, err := os.Stat(dir)
	if err != nil || !st.IsDir() {
		return nil, nil // a Hub id: mapped as before
	}
	sts, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(sts) == 0 {
		return nil, nil
	}
	files := IndexedFiles(dir, dropVariantFiles(sts))
	for _, f := range files {
		if safetensors.HasHostCopy(f) {
			return nil, nil
		}
	}
	ex, err := safetensors.Extents(files)
	if err != nil {
		return nil, err
	}
	s := &streamReader{batches: map[int]*safetensors.Batch{}, order: order, pos: map[int]int{},
		ahead: envInt("LIGHT_STREAM_READ_AHEAD", 2), recycle: dev.Kind() != device.KindCPU,
		pinned: device.IsCUDA(dev), log: os.Getenv("LIGHT_STREAM_READ_LOG") == "1", jobs: map[int]*streamRead{}}
	s.cond = sync.NewCond(&s.mu)
	s.maxBufs = s.ahead + max(slots, 1) + 1
	var total int64
	for k, i := range order {
		s.pos[i] = k
		b, err := safetensors.PlanBatch(ex, names(i, ex))
		if err != nil {
			return nil, err
		}
		s.batches[i] = b
		total += b.Bytes
	}
	rm := safetensors.ReadBuffered
	switch mode {
	case "direct":
		rm = safetensors.ReadDirect
	case "", "auto":
		// Direct when a pass's bytes take more than half the free host
		// memory: cached, they would crowd out the checkpoints the pipeline
		// maps after the steps (the FP8 H3 DiT's 16.6 GB of a 27 GB cap
		// left the VAE's 10 GB to the disk: 12 to 52 s to load it, 3 s with
		// the passes read direct, the steps as fast), or not stay cached
		// until the next pass at all.
		if avail := safetensors.HostMemAvailable(); avail > 0 && total > avail/2 {
			rm = safetensors.ReadDirect
		}
	}
	s.rd = safetensors.NewRangeReader(rm)
	s.rd.Workers = max(1, envInt("LIGHT_STREAM_READERS", 4))
	if s.log {
		fmt.Fprintf(os.Stderr, "stream read: %d blocks, %.1f GB a pass, %s reads, %d ahead\n", len(order), float64(total)/1e9, rm, s.ahead)
	}
	return s, nil
}

// Mode reports the read mode.
func (s *streamReader) Mode() safetensors.ReadMode { return s.rd.Mode }

// take returns block i's tensors (CPU tensors over a host buffer) and
// starts reading the next blocks; done hands the buffer back, after the
// block has copied its weights off it.
func (s *streamReader) take(i int) (map[string]*tensor.Tensor, func(), error) {
	k, ok := s.pos[i]
	if !ok {
		return nil, nil, fmt.Errorf("stream read: block %d is not streamed", i)
	}
	s.mu.Lock()
	if k == 0 && s.log {
		s.logPass()
	}
	j := s.jobs[i]
	if j == nil {
		j = s.start(i, true)
	}
	delete(s.jobs, i)
	// Read ahead the next blocks (the pass wraps: after the last comes the
	// next step's first, unless once); anything else in flight was not needed.
	var next []int
	for d := 1; d <= s.ahead && d < len(s.order) && !(s.once && k+d >= len(s.order)); d++ {
		next = append(next, s.order[(k+d)%len(s.order)])
	}
	for b, o := range s.jobs {
		if !slices.Contains(next, b) {
			delete(s.jobs, b)
			go func() { <-o.done; s.put(o.buf) }()
		}
	}
	for _, b := range next {
		if s.jobs[b] == nil {
			s.jobs[b] = s.start(b, false)
		}
	}
	s.mu.Unlock()
	t0 := time.Now()
	<-j.done
	s.mu.Lock()
	s.wait += time.Since(t0)
	s.mu.Unlock()
	if j.err != nil {
		s.put(j.buf)
		return nil, nil, j.err
	}
	var once sync.Once
	return j.ts, func() { once.Do(func() { s.put(j.buf) }) }, nil
}

// logPass prints the reads of the pass that just ended (s.mu held).
func (s *streamReader) logPass() {
	n, spent := s.rd.Stats()
	dn, dt := n-s.last[0], time.Duration(int64(spent)-s.last[1])
	if dn > 0 {
		fmt.Fprintf(os.Stderr, "stream read: %.2f GB, %.1f s reading (%.0f MB/s per read), %.1f s waited for by the blocks\n",
			float64(dn)/1e9, dt.Seconds(), float64(dn)/1e6/max(dt.Seconds(), 1e-9), s.wait.Seconds())
	}
	s.last = [2]int64{n, int64(spent)}
	s.wait = 0
}

// start launches block i's read (s.mu held); demand reads may take a
// buffer past maxBufs (the block is needed now), read-ahead ones wait.
func (s *streamReader) start(i int, demand bool) *streamRead {
	j := &streamRead{done: make(chan struct{})}
	b := s.batches[i]
	go func() {
		defer close(j.done)
		j.buf, j.err = s.get(b.Size, demand)
		if j.err == nil {
			j.ts, j.err = s.rd.Read(b, j.buf.b)
		}
	}()
	return j
}

// get returns a buffer of at least n bytes.
func (s *streamReader) get(n int64, demand bool) (*hostBuf, error) {
	s.mu.Lock()
	for len(s.free) == 0 && s.nbufs >= s.maxBufs && !demand {
		s.cond.Wait()
	}
	var old *hostBuf
	if k := len(s.free); k > 0 {
		old = s.free[k-1]
		s.free = s.free[:k-1]
		if int64(len(old.b)) >= n {
			s.mu.Unlock()
			return old, nil
		}
	} else {
		s.nbufs++
	}
	s.mu.Unlock()
	if old != nil && old.release != nil {
		old.release() // too small: replaced
	}
	if s.pinned {
		if b, free, err := tensor.AllocPinnedHost(int(n)); err == nil && len(b) > 0 {
			return &hostBuf{b: b, release: free}, nil
		}
	}
	return &hostBuf{b: safetensors.AlignedBytes(n)}, nil
}

// close frees the buffers once the reads in flight finish and closes the
// files (the model is gone).
func (s *streamReader) close() {
	s.mu.Lock()
	jobs := s.jobs
	s.jobs = map[int]*streamRead{}
	s.recycle = false
	free := s.free
	s.free = nil
	s.mu.Unlock()
	for _, j := range jobs {
		<-j.done
		if j.buf != nil && j.buf.release != nil {
			j.buf.release()
		}
	}
	for _, b := range free {
		if b.release != nil {
			b.release()
		}
	}
	s.rd.Close()
}

// put hands a buffer back (nil: a failed get).
func (s *streamReader) put(b *hostBuf) {
	s.mu.Lock()
	defer s.mu.Unlock()
	defer s.cond.Broadcast()
	if b == nil {
		s.nbufs--
		return
	}
	if !s.recycle {
		// On the CPU a block may keep views of the buffer: left to the GC
		// (after close, a pinned one is freed).
		s.nbufs--
		if s.pinned && b.release != nil {
			b.release()
		}
		return
	}
	s.free = append(s.free, b)
}

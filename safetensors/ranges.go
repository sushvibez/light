package safetensors

import (
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// Extent is where one tensor's bytes sit in a safetensors file.
type Extent struct {
	Path  string
	Off   int64 // file offset of the first byte
	Len   int64
	DType dtype.DType
	N     int // elements
	Shape []int
}

// Extents reads the headers of paths (no tensor bytes) and returns every
// tensor's extent, checked as LoadFiles checks them.
func Extents(paths []string) (map[string]Extent, error) {
	out := map[string]Extent{}
	for _, p := range paths {
		f, err := os.Open(p)
		if err != nil {
			return nil, err
		}
		st, err := f.Stat()
		if err != nil {
			f.Close()
			return nil, err
		}
		infos, _, dataStart, dataLen, err := readHeader(f, st.Size())
		f.Close()
		if err != nil {
			return nil, fmt.Errorf("safetensors: %s: %w", p, err)
		}
		for name, info := range infos {
			dt, n, err := checkEntry(name, info, dataLen)
			if err != nil {
				return nil, fmt.Errorf("safetensors: %s: %w", p, err)
			}
			if _, dup := out[name]; dup {
				return nil, fmt.Errorf("safetensors: tensor %q present in multiple shards", name)
			}
			lo := dataStart + int64(info.DataOffsets[0])
			out[name] = Extent{Path: p, Off: lo, Len: int64(info.DataOffsets[1] - info.DataOffsets[0]),
				DType: dt, N: n, Shape: slices.Clone(info.Shape)}
		}
	}
	return out, nil
}

// ReadAlign is the alignment of the buffers, file offsets and lengths of
// direct reads (the page size; a multiple of every usual logical block).
const ReadAlign = 4096

// Batch is a set of tensors planned for one read: their extents merged
// into runs of the same file (gaps up to batchGap are read through), each
// run placed at a ReadAlign boundary of the buffer.
type Batch struct {
	Size  int64 // buffer bytes the batch needs
	Bytes int64 // tensor bytes in it
	runs  []batchRun
	names []string
	ex    []Extent
	at    []int64 // each tensor's buffer offset
}

type batchRun struct {
	path     string
	lo, hi   int64 // file range to read (lo aligned down, hi the last needed byte + 1)
	bufStart int64 // buffer offset of lo
}

// batchGap is the largest hole between two tensors that one read spans.
const batchGap = 1 << 20

// PlanBatch plans reading the named tensors of ex.
func PlanBatch(ex map[string]Extent, names []string) (*Batch, error) {
	b := &Batch{}
	idx := make([]int, len(names))
	for i, n := range names {
		e, ok := ex[n]
		if !ok {
			return nil, fmt.Errorf("safetensors: no tensor %q", n)
		}
		b.names, b.ex = append(b.names, n), append(b.ex, e)
		b.Bytes += e.Len
		idx[i] = i
	}
	slices.SortFunc(idx, func(x, y int) int {
		ex, ey := b.ex[x], b.ex[y]
		if ex.Path != ey.Path {
			if ex.Path < ey.Path {
				return -1
			}
			return 1
		}
		return int(min(max(ex.Off-ey.Off, -1), 1))
	})
	b.at = make([]int64, len(names))
	var cur *batchRun
	for _, i := range idx {
		e := b.ex[i]
		if cur == nil || cur.path != e.Path || e.Off > cur.hi+batchGap {
			start := alignUp(b.Size, ReadAlign)
			b.runs = append(b.runs, batchRun{path: e.Path, lo: alignDown(e.Off, ReadAlign), hi: e.Off, bufStart: start})
			cur = &b.runs[len(b.runs)-1]
		}
		cur.hi = max(cur.hi, e.Off+e.Len)
		b.at[i] = cur.bufStart + e.Off - cur.lo
		b.Size = cur.bufStart + alignUp(cur.hi-cur.lo, ReadAlign)
	}
	return b, nil
}

func alignDown(x, a int64) int64 { return x &^ (a - 1) }
func alignUp(x, a int64) int64   { return (x + a - 1) &^ (a - 1) }

// AlignedBytes returns n bytes of Go memory starting at a ReadAlign
// boundary (a buffer direct reads accept).
func AlignedBytes(n int64) []byte {
	raw := make([]byte, n+ReadAlign)
	off := int64(0)
	if r := int64(uintptr(unsafe.Pointer(&raw[0])) % ReadAlign); r != 0 {
		off = ReadAlign - r
	}
	return raw[off : off+n : off+n]
}

// ReadMode picks how a RangeReader reads.
type ReadMode int

const (
	// ReadBuffered reads through the page cache (which then keeps the
	// bytes for the next read, when they fit).
	ReadBuffered ReadMode = iota
	// ReadDirect keeps the bytes out of the page cache: direct I/O where
	// the platform has it (Linux O_DIRECT), else buffered reads whose
	// pages are dropped afterwards (Linux), else plain buffered reads.
	// For checkpoints larger than the host memory, read again and again
	// (streamed blocks), where the cache only evicts itself.
	ReadDirect
)

func (m ReadMode) String() string {
	if m == ReadDirect {
		return "direct"
	}
	return "buffered"
}

// HostMemAvailable is the host memory the OS can hand out now, or 0 where
// it is not known (only Linux reports it here).
func HostMemAvailable() int64 { return memAvailable() }

// RangeReader reads Batches with large positioned reads on several
// goroutines. Safe for concurrent use.
type RangeReader struct {
	Mode ReadMode
	// Workers reads in parallel (default 4); Chunk is the bytes per read
	// (default 8 MiB, a multiple of ReadAlign).
	Workers int
	Chunk   int64

	mu    sync.Mutex
	files map[string]*rangeFile

	bytes atomic.Int64
	nanos atomic.Int64
}

type rangeFile struct {
	buffered *os.File
	direct   *os.File // nil when direct I/O is not available
}

// NewRangeReader returns a reader in mode.
func NewRangeReader(mode ReadMode) *RangeReader {
	return &RangeReader{Mode: mode, Workers: 4, Chunk: 8 << 20, files: map[string]*rangeFile{}}
}

// Stats reports the bytes read and the wall time spent in Read.
func (r *RangeReader) Stats() (bytes int64, spent time.Duration) {
	return r.bytes.Load(), time.Duration(r.nanos.Load())
}

// Close closes the files the reader opened.
func (r *RangeReader) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	var err error
	for p, f := range r.files {
		if e := f.buffered.Close(); err == nil {
			err = e
		}
		if f.direct != nil {
			f.direct.Close()
		}
		delete(r.files, p)
	}
	return err
}

func (r *RangeReader) file(path string) (*rangeFile, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if f, ok := r.files[path]; ok {
		return f, nil
	}
	b, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	adviseSequential(b)
	f := &rangeFile{buffered: b}
	if r.Mode == ReadDirect {
		f.direct = openDirect(path)
	}
	r.files[path] = f
	return f, nil
}

// Read reads b into buf (at least b.Size bytes; direct I/O also needs it
// to start at a ReadAlign boundary, AlignedBytes or pinned memory, else the
// reads are buffered) and returns CPU tensors over buf: they are valid
// only while buf is, so the caller copies them where they go before
// reusing it.
func (r *RangeReader) Read(b *Batch, buf []byte) (map[string]*tensor.Tensor, error) {
	if int64(len(buf)) < b.Size {
		return nil, fmt.Errorf("safetensors: read buffer of %d bytes for a %d-byte batch", len(buf), b.Size)
	}
	t0 := time.Now()
	aligned := len(buf) > 0 && uintptr(unsafe.Pointer(&buf[0]))%ReadAlign == 0
	chunk := r.Chunk
	if chunk <= 0 {
		chunk = 8 << 20
	}
	chunk = alignUp(chunk, ReadAlign)
	type piece struct {
		f      *rangeFile
		run    *batchRun
		lo, hi int64 // file range of this read
	}
	var pieces []piece
	for i := range b.runs {
		run := &b.runs[i]
		f, err := r.file(run.path)
		if err != nil {
			return nil, err
		}
		for lo := run.lo; lo < run.hi; lo += chunk {
			pieces = append(pieces, piece{f, run, lo, min(lo+chunk, run.hi)})
		}
	}
	workers := max(1, min(r.Workers, len(pieces)))
	var next atomic.Int64
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() {
			for {
				k := int(next.Add(1) - 1)
				if k >= len(pieces) || errs[w] != nil {
					return
				}
				p := pieces[k]
				dst := buf[p.run.bufStart+p.lo-p.run.lo:]
				errs[w] = r.readPiece(p.f, dst, p.lo, p.hi, aligned)
			}
		})
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return nil, err
	}
	out := make(map[string]*tensor.Tensor, len(b.names))
	for i, name := range b.names {
		e := b.ex[i]
		data := buf[b.at[i] : b.at[i]+e.Len : b.at[i]+e.Len]
		if e.Len == 0 {
			t, err := tensor.FromBytes(nil, e.DType, e.Shape, deviceCPU())
			if err != nil {
				return nil, fmt.Errorf("safetensors: build %q: %w", name, err)
			}
			out[name] = t
			continue
		}
		var s *storage.Storage
		if a := e.DType.ByteSize(1); a > 1 && uintptr(unsafe.Pointer(&data[0]))%uintptr(a) != 0 {
			s = storage.WrapCPUUnaligned(e.DType, e.N, data, nil)
		} else {
			s = storage.WrapCPU(e.DType, e.N, data)
		}
		t, err := tensor.FromStorage(s, e.Shape)
		if err != nil {
			return nil, fmt.Errorf("safetensors: build %q: %w", name, err)
		}
		out[name] = t
	}
	r.bytes.Add(b.Bytes)
	r.nanos.Add(int64(time.Since(t0)))
	return out, nil
}

// readPiece fills dst[:hi-lo] with the file's bytes [lo, hi): a direct
// read of the aligned span when it can, else a buffered one (whose pages
// are then dropped in ReadDirect mode).
func (r *RangeReader) readPiece(f *rangeFile, dst []byte, lo, hi int64, aligned bool) error {
	need := hi - lo
	if f.direct != nil && aligned {
		span := min(alignUp(need, ReadAlign), int64(len(dst)))
		if span%ReadAlign == 0 {
			n, err := readFull(f.direct, dst[:span], lo)
			if n >= need {
				return nil
			}
			if err != nil && !errors.Is(err, io.EOF) && !directUnsupported(err) {
				return fmt.Errorf("safetensors: read %s at %d: %w", f.direct.Name(), lo, err)
			}
		}
	}
	n, err := readFull(f.buffered, dst[:need], lo)
	if n < need {
		if err == nil || errors.Is(err, io.EOF) {
			err = io.ErrUnexpectedEOF
		}
		return fmt.Errorf("safetensors: read %s at %d: %w", f.buffered.Name(), lo, err)
	}
	if r.Mode == ReadDirect {
		dropCache(f.buffered, lo, need)
	}
	return nil
}

// readFull is ReadAt that reports how much it read (a short read at the
// end of the file is not an error here).
func readFull(f *os.File, dst []byte, off int64) (int64, error) {
	n, err := f.ReadAt(dst, off)
	return int64(n), err
}

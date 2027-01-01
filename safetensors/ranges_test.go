package safetensors

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/mmap"
	"github.com/sushvibez/light/tensor"
)

// The range reader's tensors hold the mapped file's bytes: every tensor and
// a subset with holes, buffered and direct, small and large reads, an
// aligned buffer and a misaligned one.
func TestRangeReaderMatchesMapped(t *testing.T) {
	dir := t.TempDir()
	ts := map[string]*tensor.Tensor{}
	for i, n := range []int{1, 3, 1000, 5000, 70000, 7} {
		v := make([]float32, n)
		for j := range v {
			v[j] = float32(i*100000 + j)
		}
		x, err := tensor.New(v, []int{n}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if i%2 == 1 {
			if x, err = tensorCast(x, dtype.BF16); err != nil {
				t.Fatal(err)
			}
		}
		ts[fmt.Sprintf("b.%d.w", i)] = x
	}
	var paths []string
	for k, part := range []map[string]*tensor.Tensor{ts, {"other.x": ts["b.2.w"]}} {
		p := filepath.Join(dir, fmt.Sprintf("m-%d.safetensors", k))
		var buf bytes.Buffer
		if err := Write(&buf, part, nil); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, buf.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		paths = append(paths, p)
	}
	mapped, _, err := LoadFiles(paths, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ex, err := Extents(paths)
	if err != nil {
		t.Fatal(err)
	}
	if len(ex) != len(mapped) {
		t.Fatalf("%d extents, %d tensors", len(ex), len(mapped))
	}
	var all []string
	for n := range ex {
		all = append(all, n)
	}
	sort.Strings(all)
	sets := [][]string{all, {"b.5.w", "b.0.w", "other.x"}, {"b.4.w"}}
	for _, mode := range []ReadMode{ReadBuffered, ReadDirect} {
		for _, chunk := range []int64{ReadAlign, 8 << 20} {
			for _, skew := range []int{0, 1} {
				for _, names := range sets {
					r := NewRangeReader(mode)
					r.Chunk, r.Workers = chunk, 3
					b, err := PlanBatch(ex, names)
					if err != nil {
						t.Fatal(err)
					}
					buf := AlignedBytes(b.Size + 1)[skew:]
					got, err := r.Read(b, buf)
					if err != nil {
						t.Fatal(err)
					}
					if len(got) != len(names) {
						t.Fatalf("%d tensors, want %d", len(got), len(names))
					}
					for _, n := range names {
						g, w := got[n], mapped[n]
						if g.DType() != w.DType() || !g.Shape().Equal(w.Shape()) {
							t.Fatalf("%s: %v %v, mapped %v %v", n, g.DType(), g.Shape(), w.DType(), w.Shape())
						}
						if !bytes.Equal(g.Storage().RawCPUBytes(), w.Storage().RawCPUBytes()) {
							t.Fatalf("%v chunk %d skew %d: %s differs from the mapped bytes", mode, chunk, skew, n)
						}
					}
					if n, _ := r.Stats(); n != b.Bytes {
						t.Fatalf("stats %d bytes, batch %d", n, b.Bytes)
					}
					r.Close()
				}
			}
		}
	}
	if _, err := PlanBatch(ex, []string{"nope"}); err == nil {
		t.Fatal("PlanBatch took a missing tensor")
	}
	b, _ := PlanBatch(ex, all)
	if _, err := NewRangeReader(ReadBuffered).Read(b, make([]byte, b.Size-1)); err == nil {
		t.Fatal("Read took a short buffer")
	}
}

func tensorCast(x *tensor.Tensor, dt dtype.DType) (*tensor.Tensor, error) {
	v := tensor.MustSlice[float32](x)
	raw := make([]byte, 0, 2*len(v))
	for _, f := range v {
		b := uint16(dtype.BF16FromF32(f))
		raw = append(raw, byte(b), byte(b>>8))
	}
	return tensor.FromBytes(raw, dt, x.Shape().Dims(), device.CPU())
}

// BenchmarkStreamRead-style check, skipped unless LIGHT_READ_BENCH names
// safetensors files (comma-separated, e.g. a transformer's shards): reads
// every tensor in batches of about LIGHT_READ_BENCH_BATCH MB (default 768,
// one streamed H3 block) the mapped way (page faults, the copy into a
// staging buffer on 8 goroutines, as the upload does) and with the range
// reader, buffered and direct, and prints MB/s. On Linux each pass first
// drops the files' clean cached pages (posix_fadvise, no root needed), so
// the passes read the disk; LIGHT_READ_BENCH_WARM=1 keeps the cache.
func TestReadBench(t *testing.T) {
	spec := os.Getenv("LIGHT_READ_BENCH")
	if spec == "" {
		t.Skip("set LIGHT_READ_BENCH to safetensors files")
	}
	paths := strings.Split(spec, ",")
	ex, err := Extents(paths)
	if err != nil {
		t.Fatal(err)
	}
	batchMB := int64(768)
	if v := os.Getenv("LIGHT_READ_BENCH_BATCH"); v != "" {
		fmt.Sscan(v, &batchMB)
	}
	// Tensors in file order, cut into batches.
	var names []string
	for n := range ex {
		names = append(names, n)
	}
	sort.Slice(names, func(i, j int) bool {
		a, b := ex[names[i]], ex[names[j]]
		return a.Path < b.Path || (a.Path == b.Path && a.Off < b.Off)
	})
	var batches [][]string
	var cur []string
	var size int64
	for _, n := range names {
		cur, size = append(cur, n), size+ex[n].Len
		if size >= batchMB<<20 {
			batches, cur, size = append(batches, cur), nil, 0
		}
	}
	if len(cur) > 0 {
		batches = append(batches, cur)
	}
	var total int64
	for _, e := range ex {
		total += e.Len
	}
	cold := os.Getenv("LIGHT_READ_BENCH_WARM") != "1"
	drop := func() {
		if !cold {
			return
		}
		for _, p := range paths {
			if f, err := os.Open(p); err == nil {
				st, _ := f.Stat()
				dropCache(f, 0, st.Size())
				f.Close()
			}
		}
	}
	report := func(what string, d time.Duration) {
		t.Logf("%-10s %.2f GB in %.1f s: %.0f MB/s", what, float64(total)/1e9, d.Seconds(), float64(total)/1e6/d.Seconds())
	}
	var maxBatch int64
	plans := make([]*Batch, len(batches))
	for i, b := range batches {
		if plans[i], err = PlanBatch(ex, b); err != nil {
			t.Fatal(err)
		}
		maxBatch = max(maxBatch, plans[i].Size)
	}
	buf := AlignedBytes(maxBatch)

	// Mapped: fault the pages in while copying them into buf (the staging
	// copy of an upload), 8 goroutines per tensor.
	drop()
	t0 := time.Now()
	maps := map[string]*mmap.File{}
	for _, p := range paths {
		m, err := mmap.Open(p)
		if err != nil {
			t.Fatal(err)
		}
		maps[p] = m
	}
	for _, b := range batches {
		at := int64(0)
		for _, n := range b {
			e := ex[n]
			src := maps[e.Path].Data[e.Off : e.Off+e.Len]
			dst := buf[at : at+e.Len]
			const piece = 16 << 20
			for off := int64(0); off < e.Len; off += piece {
				end := min(off+piece, e.Len)
				chunk := (end - off + 7) / 8
				var wg sync.WaitGroup
				for c := off; c < end; c += chunk {
					ce := min(c+chunk, end)
					wg.Go(func() { copy(dst[c:ce], src[c:ce]) })
				}
				wg.Wait()
			}
			at += e.Len
		}
	}
	report("mmap", time.Since(t0))
	for _, m := range maps {
		m.Close()
	}

	for _, mode := range []ReadMode{ReadBuffered, ReadDirect} {
		drop()
		r := NewRangeReader(mode)
		t0 := time.Now()
		for _, b := range plans {
			if _, err := r.Read(b, buf); err != nil {
				t.Fatal(err)
			}
		}
		report(mode.String(), time.Since(t0))
		r.Close()
	}
}

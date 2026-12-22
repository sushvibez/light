package storage

import (
	"runtime"
	"sync"

	"github.com/sushvibez/light/device"
)

// Prefetch reads one byte of every 4 KiB page of the given CPU storages
// (others are skipped), on up to eight goroutines, so that the pages of a
// mapped checkpoint are resident before compute first touches them. Page
// faults taken inside a parallel kernel cost more than a dedicated sweep:
// Jeveration's mapped weights (13 GB, warm file cache, Windows laptop) fault
// in in ~1.3 s this way, and its decision pass, which otherwise faults them
// itself, gets ~2.5 s faster. Nothing is copied or written.
func Prefetch(ss []*Storage) {
	var bs [][]byte
	for _, s := range ss {
		if s != nil && s.device.Kind() == device.KindCPU {
			bs = append(bs, s.RawCPUBytes())
		}
	}
	PrefetchBytes(bs...)
}

// PrefetchBytes is Prefetch over byte ranges (a mapped tensor about to be
// copied, for one); ranges are split into chunk-sized spans across the
// goroutines.
func PrefetchBytes(bs ...[]byte) {
	PrefetchChunked(64<<20, bs...)
}

// PrefetchChunked is PrefetchBytes with spans of at most chunk bytes.
func PrefetchChunked(chunk int, bs ...[]byte) {
	const page = 4096
	var spans [][]byte
	for _, b := range bs {
		for len(b) > chunk {
			spans = append(spans, b[:chunk])
			b = b[chunk:]
		}
		if len(b) > 0 {
			spans = append(spans, b)
		}
	}
	work := make(chan []byte, len(spans))
	for _, b := range spans {
		work <- b
	}
	close(work)
	var wg sync.WaitGroup
	var sink [8]struct {
		v byte
		_ [63]byte
	}
	for w := range min(8, runtime.GOMAXPROCS(0), len(spans)) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var s byte
			for b := range work {
				for i := 0; i < len(b); i += page {
					s += b[i]
				}
			}
			sink[w].v = s
		}()
	}
	wg.Wait()
}

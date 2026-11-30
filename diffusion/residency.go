package diffusion

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"

	"light/device"
	"light/internal/hostmem"
	"light/safetensors"
	"light/tensor"
)

// Residency is how a two-model pipeline (text encoder, then transformer:
// FLUX.2, FLUX.1, Z-Image, FLUX 3, Qwen-Image 2.1) holds its models between
// images.
type Residency int

const (
	// Resident keeps the text encoder and transformer loaded (the peak is
	// both models).
	Resident Residency = iota
	// HostCached keeps both models' checkpoint files in host memory (pinned
	// on CUDA, so an upload runs at the bus's speed) and moves each to the
	// device for its phase: encoder up, encode, encoder freed, transformer
	// up, denoise, transformer freed, decode. The device peak is the larger
	// model, as in SequentialLoad, but a swap is one fast upload per tensor
	// instead of a read of the files.
	HostCached
	// SequentialLoad loads each model from its files for its phase
	// (LoadOptions.Sequential).
	SequentialLoad
)

func (r Residency) String() string {
	switch r {
	case HostCached:
		return "host-cached"
	case SequentialLoad:
		return "sequential"
	}
	return "resident"
}

// ErrHostMemory is returned when the host cache would not fit in the
// available host memory.
var ErrHostMemory = errors.New("not enough host memory for the host cache")

// hostCacheMarginGB is the host memory left free beyond the cache.
const hostCacheMarginGB = 3

// hostCache holds checkpoint files in host memory, registered with
// safetensors so loaders read them from there.
type hostCache struct {
	paths  []string
	frees  []func()
	bytes  int64
	pinned bool // every file is in pinned memory
}

// pinnedAlloc allocates pinned host memory (tests replace it).
var pinnedAlloc = tensor.AllocPinnedHost

// newHostCache reads every safetensors file of the component folders (or
// files) into host memory: pinned when dev is CUDA and it can be had, else
// ordinary memory. It fails with ErrHostMemory when the files do not fit
// in the available host memory with a margin.
func newHostCache(dev device.Device, comps ...string) (*hostCache, error) {
	var files []string
	var total int64
	for _, c := range comps {
		st, err := os.Stat(c)
		if err != nil {
			return nil, err
		}
		fs := []string{c}
		if st.IsDir() {
			if fs, err = filepath.Glob(filepath.Join(c, "*.safetensors")); err != nil {
				return nil, err
			}
		}
		for _, f := range fs {
			fi, err := os.Stat(f)
			if err != nil {
				return nil, err
			}
			files = append(files, f)
			total += fi.Size()
		}
	}
	gb := float64(total) / (1 << 30)
	if avail := hostmem.AvailableGB(); avail > 0 && gb+hostCacheMarginGB > avail {
		return nil, fmt.Errorf("%w: %.1f GB of checkpoints, %.1f GB available", ErrHostMemory, gb, avail)
	}
	c := &hostCache{bytes: total, pinned: device.IsCUDA(dev)}
	for _, f := range files {
		fi, err := os.Stat(f)
		if err != nil {
			c.close()
			return nil, err
		}
		n := int(fi.Size())
		var buf []byte
		free := func() {}
		if c.pinned {
			var pfree func()
			if buf, pfree, err = pinnedAlloc(n); err != nil || len(buf) < n {
				buf, c.pinned = nil, false
			} else {
				free = pfree
			}
		}
		if buf == nil {
			buf = make([]byte, n)
		}
		if err := readFileParallel(f, buf); err != nil {
			free()
			c.close()
			return nil, err
		}
		safetensors.RegisterHostCopy(f, buf)
		c.paths = append(c.paths, f)
		c.frees = append(c.frees, free)
	}
	return c, nil
}

// close unregisters and frees the copies; tensors loaded from them must
// be gone (the pipeline drops its models first).
func (c *hostCache) close() {
	for i, p := range c.paths {
		safetensors.UnregisterHostCopy(p)
		c.frees[i]()
	}
	c.paths, c.frees = nil, nil
}

// readFileParallel fills buf with the file's bytes, reading 64 MB pieces
// on up to eight goroutines.
func readFileParallel(path string, buf []byte) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	const piece = 64 << 20
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup
	var mu sync.Mutex
	var first error
	for off := 0; off < len(buf); off += piece {
		end := min(off+piece, len(buf))
		sem <- struct{}{}
		wg.Add(1)
		go func() {
			defer func() { <-sem; wg.Done() }()
			if _, err := f.ReadAt(buf[off:end], int64(off)); err != nil && err != io.EOF {
				mu.Lock()
				if first == nil {
					first = err
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	return first
}

// residency is the residency state the two-model pipelines share.
type residency struct {
	res   Residency
	cache *hostCache
}

func residencyOf(sequential, hostCache bool) Residency {
	switch {
	case hostCache:
		return HostCached
	case sequential:
		return SequentialLoad
	}
	return Resident
}

// inTurn reports whether the models are loaded per phase.
func (r *residency) inTurn() bool { return r.res != Resident }

// set switches to to: drop frees the loaded models (so the next image loads
// them as the new mode does), comps are the folders to host-cache. On an
// error (ErrHostMemory) the residency is unchanged, but the models have
// been dropped.
func (r *residency) set(to Residency, dev device.Device, drop func(), comps ...string) error {
	if to != Resident {
		drop()
		releaseMemory()
	}
	if to == HostCached && r.cache == nil {
		c, err := newHostCache(dev, comps...)
		if err != nil {
			return err
		}
		r.cache = c
	}
	if to != HostCached && r.cache != nil {
		drop() // the models may be over the cached bytes (a CPU encoder)
		releaseMemory()
		r.cache.close()
		r.cache = nil
	}
	r.res = to
	return nil
}

// Residency reports how the models are held.
func (r *residency) Residency() Residency { return r.res }

// HostCache reports the host cache's size and whether it is pinned (0
// without one).
func (r *residency) HostCache() (bytes int64, pinned bool) {
	if r.cache == nil {
		return 0, false
	}
	return r.cache.bytes, r.cache.pinned
}

// finishLoad builds the host cache a HostCache load option asked for, once
// the pipeline is otherwise loaded (set is the pipeline's SetResidency).
func (r *residency) finishLoad(set func(Residency) error) error {
	if r.res != HostCached {
		return nil
	}
	r.res = SequentialLoad
	return set(HostCached)
}

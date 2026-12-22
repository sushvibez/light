//go:build !nocuda && cgo

package tensor

import (
	"bytes"
	"os"
	"testing"
	"time"

	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/mmap"
)

// Host→device upload bandwidth of the three UploadHtoD paths (pinned
// staging, the paged fallback, a pinned source) from a heap buffer and,
// with LIGHT_UPLOAD_FILE set, from a mapped file (a checkpoint shard; the
// first pass faults its pages in from the page cache), each read back and
// compared.
func TestUploadHtoDBandwidth(t *testing.T) {
	if n, err := cudart.DeviceCount(); err != nil || n < 1 {
		t.Skip("no CUDA device")
	}
	const size = 1 << 30
	src := make([]byte, size)
	for i := range src {
		src[i] = byte(i*7 + i>>12)
	}
	srcs := map[string][]byte{"heap": src}
	if f := os.Getenv("LIGHT_UPLOAD_FILE"); f != "" {
		m, err := mmap.Open(f)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		n := min(len(m.Data), 4<<30)
		srcs["mapped"] = m.Data[:n]
	}
	pinned, free, err := AllocPinnedHost(size)
	if err != nil {
		t.Fatal(err)
	}
	defer free()
	copy(pinned, src)
	if !isPinned(pinned[5:100]) || isPinned(src) {
		t.Fatal("isPinned")
	}
	srcs["pinned"] = pinned
	maxN := 0
	for _, s := range srcs {
		maxN = max(maxN, len(s))
	}
	dst, err := cudart.Malloc(uintptr(maxN))
	if err != nil {
		t.Fatal(err)
	}
	defer cudart.Free(dst)
	back := make([]byte, maxN)
	for _, name := range []string{"mapped", "heap", "pinned"} {
		s, ok := srcs[name]
		if !ok {
			continue
		}
		paths := map[string]func() error{
			"UploadHtoD": func() error { return UploadHtoD(dst, s) },
			"paged":      func() error { return uploadPaged(dst, s) },
		}
		for _, p := range []string{"UploadHtoD", "paged", "UploadHtoD"} {
			t0 := time.Now()
			if err := paths[p](); err != nil {
				t.Fatal(err)
			}
			dt := time.Since(t0)
			t.Logf("%-7s %-10s %5.2f GB in %6.0f ms: %5.2f GB/s", name, p, float64(len(s))/(1<<30), dt.Seconds()*1e3, float64(len(s))/(1<<30)/dt.Seconds())
			if err := cudart.MemcpyDtoH(back[:len(s)], dst); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(back[:len(s)], s) {
				t.Fatalf("%s %s: device copy differs", name, p)
			}
			if err := cudart.Memset(dst, 0, uintptr(len(s))); err != nil {
				t.Fatal(err)
			}
		}
	}
}

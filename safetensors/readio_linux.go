//go:build linux && (amd64 || arm64)

package safetensors

import (
	"errors"
	"os"
	"strconv"
	"strings"
	"syscall"
)

const (
	fadvSequential = 2
	fadvDontNeed   = 4
)

func fadvise(f *os.File, off, n int64, advice int) {
	syscall.Syscall6(syscall.SYS_FADVISE64, f.Fd(), uintptr(off), uintptr(n), uintptr(advice), 0, 0)
}

// adviseSequential tells the kernel f is read in long runs (a larger
// readahead window).
func adviseSequential(f *os.File) { fadvise(f, 0, 0, fadvSequential) }

// dropCache drops f's cached pages of [off, off+n): in a checkpoint larger
// than memory they would be pushed out before they are read again anyway.
func dropCache(f *os.File, off, n int64) { fadvise(f, off, n, fadvDontNeed) }

// openDirect opens path for O_DIRECT reads, or returns nil (a file system
// without direct I/O, such as tmpfs).
func openDirect(path string) *os.File {
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_DIRECT, 0)
	if err != nil {
		return nil
	}
	return f
}

// directUnsupported reports a direct read refused for its alignment or the
// file system (the reader then reads buffered).
func directUnsupported(err error) bool { return errors.Is(err, syscall.EINVAL) }

// memAvailable is the host memory the kernel can hand out now
// (MemAvailable in /proc/meminfo), or 0 when unknown.
func memAvailable() int64 {
	raw, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(raw), "\n") {
		if rest, ok := strings.CutPrefix(line, "MemAvailable:"); ok {
			kb, err := strconv.ParseInt(strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(rest), "kB")), 10, 64)
			if err != nil {
				return 0
			}
			return kb << 10
		}
	}
	return 0
}

package safetensors

import (
	"path/filepath"
	"sync"
	"sync/atomic"
)

// Host copies: a pipeline that loads the same checkpoints again and again
// (light image's host-cached swap mode, which uploads its text encoder and
// transformer for each phase of each image) registers each file's bytes,
// read once into host memory (pinned when possible), and LoadFiles then
// builds its CPU tensors over those bytes instead of mapping the file. The
// loaders see the same tensors either way.
var hostCopies struct {
	mu sync.RWMutex
	m  map[string][]byte
}

// hostKey is path with its symlinks resolved (a Hub snapshot links to
// blobs), so either spelling finds the copy.
func hostKey(path string) string {
	if r, err := filepath.EvalSymlinks(path); err == nil {
		path = r
	}
	if a, err := filepath.Abs(path); err == nil {
		path = a
	}
	return filepath.Clean(path)
}

// RegisterHostCopy makes LoadFiles read path from data, which must hold the
// whole file and stay valid and unchanged until UnregisterHostCopy (and
// while any tensor loaded from it is in use).
func RegisterHostCopy(path string, data []byte) {
	k := hostKey(path)
	hostCopies.mu.Lock()
	if hostCopies.m == nil {
		hostCopies.m = map[string][]byte{}
	}
	hostCopies.m[k] = data
	hostCopies.mu.Unlock()
}

// UnregisterHostCopy undoes RegisterHostCopy.
func UnregisterHostCopy(path string) {
	k := hostKey(path)
	hostCopies.mu.Lock()
	delete(hostCopies.m, k)
	hostCopies.mu.Unlock()
}

var hostCopyLoads atomic.Int64

// HostCopyLoads counts the files LoadFiles has read from host copies.
func HostCopyLoads() int64 { return hostCopyLoads.Load() }

// HasHostCopy reports whether path has registered bytes (RegisterHostCopy).
func HasHostCopy(path string) bool {
	hostCopies.mu.RLock()
	defer hostCopies.mu.RUnlock()
	if len(hostCopies.m) == 0 {
		return false
	}
	return hostCopies.m[hostKey(path)] != nil
}

// hostCopy returns path's registered bytes, or nil.
func hostCopy(path string) []byte {
	hostCopies.mu.RLock()
	n := len(hostCopies.m)
	hostCopies.mu.RUnlock()
	if n == 0 {
		return nil
	}
	k := hostKey(path)
	hostCopies.mu.RLock()
	defer hostCopies.mu.RUnlock()
	b := hostCopies.m[k]
	if b != nil {
		hostCopyLoads.Add(1)
	}
	return b
}

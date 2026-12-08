// Package testtmp gives tests a temporary directory that can hold
// memory-mapped files.
//
// Light maps safetensors files and unmaps one only when the garbage
// collector has freed every tensor over it. Windows refuses to delete a
// mapped file, so t.TempDir's cleanup fails ("Access is denied") when a
// test's tensors are still waiting to be collected.
package testtmp

import (
	"os"
	"runtime"
	"testing"
	"time"
)

// Dir is t.TempDir, except on Windows: there it collects garbage (which
// unmaps the files whose tensors are gone) and retries the removal for up
// to about two seconds, then leaves the directory to the OS's temp
// cleanup with a log line instead of failing the test. Elsewhere a mapped
// file can be deleted, so this is t.TempDir itself.
func Dir(t testing.TB) string {
	t.Helper()
	if runtime.GOOS != "windows" {
		return t.TempDir()
	}
	dir, err := os.MkdirTemp("", "light-test-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		for i := 0; ; i++ {
			err := os.RemoveAll(dir)
			if err == nil {
				return
			}
			if i == 20 {
				t.Logf("testtmp: leaving %s: %v", dir, err)
				return
			}
			runtime.GC()
			time.Sleep(100 * time.Millisecond)
		}
	})
	return dir
}

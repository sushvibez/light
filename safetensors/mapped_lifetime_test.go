package safetensors_test

import (
	"bytes"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestMappedTensorReadersKeepMapping reads mapped tensors through the
// tensor package's copy paths while another goroutine collects garbage
// non-stop. Each read starts from a tensor nothing else references (the
// map LoadFiles returned is dead once the tensor is picked out), so the
// only thing keeping the file mapped during the copy is the reader itself
// keeping the tensor alive (runtime.KeepAlive). Without that, the storage
// cleanup unmaps the file mid-copy: on Windows the copy faults (an access
// violation in memmove, which kills the test binary); on Linux and macOS
// it faults too, or reads whatever was mapped at that address since, which
// the alternating fill values catch as a mismatch.
func TestMappedTensorReadersKeepMapping(t *testing.T) {
	if testing.Short() {
		t.Skip("GC stress loop")
	}
	// The cleanup must be able to run while the copy is under way.
	if runtime.GOMAXPROCS(0) < 2 {
		defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(2))
	}
	const n = 1 << 21 // 8 MiB of F32: a copy long enough to be caught
	dir := testtmp.Dir(t)
	var paths [2]string
	for f := range paths {
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = float32(f + 1)
		}
		w, err := tensor.New(vals, []int{n}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		if err := safetensors.Write(&buf, map[string]*tensor.Tensor{"w": w}, nil); err != nil {
			t.Fatal(err)
		}
		paths[f] = filepath.Join(dir, []string{"a.safetensors", "b.safetensors"}[f])
		if err := os.WriteFile(paths[f], buf.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	load := func(f int) *tensor.Tensor {
		ts, _, err := safetensors.LoadFiles([]string{paths[f]}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return ts["w"]
	}

	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
				runtime.GC()
			}
		}
	}()
	defer func() { close(stop); wg.Wait() }()

	check := func(what string, f int, got []float32) {
		t.Helper()
		want := float32(f + 1)
		for _, i := range []int{0, n / 2, n - 1} {
			if got[i] != want {
				t.Fatalf("%s: element %d = %v, want %v (read after unmap)", what, i, got[i], want)
			}
		}
	}
	deadline := time.Now().Add(3 * time.Second)
	for it := 0; time.Now().Before(deadline); it++ {
		f := it % 2
		switch it % 4 {
		case 0, 3: // the CI crash: tensor.ToSlice
			got, err := tensor.ToSlice[float32](load(f))
			if err != nil {
				t.Fatal(err)
			}
			check("ToSlice", f, got)
		case 1: // CopyFrom into a heap tensor
			dst, err := tensor.New(make([]float32, n), []int{n}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			if err := dst.CopyFrom(load(f)); err != nil {
				t.Fatal(err)
			}
			check("CopyFrom", f, tensor.MustSlice[float32](dst))
		case 2: // a strided copy (Contiguous of a transposed view)
			v, err := load(f).Reshape(2, n/2)
			if err != nil {
				t.Fatal(err)
			}
			tr, err := v.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			c, err := tr.Contiguous()
			if err != nil {
				t.Fatal(err)
			}
			check("Contiguous", f, tensor.MustSlice[float32](c))
		}
	}
}

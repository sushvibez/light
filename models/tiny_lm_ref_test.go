package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/devtest"
)

// tinyLMRef is a ref.json written by a scripts/verify/ref_*.py tiny-model
// generator: the prompt ids, transformers' last-position logits (F32,
// eager, CPU) and the greedy tokens it decodes with its KV cache.
type tinyLMRef struct {
	IDs    []int64   `json:"ids"`
	Last   []float32 `json:"last_logits"`
	Greedy []int64   `json:"greedy"`
}

func loadTinyLMRef(t *testing.T, dir string) tinyLMRef {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r tinyLMRef
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatal(err)
	}
	return r
}

// checkTinyLMRef loads the tiny checkpoint in dir on dev (F32), compares
// the last-position logits of the prompt with the reference (max abs
// difference <= tol) and the greedy continuation decoded through the KV
// cache (exactly). It returns the model and its prompt logits.
func checkTinyLMRef(t *testing.T, dir string, dev device.Device, tol float64) (*Llama, []float32) {
	t.Helper()
	ref := loadTinyLMRef(t, dir)
	m, err := LoadCausalLMFromHF(dir, dev, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	if m.VocabSize() != len(ref.Last) {
		t.Fatalf("%v: vocabulary %d, reference logits %d", dev, m.VocabSize(), len(ref.Last))
	}
	cache := NewKVCache(m.NumLayers())
	row := lastLogits(t, m, ref.IDs, cache, dev)
	first := slices.Clone(row)
	d := maxAbsDiff(first, ref.Last)
	t.Logf("%v: last-position logits max diff %.2e (max |ref| %.3g)", dev, d, maxAbs(ref.Last))
	if d > tol {
		t.Errorf("%v: last-position logits differ from transformers by %.2e (tol %.0e)", dev, d, tol)
	}
	var greedy []int64
	for len(greedy) < len(ref.Greedy) {
		next := int64(top5(row)[0])
		greedy = append(greedy, next)
		row = lastLogits(t, m, []int64{next}, cache, dev)
	}
	if !slices.Equal(greedy, ref.Greedy) {
		t.Errorf("%v: greedy %v, transformers %v", dev, greedy, ref.Greedy)
	}
	return m, first
}

// checkTinyLMAllDevices runs checkTinyLMRef on the CPU (tol 1e-5), checks
// that a chunked prefill (5 tokens, then one at a time) gives the same
// last logits, then repeats the reference check on CUDA when present, else
// on WebGPU when present (tol 2e-5), and on Metal when present (same tol).
func checkTinyLMAllDevices(t *testing.T, dir string) *Llama {
	t.Helper()
	cpu := device.CPU()
	m, full := checkTinyLMRef(t, dir, cpu, 1e-5)
	ref := loadTinyLMRef(t, dir)
	cache := NewKVCache(m.NumLayers())
	lastLogits(t, m, ref.IDs[:5], cache, cpu)
	var chunked []float32
	for i := 5; i < len(ref.IDs); i++ {
		chunked = lastLogits(t, m, ref.IDs[i:i+1], cache, cpu)
	}
	if d := maxAbsDiff(full, chunked); d > 1e-5 {
		t.Errorf("chunked vs single-shot prefill differ by %.2e", d)
	}
	if device.CUDAAvailable() {
		g, err := device.CUDA(0)
		if err != nil {
			t.Fatal(err)
		}
		checkTinyLMRef(t, dir, g, 2e-5)
	} else if g, err := device.WebGPU(0); err == nil {
		checkTinyLMRef(t, dir, g, 2e-5)
	} else if devtest.Metal() == nil {
		t.Logf("no CUDA, WebGPU or Metal device: CPU only")
	}
	if g := devtest.Metal(); g != nil {
		t.Run(g.String(), func(t *testing.T) {
			devtest.TraceFallbacks(t, g)
			checkTinyLMRef(t, dir, g, 2e-5)
		})
	}
	return m
}

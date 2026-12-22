package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// lmRef is a tiny causal LM's transformers reference: ref.json holds the
// prompt's ids and generate()'s greedy tokens (KV cache on), ref.safetensors
// the F32 logits of every prompt position (T, V).
type lmRef struct {
	IDs    []int64 `json:"ids"`
	Greedy []int64 `json:"greedy"`
	logits []float32
}

func loadLMRef(t *testing.T, dir string) lmRef {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r lmRef
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	r.logits = refF32(t, ref, "logits")
	return r
}

// checkLMRef loads the model on the CPU and WebGPU (when there is an
// adapter) and checks the prompt's logits (all positions, one forward with
// an empty cache) within tol, then greedy decoding token by token through
// the KV cache against the reference's tokens.
func checkLMRef(t *testing.T, dir string, tol float64, load func(device.Device) (CausalLM, error)) {
	t.Helper()
	r := loadLMRef(t, dir)
	for _, dev := range codecDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := load(dev)
			if err != nil {
				t.Fatal(err)
			}
			cache := NewKVCache(m.NumLayers())
			x, err := tensor.New(r.IDs, []int{1, len(r.IDs)}, dev)
			if err != nil {
				t.Fatal(err)
			}
			logits, err := m.ForwardWithCache(x, cache)
			if err != nil {
				t.Fatal(err)
			}
			got, err := kHost(logits)
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, "prompt logits", got, r.logits, tol)
			V := m.VocabSize()
			row := got[len(got)-V:]
			var greedy []int64
			for len(greedy) < len(r.Greedy) {
				next := int64(top5(row)[0])
				greedy = append(greedy, next)
				row = lastLogits(t, m, []int64{next}, cache, dev)
			}
			if !slices.Equal(greedy, r.Greedy) {
				t.Errorf("greedy %v, want %v", greedy, r.Greedy)
			}
		})
	}
}

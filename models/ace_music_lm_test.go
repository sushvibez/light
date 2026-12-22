package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// TestAceMusicLMTinyMatchesRelease runs the looped LM (depth 2, orthogonal
// injection) on a tiny random 24-layer Qwen3.5 in the release's layout
// against the release's own loader (scripts/verify/ref_ace_music_lm.py): a
// 7-token prompt, then three single-token steps on the cache.
func TestAceMusicLMTinyMatchesRelease(t *testing.T) {
	dir := "testdata/ace-music-lm"
	lm, err := LoadAceMusicLM(filepath.Join(dir, "lm"), device.CPU(), dtype.F32, 0)
	if err != nil {
		t.Fatal(err)
	}
	if lm.NumLayers() != 32 {
		t.Fatalf("%d logical layers, want 32", lm.NumLayers())
	}
	var c struct {
		Prompt, Steps []int64
	}
	raw, err := os.ReadFile(filepath.Join(dir, "case.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	load := func(name string) []float32 {
		x, err := npy.ReadFile(filepath.Join(dir, name), device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](x)
	}
	cache := NewKVCache(lm.NumLayers())
	run := func(ids []int64) []float32 {
		tok, err := tensor.New(ids, []int{1, len(ids)}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		out, err := lm.ForwardWithCache(tok, cache)
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](out)
	}
	cmp := func(name string, got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		worst, peak := 0.0, 0.0
		for i := range got {
			worst = max(worst, math.Abs(float64(got[i]-want[i])))
			peak = max(peak, math.Abs(float64(want[i])))
		}
		t.Logf("%s: max error %.3g of the peak %.3g", name, worst/peak, peak)
		// The plain 24-layer Qwen3.5 on these random weights is already
		// 1.7e-5 from transformers in F32; 32 visits add to that.
		if worst/peak > 2e-4 {
			t.Errorf("%s: max error %.3g of the peak (limit 2e-4)", name, worst/peak)
		}
	}
	cmp("prompt", run(c.Prompt), load("prompt_logits.npy"))
	steps := load("step_logits.npy")
	V := len(steps) / len(c.Steps)
	for i, tok := range c.Steps {
		cmp("step", run([]int64{tok}), steps[i*V:(i+1)*V])
	}
}

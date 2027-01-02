package models

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/safetensors"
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

// aceTinyLMWide writes the tiny looped LM with attention heads of 32 (the
// decode attention kernel's smallest; the fixture's 16 take the composed
// path, which reads the position on the host): its attention weights
// replaced by seeded random ones, everything else as it is.
func aceTinyLMWide(t *testing.T) string {
	t.Helper()
	const hd = 32
	src := filepath.Join("testdata", "ace-music-lm", "lm")
	hf, _, err := safetensors.LoadFiles([]string{filepath.Join(src, "model.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	tc := cfg["text_config"].(map[string]any)
	D, NH, KH := int(tc["hidden_size"].(float64)), int(tc["num_attention_heads"].(float64)), int(tc["num_key_value_heads"].(float64))
	tc["head_dim"] = hd
	rng := rand.New(rand.NewPCG(11, 12))
	rnd := func(scale float64, dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		x, err := tensor.New(v, dims, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	names := make([]string, 0, len(hf))
	for name := range hf {
		names = append(names, name)
	}
	slices.Sort(names) // the same weights every run
	for _, name := range names {
		if !strings.Contains(name, ".self_attn.") {
			continue
		}
		switch {
		case strings.HasSuffix(name, "q_proj.weight"):
			hf[name] = rnd(0.2, 2*NH*hd, D) // queries and their gates
		case strings.HasSuffix(name, "k_proj.weight"), strings.HasSuffix(name, "v_proj.weight"):
			hf[name] = rnd(0.2, KH*hd, D)
		case strings.HasSuffix(name, "o_proj.weight"):
			hf[name] = rnd(0.2, D, NH*hd)
		case strings.HasSuffix(name, "norm.weight"):
			hf[name] = rnd(0.1, hd)
		}
	}
	dir := filepath.Join(t.TempDir(), "lm")
	if err := os.MkdirAll(filepath.Join(dir, "loop"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"loop/config.json", "loop/weights.safetensors"} {
		b, err := os.ReadFile(filepath.Join(src, f))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, f), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	b, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, hf, map[string]string{"format": "pt"}); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return dir
}

// TestAceMusicLMDecodeGraphEqualsEager decodes a tiny looped LM on CUDA
// with the captured step (the loop table read on the device) and eagerly:
// the logits are the same bit for bit, across the device table's growth
// at position 2048 (a new capture), in F32 and BF16.
func TestAceMusicLMDecodeGraphEqualsEager(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip(err)
	}
	dir := aceTinyLMWide(t)
	for _, act := range []dtype.DType{dtype.F32, dtype.BF16} {
		t.Run(act.String(), func(t *testing.T) {
			lm, err := LoadAceMusicLM(dir, dev, act, 0)
			if err != nil {
				t.Fatal(err)
			}
			prompt := make([]int64, tableChunk-6)
			for i := range prompt {
				prompt[i] = int64((i*31 + 7) % 97)
			}
			steps := []int32{3, 17, 5, 40, 2, 9, 11, 60, 1, 33, 8, 90, 4, 4, 21}
			eagerC, graphC := NewKVCache(lm.NumLayers()), NewKVCache(lm.NumLayers())
			want, err := lm.lastLogits(prompt, eagerC)
			if err != nil {
				t.Fatal(err)
			}
			got, err := lm.lastLogits(prompt, graphC)
			if err != nil {
				t.Fatal(err)
			}
			g, err := lm.newStageGraph(graphC, len(prompt)+len(steps))
			if err != nil || g == nil {
				t.Fatalf("the step did not capture: %v", err)
			}
			defer g.Close()
			for i, tok := range steps {
				if !slices.Equal(got, want) {
					t.Fatalf("step %d (position %d): graph logits differ from eager", i, eagerC.Len)
				}
				if want, err = lm.lastLogits([]int64{int64(tok)}, eagerC); err != nil {
					t.Fatal(err)
				}
				if got, err = lm.graphLogits(g, tok); err != nil {
					t.Fatal(err)
				}
			}
			if !slices.Equal(got, want) {
				t.Fatal("last step: graph logits differ from eager")
			}
			if eagerC.Len <= tableChunk || lm.tableDev.Dim(0) <= tableChunk {
				t.Fatalf("the run did not cross the table's growth (position %d, %d rows)", eagerC.Len, lm.tableDev.Dim(0))
			}
		})
	}
}

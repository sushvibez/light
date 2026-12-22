package models

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestTextEmbedTinyMatchesTransformers runs the tiny random embedders from
// scripts/verify/ref_embeddings.py (testdata/embed-tiny) through
// TextEmbedder and compares the last hidden states (real positions only)
// and the pooled, normalised embeddings with transformers on the CPU and
// WebGPU: RoBERTa (positions from padding_idx+1, padded batch, mean),
// ModernBERT (global / sliding-window layers, padded batch, mean),
// Qwen3-Embedding (last token) and Nemotron 3.5 Embed (bidirectional
// Ministral 3 text model with YaRN and Llama 4 query scaling, mean).
func TestTextEmbedTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	cases := []struct {
		name, arch, pool string
		decoder          bool
	}{
		{"roberta", "roberta", "mean", false},
		{"modernbert", "modernbert", "mean", false},
		{"qwen3", "qwen3", "lasttoken", true},
		{"nemotron", "nemotron", "mean", true},
	}
	for _, c := range cases {
		dir := testfix.Path("testdata/embed-tiny/") + c.name
		ref, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		// Token rows and the reference hidden states per row.
		var rows [][]int64
		var hidden [][]float32
		if c.decoder {
			for i := 0; ; i++ {
				ids, ok := ref[fmt.Sprintf("ids_%d", i)]
				if !ok {
					break
				}
				rows = append(rows, tensor.MustSlice[int64](ids))
				hidden = append(hidden, tensor.MustSlice[float32](ref[fmt.Sprintf("hidden_%d", i)]))
			}
		} else {
			ids, mask, h := ref["input_ids"], ref["attention_mask"], ref["hidden"]
			B, T, D := ids.Dim(0), ids.Dim(1), h.Dim(2)
			iv, mv, hv := tensor.MustSlice[int64](ids), tensor.MustSlice[int64](mask), tensor.MustSlice[float32](h)
			for b := range B {
				n := 0
				for _, v := range mv[b*T : (b+1)*T] {
					n += int(v)
				}
				rows = append(rows, iv[b*T:b*T+n])
				hidden = append(hidden, hv[b*T*D:(b*T+n)*D])
			}
		}
		want := tensor.MustSlice[float32](ref["embeddings"])
		for _, dev := range devs {
			t.Run(c.name+"/"+dev.String(), func(t *testing.T) {
				e, err := LoadTextEmbedder(dir, dev, dtype.F32)
				if err != nil {
					t.Fatal(err)
				}
				if e.Arch != c.arch || e.Pooling != c.pool || !e.Normalize {
					t.Fatalf("arch %q pooling %q normalize %v", e.Arch, e.Pooling, e.Normalize)
				}
				out, err := e.Run(rows)
				if err != nil {
					t.Fatal(err)
				}
				tol := 2e-5
				if dev.Kind() != device.KindCPU {
					tol = 1e-4
				}
				for i := range rows {
					if len(out.Hidden[i]) != len(hidden[i]) {
						t.Fatalf("row %d: %d hidden values, want %d", i, len(out.Hidden[i]), len(hidden[i]))
					}
					d := embedDiff(out.Hidden[i], hidden[i])
					t.Logf("row %d hidden: max diff %.3g", i, d)
					if d > tol {
						t.Errorf("row %d hidden differs by %.3g", i, d)
					}
				}
				D := e.Dim
				for i, v := range out.Vectors {
					d := embedDiff(v, want[i*D:(i+1)*D])
					t.Logf("row %d embedding: max diff %.3g", i, d)
					if d > tol {
						t.Errorf("row %d embedding differs by %.3g", i, d)
					}
				}
			})
		}
	}
}

// TestTextEmbedBatchIndependence checks that an encoder's padded batch
// gives each row the embedding it gets alone (the padding mask and, for
// RoBERTa, the padding-aware positions).
func TestTextEmbedBatchIndependence(t *testing.T) {
	testfix.Need(t)
	for _, name := range []string{"roberta", "modernbert"} {
		e, err := LoadTextEmbedder(testfix.Path("testdata/embed-tiny/")+name, device.CPU(), dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		rows := [][]int64{{3, 9, 17, 40, 41, 50, 60, 61, 70, 4, 5, 6, 7}, {3, 20, 30, 4}}
		both, err := e.Embed(rows)
		if err != nil {
			t.Fatal(err)
		}
		for i, r := range rows {
			one, err := e.Embed([][]int64{r})
			if err != nil {
				t.Fatal(err)
			}
			if d := embedDiff(one[0], both[i]); d > 1e-5 {
				t.Errorf("%s row %d: batched differs from alone by %v", name, i, d)
			}
		}
	}
}

// embedDiff is the largest absolute difference, +Inf when a value is NaN.
func embedDiff(a, b []float32) float64 {
	m := 0.0
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if math.IsNaN(d) {
			return math.Inf(1)
		}
		m = max(m, d)
	}
	return m
}

package engine

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestEmbedRealMatchesTransformers replays scripts/verify/ref_embeddings_real.py
// (transformers F32 with each checkpoint's sentence-transformers recipe):
// LIGHT_EMBED_REF is its output folder, one <org>--<name> folder per repo
// (Qwen3-Embedding-0.6B, ModernBERT-base, modernbert-embed-base,
// roberta-base, all-distilroberta-v1, Nemotron-3.5-Embed-1B). For each, on
// the CPU at F32 and, with CUDA, at F32 and BF16 (the default; the BERT
// family always loads at F32): the token ids of every case (its prefix
// joined as Embedder.EncodePrefixed joins it) exact, then one Run over all
// the rows (encoders as a padded batch) against the last hidden states and
// the pooled embeddings. LIGHT_EMBED_REPOS (comma separated folder names)
// picks some.
//
//	LIGHT_EMBED_REF=<out>/embed go test ./engine -run TestEmbedRealMatchesTransformers -v -timeout 60m
//
// Bars (hidden: relative RMS per row; embedding: 1 - cosine): CPU F32 1e-4
// and 1e-6; CUDA F32 1e-3 and 1e-5; CUDA BF16 6e-2 and 1e-3 (the first
// real run: Qwen3-Embedding-0.6B's 28 BF16 layers put its last hidden
// state 3.6-4.5e-2 off the F32 reference while the embeddings stayed
// within 8.1e-4 of 1 - cosine; at F32 the same rows are within 6e-6).
func TestEmbedRealMatchesTransformers(t *testing.T) {
	root := os.Getenv("LIGHT_EMBED_REF")
	if root == "" {
		t.Skip("set LIGHT_EMBED_REF to the folder of scripts/verify/ref_embeddings_real.py")
	}
	dirs, _ := filepath.Glob(filepath.Join(root, "*", "ref.json"))
	if len(dirs) == 0 {
		t.Fatalf("no */ref.json in %s", root)
	}
	var only []string
	if s := os.Getenv("LIGHT_EMBED_REPOS"); s != "" {
		only = strings.Split(s, ",")
	}
	type run struct {
		dev, dt     string
		hidden, cos float64
	}
	runs := []run{{"cpu", "f32", 1e-4, 1e-6}}
	if device.CUDAAvailable() {
		runs = append(runs, run{"gpu", "f32", 1e-3, 1e-5}, run{"gpu", "bf16", 6e-2, 1e-3})
	}
	report := map[string]any{}
	for _, refJSON := range dirs {
		dir := filepath.Dir(refJSON)
		name := filepath.Base(dir)
		if only != nil && !slices.Contains(only, name) {
			continue
		}
		var meta struct {
			Repo      string `json:"repo"`
			Pooling   string `json:"pooling"`
			Normalize bool   `json:"normalize"`
			Cases     []struct {
				Text, Prefix string
			} `json:"cases"`
		}
		raw, err := os.ReadFile(refJSON)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &meta); err != nil {
			t.Fatal(err)
		}
		ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		for _, r := range runs {
			t.Run(name+"/"+r.dev+"-"+r.dt, func(t *testing.T) {
				t0 := time.Now()
				e, err := LoadEmbedder(Spec{Repo: meta.Repo, Device: r.dev, DType: r.dt})
				if err != nil {
					t.Fatal(err)
				}
				if e.Text == nil {
					t.Fatalf("%s did not load as a text embedder", meta.Repo)
				}
				t.Logf("%s: %s, %s pooling, normalize %v, dim %d; loaded in %.1f s", meta.Repo, e.Text.Arch, e.Text.Pooling,
					e.Text.Normalize, e.Text.Dim, time.Since(t0).Seconds())
				if e.Text.Pooling != meta.Pooling || e.Text.Normalize != meta.Normalize {
					t.Errorf("pooling %s normalize %v, reference %s %v", e.Text.Pooling, e.Text.Normalize, meta.Pooling, meta.Normalize)
				}
				var rows [][]int64
				for i, c := range meta.Cases {
					ids := e.EncodePrefixed(c.Text, c.Prefix)
					want := tensor.MustSlice[int64](ref[fmt.Sprintf("ids.%d", i)])
					if !slices.Equal(ids, want) {
						t.Errorf("case %d (prefix %q, %.40q): ids\n got %v\nwant %v", i, c.Prefix, c.Text, ids, want)
						ids = slices.Clone(want) // the model check goes on with the reference's ids
					}
					rows = append(rows, ids)
				}
				t1 := time.Now()
				out, err := e.Text.Run(rows)
				if err != nil {
					t.Fatal(err)
				}
				el := time.Since(t1)
				worstH, worstC := 0.0, 0.0
				for i := range rows {
					h := embedRealRel(out.Hidden[i], tensor.MustSlice[float32](ref[fmt.Sprintf("hidden.%d", i)]))
					c := 1 - embedRealCos(out.Vectors[i], tensor.MustSlice[float32](ref[fmt.Sprintf("emb.%d", i)]))
					worstH, worstC = math.Max(worstH, h), math.Max(worstC, c)
					if !(h <= r.hidden) || !(c <= r.cos) {
						t.Errorf("case %d (%d tokens): hidden relative RMS %.3g (bar %g), 1 - cosine %.3g (bar %g)", i, len(rows[i]), h, r.hidden, c, r.cos)
					}
				}
				t.Logf("%d rows in %v: worst hidden relative RMS %.3g, worst 1 - cosine %.3g", len(rows), el.Round(time.Millisecond), worstH, worstC)
				report[name+"/"+r.dev+"-"+r.dt] = map[string]any{"hidden_rel_rms": worstH, "one_minus_cos": worstC, "run_s": el.Seconds()}
			})
		}
	}
	b, _ := json.MarshalIndent(report, "", " ")
	_ = os.WriteFile(filepath.Join(root, "light.json"), b, 0o644)
}

func embedRealRel(got, want []float32) float64 {
	if len(got) != len(want) {
		return math.Inf(1)
	}
	var d2, w2 float64
	for i := range want {
		d := float64(got[i]) - float64(want[i])
		d2, w2 = d2+d*d, w2+float64(want[i])*float64(want[i])
	}
	return math.Sqrt(d2 / math.Max(w2, 1e-30))
}

func embedRealCos(a, b []float32) float64 {
	if len(a) != len(b) {
		return 0
	}
	var ab, aa, bb float64
	for i := range a {
		ab, aa, bb = ab+float64(a[i])*float64(b[i]), aa+float64(a[i])*float64(a[i]), bb+float64(b[i])*float64(b[i])
	}
	return ab / math.Sqrt(aa*bb)
}

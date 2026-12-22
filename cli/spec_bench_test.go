package cli

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// bench -spec on a tiny checkpoint with a draft head: one line per prompt
// and setting, and tokens equal to plain decoding's; a model without a head
// is an error.
func TestBenchSpec(t *testing.T) {
	testfix.Need(t)
	t.Setenv("LIGHT_PERF_FILE", filepath.Join(testtmp.Dir(t), "perf.json"))
	dir := testtmp.Dir(t)
	var src = testfix.Path("../models/testdata/qwen35/tiny-mtp/")
	for _, f := range []string{src + "config.json", "../engine/testdata/tiny-chat/tokenizer.json", "../engine/testdata/tiny-chat/tokenizer_config.json"} {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if strings.HasSuffix(f, "/config.json") { // the tokenizer has 320 ids
			b = bytes.Replace(b, []byte(`"vocab_size": 128`), []byte(`"vocab_size": 320`), 1)
		}
		if err := os.WriteFile(filepath.Join(dir, filepath.Base(f)), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	w, meta, err := safetensors.LoadFiles([]string{src + "model.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	const emb = "model.embed_tokens.weight" // tied
	more, err := tensor.Zeros(w[emb].DType(), []int{320 - 128, w[emb].Dim(1)}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if w[emb], err = ops.Concat([]*tensor.Tensor{w[emb], more}, 0); err != nil {
		t.Fatal(err)
	}
	var file bytes.Buffer
	if err := safetensors.Write(&file, w, meta); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), file.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	e := engine.Entry{Kind: "safetensors", Spec: engine.Spec{ID: "tiny-mtp", Repo: dir}}
	var out bytes.Buffer
	if err := benchSpec(&out, e, "cpu", []string{"auto", "2"}, 20, modelFlags{dtype: "f32"}); err != nil {
		t.Fatalf("%v\n%s", err, out.String())
	}
	t.Log("\n" + out.String())
	if n := strings.Count(out.String(), "\n"); n != 2+3*(len(specPrompts)+1) {
		t.Errorf("%d lines", n)
	}
	if n := strings.Count(out.String(), " same"); n != 2*len(specPrompts) {
		t.Errorf("%d replies are the same, want %d", n, 2*len(specPrompts))
	}
	e.Spec = engine.Spec{ID: "tiny", Repo: "../engine/testdata/tiny-chat"}
	if err := benchSpec(&out, e, "cpu", []string{"1"}, 8, modelFlags{dtype: "f32"}); err == nil {
		t.Error("a model without a draft head is measured")
	}
}

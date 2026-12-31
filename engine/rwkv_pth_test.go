package engine

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/internal/testfix"
)

// A BlinkDL .pth folder (no config.json) loads through the engine: the
// model_type from its tensor names, the World tokenizer and chat template,
// the "\n\n" stop, and greedy decoding equal to BlinkDL's code on the tiny
// v6 checkpoint (models/testdata/rwkv6-tiny/ref.json, scripts/verify/ref_rwkv.py).
func TestRWKVPthThroughEngine(t *testing.T) {
	testfix.Need(t)
	dir := testfix.Path("../models/testdata/rwkv6-tiny")
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs    []int32 `json:"ids"`
		Greedy []int32 `json:"greedy"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	for _, repo := range []string{dir, dir + "/rwkv6-tiny.pth"} {
		m, err := Load(Spec{ID: "rwkv6-tiny", Repo: repo, Device: "cpu", DType: "f32",
			TokenizerPath: "../tokenizer/testdata/rwkv_world/rwkv_vocab_subset.txt"})
		if err != nil {
			t.Fatal(err)
		}
		if m.modelType != "rwkv6" || m.Template.Family != "rwkv" || m.hasBOS {
			t.Errorf("%s: model_type %q, template %q, BOS %v", repo, m.modelType, m.Template.Family, m.hasBOS)
		}
		if nl := m.Tok.Encode("\n\n"); len(nl) != 1 || !m.eos[int64(nl[0])] || !m.eos[0] {
			t.Errorf("%s: stops %v (want the \\n\\n token %v and 0)", repo, m.eos, nl)
		}
		_, st, err := m.GenerateTokens(t.Context(), ref.IDs, GenOpts{MaxTokens: len(ref.Greedy)}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(st.IDs, ref.Greedy) {
			t.Errorf("%s: greedy %v, want %v", repo, st.IDs, ref.Greedy)
		}
	}
}

// A cached BlinkDL repo (.pth files, no config.json) is listed per file.
func TestCatalogListsRWKVPth(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("../models/testdata/rwkv6-tiny/rwkv6-tiny.pth"))
	if err != nil {
		t.Fatal(err)
	}
	home := t.TempDir()
	t.Setenv("HF_HOME", home)
	snap := filepath.Join(home, "hub", "models--BlinkDL--rwkv-6-world", "snapshots", fakeSHA)
	if err := os.MkdirAll(snap, 0o755); err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(snap, "RWKV-x060-World-1B6-v2.1-20240328-ctx4096.pth")
	if err := os.WriteFile(file, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	entries, err := scanHFCache()
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("entries %+v", entries)
	}
	e := entries[0]
	if e.Spec.ID != "BlinkDL/rwkv-6-world/RWKV-x060-World-1B6-v2.1-20240328-ctx4096" || e.Spec.Repo != file || e.Kind != "pytorch" || e.ModelType != "rwkv6" || e.Params != "1.6B" {
		t.Errorf("entry %+v", e)
	}
}

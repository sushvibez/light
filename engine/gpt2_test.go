package engine

import (
	"encoding/json"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/models"
)

// The engine loads model_type gpt2 (the tiny checkpoint and byte-level BPE
// tokenizer of scripts/verify/ref_gpt2_tiny.py): the prompt tokenizes as
// transformers does, no BOS is added (GPT-2's tokenizer adds none) and greedy
// generation gives generate()'s tokens.
func TestGPT2EngineGreedy(t *testing.T) {
	const dir = "../models/testdata/gpt2-tiny"
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt string  `json:"prompt"`
		IDs    []int32 `json:"ids"`
		Greedy []int32 `json:"greedy"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	m, err := Load(Spec{ID: "gpt2-tiny", Repo: dir, DType: "f32", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := m.LM.(*models.GPT2); !ok {
		t.Fatalf("loaded %T", m.LM)
	}
	if m.hasBOS {
		t.Errorf("BOS %d would be prepended; GPT-2's tokenizer adds none", m.bos)
	}
	if ids := m.Tok.Encode(ref.Prompt); !slices.Equal(ids, ref.IDs) {
		t.Errorf("prompt ids %v, want %v", ids, ref.IDs)
	}
	_, st, err := m.GenerateTokens(t.Context(), ref.IDs, GenOpts{Temperature: 0, MaxTokens: len(ref.Greedy), IgnoreEOS: true}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(st.IDs, ref.Greedy) {
		t.Errorf("greedy %v, want %v", st.IDs, ref.Greedy)
	}
}

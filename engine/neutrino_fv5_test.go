package engine

import (
	"encoding/json"
	"os"
	"slices"
	"testing"
)

// The tiny Neutrino-layout FV5 GGUF (models/testdata/neutrino-fv5-tiny) as
// `light run` loads a GGUF file: tokenizer and Qwen3 chat template (the
// release's) from the metadata, the qwen3 architecture from
// general.architecture, the prompt ids and greedy reply of transformers on
// the same weights (scripts/verify/make_fv5_fixtures.py).
func TestNeutrinoFV5TinyEngine(t *testing.T) {
	dir := "../models/testdata/neutrino-fv5-tiny"
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt    string  `json:"prompt"`
		PromptIDs []int32 `json:"prompt_ids"`
		Greedy    []int32 `json:"greedy_ids"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	m, err := Load(Spec{ID: "gguf/neutrino-fv5-tiny", GGUF: dir + "/model.gguf", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	if m.Template.Source != "jinja" || m.Spec.Family != "chatml" {
		t.Fatalf("template source %q family %q", m.Template.Source, m.Spec.Family)
	}
	msgs := []Message{{Role: "user", Content: "Explain why the sky is blue."}}
	ids, err := m.PromptIDs(msgs, GenOpts{})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, ref.PromptIDs) {
		t.Fatalf("prompt ids %v\nwant %v (%q)", ids, ref.PromptIDs, ref.Prompt)
	}
	text, st, err := m.Generate(t.Context(), msgs, GenOpts{Temperature: 0, MaxTokens: len(ref.Greedy), IgnoreEOS: true}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := m.Tok.Decode(ref.Greedy); text != want || st.Tokens != len(ref.Greedy) {
		t.Fatalf("reply %q (%d tokens), want %q", text, st.Tokens, want)
	}
}

package engine

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/models"
)

// TestLLMRealGreedy checks any causal LM against
// scripts/colab/llm_greedy_check.py: the prompt's token ids (Light's
// tokenizer, with the model's BOS as PromptIDs adds it) and the greedy
// continuation of the reference's ids, as text. Runs when LIGHT_LLM_REF names
// the script's <out_dir>; LIGHT_LLM_DEVICE=cuda (default cpu), LIGHT_LLM_DTYPE
// (f32, the default, w16, or bf16 against a DTYPE=bfloat16 reference). LIGHT_LLM_GGUF=<file> loads that GGUF with its
// own tokenizer instead of the repo, against scripts/verify/ref_gguf_llamacpp.py.
func TestLLMRealGreedy(t *testing.T) {
	dir := os.Getenv("LIGHT_LLM_REF")
	if dir == "" {
		t.Skip("LIGHT_LLM_REF not set (scripts/colab/llm_greedy_check.py output)")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Repo     string  `json:"repo"`
		Prompt   string  `json:"prompt"`
		IDs      []int32 `json:"ids"`
		Greedy   []int64 `json:"greedy"`
		GreedyTx string  `json:"greedy_text"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dev := "cpu"
	if os.Getenv("LIGHT_LLM_DEVICE") == "cuda" {
		dev = "gpu"
	}
	dt := "f32"
	if d := os.Getenv("LIGHT_LLM_DTYPE"); d == "w16" || d == "bf16" {
		dt = d
	}
	spec := Spec{ID: ref.Repo, Repo: ref.Repo, DType: dt, Device: dev}
	if g := os.Getenv("LIGHT_LLM_GGUF"); g != "" {
		spec, dt = Spec{ID: ref.Repo, GGUF: g, Device: dev}, "gguf"
	}
	m, err := Load(spec)
	if err != nil {
		t.Fatal(err)
	}
	ids := m.Tok.Encode(ref.Prompt)
	if m.hasBOS && (len(ids) == 0 || int64(ids[0]) != m.bos) {
		ids = append([]int32{int32(m.bos)}, ids...)
	}
	// transformers' tokenizer adds BOS to plain text where its config says
	// so; the engine leaves it to the chat template when the model has one
	// (hasBOS is then false), so a missing leading BOS alone is not an error.
	if bos, ok := models.BOSTokenID(ref.Repo); ok && !m.hasBOS && len(ref.IDs) == len(ids)+1 &&
		int64(ref.IDs[0]) == bos && slices.Equal(ids, ref.IDs[1:]) {
		t.Logf("prompt ids match after transformers' BOS %d (the engine adds it through the chat template)", bos)
	} else if !slices.Equal(ids, ref.IDs) {
		t.Errorf("prompt ids differ:\n got %v\nwant %v", ids, ref.IDs)
	}
	text, _, err := m.GenerateTokens(t.Context(), ref.IDs, GenOpts{Temperature: 0, MaxTokens: len(ref.Greedy)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s (%s, %s): %q", ref.Repo, dev, dt, text)
	// The reference's tokens decoded by Light's tokenizer, up to the first
	// token the engine stops at: generate() runs past a chat stop token
	// (<|end|>) that is not in generation_config's eos_token_id, and its
	// text drops special tokens (StarCoder2's <NAME>) that Light prints.
	want := make([]int32, 0, len(ref.Greedy))
	for _, id := range ref.Greedy {
		if m.eos[id] {
			break
		}
		want = append(want, int32(id))
	}
	if wantTx := m.Tok.Decode(want); strings.TrimSpace(text) != strings.TrimSpace(wantTx) {
		t.Errorf("greedy text differs:\n got %q\nwant %q (reference text %q)", text, wantTx, ref.GreedyTx)
	}
}

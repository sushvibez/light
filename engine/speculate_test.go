package engine

import (
	"context"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
)

// tinyMTPChat is a chat checkpoint with an MTP head: the tiny random
// Qwen3.5 of models/testdata under tiny-chat's tokenizer.
func tinyMTPChat(t *testing.T) string {
	t.Helper()
	dir := testtmp.Dir(t)
	for _, f := range []string{testfix.Path("../models/testdata/qwen35/tiny-mtp/config.json"), testfix.Path("../models/testdata/qwen35/tiny-mtp/model.safetensors"),
		"testdata/tiny-chat/tokenizer.json", "testdata/tiny-chat/tokenizer_config.json"} {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, filepath.Base(f)), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// Speculative requests answer what plain ones do: tokens, streamed text,
// stop reason, greedy and sampled, up to an end-of-sequence token, the
// token limit and the context limit. Off by default; the head is loaded by
// the first request that wants it.
func TestSpeculateEqualsPlain(t *testing.T) {
	testfix.Need(t)
	rt := NewRuntime()
	m, err := rt.Load(Spec{ID: "tiny-mtp", Repo: tinyMTPChat(t), DType: "f32", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	lm := m.LM.(*models.Qwen35)
	run := func(ids []int32, o GenOpts) (string, Stats) {
		t.Helper()
		l, err := rt.Acquire(nil)
		if err != nil {
			t.Fatal(err)
		}
		defer l.Release()
		var streamed strings.Builder
		text, st, err := l.GenerateTokens(t.Context(), ids, o, func(d string) { streamed.WriteString(d) })
		if err != nil {
			t.Fatal(err)
		}
		if streamed.String() != text {
			t.Errorf("streamed %q, returned %q", streamed.String(), text)
		}
		return text, st
	}
	prompt := []int32{5, 17, 100, 42, 9}
	long := make([]int32, m.LM.MaxContext()-7)
	_, st := run(prompt, GenOpts{MaxTokens: 40, IgnoreEOS: true})
	if lm.MTP != nil || st.Drafted != 0 {
		t.Fatal("speculative without being asked to")
	}
	eos := m.eos
	for _, stopAt := range []int{-1, 0, 1, 7, 20} { // make that token of the greedy reply the end
		m.eos = map[int64]bool{}
		if stopAt >= 0 {
			m.eos[int64(st.IDs[stopAt])] = true
		}
		for _, o := range []GenOpts{{MaxTokens: 40}, {MaxTokens: 1}, {MaxTokens: 2}, {MaxTokens: 40, IgnoreEOS: true},
			{MaxTokens: 40, Temperature: 0.8, TopK: 20, Seed: 3}, {MaxTokens: 40, Temperature: 1, TopP: 0.9, Seed: 4}} {
			for _, ids := range [][]int32{prompt, long} {
				o.Speculate = "off"
				text, plain := run(ids, o)
				for _, s := range []string{"auto", "1", "2", "3"} {
					o.Speculate = s
					got, sp := run(ids, o)
					if got != text || !slices.Equal(sp.IDs, plain.IDs) || sp.Stop != plain.Stop || sp.Tokens != plain.Tokens || sp.PromptTokens != plain.PromptTokens {
						t.Fatalf("stop at %d, %+v:\n got %v %s\nwant %v %s", stopAt, o, sp.IDs, sp.Stop, plain.IDs, plain.Stop)
					}
					if s == "3" && plain.Tokens > 3 && sp.Drafted == 0 {
						t.Errorf("%+v: nothing drafted", o)
					}
				}
			}
		}
	}
	m.eos = eos

	// The runtime's setting is the default of requests.
	if err := rt.SetSpeculate("4"); err == nil {
		t.Error("SetSpeculate(4) is accepted")
	}
	if err := rt.SetSpeculate("2"); err != nil {
		t.Fatal(err)
	}
	if _, st := run(prompt, GenOpts{MaxTokens: 20, IgnoreEOS: true}); st.Drafted == 0 {
		t.Error("the runtime's setting is not used")
	}
	if _, st := run(prompt, GenOpts{MaxTokens: 20, IgnoreEOS: true, Speculate: "off"}); st.Drafted != 0 {
		t.Error("a request cannot turn it off")
	}
	if _, _, err := m.GenerateTokens(t.Context(), prompt, GenOpts{Speculate: "yes"}, nil); err == nil {
		t.Error("an unknown setting is accepted")
	}
	// Cancelled in the middle.
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	_, st, err = m.GenerateTokens(ctx, prompt, GenOpts{MaxTokens: 40, IgnoreEOS: true, Speculate: "3"}, func(string) { cancel() })
	if err != nil || st.Stop != "cancel" || st.Tokens >= 40 {
		t.Errorf("cancelled: %d tokens, stop %s, %v", st.Tokens, st.Stop, err)
	}
}

// A model without a head decodes plainly whatever is asked for.
func TestSpeculateWithoutHead(t *testing.T) {
	m, err := Load(Spec{ID: "tiny", Repo: "testdata/tiny-chat", DType: "f32", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	_, want, err := m.GenerateTokens(t.Context(), []int32{5, 17}, GenOpts{MaxTokens: 12, IgnoreEOS: true}, nil)
	if err != nil {
		t.Fatal(err)
	}
	_, got, err := m.GenerateTokens(t.Context(), []int32{5, 17}, GenOpts{MaxTokens: 12, IgnoreEOS: true, Speculate: "auto"}, nil)
	if err != nil || got.Drafted != 0 || !slices.Equal(got.IDs, want.IDs) {
		t.Errorf("%v, %+v, want %v", err, got, want.IDs)
	}
}

// Qwen3.5-0.8B with its real head on the CPU (F32): the plain greedy reply
// token for token, and drafts that are mostly right (a miswired head's are
// not).
func TestSpeculateQwen35SmallCPU(t *testing.T) {
	os.Setenv("HF_HUB_OFFLINE", "1")
	home, _ := os.UserHomeDir()
	if m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/*.safetensors")); len(m) == 0 {
		t.Skip("Qwen/Qwen3.5-0.8B not in HF cache")
	}
	m, err := Load(Spec{ID: "Qwen/Qwen3.5-0.8B", Repo: "Qwen/Qwen3.5-0.8B", DType: "f32", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{"Write a Python function that checks whether a number is prime, with a docstring.", "Tell me about the history of Paris."} {
		msgs := []Message{{Role: "user", Content: q}}
		var plain Stats
		for _, s := range []string{"off", "1", "3", "auto"} {
			_, st, err := m.Generate(t.Context(), msgs, GenOpts{MaxTokens: 64, Speculate: s, IgnoreEOS: true}, nil)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%-4s %5.1f tok/s, %d / %d drafts accepted, gave up: %v", s, st.TokPerSec, st.Accepted, st.Drafted, st.DraftsOff)
			if s == "off" {
				plain = st
				continue
			}
			if !slices.Equal(st.IDs, plain.IDs) {
				t.Errorf("%s:\n got %v\nwant %v", s, st.IDs, plain.IDs)
			}
			if s == "1" && st.Accepted*2 < st.Drafted {
				t.Errorf("%d of %d drafts accepted: is the head wired up right?", st.Accepted, st.Drafted)
			}
		}
	}
}

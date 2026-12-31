package engine

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/models"
)

// neutrinoPrompts are the chat turns of the real-file check; the second
// renders the template with enable_thinking false.
var neutrinoPrompts = []struct {
	text    string
	noThink bool
}{
	{"Explain why the sky is blue.", false},
	{"Write a haiku about a lighthouse in winter.", true},
}

// neutrinoRawPrompts are the plain-text prompts for a base pack with no
// chat template (Neutrino-0.6B, the draft), tokenized as they are.
var neutrinoRawPrompts = []string{
	"The three laws of thermodynamics state that",
	"def fibonacci(n):\n",
}

// TestNeutrinoFV5RealGreedy checks the Neutrino-8B GGUF pack
// (gguf/neutrino-8b-fv5.gguf) against the llama.cpp fork it was released
// for (branch fermion-fv5, tools/fermion-greedy). LIGHT_NEUTRINO_GGUF names
// the file and LIGHT_NEUTRINO_DIR a work folder:
//
//  1. a first run writes prompts.txt (Light's chat template and tokenizer,
//     one comma-separated id line per prompt), prompts_text.json (the
//     rendered prompts) and light.txt (Light's 32 greedy ids per prompt);
//  2. the fork then runs on them: `llama-tokenize -f` on each rendered
//     prompt into fork_tok.txt, and `llama-fermion-greedy --prompts
//     prompts.txt --ref light.txt --steps 32 --out fork.json` (its free-run
//     ids, plus a teacher-forced pass on Light's ids that lists every step
//     where its argmax differs, with the logit margin);
//  3. a second run compares: same prompt ids, same greedy ids, no forced
//     mismatch.
//
// LIGHT_NEUTRINO_RAW=1 is for a base pack with no chat template
// (gguf/neutrino-0.6b-base-fv5.gguf of fermionresearch/Neutrino-0.6B, the
// draft, with a tied FV5B head): the prompts are neutrinoRawPrompts as
// plain text, and the fork's llama-tokenize runs on them as they are.
func TestNeutrinoFV5RealGreedy(t *testing.T) {
	path, dir := os.Getenv("LIGHT_NEUTRINO_GGUF"), os.Getenv("LIGHT_NEUTRINO_DIR")
	if path == "" || dir == "" {
		t.Skip("LIGHT_NEUTRINO_GGUF and LIGHT_NEUTRINO_DIR not set")
	}
	base := os.Getenv("LIGHT_NEUTRINO_RAW") == "1"
	steps := 32
	t0 := time.Now()
	id := "neutrino-8b-fv5"
	if base {
		id = "neutrino-0.6b-base-fv5"
	}
	m, err := Load(Spec{ID: id, GGUF: path, Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %v (%d parameters)", time.Since(t0).Round(time.Millisecond), m.LM.ParamCount())

	var promptLines, lightLines []string
	var rendered []string
	var gen [][]int64
	prompts := neutrinoPrompts
	if base {
		prompts = nil
		for _, p := range neutrinoRawPrompts {
			prompts = append(prompts, struct {
				text    string
				noThink bool
			}{text: p})
		}
	}
	for _, p := range prompts {
		msgs := []Message{{Role: "user", Content: p.text}}
		opts := GenOpts{NoThink: p.noThink}
		var ids []int32
		if base {
			ids = m.Tok.Encode(p.text)
		} else if ids, err = m.PromptIDs(msgs, opts); err != nil {
			t.Fatal(err)
		}
		if base {
			rendered = append(rendered, p.text)
		} else if p.noThink {
			s, err := renderJinja(m.Template.Jinja, msgs, map[string]any{"enable_thinking": false})
			if err != nil {
				t.Fatal(err)
			}
			rendered = append(rendered, s)
		} else {
			rendered = append(rendered, m.Prompt(msgs))
		}
		prompt := make([]int64, len(ids))
		for i, id := range ids {
			prompt[i] = int64(id)
		}
		// Greedy with the KV cache, recording the top-2 margin per step.
		cache := models.NewKVCache(m.LM.NumLayers())
		tp := time.Now()
		row, err := m.step(prompt, cache)
		if err != nil {
			t.Fatal(err)
		}
		prefill := time.Since(tp)
		var out []int64
		minMargin := math.Inf(1)
		td := time.Now()
		for s := range steps {
			best, second := 0, -1
			for i, v := range row {
				if v > row[best] {
					second, best = best, i
				} else if i != best && (second < 0 || v > row[second]) {
					second = i
				}
			}
			minMargin = min(minMargin, float64(row[best]-row[second]))
			out = append(out, int64(best))
			if s+1 < steps {
				if row, err = m.step([]int64{int64(best)}, cache); err != nil {
					t.Fatal(err)
				}
			}
		}
		dec := time.Since(td)
		gen = append(gen, out)
		t.Logf("prompt %q: %d tokens, prefill %.1f tok/s, decode %.2f tok/s, min top-2 margin %.4f", p.text, len(prompt),
			float64(len(prompt))/prefill.Seconds(), float64(steps-1)/dec.Seconds(), minMargin)
		t.Logf("  ids %v", out)
		t.Logf("  text %q", m.Tok.Decode(toI32(out)))
		promptLines = append(promptLines, joinIDs(prompt))
		lightLines = append(lightLines, joinIDs(out))
	}

	receipt := filepath.Join(dir, "fork.json")
	if _, err := os.Stat(receipt); err != nil {
		write := func(name, s string) {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(s), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		write("prompts.txt", strings.Join(promptLines, "\n")+"\n")
		write("light.txt", strings.Join(lightLines, "\n")+"\n")
		js, _ := json.Marshal(rendered)
		write("prompts_text.json", string(js))
		t.Logf("wrote prompts.txt, light.txt, prompts_text.json in %s; run the fork, then this test again", dir)
		return
	}

	// The fork's tokenization of the rendered prompts.
	if raw, err := os.ReadFile(filepath.Join(dir, "fork_tok.txt")); err == nil {
		lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
		if len(lines) != len(promptLines) {
			t.Fatalf("fork_tok.txt has %d lines, want %d", len(lines), len(promptLines))
		}
		for i, l := range lines {
			if got := joinIDs(parseIDs(t, l)); got != promptLines[i] {
				t.Errorf("prompt %d ids: Light %s, fork %s", i, promptLines[i], got)
			}
		}
	} else {
		t.Log("no fork_tok.txt: prompt tokenization not compared")
	}

	raw, err := os.ReadFile(receipt)
	if err != nil {
		t.Fatal(err)
	}
	var fork struct {
		Prompts []struct {
			PromptIDs  []int64 `json:"prompt_ids"`
			FreeIDs    []int64 `json:"free_ids"`
			MinMargin  float64 `json:"free_min_top2_margin"`
			FirstDiv   int     `json:"first_divergence"`
			Mismatches []struct {
				Step   int     `json:"step"`
				Got    int64   `json:"got"`
				Want   int64   `json:"want"`
				Margin float64 `json:"margin"`
			} `json:"forced_mismatches"`
		} `json:"prompts"`
		Totals struct {
			PromptTokPerS float64 `json:"prompt_tok_per_s"`
			GenTokPerS    float64 `json:"gen_tok_per_s"`
		} `json:"totals"`
		Threads int `json:"n_threads"`
	}
	if err := json.Unmarshal(raw, &fork); err != nil {
		t.Fatal(err)
	}
	if len(fork.Prompts) != len(gen) {
		t.Fatalf("fork ran %d prompts, want %d", len(fork.Prompts), len(gen))
	}
	for i, p := range fork.Prompts {
		if joinIDs(p.PromptIDs) != promptLines[i] {
			t.Errorf("prompt %d: the fork ran other prompt ids", i)
		}
		n := min(len(p.FreeIDs), len(gen[i]))
		same := 0
		for same < n && p.FreeIDs[same] == gen[i][same] {
			same++
		}
		t.Logf("prompt %d: %d of %d greedy ids equal; fork min top-2 margin %.4f; %d forced mismatches %+v",
			i, same, n, p.MinMargin, len(p.Mismatches), p.Mismatches)
		if !slices.Equal(p.FreeIDs[:n], gen[i][:n]) {
			t.Errorf("prompt %d: greedy ids differ at %d:\n Light %v\n fork  %v", i, same, gen[i], p.FreeIDs)
		}
		if len(p.Mismatches) > 0 {
			t.Errorf("prompt %d: the fork's argmax differs from Light's at %d teacher-forced steps", i, len(p.Mismatches))
		}
	}
	t.Logf("fork (%d threads): prefill %.1f tok/s, decode %.2f tok/s", fork.Threads, fork.Totals.PromptTokPerS, fork.Totals.GenTokPerS)
}

func joinIDs(ids []int64) string {
	s := make([]string, len(ids))
	for i, id := range ids {
		s[i] = strconv.FormatInt(id, 10)
	}
	return strings.Join(s, ",")
}

// parseIDs reads "1, 2, 3", "[1, 2, 3]" or "1,2,3".
func parseIDs(t *testing.T, s string) []int64 {
	t.Helper()
	var out []int64
	for f := range strings.FieldsFuncSeq(s, func(r rune) bool { return r == ',' || r == '[' || r == ']' || r == ' ' }) {
		v, err := strconv.ParseInt(f, 10, 64)
		if err != nil {
			t.Fatal(fmt.Errorf("token id %q: %w", f, err))
		}
		out = append(out, v)
	}
	return out
}

func toI32(ids []int64) []int32 {
	out := make([]int32, len(ids))
	for i, id := range ids {
		out[i] = int32(id)
	}
	return out
}

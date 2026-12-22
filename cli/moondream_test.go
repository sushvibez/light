package cli

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// moondreamTinyDir copies the tiny Moondream (models/testdata/moondream-tiny)
// with a tokenizer block whose template ids fit its 64-token vocabulary,
// and writes a 64-token byte-level BPE tokenizer.json with starmie-v1's
// pre-tokenizer; returns the folder and the tokenizer path.
func moondreamTinyDir(t *testing.T) (string, string) {
	t.Helper()
	var td = testfix.Path("../models/testdata/moondream-tiny/")
	dir := testtmp.Dir(t)
	w, err := os.ReadFile(td + "model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), w, 0o644); err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	b, err := os.ReadFile(td + "config.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg["config"].(map[string]any)["tokenizer"] = map[string]any{
		"bos_id": 0, "eos_id": 0, "answer_id": 3, "thinking_id": 4, "coord_id": 5, "size_id": 6,
		"templates": map[string]any{
			"caption": map[string][]int{"short": {1, 20, 2, 26, 3}, "normal": {1, 20, 2, 21, 3}, "long": {1, 20, 2, 28, 3}},
			"query":   map[string][]int{"prefix": {1, 22, 2}, "suffix": {3}},
			"detect":  map[string][]int{"prefix": {1, 23, 24, 2}, "suffix": {3}},
			"point":   map[string][]int{"prefix": {1, 25, 2}, "suffix": {3}},
		},
	}
	if b, err = json.Marshal(cfg); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	// ids 30..55 a..z, 56 the byte-level space, 57..63 the digits 0..6,
	// the rest placeholders.
	vocab := map[string]int{}
	for i := range 64 {
		var s string
		switch {
		case i >= 30 && i <= 55:
			s = string(rune('a' + i - 30))
		case i == 56:
			s = "Ġ"
		case i >= 57:
			s = string(rune('0' + i - 57))
		default:
			s = fmt.Sprintf("<t%d>", i)
		}
		vocab[s] = i
	}
	tok := map[string]any{
		"version": "1.0",
		"model":   map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{}},
		"pre_tokenizer": map[string]any{"type": "Sequence", "pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{"Regex": `(?<=\d)(?=(?:\d{3})+(?!\d))|(?<=\D)(?=\d)|(?<=\d)(?=\D)|(?<=-)(?=\|)|(?<=\|)(?=-)`},
				"behavior": "Isolated", "invert": false},
			map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
		}},
		"decoder": map[string]any{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
	}
	if b, err = json.Marshal(tok); err != nil {
		t.Fatal(err)
	}
	tp := filepath.Join(dir, "tokenizer.json")
	if err := os.WriteFile(tp, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir, tp
}

// light vision -model <Moondream folder>: caption, query, detect and point
// on the tiny weights (random, so only the output shape is checked).
func TestVisionMoondreamCommand(t *testing.T) {
	testfix.Need(t)
	dir, tp := moondreamTinyDir(t)
	img := testfix.Path("../models/testdata/moondream-tiny/image.png")
	base := []string{"-device", "cpu", "-model", dir, "-tokenizer", tp, "-max-tokens", "6"}
	for _, task := range [][]string{{"-task", "caption"}, {"-task", "query", "-text", "what is 1234"}} {
		out := runLight(t, cmdVision, append(append(append([]string{}, base...), task...), img)...)
		if strings.TrimSpace(out) == "" {
			t.Fatalf("%v: empty answer", task)
		}
		t.Logf("%v: %q", task, strings.TrimSpace(out))
	}
	for _, task := range []string{"detect", "point"} {
		out := runLight(t, cmdVision, append(append([]string{}, base...), "-task", task, "-text", "cat", "-max-objects", "3", img)...)
		var res map[string][]map[string]any
		if err := json.Unmarshal([]byte(out), &res); err != nil {
			t.Fatalf("%s: not JSON: %v\n%s", task, err, out)
		}
		key := map[string]string{"detect": "objects", "point": "points"}[task]
		if len(res[key]) == 0 || len(res[key]) > 3 {
			t.Fatalf("%s: %d %s, want 1 to 3\n%s", task, len(res[key]), key, out)
		}
		t.Logf("%s: %d %s", task, len(res[key]), key)
	}
}

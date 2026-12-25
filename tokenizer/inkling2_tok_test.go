package tokenizer

import (
	"os"
	"path/filepath"
	"testing"
)

// Inkling-2-Mini (thinkingmachines/Inkling-2-Mini tokenizer.json, with its
// tokenizer_config.json): a 200k byte-level BPE with the GPT-4o split regex
// and the release's own merges and special tokens. Reference ids from
// transformers 5.27.1 (AutoTokenizer, add_special_tokens=False).
var inkling2TokRef = map[string][]int32{
	"<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Explain in one sentence why the sky is usually blue.<|end_message|><|message_model|>": {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 100887, 149881, 150011, 156021, 151661, 149876, 158808, 149884, 152978, 152778, 13, 200010, 200001},
	"Hello world!  Multiple   spaces\n\nand newlines\r\n 12345 numbers, Ünïcödé, 日本語テキスト, it's don't I'LL 🙂":                                                                                          {32269, 150770, 0, 220, 168168, 149859, 156465, 68014, 276, 150046, 69645, 68247, 220, 70904, 68358, 150920, 11, 151995, 77, 138472, 5176, 68096, 11, 220, 90626, 22912, 2804, 2064, 3527, 3529, 11, 149921, 6, 82, 150388, 6, 83, 149904, 6, 145896, 220, 104523},
	"def f(x):\n    return x**2  # comment\n\tTabs nbsp — dashes … 3.14159e-10 ٣٤٥ हिन्दी":                                                                                                            {1719, 149983, 7, 87, 8, 25, 198, 149862, 150583, 149924, 145054, 17, 220, 196994, 151522, 198, 197, 51, 31029, 1377, 32054, 150220, 149999, 31642, 151105, 220, 18, 13, 73388, 69022, 68, 12, 68026, 220, 119077, 121933, 121801, 220, 117266},
}

func TestInkling2TokenizerMatchesHF(t *testing.T) {
	home, _ := os.UserHomeDir()
	paths, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*/tokenizer.json"))
	if len(paths) == 0 {
		t.Skip("thinkingmachines/Inkling-2-Mini tokenizer.json not in HF cache")
	}
	tok, err := Load(paths[0])
	if err != nil {
		t.Fatal(err)
	}
	for text, ids := range inkling2TokRef {
		got := tok.Encode(text)
		if len(got) != len(ids) {
			t.Errorf("%q: got %v want %v", text, got, ids)
			continue
		}
		for i := range ids {
			if got[i] != ids[i] {
				t.Errorf("%q: got %v want %v", text, got, ids)
				break
			}
		}
		if d := tok.Decode(got); d != text {
			t.Errorf("decode %q != %q", d, text)
		}
	}
}

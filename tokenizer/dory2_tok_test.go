package tokenizer

import (
	"os"
	"path/filepath"
	"testing"
)

// Nemotron Dory2.0 (nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
// tokenizer.json): the 131k byte-level BPE of the Nemotron 3 family, with
// its <|im_start|> / <|im_end|> / <think> special tokens. Reference ids from
// transformers 5.27.1 (PreTrainedTokenizerFast, the tokenizer_class the
// release names; add_special_tokens=False); the first string is the chat
// template's render of one user message with the generation prompt.
var dory2TokRef = map[string][]int32{
	"<|im_start|>system\n<|im_end|>\n<|im_start|>user\nExplain in one sentence why the sky is usually blue.<|im_end|>\n<|im_start|>assistant\n<think>\n": {10, 25708, 1010, 11, 1010, 10, 3263, 1010, 2763, 44122, 1294, 1925, 19286, 5782, 1278, 21283, 1395, 7754, 10991, 1046, 11, 1010, 10, 1503, 19464, 1010, 12, 1010},
	"Hello world!  Multiple   spaces\n\nand newlines\r\n 12345 numbers, Ünïcödé, 日本語テキスト, it's don't I'LL 🙂":                                             {22177, 4304, 1033, 1032, 39321, 1256, 18971, 1267, 1421, 1875, 21067, 1013, 1010, 1032, 1049, 1050, 1051, 1052, 1053, 8091, 1044, 87171, 105678, 29487, 1337, 1044, 30367, 15199, 7282, 14742, 13854, 1044, 1494, 1681, 2607, 2405, 1362, 1039, 23947, 119685, 1153, 1130},
	"def f(x):\n    return x**2  # comment\n\tTabs nbsp — dashes … 3.14159e-10 ٣٤٥ हिन्दी":                                                               {3149, 1284, 4790, 3640, 1293, 1850, 2460, 1438, 1050, 1032, 2569, 7739, 1010, 1009, 71980, 62646, 2308, 2251, 1266, 45862, 11180, 1032, 1051, 1046, 1049, 1052, 1049, 1053, 1057, 1101, 1045, 1049, 1048, 1032, 77729, 83626, 76889, 109040, 2063},
}

func TestDory2TokenizerMatchesHF(t *testing.T) {
	home, _ := os.UserHomeDir()
	paths, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/snapshots/*/tokenizer.json"))
	if len(paths) == 0 {
		t.Skip("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 tokenizer.json not in HF cache")
	}
	tok, err := Load(paths[0])
	if err != nil {
		t.Fatal(err)
	}
	for text, ids := range dory2TokRef {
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

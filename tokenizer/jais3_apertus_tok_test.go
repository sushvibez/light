package tokenizer

import (
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// Jais 3 (inception42/Jais-3-0.9B tokenizer.json, 64k byte-level BPE): a
// Split regex with `(?i:…)`, `\p{M}` and `\u200C` / `\u200D` escapes that
// RE2 spells `\x{…}`, and an NFC normalizer.
// Reference ids from tokenizers 0.23.3: Tokenizer.from_file(path).encode(
// text, add_special_tokens=False).ids.
var jais3TokRef = map[string][]int32{
	"Hello world!  Multiple   spaces\n\nand newlines\r\n 12345 numbers, Ünïcödé, 日本語テキスト, it's don't I'LL": {16977, 2169, 2, 222, 31833, 258, 16120, 492, 465, 948, 11292, 1099, 222, 4050, 921, 7283, 13, 13997, 79, 19659, 68, 1378, 69, 489, 13, 222, 15705, 22174, 8888, 8624, 13603, 13, 497, 552, 1824, 1037, 372, 8, 925},
	"مرحبا بالعالم! كيف حالك اليوم؟ العربية لغة جميلة، والأرقام ١٢٣ و 456.":                                {1303, 364, 4287, 13212, 1344, 2, 5650, 568, 5840, 2414, 7413, 4080, 29726, 31843, 1341, 4030, 22994, 222, 151, 96, 151, 97, 151, 98, 340, 222, 9307, 15},
	"Zero\u200cwidth\u200djoiners and النص\u200cالعربي":                                                    {44220, 36764, 7538, 16441, 15984, 440, 328, 17594, 36764, 6205, 3523},
	"def f(x):\n    return x**2  # comment\n":                                                              {1883, 297, 4546, 1464, 326, 1149, 1570, 825, 19, 222, 1003, 5368, 200},
	"<|user_start|>Hi<|user_end|><|assistant_start|><thought>think</thought>ok<answer>4</answer>":          {64037, 12097, 64038, 64039, 46507, 2670, 31, 57050, 968, 433, 2670, 31, 579, 29, 18188, 31, 21, 968, 18188, 31},
	"Grüezi mitenand! Wie gaht's? Ça va très bien, merci.":                                                 {3848, 772, 70, 8569, 3798, 272, 465, 2, 44347, 31365, 487, 552, 32, 12552, 66, 13618, 12844, 7815, 13, 3925, 1493, 15},
	"<think>plan</think>  Answer <image> here <|inner_suffix|>  x":                                         {46507, 1012, 31, 16009, 968, 57050, 31, 222, 33026, 222, 64031, 2059, 884, 93, 15600, 1512, 19147, 93, 31, 222, 1570},
	"Hi <|channel>thought\n y": {12097, 884, 93, 28244, 31, 433, 2670, 200, 357},
}

// Apertus 1.5 (swiss-ai/tiny-processor-apertus1p5: the Apertus 1.5
// tokenizer pipeline with a 656-token vocabulary, kept in
// models/testdata/apertus15-tiny; the real one is 44 MB): a normalizer of
// Replace steps ("<think>" / "<thought>" -> "<|inner_prefix|>", "<answer>"
// dropped, "<|inner_suffix|>" swallows the whitespace after it, "<image>"
// -> "<|image|>") and added tokens marked normalized, which are matched in
// the normalized text only. Reference as above.
var apertus15TokRef = map[string][]int32{
	"Hello world!  Multiple   spaces\n\nand newlines\r\n 12345 numbers, Ünïcödé, 日本語テキスト, it's don't I'LL": {92, 319, 128, 131, 305, 290, 128, 120, 53, 52, 393, 386, 136, 125, 132, 302, 276, 285, 132, 433, 284, 287, 441, 328, 121, 139, 128, 279, 284, 33, 30, 52, 69, 70, 71, 72, 73, 328, 423, 118, 448, 64, 512, 176, 130, 215, 195, 119, 215, 202, 120, 357, 64, 52, 250, 171, 185, 250, 176, 192, 252, 190, 178, 516, 154, 489, 193, 489, 205, 516, 156, 64, 514, 59, 135, 286, 283, 59, 136, 382, 59, 96, 96},
	"Zero\u200cwidth\u200djoiners and النص\u200cالعربي":                                                    {110, 278, 131, 307, 160, 139, 347, 431, 307, 161, 126, 131, 279, 448, 341, 395, 365, 236, 201, 307, 160, 370, 236, 205, 372, 236, 188, 359},
	"def f(x):\n    return x**2  # comment\n":                                                              {120, 121, 122, 304, 60, 140, 61, 78, 30, 313, 364, 136, 348, 130, 52, 140, 458, 70, 52, 52, 55, 457, 496, 30},
	"<|user_start|>Hi<|user_end|><|assistant_start|><thought>think</thought>ok<answer>4</answer>":          {12, 92, 125, 13, 14, 4, 431, 279, 127, 5, 131, 127, 6, 72, 7},
	"Grüezi mitenand! Wie gaht's? Ça va très bien, merci.":                                                 {91, 134, 215, 208, 121, 142, 125, 303, 296, 282, 291, 120, 53, 508, 406, 363, 117, 498, 59, 135, 83, 512, 155, 117, 350, 117, 277, 134, 215, 188, 135, 309, 125, 282, 64, 303, 278, 119, 125, 66},
	"<think>plan</think>  Answer <image> here <|inner_suffix|>  x":                                         {4, 517, 291, 5, 52, 369, 130, 135, 139, 278, 52, 524, 330, 278, 121, 52, 5, 140},
	"Hi <|channel>thought\n y": {92, 125, 52, 4, 424},
}

func checkTokRef(t *testing.T, path string, ref map[string][]int32) {
	t.Helper()
	tk, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	for text, want := range ref {
		if got := tk.Encode(text); !slices.Equal(got, want) {
			t.Errorf("%q:\n got  %v\n want %v", text, got, want)
		}
	}
}

func TestJais3TokenizerMatchesHF(t *testing.T) {
	home, _ := os.UserHomeDir()
	paths, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--inception42--Jais-3-0.9B/snapshots/*/tokenizer.json"))
	if len(paths) == 0 {
		t.Skip("inception42/Jais-3-0.9B tokenizer.json not in HF cache (hf download inception42/Jais-3-0.9B tokenizer.json tokenizer_config.json: 5 MB)")
	}
	checkTokRef(t, paths[0], jais3TokRef)
}

func TestApertus15TokenizerMatchesHF(t *testing.T) {
	testfix.Need(t)
	checkTokRef(t, testfix.Path("../models/testdata/apertus15-tiny/tokenizer.json"), apertus15TokRef)
}

// Jais 3 inputs that NFC changes (combining marks; reference as above,
// where the tokenizer's normalizer gives unicodedata's NFC of each).
var jais3NFCTokRef = map[string][]int32{
	"Cafe\u0301 re\u0301sume\u0301 nai\u0308ve A\u030a \u212b \u2126hm":                                                                              {36, 1869, 489, 14129, 409, 489, 1071, 19659, 370, 732, 229, 732, 229, 4314, 104, 14790},
	"\u0645\u064e\u0651\u0631\u0651\u064e \u0627\u0644\u0644\u0651\u064e\u0647 \u0623\u064e\u062d\u0652\u0645\u064e\u062f \u0627\u0653 \u0627\u0654": {269, 14163, 276, 14163, 1142, 14163, 315, 405, 2677, 364, 61505, 49775, 1014, 405},
	"Vie\u0323\u0302t Nam ti\u00ea\u0301ng Vi\u1ec7t q\u0307\u0323 s\u0323\u0307":                                                                    {25116, 25966, 85, 17733, 9304, 23502, 1121, 13827, 25966, 85, 6469, 138, 98, 138, 231, 222, 41239, 104},
	"\u1100\u1161\u11a8 \u1112\u1161\u11ab\u1100\u1173\u11af \ud55c\uae00":                                                                           {15790, 225, 222, 23544, 23697, 224, 222, 23544, 23697, 224},
	"\u0915\u093c \u0958 \u05e9\u05c1\u05bc a\u0328\u0301 \u1e9b\u0323":                                                                              {685, 1797, 477, 1797, 44144, 148, 122, 149, 225, 10330, 229, 53247, 222, 6818, 251, 138, 98},
	"\u0301leading mark, x\u0335\u0301\u0327y":                                                                                                       {53247, 47923, 5610, 13, 1570, 138, 115, 138, 102, 53247, 90},
}

func TestJais3TokenizerNFC(t *testing.T) {
	home, _ := os.UserHomeDir()
	paths, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--inception42--Jais-3-0.9B/snapshots/*/tokenizer.json"))
	if len(paths) == 0 {
		t.Skip("inception42/Jais-3-0.9B tokenizer.json not in HF cache (hf download inception42/Jais-3-0.9B tokenizer.json tokenizer_config.json: 5 MB)")
	}
	checkTokRef(t, paths[0], jais3NFCTokRef)
}

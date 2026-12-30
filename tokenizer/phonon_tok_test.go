package tokenizer

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// Phonon (gradium/phonon-31m-en tokenizer.5.0.0.json, the file transformers 5
// loads): a 4000-piece Unigram whose normalizer is Pocket TTS's text
// preparation (quotes and accents folded, : ; ( ) to commas, punctuation
// before . or , dropped, the first letter capitalised, a final period),
// several steps of it written with look-around. Normalised text and ids
// from transformers 5.24.1 (add_special_tokens=False).
var phononTokRef = []struct {
	text, norm string
	ids        []int32
}{
	{"hello world", "▁Hello world.", []int32{3248, 956, 663}},
	{"Wait... what?", "▁Wait. what?", []int32{3731, 663, 695, 691}},
	{"Prices: $5, (approx) ; ok", "▁Prices, $5, approx, ok.", []int32{2369, 1314, 662, 661, 1403, 856, 661, 1774, 1352, 661, 660, 2451, 663}},
	{"“Quoted” text — dash", "▁\"Quoted\" text dash.", []int32{660, 3915, 2714, 887, 1537, 678, 3915, 2374, 1155, 1114, 663}},
	{"it's ‘fine’", "▁It's 'fine'", []int32{735, 664, 662, 660, 664, 961, 1165, 664}},
	{"Naïve café à la carte", "▁Naïve café à la carte.", []int32{1560, 599, 579, 717, 723, 2758, 1053, 2722, 993, 1142, 893, 663}},
	{"x   y\tz", "▁X y z.", []int32{2573, 1023, 660, 1152, 663}},
	{"Done!'", "▁Done!", []int32{1505, 738, 1367}},
	{"a 3.5 km run , then rest .", "▁A 3.5 km run, then rest.", []int32{803, 660, 873, 663, 856, 1588, 684, 1221, 661, 753, 1435, 663}},
	{"time 10:30 or note: this", "▁Time 10:30 or note, this.", []int32{3342, 660, 748, 720, 462, 873, 720, 711, 3084, 661, 688, 663}},
	{"H₂O and x²", "▁H2O and x².", []int32{1543, 769, 1426, 670, 660, 1352, 598, 582, 663}},
	{"école", "▁École.", []int32{660, 599, 541, 1130, 814, 663}},
	{"Is it 42", "▁Is it 42.", []int32{666, 662, 675, 660, 924, 769, 663}},
	{"  spaces around  ", "▁Spaces around.", []int32{2196, 2246, 662, 660, 923, 663}},
	{"Ok \" \"", "▁Ok \"", []int32{1082, 903, 660, 3915}},
	{"end with quote\"\"", "▁End with quote.", []int32{2434, 706, 692, 2045, 663}},
	{"tom & jerry @ 5pm #1", "▁Tom & jerry @ 5pm #1.", []int32{2655, 660, 3493, 1664, 731, 1007, 660, 468, 660, 856, 809, 684, 660, 439, 748, 663}},
	{"Hello from Phonon.", "▁Hello from Phonon.", []int32{3248, 744, 949, 1286, 697, 860, 663}},
}

func TestPhononTokenizerMatchesHF(t *testing.T) {
	// the release's file, kept with the tiny model fixture
	path := filepath.Join("..", "models", "testdata", "phonon-tiny", "tokenizer.5.0.0.json")
	if _, err := os.Stat(path); err != nil {
		t.Skip(err)
	}
	tok, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	u, ok := tok.(*Unigram)
	if !ok {
		t.Fatalf("got %T, want *Unigram", tok)
	}
	for _, c := range phononTokRef {
		if got := u.normalizer.apply(c.text); got != c.norm {
			t.Errorf("%q: normalised to %q, want %q", c.text, got, c.norm)
		}
		if got := tok.Encode(c.text); !slices.Equal(got, c.ids) {
			t.Errorf("%q: got %v want %v", c.text, got, c.ids)
		}
	}
	if got := tok.Encode("<|audio_prompt|><|audio_prompt|>Hi there<|audio_bos|>"); !slices.Equal(got[:2], []int32{5, 5}) || got[len(got)-1] != 4 {
		t.Errorf("special tokens: got %v", got)
	}
}

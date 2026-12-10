package tokenizer

import (
	"slices"
	"testing"
)

// starmieSplit against tokenizers' pre_tokenize_str on moondream/starmie-v1
// (spaces shown there as the byte-level G-dot).
func TestStarmieSplit(t *testing.T) {
	for _, c := range []struct {
		in   string
		want []string
	}{
		{"abc1234567-|x 7 ab|-c", []string{"abc", "1", "234", "567", "-", "|x ", "7", " ab|", "-c"}},
		{"What is 12 + 3,000?", []string{"What is ", "12", " + ", "3", ",", "000", "?"}},
		{" person", []string{" person"}},
		{"١٢٣٤ x", []string{"١", "٢٣٤", " x"}},
	} {
		if got := starmieSplit(c.in); !slices.Equal(got, c.want) {
			t.Errorf("%q: %q, want %q", c.in, got, c.want)
		}
	}
}

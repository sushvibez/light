package tokenizer

import "testing"

// Expected values from Python 3: bytes.decode("utf-8", errors="replace").
func TestReplaceInvalidUTF8(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"plain", "plain"},
		{"ସା\xe0", "ସା�"},                       // cut after the lead byte
		{"ସା\xe0\xac", "ସା�"},                   // cut after two of three bytes
		{"a\xe0\x80b", "a��b"},                  // E0 needs A0..BF next
		{"\xed\xa0\x80", "���"},                 // surrogate
		{"\xf0\x9f\x98", "�"},                   // truncated emoji
		{"\xf0\x9f\x98\x80\xff", "\U0001F600�"}, // valid then invalid
		{"\x80\x80", "��"},                      // lone continuations
		{"\xc0\xaf", "��"},                      // overlong
		{"\xf4\x90\x80\x80", "����"},
	} {
		if got := ReplaceInvalidUTF8(c.in); got != c.want {
			t.Errorf("%q: got %q, want %q", c.in, got, c.want)
		}
	}
}

package tokenizer

import "testing"

// Expected forms from Python's unicodedata.normalize (Unicode 15): composed
// and decomposed Latin, a singleton (U+212B), Arabic shadda / fatha out of
// canonical order, Vietnamese stacked marks, conjoining Hangul jamo, a
// composition exclusion (U+0958), Hebrew points, a leading mark, blocked
// marks and a supplementary-plane composite (Kaithi U+1109A).
var nfcCases = []struct{ in, nfc, nfd string }{
	{"Cafe\u0301 A\u030a \u212b \u2126", "Caf\u00e9 \u00c5 \u00c5 \u03a9", "Cafe\u0301 A\u030a A\u030a \u03a9"},
	{"\u0645\u064e\u0651\u0631\u0651\u064e \u0627\u0653", "\u0645\u064e\u0651\u0631\u064e\u0651 \u0622", "\u0645\u064e\u0651\u0631\u064e\u0651 \u0627\u0653"},
	{"Vie\u0323\u0302t q\u0307\u0323", "Vi\u1ec7t q\u0323\u0307", "Vie\u0323\u0302t q\u0323\u0307"},
	{"\u1100\u1161\u11a8 \ud55c\u1100\u1173\u11af", "\uac01 \ud55c\uae00", "\u1100\u1161\u11a8 \u1112\u1161\u11ab\u1100\u1173\u11af"},
	{"\u0915\u093c \u0958 \u05e9\u05c1\u05bc", "\u0915\u093c \u0915\u093c \u05e9\u05bc\u05c1", "\u0915\u093c \u0915\u093c \u05e9\u05bc\u05c1"},
	{"\u0301x\u0335\u0301\u0327y \U0001109a \U00011099\U000110ba", "\u0301x\u0335\u0327\u0301y \U0001109a \U0001109a", "\u0301x\u0335\u0327\u0301y \U00011099\U000110ba \U00011099\U000110ba"},
	{"plain ascii", "plain ascii", "plain ascii"},
}

func TestNFCAndNFD(t *testing.T) {
	for _, c := range nfcCases {
		if got := nfcString(c.in); got != c.nfc {
			t.Errorf("NFC %+q: got %+q want %+q", c.in, got, c.nfc)
		}
		if got := nfdString(c.in); got != c.nfd {
			t.Errorf("NFD %+q: got %+q want %+q", c.in, got, c.nfd)
		}
	}
}

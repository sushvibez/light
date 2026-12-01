package g2p

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// lexiconOrSkip loads the dictionaries when they are already cached (tests
// do not download).
func lexiconOrSkip(t *testing.T) *G2P { return dialectOrSkip(t, false) }

func dialectOrSkip(t *testing.T, british bool) *G2P {
	t.Helper()
	pre := "us"
	if british {
		pre = "gb"
	}
	for _, f := range []string{pre + "_gold.json", pre + "_silver.json"} {
		if _, err := os.Stat(filepath.Join(LexiconDir(), f)); err != nil {
			t.Skipf("misaki dictionaries not cached in %s (light tts downloads them)", LexiconDir())
		}
	}
	g, err := newEnglish(british)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// misaki 0.9.4 (spaCy en_core_web_sm, no espeak) on testdata/sentences.txt:
// scripts/verify/ref_kokoro_real.py --g2p.
func TestEnglishMatchesMisaki(t *testing.T) { checkMisaki(t, false, "testdata/misaki.json") }

// The same sentences in British English (KPipeline lang_code "b"):
// scripts/verify/ref_kokoro_real.py --g2p --gb.
func TestBritishMatchesMisaki(t *testing.T) { checkMisaki(t, true, "testdata/misaki_gb.json") }

func checkMisaki(t *testing.T, british bool, golden string) {
	g := dialectOrSkip(t, british)
	g.Fallback = false // misaki without espeak drops unknown words
	raw, err := os.ReadFile(golden)
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Text     string
		Phonemes []string
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		got := g.Chunks(c.Text)
		var ps []string
		for _, ch := range got {
			ps = append(ps, ch.Phonemes)
		}
		if strings.Join(ps, "|") != strings.Join(c.Phonemes, "|") {
			t.Errorf("%q\n got  %q\n want %q", c.Text, ps, c.Phonemes)
		}
	}
}

func TestNumberWords(t *testing.T) {
	for _, c := range []struct{ got, want string }{
		{cardinal(0), "zero"},
		{cardinal(21), "twenty-one"},
		{cardinal(105), "one hundred and five"},
		{cardinal(1234567), "one million, two hundred and thirty-four thousand, five hundred and sixty-seven"},
		{cardinal(-3), "minus three"},
		{ordinal(1), "first"},
		{ordinal(22), "twenty-second"},
		{ordinal(100), "one hundredth"},
		{ordinal(12), "twelfth"},
		{year(1999), "nineteen ninety-nine"},
		{year(2005), "two thousand and five"},
		{year(1905), "nineteen oh-five"},
		{year(2010), "twenty ten"},
		{year(1900), "nineteen hundred"},
		{decimal("99.5"), "ninety-nine point five"},
		{decimal("2.50"), "two point five"},
	} {
		if c.got != c.want {
			t.Errorf("got %q, want %q", c.got, c.want)
		}
	}
}

func TestSubtokenize(t *testing.T) {
	for in, want := range map[string]string{
		"well-known": "well|-|known",
		"don't":      "don't",
		"McDonald":   "Mc|Donald",
		"1,000.50":   "1,000.50",
		"-5":         "-5",
		"21st":       "21|st",
		"'hello'":    "'|hello|'",
		"and/or":     "and|/|or",
	} {
		if got := strings.Join(subtokenize(in), "|"); got != want {
			t.Errorf("subtokenize(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestApplyStress(t *testing.T) {
	for _, c := range []struct {
		ps     string
		stress float64
		want   string
	}{
		{"ðɪs", 0.5, "ðˌɪs"},
		{"həlˈO", -1, "həlˌO"},
		{"həlˈO", -2, "həlO"},
		{"ˌæbc", 2, "ˈæbc"},
		{"kæt", 2, "kˈæt"},
	} {
		if got := applyStress(c.ps, c.stress); got != c.want {
			t.Errorf("applyStress(%q, %v) = %q, want %q", c.ps, c.stress, got, c.want)
		}
	}
}

// Unknown words get letter-to-sound pronunciations in Kokoro's alphabet.
func TestFallback(t *testing.T) {
	alphabet := runeSet("AIOWYbdfhijklmnpstuvwzæðŋɑɔəɛɜɡɪɹɾʃʊʌʒʤʧˈˌθᵊᵻʔ")
	for w, want := range map[string]string{
		"kokoro":  "kˈOkəɹO",
		"zorbex":  "zˈɔɹbəks",
		"plimton": "plˈɪmtən",
	} {
		got := letterToSound(w)
		if got != want {
			t.Errorf("letterToSound(%q) = %q, want %q", w, got, want)
		}
		for _, r := range got {
			if !alphabet[r] {
				t.Errorf("%q: %q is outside Kokoro's alphabet", w, r)
			}
		}
	}
}

// Long text is cut at sentence ends into chunks of at most 510 phonemes.
func TestChunks(t *testing.T) {
	g := lexiconOrSkip(t)
	sent := "The quick brown fox jumps over the lazy dog, and then it runs away into the forest. "
	chunks := g.Chunks(strings.Repeat(sent, 12))
	if len(chunks) < 2 {
		t.Fatalf("%d chunks", len(chunks))
	}
	for i, c := range chunks {
		n := len([]rune(c.Phonemes))
		if n > MaxPhonemes || !strings.HasSuffix(c.Phonemes, ".") {
			t.Errorf("chunk %d: %d phonemes, ends %q", i, n, c.Phonemes[len(c.Phonemes)-4:])
		}
	}
	if got := g.Phonemize("Kokoro speaks."); got != "kˈOkəɹO spˈiks." {
		t.Errorf("fallback in context: %q", got)
	}
	if got := g.Phonemize("[Kokoro](/kˈOkəɹO/) speaks."); got != "kˈOkəɹO spˈiks." {
		t.Errorf("phoneme override: %q", got)
	}
}

// misaki's British suffix rules: -s / -ed as ɪz / ɪd, no flapped t before
// -ed / -ing, -ing after ə / ː left unresolved; the letter-to-sound guess
// mapped to British symbols.
func TestBritishSuffixes(t *testing.T) {
	us, gb := &lexicon{}, &lexicon{british: true}
	for _, c := range []struct{ got, want string }{
		{us.suffixS("bʌs"), "bʌsᵻz"}, {gb.suffixS("bʌs"), "bʌsɪz"},
		{us.suffixEd("nˈid"), "nˈidᵻd"}, {gb.suffixEd("nˈiːd"), "nˈiːdɪd"},
		{us.suffixEd("wˈAt"), "wˈAɾᵻd"}, {gb.suffixEd("wˈAt"), "wˈAtɪd"},
		{us.suffixIng("wˈAt"), "wˈAɾɪŋ"}, {gb.suffixIng("wˈAt"), "wˈAtɪŋ"},
		{gb.suffixIng("ʃˈɔː"), ""}, {gb.suffixIng("ɹˈʌn"), "ɹˈʌnɪŋ"},
		{toBritish("kˈæɾᵻd"), "kˈatɪd"}, {toBritish("bˈɪɹ"), "bˈɪə"}, {toBritish("bˈOtəɹ"), "bˈQtə"}, {toBritish("kˈɑɹ"), "kˈɑː"},
	} {
		if c.got != c.want {
			t.Errorf("got %q, want %q", c.got, c.want)
		}
	}
}

func TestIsBritish(t *testing.T) {
	for _, c := range []struct {
		lang, voice string
		want        bool
	}{
		{"", "bf_emma", true}, {"auto", "bm_george,af_bella", true}, {"", "af_heart", false},
		{"", "voices/bf_isabella.pt", true}, {"en-us", "bf_emma", false}, {"en-gb", "af_heart", true}, {"b", "", true},
	} {
		if got, err := IsBritish(c.lang, c.voice); err != nil || got != c.want {
			t.Errorf("IsBritish(%q, %q) = %v, %v", c.lang, c.voice, got, err)
		}
	}
	if _, err := IsBritish("fr", ""); err == nil {
		t.Error("fr accepted")
	}
}

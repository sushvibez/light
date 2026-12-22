package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tokenizer"
)

// TestIndicSpeakMatchesReference checks indic-speak's pieces against its
// own inference.py and vocos/model.py on a scaled-down token layout
// (scripts/verify/ref_indicspeak.py): build_prompt with a stand-in
// tokenizer, a tiny random Llama's prompt logits and greedy generate()
// with the card's stop tokens (one reply stops at <|end_of_speech|>),
// ids_to_codes, SNAC's from_codes (testdata/snac-tiny/dw) and the Vocos
// decoder loaded from vocos/best.pt. CPU and WebGPU.
func TestIndicSpeakMatchesReference(t *testing.T) {
	testfix.Need(t)
	dir := testfix.Path(filepath.Join("testdata", "indicspeak-tiny"))
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Codebook          int64            `json:"CODEBOOK"`
		IDs               map[string]int64 `json:"ids"`
		Prompts           [][3]string      `json:"prompts"`
		RepetitionPenalty float32          `json:"repetition_penalty"`
		MaxNewTokens      int              `json:"max_new_tokens"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	id := func(s string) int64 {
		if v, ok := meta.IDs[s]; ok {
			return v
		}
		return -1
	}
	v, err := IndicSpeakTokensFrom(id, meta.IDs["<|end_of_text|>"], meta.Codebook)
	if err != nil {
		t.Fatal(err)
	}
	enc := func(s string) []int64 { // the reference's stand-in tokenizer
		var out []int64
		for _, r := range s {
			out = append(out, (int64(r)*7)%200+20)
		}
		return out
	}
	prompts := make([][]int64, len(meta.Prompts))
	for i, p := range meta.Prompts {
		prompts[i] = v.Prompt(enc, p[0], p[1], p[2])
		want := refInts(t, ref, fmt.Sprintf("prompt.%d", i))
		if fmt.Sprint(prompts[i]) != fmt.Sprint(want) {
			t.Fatalf("prompt %d:\n got %v\nwant %v", i, prompts[i], want)
		}
	}
	reply := tensorInts64(refInts(t, ref, "reply"))
	codes, err := v.SNACCodes(reply)
	if err != nil {
		t.Fatal(err)
	}
	for lv := range 3 {
		if w := refInts(t, ref, fmt.Sprintf("codes.%d", lv)); !slices.Equal(codes[lv], w) {
			t.Fatalf("level %d codes %v, want %v", lv, codes[lv], w)
		}
	}
	for _, dev := range codecDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadCausalLMFromHF(dir, dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			for i, p := range prompts {
				logits, err := Prefill(m, p, NewKVCache(m.NumLayers()), dev)
				if err != nil {
					t.Fatal(err)
				}
				lh, err := kHost(logits)
				if err != nil {
					t.Fatal(err)
				}
				codecCmp(t, fmt.Sprintf("prompt %d logits", i), lh, refF32(t, ref, fmt.Sprintf("logits.%d", i)), 1e-4)
				want := tensorInts64(refInts(t, ref, fmt.Sprintf("generated.%d", i)))
				if n := len(want); n > 0 && (want[n-1] == v.EndOfSpeech || want[n-1] == v.EOS) {
					want = want[:n-1] // generate() keeps the stop token
				}
				got, err := GenerateIndicSpeak(m, v, p, VeenaOptions{MaxTokens: meta.MaxNewTokens, RepetitionPenalty: meta.RepetitionPenalty})
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(got, want) {
					t.Fatalf("prompt %d reply\n got %v\nwant %v", i, got, want)
				}
			}
			codec, err := LoadSNAC(filepath.Join(testfix.Path("testdata/snac-tiny"), "dw"), dev)
			if err != nil {
				t.Fatal(err)
			}
			z, err := codec.FromCodes(codes)
			if err != nil {
				t.Fatal(err)
			}
			zh, err := kHost(z)
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, "z_q", zh, refF32(t, ref, "z_q"), 1e-5)
			voc, err := LoadSNACVocos(filepath.Join(dir, "vocos", "best.pt"), filepath.Join(dir, "vocos", "config.yaml"), dev)
			if err != nil {
				t.Fatal(err)
			}
			if voc.Upsample != 4 || voc.Hop != 128 || voc.NFFT != 512 {
				t.Fatalf("vocos sizes: upsample %d, hop %d, n_fft %d", voc.Upsample, voc.Hop, voc.NFFT)
			}
			a, err := voc.Decode(z)
			if err != nil {
				t.Fatal(err)
			}
			for i, x := range a {
				a[i] = min(max(x, -1), 1)
			}
			codecCmp(t, "audio", a, refF32(t, ref, "audio"), 1e-4)
		})
	}
}

func tensorInts64(v []int) []int64 {
	out := make([]int64, len(v))
	for i, x := range v {
		out[i] = int64(x)
	}
	return out
}

// TestIndicSpeakContract covers ids_to_codes' edge cases: reading stops at
// the first non-audio token, a partial frame is dropped, a frame with a
// code from the wrong band is skipped, and no whole frame is an error.
func TestIndicSpeakContract(t *testing.T) {
	v := IndicSpeakTokens{AudioOffset: 128266, CodebookSize: 4096, EndOfSpeech: 128258, EOS: 128001}
	frame := func(c int64) []int64 {
		f := make([]int64, 7)
		for i := range f {
			f[i] = v.AudioOffset + int64(i)*v.CodebookSize + c + int64(i)
		}
		return f
	}
	if _, err := v.SNACCodes(append(frame(1)[:6], v.EndOfSpeech)); err == nil {
		t.Error("a reply without a whole frame decoded")
	}
	bad := frame(30)
	bad[3] = bad[1]
	reply := append(append(append(frame(10), bad...), frame(20)...), frame(40)[:4]...)
	reply = append(reply, v.EndOfSpeech)
	reply = append(reply, frame(50)...)
	codes, err := v.SNACCodes(reply)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(codes[0], []int{10, 20}) || !slices.Equal(codes[1], []int{11, 14, 21, 24}) ||
		!slices.Equal(codes[2], []int{12, 13, 15, 16, 22, 23, 25, 26}) {
		t.Errorf("codes %v", codes)
	}
}

// TestIndicSpeakTokenizer builds inference.py's prompts with the released
// tokenizer against transformers (ref_indicspeak.py --tokenizer, saved in
// testdata/indicspeak-tokenizer): the contract's token ids and whole
// prompts with and without speaker and style. Skipped unless the
// tokenizer is in the HF cache.
func TestIndicSpeakTokenizer(t *testing.T) {
	home, _ := os.UserHomeDir()
	m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--bodhan-ai--indic-speak/snapshots/*/tokenizer.json"))
	if len(m) == 0 {
		t.Skip(IndicSpeakRepo + " tokenizer not in HF cache")
	}
	tok, err := tokenizer.Load(m[0])
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("testdata/indicspeak-tokenizer/tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs     map[string]int64 `json:"ids"`
		EOS     int64            `json:"eos_token_id"`
		Prompts []struct {
			Text, Speaker, Style string
			IDs                  []int64
		}
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	for name, want := range ref.IDs {
		if got := int64(tok.TokenToID(name)); got != want {
			t.Errorf("%s: id %d, want %d", name, got, want)
		}
	}
	s := &IndicSpeak{Tok: tok}
	if s.Tokens, err = IndicSpeakTokensFrom(func(n string) int64 { return int64(tok.TokenToID(n)) }, int64(tok.TokenToID("<|end_of_text|>")), 4096); err != nil {
		t.Fatal(err)
	}
	if s.Tokens.EOS != ref.EOS {
		t.Errorf("eos %d, want %d", s.Tokens.EOS, ref.EOS)
	}
	for _, c := range ref.Prompts {
		if got := s.PromptIDs(c.Text, c.Speaker, c.Style); !slices.Equal(got, c.IDs) {
			t.Errorf("%q (%q, %q):\n got %v\nwant %v", c.Text, c.Speaker, c.Style, got, c.IDs)
		}
	}
}

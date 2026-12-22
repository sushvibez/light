package models

import (
	"encoding/json"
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

// TestVeenaMatchesReference checks Veena's pieces against the model card's
// code on a scaled-down token layout (scripts/verify/ref_veena.py): a tiny
// random Llama's prompt logits and greedy generate() with a repetition
// penalty and the card's stop tokens, then the card's decode_snac_tokens
// (filter, de-interleave into SNAC's three levels) through the tiny SNAC
// of testdata/snac-tiny/dw. CPU and WebGPU.
func TestVeenaMatchesReference(t *testing.T) {
	testfix.Need(t)
	const dir = "testdata/veena-tiny"
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		TextVocab         int64   `json:"TEXT_VOCAB"`
		Codebook          int64   `json:"CODEBOOK"`
		StartOfSpeech     int64   `json:"START_OF_SPEECH"`
		EndOfAI           int64   `json:"END_OF_AI"`
		AudioOffset       int64   `json:"AUDIO_CODE_BASE_OFFSET"`
		RepetitionPenalty float32 `json:"repetition_penalty"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	v := VeenaTokensFor(c.TextVocab, c.Codebook)
	if v.StartOfSpeech != c.StartOfSpeech || v.EndOfAI != c.EndOfAI || v.AudioOffset != c.AudioOffset {
		t.Fatalf("contract %+v disagrees with the reference %+v", v, c)
	}
	if d := DefaultVeenaTokens; d.StartOfSpeech != 128257 || d.EndOfAI != 128262 || d.AudioOffset != 128266 {
		t.Fatalf("Veena's contract is %+v", d)
	}
	prompt := refInts(t, ref, "prompt")
	text := make([]int64, 0, len(prompt))
	for _, p := range prompt[1 : len(prompt)-3] {
		text = append(text, int64(p))
	}
	got := v.Prompt(text)
	for i := range prompt {
		if i >= len(got) || got[i] != int64(prompt[i]) {
			t.Fatalf("prompt %v, want %v", got, prompt)
		}
	}
	for _, dev := range codecDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadCausalLMFromHF(dir, dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			logits, err := Prefill(m, got, NewKVCache(m.NumLayers()), dev)
			if err != nil {
				t.Fatal(err)
			}
			lh, err := kHost(logits)
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, "prompt logits", lh, refF32(t, ref, "logits0"), 1e-4)
			want := refInts(t, ref, "generated")
			reply, err := GenerateVeena(m, v, got, VeenaOptions{MaxTokens: len(want), RepetitionPenalty: c.RepetitionPenalty})
			if err != nil {
				t.Fatal(err)
			}
			if len(reply) != len(want) {
				t.Fatalf("reply %v, want %v", reply, want)
			}
			for i := range want {
				if reply[i] != int64(want[i]) {
					t.Fatalf("reply %v, want %v", reply, want)
				}
			}
			replyRef := refInts(t, ref, "reply")
			r := make([]int64, len(replyRef))
			for i, x := range replyRef {
				r[i] = int64(x)
			}
			codes, err := v.SNACCodes(r)
			if err != nil {
				t.Fatal(err)
			}
			for lv := range 3 {
				if w := refInts(t, ref, "codes."+string(rune('0'+lv))); !slices.Equal(codes[lv], w) {
					t.Fatalf("level %d codes %v, want %v", lv, codes[lv], w)
				}
			}
			codec, err := LoadSNAC(filepath.Join(testfix.Path("testdata/snac-tiny"), "dw"), dev)
			if err != nil {
				t.Fatal(err)
			}
			audio, err := codec.Decode(codes, snacRefNoise(t, ref))
			if err != nil {
				t.Fatal(err)
			}
			for i, x := range audio {
				audio[i] = min(max(x, -1), 1)
			}
			codecCmp(t, "audio", audio, refF32(t, ref, "audio"), 1e-4)
		})
	}
}

// TestVeenaContract covers the reply edge cases: no audio, a partial last
// frame (dropped) and a code in the wrong band (an error, as on the card).
func TestVeenaContract(t *testing.T) {
	v := DefaultVeenaTokens
	frame := func(c int64) []int64 {
		f := make([]int64, 7)
		for i := range f {
			f[i] = v.AudioOffset + int64(i)*v.CodebookSize + c + int64(i)
		}
		return f
	}
	if _, err := v.SNACCodes([]int64{1, 2, v.EndOfSpeech}); err == nil {
		t.Error("a reply without audio decoded")
	}
	reply := append(frame(10), frame(20)[:5]...)
	codes, err := v.SNACCodes(reply)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(codes[0], []int{10}) || !slices.Equal(codes[1], []int{11, 14}) || !slices.Equal(codes[2], []int{12, 13, 15, 16}) {
		t.Errorf("codes %v", codes)
	}
	bad := frame(0)
	bad[3] = bad[1] // a level-1 code where a level-2 one belongs
	if _, err := v.SNACCodes(bad); err == nil {
		t.Error("a code from the wrong band decoded")
	}
	if n := VeenaMaxTokens("नमस्ते"); n != 7*7+21 { // 6 code points: int(7.8) * 7 + 21
		t.Errorf("budget %d", n)
	}
	if n := VeenaMaxTokens(string(make([]byte, 500))); n != 700 {
		t.Errorf("budget %d, want the 700 cap", n)
	}
}

// TestVeenaTokenizer encodes the card's style of prompt ("<spk_NAME>
// text", no special tokens added) with the released tokenizer against
// transformers (ref_veena.py --tokenizer, saved in
// testdata/veena-tokenizer). Skipped unless the tokenizer is in the HF
// cache.
func TestVeenaTokenizer(t *testing.T) {
	home, _ := os.UserHomeDir()
	m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--maya-research--Veena/snapshots/*/tokenizer.json"))
	if len(m) == 0 {
		t.Skip(VeenaRepo + " tokenizer not in HF cache")
	}
	tok, err := tokenizer.Load(m[0])
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("testdata/veena-tokenizer/tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Text string
		IDs  []int32
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		if got := tok.Encode(c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("%q:\n got %v\nwant %v", c.Text, got, c.IDs)
		}
	}
}

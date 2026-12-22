package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// refRelDiff reports max |got - want| relative to max(1, max |want|).
func refRelDiff(t *testing.T, x *tensor.Tensor, want []float32) float64 {
	t.Helper()
	x, err := x.To(device.CPU())
	if err == nil {
		x, err = x.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](x)
	if len(got) != len(want) {
		t.Fatalf("%d values, want %d", len(got), len(want))
	}
	d, scale := 0.0, 1.0
	for i, w := range want {
		d = math.Max(d, math.Abs(float64(got[i]-w)))
		scale = math.Max(scale, math.Abs(float64(w)))
	}
	return d / scale
}

// A tiny MarianMTModel (scripts/verify/ref_marian.py: d_model 32, 2 + 2
// layers, 4 heads, swish, two small trained SentencePiece models and a
// shared vocab.json) against transformers in float64: the tokenizer's ids,
// the encoder output, teacher-forced decoder logits (one pass, then a
// prefill and single-token steps through the cache), greedy decoding and
// beam search (the generation config's 4 beams; 3 beams with length
// penalty 0.7, where a short hypothesis wins; a second sentence), on the
// CPU and WebGPU.
func TestMarianTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/marian-tiny")
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Vocab     int `json:"vocab"`
		Tokenizer []struct {
			Text string  `json:"text"`
			IDs  []int32 `json:"ids"`
		} `json:"tokenizer"`
		IDs      []int32   `json:"ids"`
		Encoder  []float32 `json:"encoder"`
		DecIn    []int32   `json:"decoder_input"`
		Logits   []float32 `json:"logits"`
		Greedy   []int32   `json:"greedy"`
		Beam     []int32   `json:"beam"`
		Beam3    []int32   `json:"beam3"`
		IDs2     []int32   `json:"ids2"`
		Beam2    []int32   `json:"beam2"`
		BeamText string    `json:"beam_text"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.LoadMarian(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range ref.Tokenizer {
		if got := tok.Encode(c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("Encode(%q) = %v, want %v", c.Text, got, c.IDs)
		}
	}
	if got := tok.Decode(ref.Beam); got != ref.BeamText {
		t.Errorf("Decode(beam) = %q, want %q", got, ref.BeamText)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	const tol = 1e-4
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadMarian(dir, dev)
			if err != nil {
				t.Fatal(err)
			}
			if c := m.Cfg; c.NumBeams != 4 || c.MaxLength != 16 || c.ForcedEOS != 0 || !c.Renormalize || len(c.BadWords) != 1 || c.DecoderStart != ref.Vocab-1 {
				t.Fatalf("config %+v", c)
			}
			enc, err := m.Encode(ref.IDs)
			if err != nil {
				t.Fatal(err)
			}
			if d := refRelDiff(t, enc, ref.Encoder); d > tol {
				t.Errorf("encoder output differs by %.3g (relative)", d)
			} else {
				t.Logf("encoder: %.3g", d)
			}
			cross, err := m.Cross(enc)
			if err != nil {
				t.Fatal(err)
			}
			logits, err := m.Decode(cross, &MarianCache{}, ref.DecIn)
			if err != nil {
				t.Fatal(err)
			}
			if d := refRelDiff(t, logits, ref.Logits); d > tol {
				t.Errorf("decoder logits differ by %.3g (relative)", d)
			} else {
				t.Logf("decoder logits: %.3g", d)
			}
			// The same positions through the self-attention cache.
			V, c := ref.Vocab, &MarianCache{}
			if logits, err = m.Decode(cross, c, ref.DecIn[:3]); err != nil {
				t.Fatal(err)
			}
			worst := refRelDiff(t, logits, ref.Logits[:3*V])
			for i := 3; i < len(ref.DecIn); i++ {
				if logits, err = m.Decode(cross, c, ref.DecIn[i:i+1]); err != nil {
					t.Fatal(err)
				}
				worst = math.Max(worst, refRelDiff(t, logits, ref.Logits[i*V:(i+1)*V]))
			}
			if worst > tol {
				t.Errorf("cached decoder logits differ by %.3g (relative)", worst)
			}
			check := func(name string, enc *tensor.Tensor, o MarianGenOptions, want []int32) {
				t.Helper()
				got, err := m.Generate(enc, o)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(got, want) {
					t.Errorf("%s: %v, want %v", name, got, want)
				}
			}
			check("greedy", enc, MarianGenOptions{NumBeams: 1}, ref.Greedy)
			check("beam", enc, MarianGenOptions{}, ref.Beam)
			lp := 0.7
			check("beam3", enc, MarianGenOptions{NumBeams: 3, LengthPenalty: &lp}, ref.Beam3)
			enc2, err := m.Encode(ref.IDs2)
			if err != nil {
				t.Fatal(err)
			}
			check("beam2", enc2, MarianGenOptions{}, ref.Beam2)
		})
	}
}

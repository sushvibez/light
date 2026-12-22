package models

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// Caramel-2 against the release's MLX code on tiny random weights
// (scripts/verify/ref_caramel.py, run in F32): the prefill, the first
// patch's flow steps, every patch with the reference's noise, where the
// stop head ends the utterance, and the vocoder's samples.
func TestCaramelTinyMatchesMLX(t *testing.T) {
	dir := "testdata/caramel-tiny/"
	var c struct {
		Voice    string
		Seed     int
		Steps    int
		Schedule string
		IDs      []int
		Cap      int
		Patches  int
	}
	raw, err := os.ReadFile(dir + "case.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	m, err := LoadCaramel(dir, dev)
	if err != nil {
		t.Fatal(err)
	}
	voc, err := LoadCaramelVocoder(dir, m.Cfg.VocoderRates, dev)
	if err != nil {
		t.Fatal(err)
	}
	if got := m.MaxPatches(len(c.IDs), m.Voices[c.Voice].Len); got != c.Cap {
		t.Errorf("cap %d, reference %d", got, c.Cap)
	}
	check := func(name string, got, want []float32, limit float64) {
		t.Helper()
		rel, worst := aceRel(got, want)
		t.Logf("%-8s rel %.2e, max |diff| %.2e", name, rel, worst)
		if worst > limit {
			t.Errorf("%s: max |diff| %.2e (limit %g)", name, worst, limit)
		}
	}
	st, err := m.Prefill(c.IDs, c.Voice)
	if err != nil {
		t.Fatal(err)
	}
	prefix, _ := aceReadF32(t, dir+"prefix.npy")
	check("prefix", append(tensor.MustSlice[float32](st.LM), tensor.MustSlice[float32](st.Res)...), prefix, 1e-4)

	s, err := m.Schedule(c.Steps, c.Schedule)
	if err != nil {
		t.Fatal(err)
	}
	noise, _ := aceReadF32(t, dir+"noise.npy")
	P, F := m.Cfg.PatchSize, m.Cfg.FeatDim
	nz := func(i int) *tensor.Tensor {
		x, err := tensor.New(append([]float32(nil), noise[i*P*F:(i+1)*P*F]...), []int{1, P, F}, dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	steps, _ := aceReadF32(t, dir+"steps.npy")
	var trace []float32
	if _, err := m.Patch(st, s, nz(0), func(x *tensor.Tensor) { trace = append(trace, tensor.MustSlice[float32](x)...) }); err != nil {
		t.Fatal(err)
	}
	check("steps", trace, steps, 1e-4)

	preds, _ := aceReadF32(t, dir+"preds.npy")
	var got []float32
	n := 0
	for i := range c.Cap {
		p, err := m.Patch(st, s, nz(i), nil)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, tensor.MustSlice[float32](p)...)
		n++
		stop, err := m.Step(st, p)
		if err != nil {
			t.Fatal(err)
		}
		if i > 2 && stop {
			break
		}
	}
	if n != c.Patches {
		t.Errorf("%d patches, reference %d", n, c.Patches)
	}
	if len(got) == len(preds) {
		check("patches", got, preds, 1e-3)
	}
	wav, _ := aceReadF32(t, dir+"wav.npy")
	samples, err := voc.Decode(preds, len(preds)/F)
	if err != nil {
		t.Fatal(err)
	}
	check("vocoder", samples, wav, 1e-4)
}

type caramelStubTok struct{}

func (caramelStubTok) Encode(s string) []int32 {
	out := make([]int32, 0, len(s))
	for _, r := range s {
		out = append(out, int32(r)%100+2)
	}
	return out
}
func (caramelStubTok) Decode([]int32) string  { return "" }
func (caramelStubTok) VocabSize() int         { return 120 }
func (caramelStubTok) TokenToID(string) int32 { return -1 }
func (caramelStubTok) IDToToken(int32) string { return "" }

// Speak and the mastering on the tiny weights: a seeded utterance is
// repeatable, ends within the cap, and mastering keeps it under -1.35 dBFS.
func TestCaramelSpeakTiny(t *testing.T) {
	dir := "testdata/caramel-tiny/"
	m, err := LoadCaramel(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	voc, err := LoadCaramelVocoder(dir, m.Cfg.VocoderRates, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	c := &CaramelTTS{Model: m, Vocoder: voc, Tok: caramelStubTok{}}
	r := CaramelRequest{Text: "hi there", Tone: "happy", Seed: 3, Steps: 4}
	a, err := c.Speak(r)
	if err != nil {
		t.Fatal(err)
	}
	b, err := c.Speak(r)
	if err != nil {
		t.Fatal(err)
	}
	if len(a) == 0 || !slices.Equal(a, b) {
		t.Fatalf("%d samples; repeat equal: %v", len(a), slices.Equal(a, b))
	}
	out := CaramelMaster(a, CaramelSampleRate)
	for _, v := range out {
		if math.Abs(float64(v)) > math.Pow(10, -1.35/20)+1e-6 {
			t.Fatalf("mastered sample %v over the ceiling", v)
		}
	}
	if _, err := c.Speak(CaramelRequest{Text: "x", Tone: "sad"}); err == nil {
		t.Error("an unknown tone is accepted")
	}
}

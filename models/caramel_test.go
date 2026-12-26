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

// The streamed vocoder (chunks of 3, 1, 8 and 2 frames, with its carried
// state) gives the whole decode's samples, and SpeakStream's chunks joined
// give Speak's.
func TestCaramelStreamTiny(t *testing.T) {
	dir := "testdata/caramel-tiny/"
	m, err := LoadCaramel(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	voc, err := LoadCaramelVocoder(dir, m.Cfg.VocoderRates, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	preds, _ := aceReadF32(t, dir+"preds.npy")
	F := m.Cfg.FeatDim
	T := len(preds) / F
	want, err := voc.Decode(preds, T)
	if err != nil {
		t.Fatal(err)
	}
	s := voc.Stream()
	var got []float32
	for at, i := 0, 0; at < T; i++ {
		n := min([]int{3, 1, 8, 2}[i%4], T-at)
		out, err := s.Decode(preds[at*F:(at+n)*F], n)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, out...)
		at += n
	}
	rel, worst := aceRel(got, want)
	t.Logf("stream vs whole: %d samples, rel %.2e, max |diff| %.2e", len(got), rel, worst)
	if len(got) != len(want) || worst > 1e-6 {
		t.Fatalf("streamed %d samples (max |diff| %.2e), whole %d", len(got), worst, len(want))
	}

	c := &CaramelTTS{Model: m, Vocoder: voc, Tok: caramelStubTok{}}
	r := CaramelRequest{Text: "hi there", Seed: 5, Steps: 4}
	whole, err := c.Speak(r)
	if err != nil {
		t.Fatal(err)
	}
	var joined []float32
	chunks := 0
	if err := c.SpeakStream(r, func(x []float32) error { joined = append(joined, x...); chunks++; return nil }); err != nil {
		t.Fatal(err)
	}
	rel, worst = aceRel(joined, whole)
	t.Logf("SpeakStream: %d chunks, %d samples, max |diff| %.2e", chunks, len(joined), worst)
	if len(joined) != len(whole) || worst > 1e-6 || chunks < 2 {
		t.Fatalf("SpeakStream %d samples in %d chunks (max |diff| %.2e), Speak %d", len(joined), chunks, worst, len(whole))
	}
}

// Best-of-4 on the tiny weights: each candidate is the start of the
// best-of-1 draw with its seed (the lockstep draws are independent), the
// runaway limit holds, and the kept samples are the best candidate's.
func TestCaramelBestOfTiny(t *testing.T) {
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
	r := CaramelRequest{Text: "hi there you", Seed: 11, Steps: 4, BestOf: 4}
	res, err := c.SpeakBest(r)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Candidates) != 4 || !slices.Equal(res.Samples, res.Candidates[res.Best].Samples) {
		t.Fatalf("%d candidates, best %d", len(res.Candidates), res.Best)
	}
	var finish []int
	longest := 0
	for k, cd := range res.Candidates {
		one, err := c.SpeakBest(CaramelRequest{Text: r.Text, Seed: r.Seed + uint64(k), Steps: r.Steps})
		if err != nil {
			t.Fatal(err)
		}
		solo := one.Candidates[0].Latent
		n := len(cd.Latent) / (m.Cfg.PatchSize * m.Cfg.FeatDim)
		t.Logf("candidate %d: %d patches (alone %d), stopped %v, score %+v", k, n, len(solo)/(m.Cfg.PatchSize*m.Cfg.FeatDim), cd.Stopped, cd.Score)
		if len(cd.Latent) > len(solo) || !slices.Equal(cd.Latent, solo[:len(cd.Latent)]) {
			t.Errorf("candidate %d is not the start of its own draw", k)
		}
		if cd.Stopped {
			if len(cd.Latent) != len(solo) {
				t.Errorf("candidate %d stopped at %d values, alone at %d", k, len(cd.Latent), len(solo))
			}
			finish = append(finish, n)
		}
		longest = max(longest, n)
	}
	if len(finish) >= 2 && longest > caramelRunaway(1<<30, 4, finish) {
		t.Errorf("a candidate ran %d patches past the runaway limit %d", longest, caramelRunaway(1<<30, 4, finish))
	}
}

// The FFT autocorrelation the scorer uses equals the direct sum.
func TestCaramelAutocorr(t *testing.T) {
	x := make([]float64, 300)
	for i := range x {
		x[i] = math.Sin(float64(i)*0.37) + 0.3*math.Cos(float64(i*i)*0.011)
	}
	buf := make([]complex128, 1024)
	for i, v := range x {
		buf[i] = complex(v, 0)
	}
	caramelFFT(buf, false)
	for i, v := range buf {
		buf[i] = complex(real(v)*real(v)+imag(v)*imag(v), 0)
	}
	caramelFFT(buf, true)
	for _, lag := range []int{0, 1, 17, 120, 299} {
		var s float64
		for i := lag; i < len(x); i++ {
			s += x[i] * x[i-lag]
		}
		if got := real(buf[lag]) / 1024; math.Abs(got-s) > 1e-9*max(1, math.Abs(s)) {
			t.Errorf("lag %d: %v, direct %v", lag, got, s)
		}
	}
	if got := caramelRunaway(100, 4, []int{10, 20}); got != 24 {
		t.Errorf("runaway %d, want int(15*1.35)+4 = 24", got)
	}
	if got := caramelRunaway(100, 4, []int{10}); got != 100 {
		t.Errorf("runaway with one finished %d, want the cap", got)
	}
}

package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/cmplx"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Caramel-2 on real weights against the release's MLX code in F32
// (scripts/verify/ref_caramel_real.py). LIGHT_CARAMEL names the weights
// folder, LIGHT_CARAMEL_REF the reference's; LIGHT_CARAMEL_DEVICE=cuda runs
// on the GPU. The text ids, the prefill, the first patch's flow steps, every
// patch with the reference's noise, the stop and the vocoder are compared.
func TestCaramelReal(t *testing.T) {
	dir, ref := os.Getenv("LIGHT_CARAMEL"), os.Getenv("LIGHT_CARAMEL_REF")
	if dir == "" || ref == "" {
		t.Skip("LIGHT_CARAMEL / LIGHT_CARAMEL_REF not set")
	}
	var c struct {
		Text     string
		Voice    string
		Steps    int
		Schedule string
		IDs      []int
		Cap      int
		Patches  int
		PerPatch float64 `json:"seconds_per_patch"`
	}
	raw, err := os.ReadFile(filepath.Join(ref, "case.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if os.Getenv("LIGHT_CARAMEL_DEVICE") == "cuda" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	ids, err := CaramelEncode(tok, c.Text)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, c.IDs) {
		t.Errorf("ids %v\nwant %v", ids, c.IDs)
	}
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
	cpu := func(x *tensor.Tensor) []float32 {
		y, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](y)
	}
	check := func(name string, got, want []float32, limit float64) {
		t.Helper()
		rel, worst := aceRel(got, want)
		t.Logf("%-8s rel %.2e, max |diff| %.2e", name, rel, worst)
		if rel > limit {
			t.Errorf("%s: rel %.2e (limit %g)", name, rel, limit)
		}
	}
	st, err := m.Prefill(c.IDs, c.Voice)
	if err != nil {
		t.Fatal(err)
	}
	prefix, _ := aceReadF32(t, filepath.Join(ref, "prefix.npy"))
	check("prefix", append(cpu(st.LM), cpu(st.Res)...), prefix, 1e-4)
	s, err := m.Schedule(c.Steps, c.Schedule)
	if err != nil {
		t.Fatal(err)
	}
	noise, _ := aceReadF32(t, filepath.Join(ref, "noise.npy"))
	P, F := m.Cfg.PatchSize, m.Cfg.FeatDim
	nz := func(i int) *tensor.Tensor {
		x, err := tensor.New(append([]float32(nil), noise[i*P*F:(i+1)*P*F]...), []int{1, P, F}, dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	steps, _ := aceReadF32(t, filepath.Join(ref, "steps.npy"))
	var trace []float32
	if _, err := m.Patch(st, s, nz(0), func(x *tensor.Tensor) { trace = append(trace, cpu(x)...) }); err != nil {
		t.Fatal(err)
	}
	check("steps", trace, steps, 1e-4)

	preds, _ := aceReadF32(t, filepath.Join(ref, "preds.npy"))
	var got []float32
	t0 := time.Now()
	for i := range c.Cap {
		p, err := m.Patch(st, s, nz(i), nil)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, cpu(p)...)
		stop, err := m.Step(st, p)
		if err != nil {
			t.Fatal(err)
		}
		if i > 2 && stop {
			break
		}
	}
	n := len(got) / (P * F)
	t.Logf("%d patches (reference %d), %.2f s a patch (reference %.2f)", n, c.Patches, time.Since(t0).Seconds()/float64(n), c.PerPatch)
	if n != c.Patches {
		t.Errorf("%d patches, reference %d", n, c.Patches)
	}
	if k := min(len(got), len(preds)); k > 0 {
		check("patches", got[:k], preds[:k], 1e-2)
	}
	wav, _ := aceReadF32(t, filepath.Join(ref, "wav.npy"))
	samples, err := voc.Decode(preds, len(preds)/F)
	if err != nil {
		t.Fatal(err)
	}
	check("vocoder", samples, wav, 1e-4)
}

// Caramel-2's best-of-4 on real weights against the release's
// _patches_batch and _score_candidates (scripts/verify/ref_caramel_best_real.py):
// the scorer's bands against scipy's, its parts and pick on the release's
// own candidates, then Light's lockstep draw with the release's noise: each
// candidate's length, stop and patches, and the candidate Light keeps.
// LIGHT_CARAMEL names the weights, LIGHT_CARAMEL_BEST_REF the reference.
func TestCaramelBestReal(t *testing.T) {
	dir, ref := os.Getenv("LIGHT_CARAMEL"), os.Getenv("LIGHT_CARAMEL_BEST_REF")
	if dir == "" || ref == "" {
		t.Skip("LIGHT_CARAMEL / LIGHT_CARAMEL_BEST_REF not set")
	}
	type parts struct {
		Total, HNR, Fry, Bleed, Sim float64
		DurDev                      float64 `json:"dur_dev"`
		StopPen                     float64 `json:"stop_pen"`
	}
	var c struct {
		Text, Voice, Schedule string
		Seed                  uint64
		Steps, Cap            int
		BestOf                int `json:"best_of"`
		Best                  int
		Candidates            []struct {
			Patches, Samples int
			Stopped          bool
			Score            *parts
		}
		SOS      map[string][][6]float64
		VecShape []int   `json:"vec_shape"`
		Gen      float64 `json:"seconds_generate"`
	}
	raw, err := os.ReadFile(filepath.Join(ref, "best.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	t.Logf("voice vec %v", c.VecShape)

	// The bands: the response of Light's sections against scipy's.
	for name, band := range map[string][2]float64{"voice": {80, 3400}, "mid": {150, 3400}} {
		mine := caramelBandpass(3, band[0], band[1], CaramelSampleRate)
		worst := 0.0
		for _, hz := range []float64{20, 80, 150, 500, 1000, 3400, 8000, 20000} {
			a, b := caramelSOSResponse(mine, hz), caramelSOSResponse(c.SOS[name], hz)
			worst = max(worst, math.Abs(a-b)/b)
		}
		t.Logf("%s band: worst response rel diff %.2e", name, worst)
		if worst > 1e-9 {
			t.Errorf("%s band differs from scipy's by %.2e", name, worst)
		}
	}

	dev := device.CPU()
	if os.Getenv("LIGHT_CARAMEL_DEVICE") == "cuda" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	tts, err := LoadCaramelTTS(dir, dev)
	if err != nil {
		t.Fatal(err)
	}
	F, P := tts.Model.Cfg.FeatDim, tts.Model.Cfg.PatchSize
	vec := tts.Model.Voices[c.Voice].Vec
	cmpScores := func(label string, cands []CaramelCandidate, limit float64) {
		t.Helper()
		for k, cd := range cands {
			w := c.Candidates[k].Score
			if w == nil {
				if !math.IsNaN(cd.Score.Total) {
					t.Errorf("%s candidate %d: scored %.4f, the release skipped it", label, k, cd.Score.Total)
				}
				continue
			}
			g := cd.Score
			t.Logf("%s candidate %d: total %.5f (release %.5f) hnr %.5f/%.5f fry %.4f/%.4f bleed %.5f/%.5f sim %.5f/%.5f dur %.4f/%.4f stop %.1f/%.1f",
				label, k, g.Total, w.Total, g.HNR, w.HNR, g.Fry, w.Fry, g.Bleed, w.Bleed, g.Sim, w.Sim, g.DurDev, w.DurDev, g.StopPen, w.StopPen)
			if d := math.Abs(g.Total - w.Total); d > limit {
				t.Errorf("%s candidate %d: score %.5f, release %.5f", label, k, g.Total, w.Total)
			}
		}
	}

	// 1. The scorer on the release's own candidates.
	var own []CaramelCandidate
	for k, rc := range c.Candidates {
		lat, _ := aceReadF32(t, filepath.Join(ref, fmt.Sprintf("cand%d_lat.npy", k)))
		wav, _ := aceReadF32(t, filepath.Join(ref, fmt.Sprintf("cand%d_wav.npy", k)))
		own = append(own, CaramelCandidate{Latent: lat, Samples: wav, Stopped: rc.Stopped})
	}
	t0 := time.Now()
	best := caramelScore(own, vec, F, CaramelSampleRate)
	t.Logf("scored the release's candidates in %.2f s: best %d (release %d)", time.Since(t0).Seconds(), best, c.Best)
	cmpScores("release's", own, 1e-4)
	if best != c.Best {
		t.Errorf("picked %d of the release's candidates, it picked %d", best, c.Best)
	}

	// 2. Light's lockstep draw with the release's noise.
	noise, _ := aceReadF32(t, filepath.Join(ref, "noise.npy"))
	t0 = time.Now()
	res, err := tts.SpeakBest(CaramelRequest{Text: c.Text, Voice: c.Voice, Seed: c.Seed, Steps: c.Steps, Schedule: c.Schedule, BestOf: c.BestOf,
		Noise: func(k, i int) []float32 {
			at := (k*c.Cap + i) * P * F
			return append([]float32(nil), noise[at:at+P*F]...)
		}})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("Light drew and scored %d candidates in %.1f s (release drew them in %.1f s)", c.BestOf, time.Since(t0).Seconds(), c.Gen)
	for k, cd := range res.Candidates {
		n := len(cd.Latent) / (P * F)
		rc := c.Candidates[k]
		if n != rc.Patches || cd.Stopped != rc.Stopped {
			t.Errorf("candidate %d: %d patches, stopped %v; release %d, %v", k, n, cd.Stopped, rc.Patches, rc.Stopped)
		}
		m := min(len(cd.Latent), len(own[k].Latent))
		rel, worst := aceRel(cd.Latent[:m], own[k].Latent[:m])
		t.Logf("candidate %d patches rel %.2e, max |diff| %.2e", k, rel, worst)
		if rel > 1e-2 {
			t.Errorf("candidate %d patches rel %.2e", k, rel)
		}
	}
	cmpScores("Light's", res.Candidates, 2e-2)

	// 3. The vocoder streamed in 8-frame chunks (two patches, as the
	// release's stream) against the whole decode of the same frames.
	lat := own[0].Latent
	whole, err := tts.Vocoder.Decode(lat, len(lat)/F)
	if err != nil {
		t.Fatal(err)
	}
	vs := tts.Vocoder.Stream()
	var streamed []float32
	for at := 0; at < len(lat)/F; at += 8 {
		n := min(8, len(lat)/F-at)
		o, err := vs.Decode(lat[at*F:(at+n)*F], n)
		if err != nil {
			t.Fatal(err)
		}
		streamed = append(streamed, o...)
	}
	_, worst := aceRel(streamed, whole)
	t.Logf("vocoder streamed: %d samples, max |diff| %.2e from the whole decode", len(streamed), worst)
	if len(streamed) != len(whole) || worst > 1e-5 {
		t.Errorf("streamed %d samples (max |diff| %.2e), whole %d", len(streamed), worst, len(whole))
	}
	if res.Best != c.Best {
		t.Errorf("Light kept candidate %d, the release %d", res.Best, c.Best)
	}
}

// caramelSOSResponse is |H| of the sections at hz (48 kHz).
func caramelSOSResponse(sos [][6]float64, hz float64) float64 {
	z := cmplx.Exp(complex(0, -2*math.Pi*hz/CaramelSampleRate))
	h := complex(1, 0)
	for _, s := range sos {
		h *= (complex(s[0], 0) + complex(s[1], 0)*z + complex(s[2], 0)*z*z) / (complex(s[3], 0) + complex(s[4], 0)*z + complex(s[5], 0)*z*z)
	}
	return cmplx.Abs(h)
}

package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// kokoroHashNoise is scripts/verify/ref_kokoro.py's stand-in for the
// source's torch.randn_like.
func kokoroHashNoise(n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		h := (int64(i)*1103515245 + 12345) % (1 << 31)
		v[i] = float32((float64(h)/(1<<31)*2 - 1) * 1.7)
	}
	return v
}

type kokoroRef struct {
	Phonemes     string
	IDs          []int
	RefS         []float32 `json:"ref_s"`
	Bert, D      []float32
	Dur          []int
	F0, N        []float32
	TEn          []float32 `json:"t_en"`
	Audio        []float32
	DurFast      []int `json:"dur_fast"`
	AudioFastLen int   `json:"audio_fast_len"`
}

// maxRel is max|a−b| / max|b|.
func maxRel(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("length %d, want %d", len(a), len(b))
	}
	var d, s float64
	for i := range a {
		d = math.Max(d, math.Abs(float64(a[i])-float64(b[i])))
		s = math.Max(s, math.Abs(float64(b[i])))
	}
	return d / math.Max(s, 1e-12), nil
}

// checkKokoroHar compares the source spectrogram (11 magnitude rows, 11
// phase rows) with the reference's: magnitudes within 2e-3 of the largest,
// phases (mod 2π) within 0.02 rad wherever the magnitude is at least 1 % of
// the largest (tiny model; the real one passes its own bounds). The F0
// curve's float32 rounding integrates into the sine phase, and the phase of
// a near-zero bin is noise, so neither is exact.
func checkKokoroHar(t *testing.T, got, want []float32, magTol, phaseTol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("har: %d values, want %d", len(got), len(want))
	}
	bins := 11
	fr := len(want) / (2 * bins)
	mag, err := maxRel(got[:bins*fr], want[:bins*fr])
	if err != nil {
		t.Fatal(err)
	}
	var magMax, worst float64
	for _, v := range want[:bins*fr] {
		magMax = math.Max(magMax, float64(v))
	}
	for i := range bins * fr {
		if float64(want[i]) < 0.01*magMax {
			continue
		}
		d := math.Abs(float64(got[bins*fr+i] - want[bins*fr+i]))
		worst = math.Max(worst, math.Min(d, 2*math.Pi-d))
	}
	t.Logf("har    magnitude %.3g, phase %.3g rad", mag, worst)
	if mag > magTol || worst > phaseTol {
		t.Errorf("har: magnitude error %.3g, phase error %.3g rad", mag, worst)
	}
}

// Tiny random-weight Kokoro (scripts/verify/ref_kokoro.py: the kokoro
// package's modules, KModel.forward_with_tokens, CPU F32): every stage —
// PL-BERT, duration encoder, durations, F0 / energy curves, text encoder,
// the source spectrogram and the decoder's audio (on the reference's
// spectrogram) — against the reference, on CPU and WebGPU.
func TestKokoroTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/kokoro-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref kokoroRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	harT, err := npy.ReadFile(testfix.Path("testdata/kokoro-tiny/har.npy"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	har := tensor.MustSlice[float32](harT)
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadKokoroFromHF(testfix.Path("testdata/kokoro-tiny"), dev)
			if err != nil {
				t.Fatal(err)
			}
			voice, err := LoadKokoroVoice(testfix.Path("testdata/kokoro-tiny"), "tiny")
			if err != nil {
				t.Fatal(err)
			}
			ids := append(append([]int{0}, m.PhonemeIDs(ref.Phonemes)...), 0)
			if fmt.Sprint(ids) != fmt.Sprint(ref.IDs) {
				t.Fatalf("ids %v, want %v", ids, ref.IDs)
			}
			row := len([]rune(ref.Phonemes)) - 1
			if r, _ := maxRel(voice[row*256:(row+1)*256], ref.RefS); r > 1e-6 { // ref_s is rounded to 7 digits
				t.Fatalf("voice row differs (%g)", r)
			}
			m.Noise = kokoroHashNoise
			m.trace = &kokoroTrace{harIn: har}
			out, err := m.Synthesize(ref.Phonemes, voice, 1)
			if err != nil {
				t.Fatal(err)
			}
			tr := m.trace
			checkKokoroHar(t, tr.har, har, 2e-3, 0.02)
			if fmt.Sprint(tr.dur) != fmt.Sprint(ref.Dur) {
				t.Fatalf("durations %v, want %v", tr.dur, ref.Dur)
			}
			for _, c := range []struct {
				name      string
				got, want []float32
				tol       float64
			}{
				{"bert", tr.bert, ref.Bert, 1e-5},
				{"d", tr.d, ref.D, 1e-5},
				{"F0", tr.f0, ref.F0, 1e-5},
				{"N", tr.n, ref.N, 1e-5},
				{"t_en", tr.tEn, ref.TEn, 1e-5},
				{"audio", out.Audio, ref.Audio, 1e-4},
			} {
				r, err := maxRel(c.got, c.want)
				if err != nil {
					t.Fatalf("%s: %v", c.name, err)
				}
				t.Logf("%-6s max |Δ| / max |ref| = %.3g", c.name, r)
				if r > c.tol {
					t.Errorf("%s: relative error %.3g > %g", c.name, r, c.tol)
				}
			}
			m.trace = &kokoroTrace{}
			fast, err := m.Synthesize(ref.Phonemes, voice, 1.3)
			if err != nil {
				t.Fatal(err)
			}
			if fmt.Sprint(m.trace.dur) != fmt.Sprint(ref.DurFast) || len(fast.Audio) != ref.AudioFastLen {
				t.Errorf("speed 1.3: durations %v (%d samples), want %v (%d)", m.trace.dur, len(fast.Audio), ref.DurFast, ref.AudioFastLen)
			}
		})
	}
}

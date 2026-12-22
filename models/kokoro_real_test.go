package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// Real hexgrad/Kokoro-82M (af_heart) against kokoro 0.9.4 on one sentence:
// LIGHT_KOKORO_REF names the folder scripts/verify/ref_kokoro_real.py wrote
// (ref.json, audio.npy, har.npy). Skipped without it or without the
// checkpoint in the HF cache. Durations must be equal; the decoder runs on
// the reference's source spectrogram (see checkKokoroHar for why) and on its
// own, whose audio is reported as an SNR.
func TestKokoroRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_KOKORO_REF")
	if dir == "" {
		t.Skip("LIGHT_KOKORO_REF not set")
	}
	home, _ := os.UserHomeDir()
	if m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--hexgrad--Kokoro-82M/snapshots/*/kokoro-v1_0.pth")); len(m) == 0 {
		t.Skip(KokoroRepo + " not in HF cache")
	}
	os.Setenv("HF_HUB_OFFLINE", "1")
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Phonemes string
		Dur      []int
		F0, N    []float32
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	load := func(name string) []float32 {
		x, err := npy.ReadFile(filepath.Join(dir, name), device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](x)
	}
	audio, har := load("audio.npy"), load("har.npy")
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			t0 := time.Now()
			m, err := LoadKokoroFromHF(KokoroRepo, dev)
			if err != nil {
				t.Fatal(err)
			}
			voice, err := LoadKokoroVoice(KokoroRepo, "af_heart")
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("loaded in %.2f s", time.Since(t0).Seconds())
			m.Noise = kokoroHashNoise
			m.trace = &kokoroTrace{harIn: har}
			out, err := m.Synthesize(ref.Phonemes, voice, 1)
			if err != nil {
				t.Fatal(err)
			}
			tr := m.trace
			if len(tr.dur) != len(ref.Dur) {
				t.Fatalf("%d durations, want %d", len(tr.dur), len(ref.Dur))
			}
			for i := range ref.Dur {
				if tr.dur[i] != ref.Dur[i] {
					t.Fatalf("durations %v, want %v", tr.dur, ref.Dur)
				}
			}
			// 4.8 s of F0 rounding (1.6e-6) integrates to ~0.1 rad of phase.
			checkKokoroHar(t, tr.har, har, 1e-2, 0.3)
			for _, c := range []struct {
				name      string
				got, want []float32
				tol       float64
			}{{"F0", tr.f0, ref.F0, 1e-4}, {"N", tr.n, ref.N, 1e-4}, {"audio", out.Audio, audio, 1e-4}} {
				r, err := maxRel(c.got, c.want)
				if err != nil {
					t.Fatalf("%s: %v", c.name, err)
				}
				t.Logf("%-6s max |Δ| / max |ref| = %.3g", c.name, r)
				if r > c.tol {
					t.Errorf("%s: relative error %.3g > %g", c.name, r, c.tol)
				}
			}
			// End to end, with Light's own source spectrogram.
			m.trace = nil
			t1 := time.Now()
			own, err := m.Synthesize(ref.Phonemes, voice, 1)
			if err != nil {
				t.Fatal(err)
			}
			el := time.Since(t1).Seconds()
			var se, ss float64
			for i, v := range audio {
				d := float64(own.Audio[i] - v)
				se += d * d
				ss += float64(v) * float64(v)
			}
			sec := float64(len(audio)) / KokoroSampleRate
			t.Logf("own source: SNR %.1f dB vs the reference; %.2f s for %.2f s of audio (real-time factor %.3f)",
				10*math.Log10(ss/se), el, sec, el/sec)
			// For scale: the reference's own Gaussian noise is random, so
			// two of its runs differ too. Light with random noise:
			m.Noise = nil
			rnd, err := m.Synthesize(ref.Phonemes, voice, 1)
			if err != nil {
				t.Fatal(err)
			}
			se = 0
			for i, v := range audio {
				d := float64(rnd.Audio[i] - v)
				se += d * d
			}
			t.Logf("random noise: SNR %.1f dB vs the reference", 10*math.Log10(ss/se))
		})
	}
}

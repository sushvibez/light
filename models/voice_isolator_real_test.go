package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// Real inworld/voice-isolator-v1.5 and inworld/voice-isolator (offline
// denoiser.safetensors) against the release's package
// (inworld-voice-isolation, F32, CPU): LIGHT_VOICE_ISOLATOR_REF names the
// folder scripts/verify/ref_voice_isolator_real.py wrote. Per case (speech
// mixed with noise and music at 0 dB): the first window's decoder output
// from Light's own chain, then the whole clip's voice (8 s windows, 2 s
// crossfades) and its SI-SDR against the clean speech; for the short case
// also the STFT, the band tokens and every block teacher-forced on the
// reference's input to it. LIGHT_VOICE_ISOLATOR_OUT writes Light's voices
// as WAVs.
func TestVoiceIsolatorRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_VOICE_ISOLATOR_REF")
	if dir == "" {
		t.Skip("LIGHT_VOICE_ISOLATOR_REF not set")
	}
	metas, _ := filepath.Glob(filepath.Join(dir, "*", "meta.json"))
	if len(metas) == 0 {
		t.Fatal("no cases in " + dir)
	}
	nets := map[string]*VoiceIsolator{}
	for _, mp := range metas {
		cd := filepath.Dir(mp)
		t.Run(filepath.Base(cd), func(t *testing.T) {
			var meta struct {
				Repo      string  `json:"repo"`
				Policy    *string `json:"policy"`
				EnhanceS  float64 `json:"enhance_s"`
				Seconds   float64 `json:"seconds"`
				Threads   int     `json:"threads"`
				SDRInput  float64 `json:"si_sdr_input"`
				SDRVoice  float64 `json:"si_sdr_voice"`
				SampleCnt int     `json:"samples"`
			}
			raw, err := os.ReadFile(mp)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(raw, &meta); err != nil {
				t.Fatal(err)
			}
			m := nets[meta.Repo]
			if m == nil {
				t0 := time.Now()
				if m, err = LoadVoiceIsolator(meta.Repo, device.CPU()); err != nil {
					t.Fatal(err)
				}
				t.Logf("loaded %s in %.1f s", meta.Repo, time.Since(t0).Seconds())
				nets[meta.Repo] = m
			}
			if meta.Policy != nil {
				if err := m.SetPolicy(*meta.Policy); err != nil {
					t.Fatal(err)
				}
			}
			load := func(name string) (*tensor.Tensor, []float32) {
				x, err := npy.ReadFile(filepath.Join(cd, name), device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				return x, tensor.MustSlice[float32](x)
			}
			has := func(name string) bool { _, err := os.Stat(filepath.Join(cd, name)); return err == nil }
			_, x := load("input.npy")
			_, clean := load("clean.npy")
			chunk := min(len(x), int(m.Cfg.ChunkSeconds*float64(m.Cfg.SampleRate)))
			s, err := m.STFT(x[:chunk])
			if err != nil {
				t.Fatal(err)
			}
			rel := func(got []float32, want []float32) (float64, float64) {
				return maxAbsDiff(got, want), maxAbs(want)
			}
			if has("stft_re.npy") {
				_, re := load("stft_re.npy")
				_, im := load("stft_im.npy")
				dr, mr := rel(s.Re, re)
				di, _ := rel(s.Im, im)
				t.Logf("stft: max |diff| %.2e / %.2e (max |X| %.1f)", dr, di, mr)
				if max(dr, di) > 1e-4*mr {
					t.Errorf("stft mismatch")
				}
				h, err := m.Encode(s)
				if err != nil {
					t.Fatal(err)
				}
				_, enc := load("encode.npy")
				d, mx := rel(tensor.MustSlice[float32](h), enc)
				t.Logf("band tokens: max |diff| %.2e (max %.1f)", d, mx)
				if d > 1e-3*mx {
					t.Errorf("encode mismatch")
				}
				prev, _ := load("encode.npy")
				for i := range m.Blocks {
					name := "block" + string(rune('0'+i)) + ".npy"
					refT, ref := load(name)
					tb := time.Now()
					y, err := m.Block(i, prev)
					if err != nil {
						t.Fatal(err)
					}
					d, mx := rel(tensor.MustSlice[float32](y), ref)
					t.Logf("block %d (%s, teacher forced): max |diff| %.2e (max %.1f), %.2f s", i, m.Cfg.BlockTypes[i], d, mx, time.Since(tb).Seconds())
					if d > 1e-3*mx {
						t.Errorf("block %d mismatch", i)
					}
					prev = refT
				}
			}
			// Light's own chain over the first window.
			tc := time.Now()
			h, err := m.Encode(s)
			if err != nil {
				t.Fatal(err)
			}
			for i := range m.Blocks {
				if h, err = m.Block(i, h); err != nil {
					t.Fatal(err)
				}
			}
			got, err := m.Decode(h)
			if err != nil {
				t.Fatal(err)
			}
			_, refRaw := load("raw.npy")
			d, mx := rel(got, refRaw)
			t.Logf("first window decoder output: max |diff| %.2e (max %.2f), %.1f s", d, mx, time.Since(tc).Seconds())
			if d > 1e-2*mx {
				t.Errorf("decoder output mismatch")
			}
			// The whole clip.
			ti := time.Now()
			voice, err := m.Isolate(x)
			if err != nil {
				t.Fatal(err)
			}
			el := time.Since(ti).Seconds()
			_, refVoice := load("voice.npy")
			snr := snrDB(refVoice, voice)
			sdr := siSDR(clean, voice)
			t.Logf("voice: SNR vs reference %.1f dB; SI-SDR %.2f dB (reference %.2f, input %.2f); %.1f s for %.1f s of audio (reference %.1f s at %d threads)",
				snr, sdr, meta.SDRVoice, meta.SDRInput, el, meta.Seconds, meta.EnhanceS, meta.Threads)
			if snr < 40 {
				t.Errorf("voice differs from the reference")
			}
			if out := os.Getenv("LIGHT_VOICE_ISOLATOR_OUT"); out != "" {
				_ = os.MkdirAll(out, 0o755)
				if f, err := os.Create(filepath.Join(out, filepath.Base(cd)+".wav")); err == nil {
					_ = audio.WriteWAV16(f, voice, m.SampleRate())
					f.Close()
				}
			}
		})
	}
}

// siSDR is the scale-invariant signal-to-distortion ratio of est against ref.
func siSDR(ref, est []float32) float64 {
	var rr, re float64
	for i := range ref {
		rr += float64(ref[i]) * float64(ref[i])
		re += float64(ref[i]) * float64(est[i])
	}
	a := re / rr
	var num, den float64
	for i := range ref {
		tv := a * float64(ref[i])
		e := float64(est[i]) - tv
		num += tv * tv
		den += e * e
	}
	return 10 * math.Log10(num/den)
}

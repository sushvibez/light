package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// Real gradium/phonon-31m-en against transformers'
// GradiumPhononTTSForConditionalGeneration (F32, CPU): LIGHT_PHONON_REF names
// the folder scripts/verify/ref_phonon_real.py wrote. Per case: the prompt
// ids, frame budget and frames after end of speech; teacher forced on the
// reference's latents and noise, every frame's hidden state, end-of-speech
// logit and sampled latent; the codec on the reference's latents against its
// waveform; then Light's own run on the reference's noise (frame count,
// latents, waveform).
func TestPhononRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_PHONON_REF")
	if dir == "" {
		t.Skip("LIGHT_PHONON_REF not set")
	}
	repo := os.Getenv("LIGHT_PHONON_REPO")
	if repo == "" {
		home, _ := os.UserHomeDir()
		if m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--gradium--phonon-31m-en/snapshots/*/model.safetensors")); len(m) == 0 {
			t.Skip(PhononRepo + " not in HF cache")
		}
		repo = PhononRepo
	}
	t0 := time.Now()
	m, err := LoadPhonon(repo, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.2f s", time.Since(t0).Seconds())
	cases, _ := filepath.Glob(filepath.Join(dir, "*", "meta.json"))
	if len(cases) == 0 {
		t.Fatal("no cases in " + dir)
	}
	for _, mp := range cases {
		cd := filepath.Dir(mp)
		t.Run(filepath.Base(cd), func(t *testing.T) {
			var meta struct {
				Text                   string
				Sample                 bool
				Frames, FramesAfterEOS int     `json:"-"`
				FAE                    int     `json:"frames_after_eos"`
				MaxNew                 int     `json:"max_new_tokens"`
				Fr                     int     `json:"frames"`
				GenS                   float64 `json:"gen_s"`
				DecS                   float64 `json:"dec_s"`
				AudioS                 float64 `json:"audio_s"`
				Threads                int     `json:"threads"`
			}
			raw, err := os.ReadFile(mp)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(raw, &meta); err != nil {
				t.Fatal(err)
			}
			load := func(name string) (*tensor.Tensor, []float32) {
				x, err := npy.ReadFile(filepath.Join(cd, name), device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				return x, tensor.MustSlice[float32](x)
			}
			rows := func(name string) [][]float32 {
				x, d := load(name)
				n, w := x.Dim(0), x.Dim(1)
				out := make([][]float32, n)
				for i := range n {
					out[i] = d[i*w : (i+1)*w]
				}
				return out
			}
			idsT, err := npy.ReadFile(filepath.Join(cd, "input_ids.npy"), device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			refIDs := tensor.MustSlice[int64](idsT)
			vT, vD := load("voice.npy")
			voice := &PhononVoice{Frames: vT.Dim(0), Data: vD}
			p, err := m.Prompt(meta.Text, voice)
			if err != nil {
				t.Fatal(err)
			}
			want := []int32{}
			for _, id := range refIDs {
				if id != 5 && id != 4 {
					want = append(want, int32(id))
				}
			}
			if !slices.Equal(p.TextIDs, want) {
				t.Fatalf("text ids %v, want %v", p.TextIDs, want)
			}
			if len(refIDs) != voice.Frames+len(want)+1 || refIDs[len(refIDs)-1] != 4 {
				t.Fatalf("reference prompt layout unexpected: %d ids", len(refIDs))
			}
			if p.MaxFrames != meta.MaxNew || p.FramesAfterEOS != meta.FAE {
				t.Fatalf("budget %d / after eos %d, want %d / %d", p.MaxFrames, p.FramesAfterEOS, meta.MaxNew, meta.FAE)
			}
			cond, noise, lat := rows("cond.npy"), rows("noise.npy"), rows("latents.npy")
			_, eos := load("eos.npy")
			// Teacher forced.
			r, err := m.Generate(p, PhononOptions{Noise: func(i int) []float32 { return noise[i] }, Teacher: func(i int) []float32 { return lat[i] }})
			if err != nil {
				t.Fatal(err)
			}
			if len(r.Cond) != len(cond) {
				t.Errorf("teacher forced: %d frames, want %d", len(r.Cond), len(cond))
			}
			var condErr, eosErr, latErr, condMax float64
			for i := range min(len(r.Cond), len(cond)) {
				condErr = max(condErr, maxAbsDiff(r.Cond[i], cond[i]))
				condMax = max(condMax, maxAbs(cond[i]))
				eosErr = max(eosErr, math.Abs(float64(r.EOS[i]-eos[i])))
				// the flow head alone, on the reference's hidden state and noise
				l, err := m.SampleLatent(cond[i], noise[i])
				if err != nil {
					t.Fatal(err)
				}
				latErr = max(latErr, maxAbsDiff(l, lat[i]))
			}
			t.Logf("teacher forced %d frames: hidden max |diff| %.2e (max |h| %.1f), eos logit %.2e, flow head latent %.2e", len(cond), condErr, condMax, eosErr, latErr)
			if condErr > 1e-3*condMax || eosErr > 1e-3 || latErr > 1e-3 {
				t.Errorf("teacher-forced mismatch")
			}
			// Codec on the reference's latents.
			refLat := rows("audio_latents.npy")
			_, refAudio := load("audio.npy")
			den := m.Denormalize(lat)
			var denErr float64
			for i := range refLat {
				denErr = max(denErr, maxAbsDiff(den[i], refLat[i]))
			}
			td := time.Now()
			a, err := m.Decode(refLat)
			if err != nil {
				t.Fatal(err)
			}
			dec := time.Since(td).Seconds()
			if len(a) != len(refAudio) {
				t.Fatalf("decoded %d samples, want %d", len(a), len(refAudio))
			}
			snr := snrDB(refAudio, a)
			t.Logf("codec: denormalised latents %.2e, waveform SNR %.1f dB (%d samples), decode %.2f s (reference %.2f s)", denErr, snr, len(a), dec, meta.DecS)
			if denErr > 1e-4 || snr < 60 {
				t.Errorf("codec mismatch")
			}
			// Light's own run on the reference's noise.
			tg := time.Now()
			own, err := m.Generate(p, PhononOptions{Noise: func(i int) []float32 {
				if i < len(noise) {
					return noise[i]
				}
				return make([]float32, len(noise[0]))
			}, Greedy: !meta.Sample})
			if err != nil {
				t.Fatal(err)
			}
			gen := time.Since(tg).Seconds()
			var ownErr float64
			for i := range min(len(own.Latents), len(lat)) {
				ownErr = max(ownErr, maxAbsDiff(own.Latents[i], lat[i]))
			}
			oa, err := m.Decode(m.Denormalize(own.Latents))
			if err != nil {
				t.Fatal(err)
			}
			osnr := math.NaN()
			if len(oa) == len(refAudio) {
				osnr = snrDB(refAudio, oa)
			}
			t.Logf("own run: %d frames (reference %d), latents max |diff| %.2e, waveform SNR %.1f dB; generate %.2f s (reference %.2f s at %d threads), %.2f s of audio",
				len(own.Latents), len(lat), ownErr, osnr, gen, meta.GenS, meta.Threads, float64(len(oa))/24000)
			if len(own.Latents) != len(lat) || ownErr > 1e-2 || osnr < 40 {
				t.Errorf("own run differs from the reference")
			}
			if out := os.Getenv("LIGHT_PHONON_OUT"); out != "" {
				_ = os.MkdirAll(out, 0o755)
				if f, err := os.Create(filepath.Join(out, filepath.Base(cd)+".wav")); err == nil {
					_ = audio.WriteWAV16(f, oa, 24000)
					f.Close()
				}
			}
		})
	}
}

func snrDB(ref, got []float32) float64 {
	var s, n float64
	for i := range ref {
		s += float64(ref[i]) * float64(ref[i])
		d := float64(got[i]) - float64(ref[i])
		n += d * d
	}
	return 10 * math.Log10(s/max(n, 1e-30))
}

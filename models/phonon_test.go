package models

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Fixture from scripts/verify/ref_phonon_tiny.py: the release's checkpoint
// layout at toy size with random weights, run by transformers'
// GradiumPhononTTSForConditionalGeneration and its PocketTTS codec.
const phononTinyDir = "testdata/phonon-tiny"

// TestPhononTinyMatchesReference checks, per case (sampled and greedy), the
// prompt ids, the teacher-forced hidden states, end-of-speech logits and
// flow-head latents, the codec's waveform on the reference's latents, and
// Light's own run on the reference's noise.
func TestPhononTinyMatchesReference(t *testing.T) {
	f, err := os.Open(phononTinyDir + "/ref.safetensors")
	if err != nil {
		t.Skip(err)
	}
	ref, _, err := safetensors.Load(f, device.CPU())
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(phononTinyDir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var metas map[string]struct {
		Text   string
		Sample bool
		Frames int
		FAE    int `json:"frames_after_eos"`
		MaxNew int `json:"max_new_tokens"`
	}
	if err := json.Unmarshal(raw, &metas); err != nil {
		t.Fatal(err)
	}
	m, err := LoadPhonon(phononTinyDir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	voice, err := LoadPhononVoice(phononTinyDir, "")
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"s", "g"} {
		meta := metas[name]
		t.Run(name, func(t *testing.T) {
			get := func(k string) *tensor.Tensor {
				x, ok := ref[name+"."+k]
				if !ok {
					t.Fatalf("ref has no %s.%s", name, k)
				}
				return x
			}
			rows := func(k string) [][]float32 {
				x := get(k)
				d := tensor.MustSlice[float32](x)
				w := x.Dim(x.Rank() - 1)
				var out [][]float32
				for i := 0; i < len(d); i += w {
					out = append(out, d[i:i+w])
				}
				return out
			}
			p, err := m.Prompt(meta.Text, voice)
			if err != nil {
				t.Fatal(err)
			}
			var want []int32
			ids := tensor.MustSlice[int64](get("input_ids"))
			for _, id := range ids {
				if id != 4 && id != 5 {
					want = append(want, int32(id))
				}
			}
			if !slices.Equal(p.TextIDs, want) || len(ids) != voice.Frames+len(want)+1 {
				t.Fatalf("text ids %v, want %v (%d prompt ids)", p.TextIDs, want, len(ids))
			}
			if p.FramesAfterEOS != meta.FAE {
				t.Fatalf("frames after eos %d, want %d", p.FramesAfterEOS, meta.FAE)
			}
			p.MaxFrames = meta.MaxNew
			cond, noise, lat := rows("cond"), rows("noise"), rows("latents")
			eos := tensor.MustSlice[float32](get("eos"))
			r, err := m.Generate(p, PhononOptions{Noise: func(i int) []float32 { return noise[i] }, Teacher: func(i int) []float32 { return lat[i] }})
			if err != nil {
				t.Fatal(err)
			}
			if len(r.Cond) != len(cond) {
				t.Fatalf("teacher forced: %d frames, want %d", len(r.Cond), len(cond))
			}
			var condErr, eosErr, latErr float64
			for i := range cond {
				condErr = max(condErr, maxAbsDiff(r.Cond[i], cond[i]))
				eosErr = max(eosErr, math.Abs(float64(r.EOS[i]-eos[i])))
				l, err := m.SampleLatent(cond[i], noise[i])
				if err != nil {
					t.Fatal(err)
				}
				latErr = max(latErr, maxAbsDiff(l, lat[i]))
			}
			t.Logf("%d frames: hidden %.2e, eos %.2e, flow latent %.2e", len(cond), condErr, eosErr, latErr)
			if condErr > 1e-4 || eosErr > 1e-4 || latErr > 1e-4 {
				t.Errorf("teacher-forced mismatch")
			}
			refLat := rows("audio_latents")
			refAudio := tensor.MustSlice[float32](get("audio"))
			den := m.Denormalize(lat)
			var denErr float64
			for i := range refLat {
				denErr = max(denErr, maxAbsDiff(den[i], refLat[i]))
			}
			a, err := m.Decode(refLat)
			if err != nil {
				t.Fatal(err)
			}
			if len(a) != len(refAudio) {
				t.Fatalf("decoded %d samples, want %d", len(a), len(refAudio))
			}
			snr := snrDB(refAudio, a)
			t.Logf("codec: denormalised %.2e, waveform SNR %.1f dB", denErr, snr)
			if denErr > 1e-5 || snr < 80 {
				t.Errorf("codec mismatch")
			}
			own, err := m.Generate(p, PhononOptions{Noise: func(i int) []float32 { return noise[i] }, Greedy: !meta.Sample})
			if err != nil {
				t.Fatal(err)
			}
			// Free running, float32 rounding grows from frame to frame (4e-6
			// on the first, 4e-4 by the tenth of the greedy case, latents
			// around 15): the bar is relative.
			var ownErr, latMax float64
			for i := range min(len(own.Latents), len(lat)) {
				ownErr = max(ownErr, maxAbsDiff(own.Latents[i], lat[i]))
				latMax = max(latMax, maxAbs(lat[i]))
			}
			t.Logf("own run: %d frames (reference %d), latents %.2e (max %.1f)", len(own.Latents), len(lat), ownErr, latMax)
			if len(own.Latents) != len(lat) || ownErr > 1e-4*latMax {
				t.Errorf("own run differs from the reference")
			}
		})
	}
}

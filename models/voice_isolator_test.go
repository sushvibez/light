package models

import (
	"os"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Fixture from scripts/verify/ref_voice_isolator_tiny.py: the release's
// network at toy size with random weights (11 bands, a transformer, a Mamba
// and a transformer block), the clip longer than one window.
const voiceIsolatorTinyDir = "testdata/voice-isolator-tiny"

// TestVoiceIsolatorTinyMatchesReference checks the first window's STFT,
// band tokens, every block (teacher forced) and the decoder output, then
// the voice of the whole clip (windows and crossfades), at both policies.
func TestVoiceIsolatorTinyMatchesReference(t *testing.T) {
	f, err := os.Open(voiceIsolatorTinyDir + "/ref.safetensors")
	if err != nil {
		t.Skip(err)
	}
	ref, _, err := safetensors.Load(f, device.CPU())
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadVoiceIsolator(voiceIsolatorTinyDir+"/denoiser.safetensors", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Edges) != 11 {
		t.Fatalf("%d bands, want 11", len(m.Edges))
	}
	get := func(k string) []float32 {
		x, ok := ref[k]
		if !ok {
			t.Fatalf("ref has no %s", k)
		}
		return tensor.MustSlice[float32](x)
	}
	check := func(what string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
		}
		d, mx := maxAbsDiff(got, want), maxAbs(want)
		t.Logf("%s: max |diff| %.2e (max %.3f)", what, d, mx)
		if d > tol*mx {
			t.Errorf("%s mismatch", what)
		}
	}
	x := get("input")
	chunk := int(m.Cfg.ChunkSeconds * float64(m.Cfg.SampleRate))
	s, err := m.STFT(x[:chunk])
	if err != nil {
		t.Fatal(err)
	}
	check("stft re", s.Re, get("stft_re"), 1e-5)
	check("stft im", s.Im, get("stft_im"), 1e-5)
	for _, policy := range m.Policies() {
		if err := m.SetPolicy(policy); err != nil {
			t.Fatal(err)
		}
		h, err := m.Encode(s)
		if err != nil {
			t.Fatal(err)
		}
		check(policy+" band tokens", tensor.MustSlice[float32](h), get(policy+".encode"), 1e-5)
		prev := ref[policy+".encode"]
		for i := range m.Blocks {
			y, err := m.Block(i, prev)
			if err != nil {
				t.Fatal(err)
			}
			prev = ref[policy+".block"+string(rune('0'+i))]
			check(policy+" block "+m.Cfg.BlockTypes[i], tensor.MustSlice[float32](y), tensor.MustSlice[float32](prev), 1e-4)
		}
		raw, err := m.Decode(prev)
		if err != nil {
			t.Fatal(err)
		}
		check(policy+" decoder", raw, get(policy+".raw"), 1e-4)
		voice, err := m.Isolate(x)
		if err != nil {
			t.Fatal(err)
		}
		check(policy+" voice", voice, get(policy+".voice"), 1e-4)
	}
	// The release's kaiser_best resampling (light isolate's rate changes).
	up, err := audio.ResampleKaiserBest(get("resample16"), 16000, 48000)
	if err != nil {
		t.Fatal(err)
	}
	check("resample 16 -> 48 kHz", up, get("resample48"), 1e-5)
	down, err := audio.ResampleKaiserBest(get("resample48"), 48000, 44100)
	if err != nil {
		t.Fatal(err)
	}
	check("resample 48 -> 44.1 kHz", down, get("resample44"), 1e-5)
}

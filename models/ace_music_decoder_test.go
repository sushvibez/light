package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// relMax is max |a−b| / max |b|.
func aceRelMax(t *testing.T, got, want []float32) float64 {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length %d, want %d", len(got), len(want))
	}
	var diff, scale float64
	for i := range got {
		diff = max(diff, math.Abs(float64(got[i])-float64(want[i])))
		scale = max(scale, math.Abs(float64(want[i])))
	}
	return diff / scale
}

// TestAceMusicDecoderTinyMatchesReference checks the spectral decoder on a
// width-4 random checkpoint in the release's folded layout, against ACE
// Music's own loader and streaming decoder (scripts/verify/
// ref_ace_music_decoder.py): one chunk's left spectra, then a 21-frame
// decode in chunks of 8 with an overlap of 4.
func TestAceMusicDecoderTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/ace-music-tiny")
	m, err := LoadAceMusicDecoder(dir+"/decoder", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	lat, err := npy.ReadFile(dir+"/latent.npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	latent := tensor.MustSlice[float32](lat)
	frames := lat.Dim(0)

	// One chunk: the first 6 frames as (1, 128, 6).
	const n = 6
	feat := make([]float32, 128*n)
	for f := range n {
		for c := range 128 {
			feat[c*n+f] = latent[f*128+c]
		}
	}
	x, err := tensor.New(feat, []int{1, 128, n}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	left, _, err := m.Spectra(x)
	if err != nil {
		t.Fatal(err)
	}
	want, err := npy.ReadFile(dir+"/spec_left.npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if !left.Shape().Equal(want.Shape()) {
		t.Fatalf("spectra shape %v, want %v", left.Shape(), want.Shape())
	}
	if r := aceRelMax(t, tensor.MustSlice[float32](left), tensor.MustSlice[float32](want)); r > 1e-4 {
		t.Errorf("left spectra: max error %.3g of the largest value", r)
	} else {
		t.Logf("left spectra: max error %.3g of the largest value", r)
	}

	pcm, err := m.Decode(latent, frames)
	if err != nil {
		t.Fatal(err)
	}
	wantPCM, err := npy.ReadFile(dir+"/pcm.npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if r := aceRelMax(t, pcm, tensor.MustSlice[float32](wantPCM)); r > 1e-4 {
		t.Errorf("pcm: max error %.3g of the peak", r)
	} else {
		t.Logf("pcm (%d samples): max error %.3g of the peak", len(pcm)/2, r)
	}
}

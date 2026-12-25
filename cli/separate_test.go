package cli

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestSeparateTiny runs `light separate` on the tiny DeFormer checkpoint:
// a song at the model's rate gives the release's Separator stems
// (models/testdata/deformer-tiny, run sep0), written as float WAVs.
func TestSeparateTiny(t *testing.T) {
	dir := filepath.Join("..", "models", "testdata", "deformer-tiny")
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	song := tensor.MustSlice[float32](ref["song0"])
	want := tensor.MustSlice[float32](ref["sep0"])
	n := len(song) / 2
	tmp := t.TempDir()
	in := filepath.Join(tmp, "song.wav")
	if err := writeFloatWAV(in, [][]float32{song[:n], song[n:]}, 8000); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(tmp, "out")
	if err := cmdSeparate([]string{"-model", filepath.Join(dir, "deformer_tiny.pt"), "-device", "cpu", "-o", out, in}); err != nil {
		t.Fatal(err)
	}
	sources := []string{"drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind", "pitched_perc", "keys", "sitar", "sfx", "strings"}
	worst := 0.0
	for k, s := range sources {
		chans, rate, err := audio.ReadWAVChannels(filepath.Join(out, "song", s+".wav"))
		if err != nil {
			t.Fatal(err)
		}
		if rate != 8000 || len(chans) != 2 || len(chans[0]) != n {
			t.Fatalf("%s: %d Hz, %d channels of %d samples", s, rate, len(chans), len(chans[0]))
		}
		for c := range 2 {
			for i, v := range chans[c] {
				d := float64(v - want[(k*2+c)*n+i])
				worst = max(worst, d, -d)
			}
		}
	}
	t.Logf("12 stems, max |diff| %.3g", worst)
	if worst > 1e-5 {
		t.Errorf("max |diff| %.3g", worst)
	}
	if _, err := os.Stat(filepath.Join(out, "song", "strings.wav")); err != nil {
		t.Error(err)
	}
}

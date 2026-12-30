package cli

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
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

// TestSeparateStemFissionTiny runs `light separate -model <folder>
// -variant ...` on the tiny refining Stem Fission model of
// models/testdata/stemfission-tiny (song b: one stem and the residual).
func TestSeparateStemFissionTiny(t *testing.T) {
	src := filepath.Join("..", "models", "testdata", "stemfission-tiny")
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(src, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	tmp := t.TempDir()
	dir := filepath.Join(tmp, "stem-fission")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"encoder.pt", "sep_b.pt"} {
		b, err := os.ReadFile(filepath.Join(src, f))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, f), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	models.StemFissionModels["tiny-test"] = models.StemFissionRelease{Stems: []string{"v", "rest"},
		Encoder:        models.StemFissionEncoderConfig{Dim: 128, Depth: 1, Heads: 2, LoudestChannel: true},
		EncoderWeights: "encoder.pt",
		Separator: models.StemFissionSeparatorConfig{Stems: 1, Dim: 16, Heads: 1, Bands: 8, SpectralDim: 8, SpectralHeads: 2,
			FeatureLayers: 2, FeatureDim: 1024, RefinementPasses: 2, Strides: []int{1, 1, 1, 1, 1, 1, 1, 1}, BandBias: true},
		Separators: []models.StemFissionSeparatorFile{{Stems: []string{"v"}, File: "sep_b.pt"}},
		Residual:   "rest", DefaultQuality: "highest"}
	defer delete(models.StemFissionModels, "tiny-test")
	song := tensor.MustSlice[float32](ref["b.song"])
	want := tensor.MustSlice[float32](ref["b.stems"])
	n := len(song) / 2
	in := filepath.Join(tmp, "song.wav")
	if err := writeFloatWAV(in, [][]float32{song[:n], song[n:]}, 44100); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(tmp, "out")
	if err := cmdSeparate([]string{"-model", dir, "-variant", "tiny-test", "-device", "cpu", "-o", out, in}); err != nil {
		t.Fatal(err)
	}
	worst := 0.0
	for k, s := range []string{"v", "rest"} {
		chans, rate, err := audio.ReadWAVChannels(filepath.Join(out, "song", s+".wav"))
		if err != nil {
			t.Fatal(err)
		}
		if rate != 44100 || len(chans) != 2 || len(chans[0]) != n {
			t.Fatalf("%s: %d Hz, %d channels of %d samples", s, rate, len(chans), len(chans[0]))
		}
		for c := range 2 {
			for i, v := range chans[c] {
				d := float64(v - want[(k*2+c)*n+i])
				worst = max(worst, d, -d)
			}
		}
	}
	t.Logf("2 stems, max |diff| %.3g", worst)
	if worst > 1e-4 {
		t.Errorf("max |diff| %.3g", worst)
	}
}

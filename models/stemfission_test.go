package models

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// stemFissionTiny holds two seeded tiny models in the release's checkpoint
// format and the release's outputs (scripts/verify/ref_stemfission_tiny.py).
const stemFissionTiny = "testdata/stemfission-tiny"

func stemFissionTinyRelease(b bool) StemFissionRelease {
	enc := StemFissionEncoderConfig{Dim: 128, Depth: 1, Heads: 2}
	if !b {
		return StemFissionRelease{Stems: []string{"s0", "s1"}, Encoder: enc, EncoderWeights: "encoder.pt",
			Separator: StemFissionSeparatorConfig{Stems: 2, Dim: 16, Heads: 2, Bands: 8, SpectralDim: 8, SpectralHeads: 2,
				FeatureLayers: 2, FeatureDim: 1024, Strides: []int{1, 2, 4, 2, 1}, ConvKernel: 3, ValueGain: true},
			Separators:  []StemFissionSeparatorFile{{[]string{"s0", "s1"}, "sep_a.pt"}},
			ExtendEdges: true, DefaultQuality: "medium"}
	}
	enc.LoudestChannel = true
	return StemFissionRelease{Stems: []string{"v", "rest"}, Encoder: enc, EncoderWeights: "encoder.pt",
		Separator: StemFissionSeparatorConfig{Stems: 1, Dim: 16, Heads: 1, Bands: 8, SpectralDim: 8, SpectralHeads: 2,
			FeatureLayers: 2, FeatureDim: 1024, RefinementPasses: 2, Strides: []int{1, 1, 1, 1, 1, 1, 1, 1}, BandBias: true},
		Separators: []StemFissionSeparatorFile{{[]string{"v"}, "sep_b.pt"}},
		Residual:   "rest", DefaultQuality: "highest"}
}

func loadStemFissionTiny(t *testing.T, b bool) (*StemFission, map[string]*tensor.Tensor) {
	t.Helper()
	m, err := LoadStemFissionRelease(stemFissionTiny, stemFissionTinyRelease(b), nil, "", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(stemFissionTiny, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return m, ref
}

// sfCheck compares got with want by relative RMS error and max |diff|.
func sfCheck(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	var num, den float64
	for i, w := range want {
		d := float64(got[i]) - float64(w)
		num += d * d
		den += float64(w) * float64(w)
	}
	rel := math.Sqrt(num / max(den, 1e-30))
	t.Logf("%s: rel RMS %.3g, max |diff| %.3g", name, rel, maxAbsDiff(got, want))
	if !(rel <= tol) {
		t.Errorf("%s: rel RMS %.3g > %.3g", name, rel, tol)
	}
}

func sfRef(t *testing.T, ref map[string]*tensor.Tensor, name string) []float32 {
	t.Helper()
	r, ok := ref[name]
	if !ok {
		t.Fatalf("reference has no %s", name)
	}
	return tensor.MustSlice[float32](r)
}

func sfSong(t *testing.T, ref map[string]*tensor.Tensor, name string) [][]float32 {
	r := ref[name]
	x := sfRef(t, ref, name)
	n := r.Dim(1)
	return [][]float32{x[:n], x[n : 2*n]}
}

// sfSlice takes the first rows of each (F, W) plane of (C, F, W) host
// data, and the first cols of each row.
func sfSlice(x []float32, C, F, W, rows, cols int) []float32 {
	var out []float32
	for c := range C {
		for f := range rows {
			out = append(out, x[(c*F+f)*W:][:cols]...)
		}
	}
	return out
}

func TestStemFissionChunkStarts(t *testing.T) {
	// 8.2 s, two chunks per sample: 4 s of reflection each side.
	starts, pad := StemFissionChunkStarts(361620, 2, true)
	if pad != 4*44100 || !slices.Equal(starts, []int{0, 176400, 352800, 529200}) {
		t.Errorf("starts %v, padding %d", starts, pad)
	}
	// No edge extension: the last chunk is flush with the end.
	starts, pad = StemFissionChunkStarts(20*44100, 4, false)
	if pad != 0 || !slices.Equal(starts, []int{0, 88200, 176400, 264600, 352800, 441000, 529200}) {
		t.Errorf("starts %v, padding %d", starts, pad)
	}
	if starts, _ = StemFissionChunkStarts(1000, 4, false); !slices.Equal(starts, []int{0}) {
		t.Errorf("short song: starts %v", starts)
	}
}

// TestStemFissionTinyStages checks song b's only chunk stage by stage:
// the loudest-channel encoder, the spectral encoder, the masks and each
// refinement pass.
func TestStemFissionTinyStages(t *testing.T) {
	m, ref := loadStemFissionTiny(t, true)
	song := sfSong(t, ref, "b.song")
	var tr sfChunkTrace
	est, err := m.separateChunk(song, &tr)
	if err != nil {
		t.Fatal(err)
	}
	sfCheck(t, "mel", tr.enc.mel, sfRef(t, ref, "b.mel"), 1e-5)
	feat, err := kHost(tr.feat)
	if err != nil {
		t.Fatal(err)
	}
	sfCheck(t, "features", feat[:12*2*1024], sfRef(t, ref, "b.features"), 1e-4)
	st := tr.seps[0]
	tok, err := kHost(st.tokens[0])
	if err != nil {
		t.Fatal(err)
	}
	sfCheck(t, "spectral encoder", tok[:12*8*16], sfRef(t, ref, "b.enc_tokens"), 1e-4)
	mk, err := kHost(st.masks[0])
	if err != nil {
		t.Fatal(err)
	}
	sfCheck(t, "masks", sfSlice(mk, 16, 801, sfFreqs, 12, 64), sfRef(t, ref, "b.masks"), 1e-4)
	if len(st.passes) != 3 {
		t.Fatalf("%d passes, want 3", len(st.passes))
	}
	for i, p := range st.passes {
		var got []float32
		for _, o := range p {
			for _, c := range o {
				got = append(got, c[:4000]...)
			}
		}
		sfCheck(t, "pass "+string(rune('0'+i)), got, sfRef(t, ref, "b.pass"+string(rune('0'+i))), 1e-4)
	}
	sfCheck(t, "chunk stems", stemsFlat(est), sfRef(t, ref, "b.stems")[:2*44100], 1e-4)
}

// TestStemFissionTinySongs runs both songs end to end: song a resampled
// from 4 kHz through four cross-faded chunks, song b with the residual stem.
func TestStemFissionTinySongs(t *testing.T) {
	for _, b := range []bool{false, true} {
		m, ref := loadStemFissionTiny(t, b)
		p, rate := "a.", 4000
		if b {
			p, rate = "b.", 44100
		}
		out, err := m.Separate(sfSong(t, ref, p+"song"), rate, nil)
		if err != nil {
			t.Fatal(err)
		}
		sfCheck(t, p+"stems", stemsFlat(out), sfRef(t, ref, p+"stems"), 1e-4)
	}
}

package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// deformerTiny is a seeded tiny DeFormer in the release's checkpoint format,
// with the release's outputs (scripts/verify/ref_deformer_tiny.py).
const deformerTiny = "testdata/deformer-tiny"

func loadDeFormerTiny(t *testing.T) (*DeFormer, map[string]*tensor.Tensor) {
	t.Helper()
	m, err := LoadDeFormer(filepath.Join(deformerTiny, "deformer_tiny.pt"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(deformerTiny, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return m, ref
}

func deformerHost(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	h, err := kHost(x)
	if err != nil {
		t.Fatal(err)
	}
	return h
}

// deformerCheck compares got with the reference and reports the max |diff|
// against the reference's scale.
func deformerCheck(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	d, scale := maxAbsDiff(got, want), 0.0
	for _, v := range want {
		scale = max(scale, float64(abs32(v)))
	}
	t.Logf("%s: max |diff| %.3g (scale %.3g)", name, d, scale)
	if d > tol {
		t.Errorf("%s: max |diff| %.3g > %.3g", name, d, tol)
	}
}

// stemsFlat lays stems[k][c] out as (K, C, N).
func stemsFlat(stems [][][]float32) []float32 {
	var out []float32
	for _, k := range stems {
		for _, c := range k {
			out = append(out, c...)
		}
	}
	return out
}

func TestDeFormerConfig(t *testing.T) {
	c := DefaultDeFormerConfig()
	if p := c.STFTPadding(); p != 752 {
		t.Errorf("paper STFT padding %d, want 752", p)
	}
	if fr, tm := c.LatentShape(); fr != 57 || tm != 174 {
		t.Errorf("paper latent (%d, %d), want (57, 174)", fr, tm)
	}
	for dim, want := range map[int]int{960: 15, 480: 8, 240: 4, 896: 14, 128: 2, 24: 1} {
		if h := dfPickHeads(dim); h != want {
			t.Errorf("heads(%d) = %d, want %d", dim, h, want)
		}
	}
}

// TestDeFormerWindow checks one window stage by stage against the
// release's DeFormer.forward.
func TestDeFormerWindow(t *testing.T) {
	m, ref := loadDeFormerTiny(t)
	mix := deformerHost(t, ref["mix"])
	L := m.Cfg.SegmentSamples
	chans := [][]float32{mix[:L], mix[L:]}
	var tr deformerTrace
	stems, err := m.separateWindow(chans, &tr)
	if err != nil {
		t.Fatal(err)
	}
	deformerCheck(t, "spec", deformerHost(t, tr.spec), deformerHost(t, ref["spec"]), 1e-5)
	for i, s := range tr.skips {
		deformerCheck(t, "skip"+string(rune('0'+i)), deformerHost(t, s), deformerHost(t, ref["skip"+string(rune('0'+i))]), 1e-5)
	}
	deformerCheck(t, "latent", deformerHost(t, tr.latent), deformerHost(t, ref["latent"]), 1e-5)
	deformerCheck(t, "slots", deformerHost(t, tr.slots), deformerHost(t, ref["slots"]), 1e-5)
	var spec []float32
	for _, s := range tr.stemsSpec {
		spec = append(spec, deformerHost(t, s)...)
	}
	deformerCheck(t, "stems_spec", spec, deformerHost(t, ref["stems_spec"]), 1e-5)
	deformerCheck(t, "stems", stemsFlat(stems), deformerHost(t, ref["stems"]), 1e-5)
}

// TestDeFormerSeparate checks whole-song overlap-add runs against the
// release's Separator.separate_tensor: several windows at overlap 0.5 and
// 0.25 (last window flush with the end) and a song shorter than a window.
func TestDeFormerSeparate(t *testing.T) {
	m, ref := loadDeFormerTiny(t)
	raw, err := os.ReadFile(filepath.Join(deformerTiny, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Runs []struct {
			N       int     `json:"n"`
			Overlap float64 `json:"overlap"`
			Starts  []int   `json:"starts"`
		} `json:"runs"`
		Sources []string `json:"sources"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(meta.Sources, m.Cfg.Sources) || !slices.Equal(m.Cfg.Sources, DeFormerSources) {
		t.Errorf("sources %v, release %v", m.Cfg.Sources, meta.Sources)
	}
	for j, r := range meta.Runs {
		name := "sep" + string(rune('0'+j))
		if got := DeFormerWindowStarts(max(r.N, m.Cfg.SegmentSamples), m.Cfg.SegmentSamples, r.Overlap); !slices.Equal(got, r.Starts) {
			t.Errorf("%s: window starts %v, want %v", name, got, r.Starts)
		}
		song := deformerHost(t, ref["song"+string(rune('0'+j))])
		stems, err := m.Separate([][]float32{song[:r.N], song[r.N:]}, m.Cfg.SampleRate, r.Overlap, nil)
		if err != nil {
			t.Fatal(err)
		}
		deformerCheck(t, name, stemsFlat(stems), deformerHost(t, ref[name]), 1e-5)
	}
}

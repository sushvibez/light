package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// asrRelTol is the F32 bar for features and encoder outputs (‖Δ‖ / ‖ref‖).
const asrRelTol = 1e-4

func loadASRRef(t *testing.T, dir string, meta any) map[string]*tensor.Tensor {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

func asrCmp(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	rel, mx := relErr(got, want)
	t.Logf("%s: rel %.3g, max abs %.3g", name, rel, mx)
	if !(rel <= asrRelTol) {
		t.Errorf("%s: relative error %.3g > %g", name, rel, asrRelTol)
	}
}

func asrIDs(t *testing.T, name string, got []int64, want []int) {
	t.Helper()
	w := make([]int64, len(want))
	for i, v := range want {
		w[i] = int64(v)
	}
	if !slices.Equal(got, w) {
		t.Errorf("%s: ids %v, want %v", name, got, w)
	}
}

type parakeetRef struct {
	TDT     []int `json:"ids_tdt"`
	RNNT    []int `json:"ids_rnnt"`
	CTC     []int `json:"ids_ctc"`
	Valid   int   `json:"valid_frames"`
	Encoder int   `json:"encoder_frames"`
}

// The NeMo front ends against transformers' ParakeetFeatureExtractor
// (16 and 128 bins) and IndicConformer's preprocessor.ts (16 bins
// transcribed, 80 bins the real TorchScript module):
// scripts/verify/ref_parakeet.py.
func TestNeMoLogMelMatchesReference(t *testing.T) {
	testfix.Need(t)
	var pm parakeetRef
	pref := loadASRRef(t, filepath.Join(testfix.Path("testdata/parakeet-tiny")), &pm)
	var im indicRef
	iref := loadASRRef(t, testfix.Path(filepath.Join("testdata", "indicconformer-tiny")), &im)
	samples := refF32(t, pref, "audio")
	for _, c := range []struct {
		name string
		cfg  audio.NeMoMelConfig
		want []float32
		n    int
	}{
		{"parakeet 16", audio.ParakeetMelConfig(16), refF32(t, pref, "mel16"), pm.Valid},
		{"parakeet 128", audio.ParakeetMelConfig(128), refF32(t, pref, "mel128"), pm.Valid},
		{"indic 16", func() audio.NeMoMelConfig { c := audio.IndicConformerMelConfig(); c.NMels = 16; return c }(), refF32(t, iref, "mel"), im.Frames},
		{"indic 80", audio.IndicConformerMelConfig(), refF32(t, iref, "mel80"), im.Frames},
	} {
		mel, frames, err := audio.NeMoLogMel(samples, c.cfg.NeMoFilterBank(), c.cfg)
		if err != nil {
			t.Fatal(err)
		}
		if frames != c.n {
			t.Fatalf("%s: %d frames, want %d", c.name, frames, c.n)
		}
		asrCmp(t, c.name, mel, c.want)
	}
}

// Tiny Parakeet TDT / RNN-T / CTC (transformers' ParakeetFor* with random
// weights; ids from model.generate, TDT also checked against NeMo's loop)
// on CPU and WebGPU: encoder output on the reference features, greedy ids
// from those and from Light's own features.
func TestParakeetMatchesReference(t *testing.T) {
	testfix.Need(t)
	dir := filepath.Join(testfix.Path("testdata/parakeet-tiny"))
	var meta parakeetRef
	ref := loadASRRef(t, dir, &meta)
	mel := refF32(t, ref, "mel16")
	samples := refF32(t, ref, "audio")
	for _, dev := range codecDevices() {
		t.Run(dev.Kind().String(), func(t *testing.T) {
			for _, c := range []struct {
				kind string
				ids  []int
			}{{"tdt", meta.TDT}, {"rnnt", meta.RNNT}, {"ctc", meta.CTC}} {
				m, err := LoadParakeet(filepath.Join(dir, c.kind), dev)
				if err != nil {
					t.Fatal(err)
				}
				if m.Kind != "parakeet_"+c.kind {
					t.Fatalf("kind %q", m.Kind)
				}
				enc, err := m.Enc.Encode(mel, meta.Valid)
				if err != nil {
					t.Fatal(err)
				}
				if enc.Dim(0) != meta.Encoder || m.Enc.Cfg.SubsampledLen(meta.Valid) != meta.Encoder {
					t.Fatalf("%s: %d encoder frames, want %d", c.kind, enc.Dim(0), meta.Encoder)
				}
				got, err := kHost(enc)
				if err != nil {
					t.Fatal(err)
				}
				asrCmp(t, c.kind+" encoder", got, refF32(t, ref, "enc_"+c.kind))
				ids, err := m.Decode(enc)
				if err != nil {
					t.Fatal(err)
				}
				asrIDs(t, c.kind, ids, c.ids)
				cfg := m.MelConfig()
				own, frames, err := audio.NeMoLogMel(samples, cfg.NeMoFilterBank(), cfg)
				if err != nil {
					t.Fatal(err)
				}
				if ids, err = m.Transcribe(own, frames); err != nil {
					t.Fatal(err)
				}
				asrIDs(t, c.kind+" (own features)", ids, c.ids)
			}
		})
	}
}

type indicRef struct {
	Frames  int `json:"frames"`
	Encoder int `json:"encoder_frames"`
	raw     map[string]json.RawMessage
}

func (r *indicRef) UnmarshalJSON(b []byte) error {
	if err := json.Unmarshal(b, &r.raw); err != nil {
		return err
	}
	if err := json.Unmarshal(r.raw["frames"], &r.Frames); err != nil {
		return err
	}
	return json.Unmarshal(r.raw["encoder_frames"], &r.Encoder)
}

func (r *indicRef) ids(t *testing.T, key string) []int {
	t.Helper()
	var v []int
	if err := json.Unmarshal(r.raw[key], &v); err != nil {
		t.Fatalf("%s: %v", key, err)
	}
	return v
}

func (r *indicRef) text(t *testing.T, key string) string {
	t.Helper()
	var v string
	if err := json.Unmarshal(r.raw[key], &v); err != nil {
		t.Fatalf("%s: %v", key, err)
	}
	return v
}

// Tiny IndicConformer (model_onnx.py's CTC and RNN-T decoding on torch
// modules, transformers' ParakeetEncoder with xscaling) on CPU and
// WebGPU: encoder output, per-language CTC and RNN-T ids and text.
func TestIndicConformerMatchesReference(t *testing.T) {
	dir := testfix.Path(filepath.Join("testdata", "indicconformer-tiny"))
	var meta indicRef
	ref := loadASRRef(t, dir, &meta)
	mel := refF32(t, ref, "mel")
	samples := refF32(t, ref, "audio")
	for _, dev := range codecDevices() {
		t.Run(dev.Kind().String(), func(t *testing.T) {
			m, err := LoadIndicConformer(dir, dev)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := m.Language(""); err == nil {
				t.Error("empty language accepted")
			}
			enc, err := m.Enc.Encode(mel, meta.Frames)
			if err != nil {
				t.Fatal(err)
			}
			if enc.Dim(0) != meta.Encoder {
				t.Fatalf("%d encoder frames, want %d", enc.Dim(0), meta.Encoder)
			}
			got, err := kHost(enc)
			if err != nil {
				t.Fatal(err)
			}
			asrCmp(t, "encoder", got, refF32(t, ref, "enc"))
			for _, lang := range m.Languages {
				ids, err := m.DecodeCTC(enc, lang)
				if err != nil {
					t.Fatal(err)
				}
				asrIDs(t, lang+" ctc", ids, meta.ids(t, "ctc_"+lang))
				if got, want := m.Text(ids, lang), meta.text(t, "ctc_text_"+lang); got != want {
					t.Errorf("%s ctc text %q, want %q", lang, got, want)
				}
				if ids, err = m.DecodeRNNT(enc, lang); err != nil {
					t.Fatal(err)
				}
				asrIDs(t, lang+" rnnt", ids, meta.ids(t, "rnnt_"+lang))
				if got, want := m.Text(ids, lang), meta.text(t, "rnnt_text_"+lang); got != want {
					t.Errorf("%s rnnt text %q, want %q", lang, got, want)
				}
			}
			cfg := m.MelConfig()
			own, frames, err := audio.NeMoLogMel(samples, cfg.NeMoFilterBank(), cfg)
			if err != nil {
				t.Fatal(err)
			}
			for _, dec := range []string{"ctc", "rnnt"} {
				ids, err := m.Transcribe(own, frames, "bn", dec)
				if err != nil {
					t.Fatal(err)
				}
				asrIDs(t, "bn "+dec+" (own features)", ids, meta.ids(t, dec+"_bn"))
			}
		})
	}
}

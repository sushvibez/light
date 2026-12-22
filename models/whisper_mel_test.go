package models

import (
	"testing"

	"github.com/sushvibez/light/audio"
)

// whisper-large-v3 (and its turbo) ship preprocessor_config.json without
// mel_filters: the bank is computed from feature_size, as transformers'
// WhisperFeatureExtractor does at load; shipped filters are used as given.
func TestWhisperMelFiltersWithoutShippedBank(t *testing.T) {
	v3 := []byte(`{"feature_size": 128, "n_fft": 400, "sampling_rate": 16000, "hop_length": 160}`)
	got, err := whisperMelFilters(v3)
	if err != nil {
		t.Fatal(err)
	}
	want := audio.MelFilterBank(128, 400, 16000, 0, 8000)
	if len(got) != 128 || len(got[0]) != 201 {
		t.Fatalf("%d x %d filters, want 128 x 201", len(got), len(got[0]))
	}
	for i := range want {
		for j := range want[i] {
			if got[i][j] != want[i][j] {
				t.Fatalf("filter %d bin %d: %g, want %g", i, j, got[i][j], want[i][j])
			}
		}
	}
	if def, err := whisperMelFilters([]byte(`{}`)); err != nil || len(def) != 80 {
		t.Fatalf("default bank: %d filters, %v (want 80)", len(def), err)
	}
	shipped, err := whisperMelFilters([]byte(`{"feature_size": 80, "mel_filters": [[0.5, 0.25], [1, 2]]}`))
	if err != nil || len(shipped) != 2 || shipped[1][1] != 2 {
		t.Fatalf("shipped filters not used: %v, %v", shipped, err)
	}
}

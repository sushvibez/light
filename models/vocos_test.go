package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/safetensors"
)

// checkVocos compares the log mel of the reference clip (in the linear
// domain: near the 1e-5 floor the log magnifies float32 noise), then
// decodes the reference mel and a random one.
func checkVocos(t *testing.T, m *Vocos, dir string, tol float64) {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	mel, frames, err := m.Mel(refF32(t, ref, "audio"))
	if err != nil {
		t.Fatal(err)
	}
	want := refF32(t, ref, "mel")
	if frames != ref["mel"].Dim(1) {
		t.Fatalf("%d mel frames, want %d", frames, ref["mel"].Dim(1))
	}
	lin := func(v []float32) []float32 {
		o := make([]float32, len(v))
		for i, x := range v {
			o[i] = float32(math.Exp(float64(x)))
		}
		return o
	}
	lw := lin(want)
	codecCmp(t, "mel (linear)", lin(mel), lw, 1e-5*max(1, maxAbs(lw)))
	for _, k := range []string{"mel", "random_mel"} {
		x := refF32(t, ref, k)
		out, err := m.Decode(x, ref[k].Dim(1))
		if err != nil {
			t.Fatal(err)
		}
		name := "out"
		if k == "random_mel" {
			name = "random_out"
		}
		codecCmp(t, k+" audio", out, refF32(t, ref, name), tol)
	}
}

// TestVocosMatchesReference runs Vocos (ConvNeXt backbone, ISTFT head)
// with tiny random weights against its own modules
// (scripts/verify/ref_vocos.py), with torch.istft's "center" padding and
// Vocos's "same" overlap-add, and the log mel features. CPU, WebGPU and
// Metal.
func TestVocosMatchesReference(t *testing.T) {
	for _, dev := range devtest.AddMetal(codecDevices()) {
		for _, name := range []string{"center", "same"} {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				devtest.TraceFallbacks(t, dev)
				dir := testfix.Path(filepath.Join("testdata", "vocos-tiny", name))
				m, err := LoadVocos(dir, dev)
				if err != nil {
					t.Fatal(err)
				}
				checkVocos(t, m, dir, 1e-4)
			})
		}
	}
}

// TestVocosRealMatchesReference runs charactr/vocos-mel-24khz on the mel
// of a 1 s chirp and on a random mel against Vocos (ref_vocos.py --real,
// saved in testdata/vocos-mel-24khz-real). Skipped unless the checkpoint
// is in the HF cache.
func TestVocosRealMatchesReference(t *testing.T) {
	home, _ := os.UserHomeDir()
	if m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--charactr--vocos-mel-24khz/snapshots/*/pytorch_model.bin")); len(m) == 0 {
		t.Skip(VocosRepo + " not in HF cache")
	}
	t.Setenv("HF_HUB_OFFLINE", "1")
	for _, dev := range codecDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadVocos(VocosRepo, dev)
			if err != nil {
				t.Fatal(err)
			}
			checkVocos(t, m, testfix.Path(filepath.Join("testdata", "vocos-mel-24khz-real")), 1e-4)
		})
	}
}

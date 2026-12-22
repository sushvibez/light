package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
)

// TestIndicF5RealMatchesReference replays scripts/verify/ref_indicf5_real.py
// (the official infer_batch_process on ai4bharat/IndicF5, F32, 32 Euler
// steps with CFG 2 and sway -1, the y0 noise recorded, the model card's
// reference clip at 24 kHz) with LoadIndicF5 on CUDA (else the CPU): the
// text ids exact, every 4th ODE state, the generated mel and the audio.
// Light's audio is written to light.wav beside ref.wav.
//
//	LIGHT_INDICF5_REF=<out>/indicf5 go test ./models -run TestIndicF5RealMatchesReference -v -timeout 60m
//
// Bars: states and mel 1e-3 relative to their peak (22 F32 layers, 32
// steps), audio 1e-3.
func TestIndicF5RealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_INDICF5_REF")
	if dir == "" {
		t.Skip("set LIGHT_INDICF5_REF to the folder of scripts/verify/ref_indicf5_real.py")
	}
	var meta struct {
		Repo       string
		RefText    string  `json:"ref_text"`
		GenText    string  `json:"gen_text"`
		NFE        int     `json:"nfe"`
		CFG        float64 `json:"cfg"`
		Sway       float64 `json:"sway"`
		TargetRMS  float64 `json:"target_rms"`
		Duration   int     `json:"duration"`
		StateSteps []int   `json:"state_steps"`
		Frames     int     `json:"frames"`
		GenerateS  float64 `json:"generate_s"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if device.CUDAAvailable() && os.Getenv("LIGHT_INDICF5_CPU") != "1" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	t0 := time.Now()
	m, err := LoadIndicF5(meta.Repo, dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s on %v: loaded in %.1f s", meta.Repo, dev, time.Since(t0).Seconds())
	// infer_batch_process adds a space after a 1-byte last character.
	if ids, want := m.TextIDs(meta.RefText+" "+meta.GenText), refInts(t, ref, "text_ids"); !slices.Equal(ids, want) {
		t.Errorf("text ids\n got %v\nwant %v", ids, want)
	}
	noise := refF32(t, ref, "noise")
	states := refF32(t, ref, "states")
	C := m.Cfg.MelDim
	N := meta.Frames
	o := IndicF5Options{Steps: meta.NFE, CFG: meta.CFG, Sway: meta.Sway, Speed: 1, TargetRMS: meta.TargetRMS,
		Noise: func(n, c int) []float32 { return noise }}
	o.Trace = func(i int, y []float32) {
		if k := slices.Index(meta.StateSteps, i); k >= 0 {
			relCmp(t, fmt.Sprintf("state %d", i), y, states[k*N*C:(k+1)*N*C], 1e-3)
		}
	}
	t1 := time.Now()
	wave, mel, _, err := m.Generate(refF32(t, ref, "ref_audio"), meta.RefText, meta.GenText, o)
	if err != nil {
		t.Fatal(err)
	}
	el := time.Since(t1).Seconds()
	t.Logf("%.2f s of audio in %.1f s (the reference: %.1f s)", float64(len(wave))/24000, el, meta.GenerateS)
	relCmp(t, "generated mel", mel, refF32(t, ref, "mel"), 1e-3)
	relCmp(t, "audio", wave, refF32(t, ref, "wave"), 1e-3)
	if f, err := os.Create(filepath.Join(dir, "light.wav")); err == nil {
		_ = audio.WriteWAV16(f, wave, 24000)
		f.Close()
	}
	b, _ := json.MarshalIndent(map[string]any{"device": dev.String(), "generate_s": el, "seconds": float64(len(wave)) / 24000}, "", " ")
	_ = os.WriteFile(filepath.Join(dir, "light.json"), b, 0o644)
}

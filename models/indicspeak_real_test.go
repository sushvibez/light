package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestIndicSpeakRealMatchesReference replays
// scripts/verify/ref_indicspeak_real.py (the repo's inference.py and
// vocos/load.py on bodhan-ai/indic-speak, greedy, SNAC 24 kHz's quantizer)
// with LoadIndicSpeak on CUDA (else the CPU) at the reference's dtype: for
// every sentence the prompt ids exact, the prompt's last logits, the
// greedy reply, SNAC's z_q and the Vocos audio for the reference's reply;
// Light's own reply is decoded to light_<i>.wav beside ref_<i>.wav.
//
//	LIGHT_INDICSPEAK_REF=<out>/indicspeak go test ./models -run TestIndicSpeakRealMatchesReference -v -timeout 60m
//
// Bars as for Veena: logits relative RMS 2e-2 at BF16 (1e-4 at F32); the
// reply equal to the reference's for its first 28 tokens unless it parts
// at a near tie (logged); z_q 1e-4 and audio 1e-3 max |diff|.
func TestIndicSpeakRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_INDICSPEAK_REF")
	if dir == "" {
		t.Skip("set LIGHT_INDICSPEAK_REF to the folder of scripts/verify/ref_indicspeak_real.py")
	}
	var meta struct {
		Repo, Speaker, Style, DType string
		Texts                       []string
		MaxNew                      int `json:"max_new_tokens"`
		Runs                        []struct {
			TokensPerS float64 `json:"tokens_per_s"`
		} `json:"runs"`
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
	if device.CUDAAvailable() && os.Getenv("LIGHT_INDICSPEAK_CPU") != "1" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	wdt, logitTol, tie := dtype.BF16, 2e-2, float32(0.25)
	if meta.DType == "float32" {
		wdt, logitTol, tie = dtype.F32, 1e-4, 0.01
	}
	t0 := time.Now()
	s, err := LoadIndicSpeak(meta.Repo, "", dev, wdt)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s at %v on %v: loaded in %.1f s", meta.Repo, wdt, dev, time.Since(t0).Seconds())
	report := []map[string]any{}
	for i, text := range meta.Texts {
		prompt := s.PromptIDs(text, meta.Speaker, meta.Style)
		want := tensor.MustSlice[int64](ref[fmt.Sprintf("prompt.%d", i)])
		if fmt.Sprint(prompt) != fmt.Sprint(want) {
			t.Errorf("sentence %d: prompt ids\n got %v\nwant %v", i, prompt, want)
			prompt = append([]int64(nil), want...)
		}
		logits, err := Prefill(s.LM, prompt, NewKVCache(s.LM.NumLayers()), dev)
		if err != nil {
			t.Fatal(err)
		}
		lh, err := kHost(logits)
		if err != nil {
			t.Fatal(err)
		}
		wl := refF32(t, ref, fmt.Sprintf("logits.%d", i))
		lh = lh[len(lh)-len(wl):]
		var d2, w2 float64
		for j := range wl {
			d := float64(lh[j] - wl[j])
			d2, w2 = d2+d*d, w2+float64(wl[j])*float64(wl[j])
		}
		rel := math.Sqrt(d2 / w2)
		t.Logf("sentence %d: prompt logits relative RMS %.3g", i, rel)
		if !(rel <= logitTol) {
			t.Errorf("sentence %d: prompt logits differ: relative RMS %.3g > %g", i, rel, logitTol)
		}
		t1 := time.Now()
		reply, err := GenerateIndicSpeak(s.LM, s.Tokens, prompt, VeenaOptions{MaxTokens: meta.MaxNew})
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(t1).Seconds()
		wr := tensor.MustSlice[int64](ref[fmt.Sprintf("reply.%d", i)])
		k := 0
		for k < min(len(reply), len(wr)) && reply[k] == wr[k] {
			k++
		}
		margins := tensor.MustSlice[float32](ref[fmt.Sprintf("margin.%d", i)])
		refTPS := 0.0
		if i < len(meta.Runs) {
			refTPS = meta.Runs[i].TokensPerS
		}
		t.Logf("sentence %d: %d tokens in %.1f s (%.1f tok/s; transformers %.1f), equal to the reference's %d for %d", i, len(reply), el,
			float64(len(reply)+1)/el, refTPS, len(wr), k)
		if k < len(wr) && k < 28 {
			if k < len(margins) && margins[k] < tie {
				t.Logf("sentence %d: parts at token %d, a near tie (margin %.3g)", i, k, margins[k])
			} else {
				t.Errorf("sentence %d: reply parts from the reference at token %d (margin %.3g)", i, k, margins[min(k, len(margins)-1)])
			}
		}
		if _, ok := ref[fmt.Sprintf("audio.%d", i)]; ok {
			codes, err := s.Tokens.SNACCodes(wr)
			if err != nil {
				t.Fatal(err)
			}
			z, err := s.SNAC.FromCodes(codes)
			if err != nil {
				t.Fatal(err)
			}
			zh, err := kHost(z)
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, fmt.Sprintf("sentence %d z_q", i), zh, refF32(t, ref, fmt.Sprintf("z_q.%d", i)), 1e-4)
			a, err := s.Decode(wr)
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, fmt.Sprintf("sentence %d audio", i), a, refF32(t, ref, fmt.Sprintf("audio.%d", i)), 1e-3)
		}
		if a, err := s.Decode(reply); err == nil {
			if f, err := os.Create(filepath.Join(dir, fmt.Sprintf("light_%d.wav", i))); err == nil {
				_ = audio.WriteWAV16(f, a, 24000)
				f.Close()
			}
		}
		report = append(report, map[string]any{"logits_rel_rms": rel, "tokens": len(reply), "equal_prefix": k,
			"reference_tokens": len(wr), "generate_s": el, "tokens_per_s": float64(len(reply)+1) / el})
	}
	b, _ := json.MarshalIndent(map[string]any{"device": dev.String(), "dtype": wdt.String(), "sentences": report}, "", " ")
	_ = os.WriteFile(filepath.Join(dir, "light.json"), b, 0o644)
}

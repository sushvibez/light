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

// TestVeenaRealMatchesReference replays scripts/verify/ref_veena_real.py
// (the model card's generate_speech on maya-research/Veena, greedy, its
// repetition penalty 1.05; SNAC 24 kHz with recorded noise) with
// LoadVeena on CUDA (else the CPU) at the reference's dtype (BF16 by
// default; F32 for a DTYPE=f32 reference): for every sentence the prompt
// ids exact, the prompt's last logits, the greedy reply, and SNAC's
// audio for the reference's reply with its noise; Light's own reply is
// decoded to light_<i>.wav beside ref_<i>.wav for a listen, and the
// tokens per second logged against transformers'.
//
//	LIGHT_VEENA_REF=<out>/veena go test ./models -run TestVeenaRealMatchesReference -v -timeout 60m
//
// Bars: logits relative RMS 2e-2 at BF16 (1e-4 at F32); the reply equal to
// the reference's for at least its first 28 tokens (4 SNAC frames) unless
// it parts at a near tie (margin at most 0.5 at BF16, 0.01 at F32: logged;
// BF16 logits of 16 to 32 are 0.125 apart, so the reference's margins are
// steps of 0.125, and the first real run, with prompt logits 1.0-1.4e-2
// relative RMS off, parted at margins 0.125, 0.125 and 0.25),
// the common prefix and full match reported; audio within 1e-3 max |diff|.
func TestVeenaRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_VEENA_REF")
	if dir == "" {
		t.Skip("set LIGHT_VEENA_REF to the folder of scripts/verify/ref_veena_real.py")
	}
	var meta struct {
		Repo, Speaker, DType string
		Texts                []string
		RepetitionPenalty    float32 `json:"repetition_penalty"`
		Runs                 []struct {
			Budget      int     `json:"budget"`
			TokensPerS  float64 `json:"tokens_per_s"`
			GenerateS   float64 `json:"generate_s"`
			ReplyTokens int     `json:"tokens"`
		} `json:"runs"`
		PeakGiB float64 `json:"peak_gib"`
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
	if device.CUDAAvailable() && os.Getenv("LIGHT_VEENA_CPU") != "1" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	wdt, logitTol, tie := dtype.BF16, 2e-2, float32(0.5)
	if meta.DType == "float32" {
		wdt, logitTol, tie = dtype.F32, 1e-4, 0.01
	}
	t0 := time.Now()
	v, err := LoadVeena(meta.Repo, "", dev, wdt)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s at %v on %v: loaded in %.1f s", meta.Repo, wdt, dev, time.Since(t0).Seconds())
	report := []map[string]any{}
	for i, text := range meta.Texts {
		prompt := v.Tokens.Prompt(v.PromptIDs(text, meta.Speaker))
		want := tensor.MustSlice[int64](ref[fmt.Sprintf("prompt.%d", i)])
		if fmt.Sprint(prompt) != fmt.Sprint(want) {
			t.Errorf("sentence %d: prompt ids\n got %v\nwant %v", i, prompt, want)
			prompt = append([]int64(nil), want...)
		}
		logits, err := Prefill(v.LM, prompt, NewKVCache(v.LM.NumLayers()), dev)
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

		budget := VeenaMaxTokens(text)
		if i < len(meta.Runs) && meta.Runs[i].Budget != budget {
			t.Errorf("sentence %d: reply budget %d, the card's %d", i, budget, meta.Runs[i].Budget)
		}
		t1 := time.Now()
		reply, err := GenerateVeena(v.LM, v.Tokens, prompt, VeenaOptions{MaxTokens: budget, RepetitionPenalty: meta.RepetitionPenalty})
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
			if k < len(margins) && margins[k] <= tie {
				t.Logf("sentence %d: parts at token %d, a near tie (margin %.3g)", i, k, margins[k])
			} else {
				t.Errorf("sentence %d: reply parts from the reference at token %d (margin %.3g)", i, k, margins[min(k, len(margins)-1)])
			}
		}

		if _, ok := ref[fmt.Sprintf("audio.%d", i)]; ok {
			codes, err := v.Tokens.SNACCodes(wr)
			if err != nil {
				t.Fatal(err)
			}
			noise := func(block, n int) []float32 { return refF32(t, ref, fmt.Sprintf("noise.%d.%d", i, block)) }
			a, err := v.SNAC.Decode(codes, noise)
			if err != nil {
				t.Fatal(err)
			}
			for j, x := range a {
				a[j] = min(max(x, -1), 1)
			}
			codecCmp(t, fmt.Sprintf("sentence %d audio", i), a, refF32(t, ref, fmt.Sprintf("audio.%d", i)), 1e-3)
		}
		if codes, err := v.Tokens.SNACCodes(reply); err == nil {
			if a, err := v.SNAC.Decode(codes, nil); err == nil {
				for j, x := range a {
					a[j] = min(max(x, -1), 1)
				}
				if f, err := os.Create(filepath.Join(dir, fmt.Sprintf("light_%d.wav", i))); err == nil {
					_ = audio.WriteWAV16(f, a, 24000)
					f.Close()
				}
			}
		}
		report = append(report, map[string]any{"logits_rel_rms": rel, "tokens": len(reply), "equal_prefix": k,
			"reference_tokens": len(wr), "generate_s": el, "tokens_per_s": float64(len(reply)+1) / el})
	}
	b, _ := json.MarshalIndent(map[string]any{"device": dev.String(), "dtype": wdt.String(), "sentences": report}, "", " ")
	_ = os.WriteFile(filepath.Join(dir, "light.json"), b, 0o644)
}

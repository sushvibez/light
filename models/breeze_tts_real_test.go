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

// breezeRelRMS is |got − want| / |want| (RMS).
func breezeRelRMS(got, want []float32) float64 {
	var d2, w2 float64
	for i := range want {
		d := float64(got[i] - want[i])
		d2, w2 = d2+d*d, w2+float64(want[i])*float64(want[i])
	}
	return math.Sqrt(d2 / w2)
}

// TestBreezeTTSRealMatchesReference replays
// scripts/verify/ref_breeze_tts_real.py (the official breeze-tts code on
// BreezeBlue/Breeze-TTS-2, greedy with repetition penalty 1.1; an English,
// a Chinese and an instruction prompt with CFG 4) with LoadBreezeTTS on
// CUDA (else the CPU) at the reference's dtype: the prompt ids exact, the
// backbone's first logits and the depth decoder's teacher-forced logits
// (relative RMS 2e-2 at BF16, 1e-4 at F32), the greedy frames (the first
// frame equal unless the reference's top-2 margin is a near tie; the common
// prefix logged) and the codec's audio for the reference's frames within
// 1e-3. Light's own frames are decoded to light_<i>.wav beside ref_<i>.wav.
//
//	LIGHT_BREEZE_TTS_REF=<out>/breeze go test ./models -run TestBreezeTTSRealMatchesReference -v -timeout 60m
func TestBreezeTTSRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_BREEZE_TTS_REF")
	if dir == "" {
		t.Skip("set LIGHT_BREEZE_TTS_REF to the folder of scripts/verify/ref_breeze_tts_real.py")
	}
	var meta struct {
		Repo, DType       string
		MaxFrames         int     `json:"max_frames"`
		RepetitionPenalty float64 `json:"repetition_penalty"`
		Runs              []struct {
			Text        string  `json:"text"`
			Instruction string  `json:"instruction"`
			CFGScale    float64 `json:"cfg_scale"`
			Frames      int     `json:"frames"`
			FramesPerS  float64 `json:"frames_per_s"`
			FirstMargin float64 `json:"first_margin"`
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
	if device.CUDAAvailable() && os.Getenv("LIGHT_BREEZE_TTS_CPU") != "1" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	wdt, tol, tie := dtype.BF16, 2e-2, 0.5
	if meta.DType == "float32" {
		wdt, tol, tie = dtype.F32, 1e-4, 0.01
	}
	t0 := time.Now()
	m, err := LoadBreezeTTS(meta.Repo, dev, wdt)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s at %v on %v: loaded in %.1f s", meta.Repo, wdt, dev, time.Since(t0).Seconds())
	ints := func(name string) []int64 { return append([]int64(nil), tensor.MustSlice[int64](ref[name])...) }
	K := m.Cfg.NumCodebooks
	report := []map[string]any{}
	for i, run := range meta.Runs {
		prompt, err := m.PromptIDs(run.Text, "S0", run.Instruction)
		if err != nil {
			t.Fatal(err)
		}
		if want := ints(fmt.Sprintf("prompt.%d", i)); fmt.Sprint(prompt) != fmt.Sprint(want) {
			t.Errorf("prompt %d: ids\n got %v\nwant %v", i, prompt, want)
			prompt = want
		}
		var negative []int64
		if _, ok := ref[fmt.Sprintf("negative.%d", i)]; ok {
			if negative, err = m.PromptIDs(run.Text, "S0", ""); err != nil {
				t.Fatal(err)
			}
			if want := ints(fmt.Sprintf("negative.%d", i)); fmt.Sprint(negative) != fmt.Sprint(want) {
				t.Errorf("prompt %d: negative ids\n got %v\nwant %v", i, negative, want)
				negative = want
			}
		}
		b, err := m.prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		rel := breezeRelRMS(b.logits, refF32(t, ref, fmt.Sprintf("logits.%d", i)))
		t.Logf("prompt %d: first logits relative RMS %.3g", i, rel)
		if !(rel <= tol) {
			t.Errorf("prompt %d: first logits differ: relative RMS %.3g > %g", i, rel, tol)
		}
		wf := ints(fmt.Sprintf("frames.%d", i))
		want := make([][]int64, len(wf)/K)
		for f := range want {
			want[f] = wf[f*K : (f+1)*K]
		}
		if len(want) > 0 {
			dl, err := breezeTeacherForced(m, b.hidden, want[0])
			if err != nil {
				t.Fatal(err)
			}
			drel := breezeRelRMS(dl, refF32(t, ref, fmt.Sprintf("depth_logits.%d", i)))
			t.Logf("prompt %d: depth decoder logits relative RMS %.3g", i, drel)
			if !(drel <= tol) {
				t.Errorf("prompt %d: depth decoder logits differ: relative RMS %.3g > %g", i, drel, tol)
			}
		}

		o := BreezeTTSOptions{MaxFrames: meta.MaxFrames, RepetitionPenalty: meta.RepetitionPenalty, CFGScale: run.CFGScale}
		if negative == nil {
			o.CFGScale = 1
		}
		t1 := time.Now()
		frames, err := m.Generate(prompt, negative, o)
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(t1).Seconds()
		k := 0
		for k < min(len(frames), len(want)) && fmt.Sprint(frames[k]) == fmt.Sprint(want[k]) {
			k++
		}
		t.Logf("prompt %d: %d frames in %.1f s (%.1f frames/s; reference %.1f), equal to the reference's %d for %d",
			i, len(frames), el, float64(len(frames))/el, run.FramesPerS, len(want), k)
		if k == 0 && len(want) > 0 && (len(frames) == 0 || frames[0][0] != want[0][0]) {
			if run.FirstMargin <= tie {
				t.Logf("prompt %d: the first code parts at a near tie (margin %.3g)", i, run.FirstMargin)
			} else {
				t.Errorf("prompt %d: the first frame %v, the reference's %v (margin %.3g)", i, frames[:min(1, len(frames))], want[0], run.FirstMargin)
			}
		}
		if len(want) > 0 {
			a, err := m.Codec.ChunkedDecode(want, 300, 25)
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, fmt.Sprintf("prompt %d audio", i), a, refF32(t, ref, fmt.Sprintf("audio.%d", i)), 1e-3)
		}
		if len(frames) > 0 {
			if a, err := m.Codec.ChunkedDecode(frames, 300, 25); err == nil {
				if f, err := os.Create(filepath.Join(dir, fmt.Sprintf("light_%d.wav", i))); err == nil {
					_ = audio.WriteWAV16(f, a, m.SampleRate())
					f.Close()
				}
			}
		}
		report = append(report, map[string]any{"logits_rel_rms": rel, "frames": len(frames), "equal_prefix": k,
			"reference_frames": len(want), "generate_s": el, "frames_per_s": float64(len(frames)) / el})
	}
	b, _ := json.MarshalIndent(map[string]any{"device": dev.String(), "dtype": wdt.String(), "prompts": report}, "", " ")
	_ = os.WriteFile(filepath.Join(dir, "light.json"), b, 0o644)
}

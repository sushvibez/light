package models

import (
	"encoding/json"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestQwen3OmniRealMatchesTransformers replays
// scripts/verify/ref_qwen3_omni_real.py (transformers' thinker on
// Qwen/Qwen3-Omni-30B-A3B-Instruct: a speech clip, a photo, a drawn video
// without and with the speech clip as its sound; greedy) with LoadQwen3Omni
// on CUDA (else the CPU) at BF16 (LIGHT_QWEN3_OMNI_F32=1: F32 weights, about
// 120 GB). On the reference's own log-mel and image patches: the audio and
// image features. For the videos, Light samples the clip's frames, cuts
// its own patches (checked against the processor's) and builds its own
// placeholder run, which must make the reference's prompt ids exactly.
// Then the prompt's last logits (relative RMS 5e-2 at BF16, 1e-3 at F32)
// and the greedy tokens (equal at F32, where a first-token near tie is
// logged; at BF16 the common prefix is logged and the first token must
// match unless it is a near tie). When the reference spoke the audio case
// (SPEECH=1), the talker and code predictor run teacher-forced on its codes
// (each frame's own picks agree with them at least 90 % per code group),
// free (the common prefix is logged) and code2wav decodes the reference
// codes into its waveform (relative RMS 0.1).
//
//	LIGHT_QWEN3_OMNI_REF=<out> go test ./models -run TestQwen3OmniRealMatchesTransformers -v -timeout 90m
func TestQwen3OmniRealMatchesTransformers(t *testing.T) {
	dir := os.Getenv("LIGHT_QWEN3_OMNI_REF")
	if dir == "" {
		t.Skip("set LIGHT_QWEN3_OMNI_REF to the folder of scripts/verify/ref_qwen3_omni_real.py")
	}
	var meta struct {
		Repo  string `json:"repo"`
		DType string `json:"dtype"`
		Cases []struct {
			Name         string  `json:"name"`
			IDs          []int64 `json:"ids"`
			MelFrames    []int   `json:"mel_frames"`
			ImageGrid    []int   `json:"image_grid"`
			VideoGrid    []int   `json:"video_grid"`
			SecsPerGrid  float64 `json:"video_seconds_per_grid"`
			VideoIndices []int   `json:"video_indices"`
			VideoFPS     float64 `json:"video_fps"`
			SampleFPS    float64 `json:"sample_fps"`
			AudioInVideo bool    `json:"audio_in_video"`
			Gen          []int64 `json:"gen"`
			GenText      string  `json:"gen_text"`
			FirstMargin  float64 `json:"first_margin"`
			TokensPerS   float64 `json:"tokens_per_s"`
		} `json:"cases"`
		Speech *struct {
			Case  string    `json:"case"`
			Gen   []int64   `json:"gen"`
			Codes [][]int64 `json:"codes"`
			Text  string    `json:"text"`
		} `json:"speech"`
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
	if device.CUDAAvailable() && os.Getenv("LIGHT_QWEN3_OMNI_CPU") != "1" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	wdt, tol := dtype.BF16, 5e-2
	if os.Getenv("LIGHT_QWEN3_OMNI_F32") == "1" {
		wdt, tol = dtype.F32, 1e-3
	}
	exact := wdt == dtype.F32 && meta.DType == "float32"
	t0 := time.Now()
	m, err := LoadQwen3Omni(meta.Repo, dev, wdt, Qwen3OmniOptions{Speech: meta.Speech != nil})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s at %v on %v against a %s reference: loaded in %.1f s", meta.Repo, wdt, dev, meta.DType, time.Since(t0).Seconds())
	host := func(x *tensor.Tensor) []float32 {
		t.Helper()
		v, err := qwen25OmniHostF32(x)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	check := func(name string, got, want []float32, tol float64) float64 {
		t.Helper()
		if len(got) != len(want) {
			t.Errorf("%s: %d values, want %d", name, len(got), len(want))
			return -1
		}
		rel := breezeRelRMS(got, want)
		t.Logf("%s: relative RMS %.3g", name, rel)
		if !(rel <= tol) {
			t.Errorf("%s differs: relative RMS %.3g > %g", name, rel, tol)
		}
		return rel
	}
	report := map[string]any{}
	prompts := map[string]Qwen3OmniPrompt{}
	var frames []image.Image
	for _, c := range meta.Cases {
		r := map[string]any{}
		p := Qwen3OmniPrompt{IDs: c.IDs}
		for i := range c.MelFrames {
			mel, valid, err := m.PadMel(tensor.MustSlice[float32](ref[c.Name+".mel"+string(rune('0'+i))]))
			if err != nil {
				t.Fatal(err)
			}
			a, err := m.EncodeAudio(mel, valid)
			if err != nil {
				t.Fatal(err)
			}
			if want, ok := ref[c.Name+".audio_feat"]; ok && i == 0 {
				r["audio_feat_rel_rms"] = check(c.Name+" audio features", host(a), tensor.MustSlice[float32](want), tol)
			}
			p.Audio = append(p.Audio, a)
		}
		if len(c.ImageGrid) == 3 {
			px, err := ref[c.Name+".image"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			v, err := m.EncodeVision(px, [3]int(c.ImageGrid), 0)
			if err != nil {
				t.Fatal(err)
			}
			if want, ok := ref[c.Name+".image_feat"]; ok {
				r["image_feat_rel_rms"] = check(c.Name+" image features", host(v.Merged), tensor.MustSlice[float32](want), tol)
			}
			p.Images = append(p.Images, v)
		}
		if len(c.VideoGrid) == 3 {
			// Light's own frame sampling, patches and placeholder run.
			if frames == nil {
				frames = realFrames(t, ref["frames"])
			}
			idx := QwenSampleFrames(len(frames), c.VideoFPS, c.SampleFPS, 4, 768, m.Vision.Cfg.TemporalPatchSize)
			if !slices.Equal(idx, c.VideoIndices) {
				t.Errorf("%s: sampled frames %v, want %v", c.Name, idx, c.VideoIndices)
			}
			var picked []image.Image
			for _, i := range idx {
				picked = append(picked, frames[i])
			}
			vc := DefaultQwen3OmniVideoConfig()
			cfg := m.Vision.ImageConfig()
			cfg.MinPixels, cfg.MaxPixels = vc.MinPixels, vc.MaxPixels
			px, grid, err := QwenVideoPatches(picked, cfg)
			if err != nil {
				t.Fatal(err)
			}
			if grid != [3]int(c.VideoGrid) {
				t.Fatalf("%s: video grid %v, want %v", c.Name, grid, c.VideoGrid)
			}
			wantPx := tensor.MustSlice[float32](ref[c.Name+".video"])
			md := 0.0
			for i := range wantPx {
				md = max(md, math.Abs(float64(px[i]-wantPx[i])))
			}
			r["video_patches_max_diff"] = md
			t.Logf("%s: %d frames sampled, grid %v, patches max diff %.3g", c.Name, len(idx), grid, md)
			if md > 2.5/127.5 { // at most two uint8 levels from the resize
				t.Errorf("%s: video patches differ by %.3g", c.Name, md)
			}
			n := grid[0] * grid[1] * grid[2]
			pt, err := tensor.New(px, []int{n, len(px) / n}, dev)
			if err != nil {
				t.Fatal(err)
			}
			v, err := m.EncodeVision(pt, grid, c.SecsPerGrid)
			if err != nil {
				t.Fatal(err)
			}
			if want, ok := ref[c.Name+".image_feat"]; ok {
				r["video_feat_rel_rms"] = check(c.Name+" video features", host(v.Merged), tensor.MustSlice[float32](want), tol)
			}
			p.Videos = append(p.Videos, v)
			sound := 0
			if c.AudioInVideo {
				sound = p.Audio[0].Dim(0)
				p.AudioInVideo = true
			}
			run := Qwen3OmniVideoPlaceholders(m.Cfg.Tokens, grid, m.Vision.Cfg.SpatialMergeSize, c.SecsPerGrid, m.Cfg.PositionPerSecond, sound)
			vs := slices.Index(c.IDs, m.Cfg.Tokens.VisionStart)
			ve := slices.Index(c.IDs, m.Cfg.Tokens.VisionEnd)
			if vs < 0 || ve < vs {
				t.Fatalf("%s: no vision run in the prompt", c.Name)
			}
			ids := slices.Concat(c.IDs[:vs+1], run, c.IDs[ve:])
			r["ids_equal"] = slices.Equal(ids, c.IDs)
			if !slices.Equal(ids, c.IDs) {
				t.Errorf("%s: Light's prompt ids (%d) differ from the processor's (%d)", c.Name, len(ids), len(c.IDs))
			}
			p.IDs = ids
		}
		prompts[c.Name] = p
		_, lg, err := m.Prefill(p)
		if err != nil {
			t.Fatal(err)
		}
		want := tensor.MustSlice[float32](ref[c.Name+".logits"])
		r["logits_rel_rms"] = check(c.Name+" last logits", lg[len(lg)-len(want):], want, tol)
		t1 := time.Now()
		_, gen, err := m.GenerateText(p, Qwen3OmniTextOptions{MaxTokens: len(c.Gen), EOS: []int64{m.Cfg.Tokens.IMEnd}})
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(t1).Seconds()
		k := 0
		for k < min(len(gen), len(c.Gen)) && gen[k] == c.Gen[k] {
			k++
		}
		t.Logf("%s: %d tokens in %.1f s (%.1f tokens/s with the prefill; reference %.1f), equal for %d of %d; reference %q",
			c.Name, len(gen), el, float64(len(gen))/el, c.TokensPerS, k, len(c.Gen), c.GenText)
		nearTie := c.FirstMargin < 0.05
		switch {
		case exact && !slices.Equal(gen, c.Gen) && !(k == 0 && nearTie):
			t.Errorf("%s: greedy tokens\n got %v\nwant %v", c.Name, gen, c.Gen)
		case !exact && k == 0 && !nearTie:
			t.Errorf("%s: the first token differs (margin %.3g): got %v, want %v", c.Name, c.FirstMargin, gen, c.Gen)
		}
		r["tokens"], r["equal_prefix"], r["generate_s"] = len(gen), k, el
		report[c.Name] = r
	}
	if sp := meta.Speech; sp != nil {
		r := map[string]any{}
		var p Qwen3OmniPrompt
		for _, c := range meta.Cases {
			if c.Name == sp.Case {
				p = prompts[c.Name]
			}
		}
		if p.IDs == nil {
			t.Fatalf("speech: no case %q", sp.Case)
		}
		// The thinker teacher-forced on the reference's reply.
		st, _, err := m.Prefill(p)
		if err != nil {
			t.Fatal(err)
		}
		for _, tok := range sp.Gen[:len(sp.Gen)-1] {
			if _, err := m.Step(st, tok); err != nil {
				t.Fatal(err)
			}
		}
		G, F := len(sp.Codes), len(sp.Codes[0])
		agree := make([]int, G)
		endOK := false
		t1 := time.Now()
		_, _, err = m.Speak(st, sp.Gen, Qwen3OmniSpeechOptions{Speaker: "ethan", RepetitionPenalty: 1.05, Force: sp.Codes,
			OnForced: func(step int, own []int64) {
				if step == F {
					endOK = own[0] == m.Talker.Cfg.CodecEOS
					return
				}
				for g, c := range own {
					if c == sp.Codes[g][step] {
						agree[g]++
					}
				}
			}})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("speech, teacher-forced over %d frames in %.1f s: own picks equal per code group %v; the end code after the last frame: %v",
			F, time.Since(t1).Seconds(), agree, endOK)
		rates := make([]float64, G)
		for g := range G {
			rates[g] = float64(agree[g]) / float64(F)
			if rates[g] < 0.9 {
				t.Errorf("speech: code group %d agrees on %d of %d forced frames", g, agree[g], F)
			}
		}
		r["forced_frames"], r["forced_agree"], r["forced_end"] = F, rates, endOK
		// Free greedy codes from the same thinker turn.
		t1 = time.Now()
		codes, wav, err := m.Speak(st, sp.Gen, Qwen3OmniSpeechOptions{Speaker: "ethan", RepetitionPenalty: 1.05, MaxCodes: F + 50})
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(t1).Seconds()
		k := 0
		for k < min(len(codes[0]), F) && slices.EqualFunc(codes, sp.Codes, func(a, b []int64) bool { return a[k] == b[k] }) {
			k++
		}
		t.Logf("speech, free greedy: %d frames (reference %d), all groups equal for the first %d; %.1f s of audio in %.1f s",
			len(codes[0]), F, k, float64(len(wav))/24000, el)
		r["free_frames"], r["free_equal_prefix"], r["free_s"] = len(codes[0]), k, el
		// code2wav on the reference codes.
		got, err := m.Code2Wav.ChunkedDecode(sp.Codes, 300, 25)
		if err != nil {
			t.Fatal(err)
		}
		want := tensor.MustSlice[float32](ref["speech.wav"])
		if len(got) != len(want) {
			t.Errorf("speech: %d samples, want %d", len(got), len(want))
		} else {
			r["wav_rel_rms"] = check("speech waveform from the reference codes", got, want, 0.1)
		}
		report["speech"] = r
	}
	b, _ := json.MarshalIndent(map[string]any{"device": dev.String(), "dtype": wdt.String(), "results": report}, "", " ")
	_ = os.WriteFile(filepath.Join(dir, "light.json"), b, 0o644)
}

// realFrames turns a (T, H, W, 3) uint8 clip into images.
func realFrames(t *testing.T, x *tensor.Tensor) []image.Image {
	t.Helper()
	if x == nil || x.Rank() != 4 {
		t.Fatal("ref has no (T, H, W, 3) frames")
	}
	T, H, W := x.Dim(0), x.Dim(1), x.Dim(2)
	v := tensor.MustSlice[uint8](x)
	out := make([]image.Image, T)
	for i := range T {
		img := image.NewRGBA(image.Rect(0, 0, W, H))
		for p := range H * W {
			copy(img.Pix[4*p:4*p+3], v[(i*H*W+p)*3:(i*H*W+p)*3+3])
			img.Pix[4*p+3] = 255
		}
		out[i] = img
	}
	return out
}

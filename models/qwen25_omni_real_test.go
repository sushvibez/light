package models

import (
	"encoding/json"
	"image"
	_ "image/png"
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

// TestQwen25OmniRealMatchesTransformers replays
// scripts/verify/ref_qwen25_omni_real.py (transformers' thinker in F32 on
// Qwen/Qwen2.5-Omni-3B: a speech clip and a photo, greedy) with
// LoadQwen25Omni on CUDA (else the CPU) at F32 (LIGHT_QWEN25_OMNI_BF16=1:
// BF16 decoder weights): Light's log-mel and image patches against the
// processor's (relative RMS 1e-3), then on the reference's own inputs the
// audio and image features, the prompt's last logits (relative RMS 1e-3 at
// F32, 5e-2 at BF16) and the greedy tokens (equal at F32, where a
// first-token near tie is logged; only the common prefix at BF16).
//
//	LIGHT_QWEN25_OMNI_REF=<out> go test ./models -run TestQwen25OmniRealMatchesTransformers -v -timeout 60m
func TestQwen25OmniRealMatchesTransformers(t *testing.T) {
	dir := os.Getenv("LIGHT_QWEN25_OMNI_REF")
	if dir == "" {
		t.Skip("set LIGHT_QWEN25_OMNI_REF to the folder of scripts/verify/ref_qwen25_omni_real.py")
	}
	var meta struct {
		Repo  string `json:"repo"`
		Cases []struct {
			Name        string  `json:"name"`
			IDs         []int64 `json:"ids"`
			MelFrames   []int   `json:"mel_frames"`
			ImageGrid   []int   `json:"image_grid"`
			Gen         []int64 `json:"gen"`
			GenText     string  `json:"gen_text"`
			FirstMargin float64 `json:"first_margin"`
			TokensPerS  float64 `json:"tokens_per_s"`
		} `json:"cases"`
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
	if device.CUDAAvailable() && os.Getenv("LIGHT_QWEN25_OMNI_CPU") != "1" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	wdt, tol := dtype.F32, 1e-3
	if os.Getenv("LIGHT_QWEN25_OMNI_BF16") == "1" {
		wdt, tol = dtype.BF16, 5e-2
	}
	t0 := time.Now()
	m, err := LoadQwen25Omni(meta.Repo, dev, wdt, Qwen25OmniLoadOpts{})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s at %v on %v: loaded in %.1f s", meta.Repo, wdt, dev, time.Since(t0).Seconds())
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

	// Light's own front ends on the same wav and picture.
	if w, ok := ref["wav"]; ok {
		if want, ok := ref["audio.mel0"]; ok {
			clip, err := Qwen25OmniMel(tensor.MustSlice[float32](w), Qwen25OmniMelFilters(want.Dim(0)))
			if err != nil {
				t.Fatal(err)
			}
			if clip.Frames != want.Dim(1) {
				t.Errorf("log-mel: %d frames, want %d", clip.Frames, want.Dim(1))
			} else {
				report["mel_rel_rms"] = check("log-mel", clip.Mel, tensor.MustSlice[float32](want), 1e-3)
			}
		}
	}
	if f, err := os.Open(filepath.Join(dir, "image.png")); err == nil {
		img, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		v, err := m.ImagePatches(img)
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range meta.Cases {
			if len(c.ImageGrid) == 3 {
				if v.Grid != [3]int(c.ImageGrid) {
					t.Errorf("image grid %v, want %v", v.Grid, c.ImageGrid)
				} else {
					report["patches_rel_rms"] = check("image patches", host(v.Pixels), tensor.MustSlice[float32](ref[c.Name+".image"]), 1e-3)
				}
			}
		}
	}

	for _, c := range meta.Cases {
		in := &Qwen25OmniInput{IDs: c.IDs}
		for i, fr := range c.MelFrames {
			mel := ref[c.Name+".mel"+string(rune('0'+i))]
			in.Audio = append(in.Audio, Qwen25OmniAudioClip{Mel: tensor.MustSlice[float32](mel), Frames: fr})
		}
		if len(c.ImageGrid) == 3 {
			in.Images = []Qwen25OmniVisual{{Pixels: ref[c.Name+".image"], Grid: [3]int(c.ImageGrid)}}
		}
		r := map[string]any{}
		audio, img, _, err := m.Features(in)
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range []struct {
			key string
			got *tensor.Tensor
		}{{"audio_feat", audio}, {"image_feat", img}} {
			if want, ok := ref[c.Name+"."+f.key]; ok && f.got != nil {
				r[f.key+"_rel_rms"] = check(c.Name+" "+f.key, host(f.got), tensor.MustSlice[float32](want), tol)
			}
		}
		t1 := time.Now()
		out, err := m.Generate(in, Qwen25OmniGenOpts{MaxTokens: len(c.Gen)})
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(t1).Seconds()
		want := tensor.MustSlice[float32](ref[c.Name+".logits"])
		lg := host(out.Prefill.Logits)
		r["logits_rel_rms"] = check(c.Name+" last logits", lg[len(lg)-len(want):], want, tol)
		k := 0
		for k < min(len(out.IDs), len(c.Gen)) && out.IDs[k] == c.Gen[k] {
			k++
		}
		t.Logf("%s: %d tokens in %.1f s (%.1f tokens/s with the prefill; reference %.1f), equal for %d of %d; reference %q",
			c.Name, len(out.IDs), el, float64(len(out.IDs))/el, c.TokensPerS, k, len(c.Gen), c.GenText)
		if !slices.Equal(out.IDs, c.Gen) && wdt == dtype.F32 {
			if k == 0 && c.FirstMargin < 0.05 {
				t.Logf("%s: the first token parts at a near tie (margin %.3g)", c.Name, c.FirstMargin)
			} else {
				t.Errorf("%s: greedy tokens\n got %v\nwant %v", c.Name, out.IDs, c.Gen)
			}
		}
		r["tokens"], r["equal_prefix"], r["generate_s"] = len(out.IDs), k, el
		report[c.Name] = r
	}
	b, _ := json.MarshalIndent(map[string]any{"device": dev.String(), "dtype": wdt.String(), "results": report}, "", " ")
	_ = os.WriteFile(filepath.Join(dir, "light.json"), b, 0o644)
}

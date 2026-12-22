package models

import (
	"encoding/json"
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
// Qwen/Qwen3-Omni-30B-A3B-Instruct, F32 on the CPU by default: a speech clip
// and a photo, greedy) with LoadQwen3Omni on CUDA (else the CPU) at BF16
// (LIGHT_QWEN3_OMNI_F32=1: F32 weights, about 120 GB). On the reference's own
// log-mel and image patches: the audio and image features, the prompt's
// last logits (relative RMS 5e-2 at BF16, 1e-3 at F32) and the greedy tokens
// (equal at F32, where a first-token near tie is logged; at BF16 the common
// prefix is logged and the first token must match unless it is a near tie).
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
	m, err := LoadQwen3Omni(meta.Repo, dev, wdt, Qwen3OmniOptions{})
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
	b, _ := json.MarshalIndent(map[string]any{"device": dev.String(), "dtype": wdt.String(), "results": report}, "", " ")
	_ = os.WriteFile(filepath.Join(dir, "light.json"), b, 0o644)
}

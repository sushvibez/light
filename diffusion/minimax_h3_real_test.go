package diffusion

import (
	"encoding/json"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// MiniMax-H3 t2va on the real weights against diffusers' modular pipeline
// (scripts/verify/ref_minimax_h3_real.py writes <dir>/ref.safetensors and
// ref.json): BF16 on CUDA from the reference's noise - token tags, the
// Qwen3-VL conditioner state, the final video and audio latents and the
// decoded clip and soundtrack (mean / max |diff|), seconds per step. Runs
// when LIGHT_MINIMAX_H3_REF names <dir>; LIGHT_MINIMAX_H3_PIPE is the
// pipeline folder (default: the Hub's MiniMaxAI/MiniMax-H3).
// LIGHT_MINIMAX_H3_LORA, when set, is an adapter file applied with its own
// schedule (AnyFlow 2.0 against scripts/verify/ref_minimax_h3_anyflow_real.py);
// LIGHT_MINIMAX_H3_REFIMG, an image for a ref2va run with it.
func TestMiniMaxH3RealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_MINIMAX_H3_REF")
	if dir == "" {
		t.Skip("LIGHT_MINIMAX_H3_REF not set")
	}
	repo := os.Getenv("LIGHT_MINIMAX_H3_PIPE")
	if repo == "" {
		repo = "MiniMaxAI/MiniMax-H3"
	}
	var meta struct {
		Prompt                       string
		Height, Width, Frames, Steps int
		SteadyStep                   float64 `json:"steady_step_s"`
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
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	compare := func(name string, got, want *tensor.Tensor) (mean, max float64) {
		t.Helper()
		g, w := minimaxF32(t, got), minimaxF32(t, want)
		if len(g) != len(w) {
			t.Fatalf("%s: %v, want %v", name, got.Shape(), want.Shape())
		}
		mw := 0.0
		for i := range w {
			d := math.Abs(float64(g[i] - w[i]))
			mean += d
			max = math.Max(max, d)
			mw = math.Max(mw, math.Abs(float64(w[i])))
		}
		mean /= float64(len(w))
		t.Logf("%s %v: mean |diff| %.3g, max %.3g (max |ref| %.3g)", name, got.Shape(), mean, max, mw)
		return
	}
	// One model on the card at a time, the DiT placed to fit (as light video
	// runs it), so a 96 GB card is enough.
	lo := MiniMaxH3LoadOptions{Storage16: true, Mixed16: true, Sequential: true, FitDevice: true}
	steps := meta.Steps
	if l := os.Getenv("LIGHT_MINIMAX_H3_LORA"); l != "" {
		lo.Loras, steps = []FluxLoRA{{Path: l, Scale: 1}}, 0
	}
	var refs []MiniMaxH3Reference
	if path := os.Getenv("LIGHT_MINIMAX_H3_REFIMG"); path != "" {
		f, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		img, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		refs, lo.Ref = []MiniMaxH3Reference{{Image: img}}, true
	}
	t0 := time.Now()
	p, err := LoadMiniMaxH3(repo, dev, lo)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %v", time.Since(t0))
	var stepAt []time.Time
	t0 = time.Now()
	r, err := p.Generate(MiniMaxH3Options{Prompt: meta.Prompt, Width: meta.Width, Height: meta.Height, References: refs,
		Frames: meta.Frames, Steps: steps, VideoNoise: ref["noise_v"], AudioNoise: ref["noise_a_rows"],
		OnStep: func(int, int) {
			_ = cudart.DeviceSynchronize()
			stepAt = append(stepAt, time.Now())
		}})
	if err != nil {
		t.Fatal(err)
	}
	end := time.Now()
	if len(stepAt) > 2 {
		steady := stepAt[len(stepAt)-1].Sub(stepAt[1]) / time.Duration(len(stepAt)-2)
		t.Logf("timing: encode + first step %v, %v / step (diffusers %.2f s), decode %v, total %v",
			stepAt[0].Sub(t0), steady, meta.SteadyStep, end.Sub(stepAt[len(stepAt)-1]), end.Sub(t0))
	}
	if tags, ok := ref["text_token_tags"]; ok {
		want := tensor.MustSlice[int64](tags)
		got := make([]int64, len(r.Tags))
		for i, g := range r.Tags {
			got[i] = int64(g)
		}
		if !slices.Equal(got, want) {
			t.Errorf("token tags: %d rows, want %d", len(got), len(want))
		}
	}
	compare("conditioner state", r.Embeds, ref["prompt_embeds"])
	if len(refs) > 0 && len(r.Tags) == r.Embeds.Dim(1) {
		// Where the conditioner differs: text rows against vision rows.
		g, w := minimaxF32(t, r.Embeds), minimaxF32(t, ref["prompt_embeds"])
		D := r.Embeds.Dim(2)
		type acc struct {
			d, d2, w2 float64
			n         int
		}
		by := map[int]*acc{}
		for i, tag := range r.Tags {
			a := by[tag]
			if a == nil {
				a = &acc{}
				by[tag] = a
			}
			for j := i * D; j < (i+1)*D; j++ {
				d := float64(g[j] - w[j])
				a.d, a.d2, a.w2 = a.d+math.Abs(d), a.d2+d*d, a.w2+float64(w[j])*float64(w[j])
			}
			a.n++
		}
		for tag, a := range by {
			t.Logf("conditioner rows with tag %d (%d rows): mean |diff| %.3g, relative RMS %.3g", tag, a.n, a.d/float64(a.n*D), math.Sqrt(a.d2/a.w2))
		}
	}
	compare("video latents", r.Latents, ref["latents"])
	compare("audio latents", r.AudioLatents, ref["audio_latents"])
	if ref["videos"] == nil || ref["audio"] == nil {
		t.Log("the reference has no decoded clip: latents only")
		return
	}
	if m, _ := compare("video", r.Video, ref["videos"]); m > 0.06 {
		t.Errorf("video differs: mean %.3g of the [0, 1] range", m)
	}
	want := ref["audio"]
	if want.Shape().Rank() == 3 { // (1, 2, samples)
		if want, err = want.Reshape(want.Dim(1), want.Dim(2)); err != nil {
			t.Fatal(err)
		}
	}
	compare("audio", r.Audio, want)
	if err := SaveWanVideo(filepath.Join(dir, "light.avi"), r.Video, r.FPS); err != nil {
		t.Log(err)
	}
}

package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"light/device"
	"light/safetensors"
	"light/tensor"
)

// TestKandinsky6RealMatchesDiffusers replays scripts/colab/kandinsky6_check.py
// (diffusers' Kandinsky6TI2VAPipeline on the real checkpoint, BF16) with
// Light on CUDA (BF16 storage): LIGHT_K6_MODEL is the pipeline folder,
// LIGHT_K6_REF the script's output folder. Light encodes the prompt
// itself; the starting noise is the reference's. It reports relative RMS
// for the prompt encodings, every step's latents, the final video and
// audio latents, the frames and the waveform, and writes Light's frames to
// LIGHT_K6_REF/k6_light.mp4.
func TestKandinsky6RealMatchesDiffusers(t *testing.T) {
	modelDir, refDir := os.Getenv("LIGHT_K6_MODEL"), os.Getenv("LIGHT_K6_REF")
	if modelDir == "" || refDir == "" {
		t.Skip("set LIGHT_K6_MODEL and LIGHT_K6_REF")
	}
	if !device.CUDAAvailable() {
		t.Skip("needs CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Prompt   string  `json:"prompt"`
		W        int     `json:"width"`
		H        int     `json:"height"`
		Frames   int     `json:"frames"`
		Steps    int     `json:"steps"`
		FPS      float64 `json:"fps"`
		Guidance float64 `json:"guidance"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(refDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f := func(n string) []float32 {
		x, ok := ref[n]
		if !ok {
			t.Fatalf("no %s in the reference", n)
		}
		return tensor.MustSlice[float32](x)
	}
	rel := func(what string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Errorf("%s: %d values, want %d", what, len(got), len(want))
			return
		}
		var num, den float64
		for i := range want {
			d := float64(got[i]) - float64(want[i])
			num += d * d
			den += float64(want[i]) * float64(want[i])
		}
		r := math.Sqrt(num / max(den, 1e-30))
		t.Logf("%s: relative RMS %.3g", what, r)
		if r > tol {
			t.Errorf("%s differs (relative RMS %.3g > %.3g)", what, r, tol)
		}
	}
	p, err := LoadKandinsky6(modelDir, dev, Kandinsky6LoadOptions{Storage16: true})
	if err != nil {
		t.Fatal(err)
	}
	if os.Getenv("LIGHT_K6_DECODE_REF") == "1" {
		// diffusers' final latents through Light's decoders: splits a decoder
		// problem from a denoising one.
		d, err := p.DecodeLatents(Kandinsky6Options{Width: c.W, Height: c.H, Frames: c.Frames}, f("latents"), f("alatents"))
		if err != nil {
			t.Fatal(err)
		}
		dv, _ := host(d.Video)
		for i, x := range dv {
			dv[i] = min(max((x+1)/2, 0), 1)
		}
		rel("frames from diffusers' latents", dv, f("video"), 0.05)
		rel("waveform from diffusers' latents", d.Audio, f("wav"), 0.1)
		if err := SaveWanVideo(filepath.Join(refDir, "k6_decode_ref.mp4"), d.Video, c.FPS); err != nil {
			t.Log(err)
		}
		return
	}
	o := Kandinsky6Options{Prompt: c.Prompt, Width: c.W, Height: c.H, Frames: c.Frames, FPS: c.FPS,
		Steps: c.Steps, Guidance: c.Guidance, Noise: f("noise"), AudioNoise: f("anoise")}
	// LIGHT_K6_REFEMB=1: diffusers' prompt encodings in place of Light's
	// (separates the text encoders from the denoiser).
	if os.Getenv("LIGHT_K6_REFEMB") == "1" {
		if o.Embeds, err = ref["embeds"].To(dev); err != nil {
			t.Fatal(err)
		}
		if o.Pooled, err = ref["pooled"].To(dev); err != nil {
			t.Fatal(err)
		}
	}
	var last, lastA []float32
	// LIGHT_K6_FORCE=1: after each step, continue from diffusers' latents
	// (teacher forcing), so each step's error is measured on its own.
	force := os.Getenv("LIGHT_K6_FORCE") == "1"
	o.OnStep = func(i int, v, a []float32) {
		last, lastA = append([]float32(nil), v...), append([]float32(nil), a...)
		if s, ok := ref["step"+strconv.Itoa(i)]; ok {
			want := tensor.MustSlice[float32](s)
			rel("latents after step "+strconv.Itoa(i+1), v, want, 1)
			if force && len(want) == len(v) {
				copy(v, want)
			}
		}
		if s, ok := ref["astep"+strconv.Itoa(i)]; ok {
			if al := ref["alatents"]; s.Rank() == 3 && al.Rank() == 3 && s.Dim(1) != al.Dim(1) {
				// The callback's audio latents are (1, C, L): to Light's (1, L, C).
				if s, err = s.Transpose(1, 2); err == nil {
					s, err = s.Contiguous()
				}
				if err != nil {
					t.Fatal(err)
				}
			}
			want := tensor.MustSlice[float32](s)
			rel("audio latents after step "+strconv.Itoa(i+1), a, want, 1)
			if force && len(want) == len(a) {
				copy(a, want)
			}
		}
	}
	r, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	e, _ := host(r.Embeds)
	rel("prompt embeddings", e, f("embeds"), 2e-2)
	pl, _ := host(r.Pooled)
	rel("pooled CLIP", pl, f("pooled"), 2e-2)
	rel("video latents", last, f("latents"), 0.1)
	rel("audio latents", lastA, f("alatents"), 0.1)
	v, _ := host(r.Video)
	v01 := make([]float32, len(v)) // Light's frames are in [-1, 1], diffusers' in [0, 1]
	for i, x := range v {
		v01[i] = min(max((x+1)/2, 0), 1)
	}
	rel("frames", v01, f("video"), 0.1)
	rel("waveform", r.Audio, f("wav"), 0.3)
	if err := SaveWanVideo(filepath.Join(refDir, "k6_light.mp4"), r.Video, c.FPS); err != nil {
		t.Log(err)
	}
}

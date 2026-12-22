package models

import (
	"encoding/json"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// TestSDRestyleRealMatchesDiffusers runs SD-Turbo or SDXL-Turbo
// image-to-image on real weights from scripts/verify/ref_sd_restyle_real.py's
// frame and noise (LIGHT_RESTYLE_REF=<its out dir>) at F32 on CUDA when
// present (else the CPU) and compares the image with diffusers' (F32, TF32
// off): relative RMS and mean / max |Δ| of the [0, 1] pixels; bar 1e-3
// relative RMS. LIGHT_RESTYLE_OUT=<dir> also writes Light's image.
func TestSDRestyleRealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_RESTYLE_REF")
	if dir == "" {
		t.Skip("LIGHT_RESTYLE_REF not set (scripts/verify/ref_sd_restyle_real.py)")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Repo          string
		Prompt        string
		Width, Height int
		Steps         int
		Strength      float32
		StepNoises    int `json:"step_noises"`
		Seconds       struct {
			F32 float64 `json:"f32_frame"`
		}
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if device.CUDAAvailable() {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	W, H := ref.Width, ref.Height
	lat := []int{1, 4, H / 8, W / 8}
	n := lat[0] * lat[1] * lat[2] * lat[3]
	o := DefaultSDGenerateOpts(ref.Prompt)
	o.Width, o.Height, o.NumInference, o.GuidanceScale = W, H, ref.Steps, 0
	o.Strength = ref.Strength
	o.InitImage = restylePNGAt(t, filepath.Join(dir, "frame.png"))
	o.Noise = restyleT(t, readF32File(t, filepath.Join(dir, "noise.f32")), lat, dev)
	if ref.StepNoises > 0 {
		all := readF32File(t, filepath.Join(dir, "step_noise.f32"))
		for i := range ref.StepNoises {
			o.StepNoise = append(o.StepNoise, restyleT(t, all[i*n:(i+1)*n], lat, dev))
		}
	}
	releaseModelMemory(t)
	var gen func(SDGenerateOpts, device.Device) (*tensor.Tensor, error)
	if strings.Contains(strings.ToLower(ref.Repo), "xl") {
		sd, err := LoadSDXLFromHF(ref.Repo, dtype.F32, dev)
		if err != nil {
			t.Fatal(err)
		}
		gen = sd.Generate
	} else {
		sd, err := LoadSD15FromHFWithDType(ref.Repo, dtype.F32, dev)
		if err != nil {
			t.Fatal(err)
		}
		gen = sd.Generate
	}
	var img *tensor.Tensor
	var secs []float64
	for range 2 { // the second run is warm
		t0 := time.Now()
		if img, err = gen(o, dev); err != nil {
			t.Fatal(err)
		}
		secs = append(secs, time.Since(t0).Seconds())
	}
	got := tensor.MustSlice[float32](img)
	want := readF32File(t, filepath.Join(dir, "image.f32"))
	if len(got) != len(want) {
		t.Fatalf("%d values, want %d", len(got), len(want))
	}
	chw := make([]float32, len(got))
	var sum, mx float64
	for c := range 3 {
		for i := range H * W {
			v := got[i*3+c]
			chw[c*H*W+i] = v
			d := math.Abs(float64(v - want[c*H*W+i]))
			sum += d
			mx = math.Max(mx, d)
		}
	}
	rr := relRMS(chw, want)
	t.Logf("REAL restyle %s on %v (F32, %d steps, strength %.2f): image rel RMS %.3g, mean |Δ| %.3g, max %.3g; "+
		"frame %.2f s cold, %.2f s warm (diffusers F32 %.2f s)", ref.Repo, dev, ref.Steps, ref.Strength, rr,
		sum/float64(len(want)), mx, secs[0], secs[1], ref.Seconds.F32)
	if p := os.Getenv("LIGHT_RESTYLE_OUT"); p != "" {
		savePNGHWC(t, filepath.Join(p, "light.png"), img)
	}
	if rr > 1e-3 {
		t.Errorf("image differs from diffusers': relative RMS %.3g", rr)
	}
}

func restylePNGAt(t *testing.T, path string) image.Image {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return img
}

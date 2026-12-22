package models

import (
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestSDEditRealMatchesDiffusers runs SD 1.5 text-to-image, inpainting
// (stable-diffusion-inpainting) and ControlNet (sd-controlnet-canny) on the
// real weights from scripts/colab/sd_edit_check.py's noise and images
// (LIGHT_SD_EDIT_REF=<its out_dir>) at F32 on CUDA when present, and
// compares the images with diffusers' (F32, TF32 off): mean / max |Δ| of
// the [0, 1] pixels and the median step time on each side.
func TestSDEditRealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_SD_EDIT_REF")
	if dir == "" {
		t.Skip("LIGHT_SD_EDIT_REF not set (scripts/colab/sd_edit_check.py)")
	}
	dev := device.CPU()
	if device.CUDAAvailable() {
		var err error
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	raw, err := os.ReadFile(filepath.Join(dir, "sd_edit.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Size, Steps int
		Guidance    float32
		Prompts     map[string]string
		T2I         struct {
			StepS float64 `json:"step_s"`
		} `json:"t2i"`
		Inpaint struct {
			StepS float64 `json:"step_s"`
		} `json:"inpaint"`
		Control struct {
			StepS float64 `json:"step_s"`
		} `json:"control"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "sd_edit.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	load := func(name string) image.Image {
		f, err := os.Open(filepath.Join(dir, name))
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
	S := meta.Size
	// LIGHT_SD_EDIT_DTYPE=bf16: BF16 UNet / VAE / ControlNet weights and
	// activations (the CUDA path SD 1.5 has run on); default F32.
	wdt, tol := dtype.F32, 0.02
	if os.Getenv("LIGHT_SD_EDIT_DTYPE") == "bf16" {
		wdt, tol = dtype.BF16, 0.04
	}
	// LIGHT_SD_EDIT_ONLY=t2i,control,... runs only those (speed work).
	only := os.Getenv("LIGHT_SD_EDIT_ONLY")
	want := func(name string) bool { return only == "" || slices.Contains(strings.Split(only, ","), name) }
	run := func(name string, gen func(SDGenerateOpts, device.Device) (*tensor.Tensor, error), edit func(*SDGenerateOpts), refStep float64) {
		o := DefaultSDGenerateOpts(meta.Prompts[name])
		o.Width, o.Height, o.NumInference, o.GuidanceScale = S, S, meta.Steps, meta.Guidance
		n, err := ref[name+"_noise"].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		o.Noise = n
		var steps []float64
		o.OnStep = func(_, _, _ int, d time.Duration) { steps = append(steps, d.Seconds()) }
		edit(&o)
		t0 := time.Now()
		img, err := gen(o, dev)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		total := time.Since(t0).Seconds()
		got := tensor.MustSlice[float32](img)
		want := tensor.MustSlice[float32](ref[name])
		var sum, mx float64
		for c := range 3 {
			for i := range S * S {
				d := math.Abs(float64(got[i*3+c] - want[c*S*S+i]))
				sum += d
				mx = math.Max(mx, d)
			}
		}
		mean := sum / float64(3*S*S)
		slices.Sort(steps)
		t.Logf("%s on %v (%v): mean |Δ| %.4g, max %.4g; step %.3f s (diffusers %.3f s), total %.1f s", name, dev, wdt, mean, mx,
			steps[len(steps)/2], refStep, total)
		if mean > tol {
			t.Errorf("%s: mean pixel difference %.4g", name, mean)
		}
		if p := os.Getenv("LIGHT_SD_EDIT_OUT"); p != "" {
			savePNGHWC(t, filepath.Join(p, "light_"+name+".png"), img)
		}
	}
	releaseModelMemory(t)
	sd, err := LoadSD15FromHFWithDType("stable-diffusion-v1-5/stable-diffusion-v1-5", wdt, dev)
	if err != nil {
		t.Fatal(err)
	}
	if want("t2i") {
		run("t2i", sd.Generate, func(*SDGenerateOpts) {}, meta.T2I.StepS)
	}
	if want("control") {
		cn, err := LoadSDControlNet("lllyasviel/sd-controlnet-canny", wdt, dev)
		if err != nil {
			t.Fatal(err)
		}
		ctl := load("sd_edit_control.png")
		run("control", sd.Generate, func(o *SDGenerateOpts) { o.Controls = []SDControl{{Net: cn, Image: ctl, Scale: 1}} }, meta.Control.StepS)
	}
	sd = nil
	releaseModelMemory(t)
	if !want("inpaint") {
		return
	}
	// The inpainting repo ships F32 weights only as .bin: sd_edit_check.py
	// re-saves the pipeline as safetensors in <out_dir>/inpainting.
	inp, err := LoadSD15FromHFWithDType(filepath.Join(dir, "inpainting"), wdt, dev)
	if err != nil {
		t.Fatal(err)
	}
	init, mask := load("sd_edit_init.png"), load("sd_edit_mask.png")
	run("inpaint", inp.Generate, func(o *SDGenerateOpts) { o.InitImage, o.Mask, o.Strength = init, mask, 1 }, meta.Inpaint.StepS)
}

// savePNGHWC writes an (H, W, 3) image in [0, 1] as a PNG.
func savePNGHWC(t *testing.T, path string, img *tensor.Tensor) {
	H, W := img.Dim(0), img.Dim(1)
	px := tensor.MustSlice[float32](img)
	out := image.NewNRGBA(image.Rect(0, 0, W, H))
	to8 := func(v float32) uint8 { return uint8(math.Round(math.Min(math.Max(float64(v), 0), 1) * 255)) }
	for i := range H * W {
		out.SetNRGBA(i%W, i/W, color.NRGBA{to8(px[i*3]), to8(px[i*3+1]), to8(px[i*3+2]), 255})
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := png.Encode(f, out); err != nil {
		t.Fatal(err)
	}
}

package models

import (
	"os"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
)

// TestSDRealStepTimes times guided DDIM steps of SD 1.5 or SDXL base on the
// real weights (LIGHT_SD_BENCH=sd15 | sdxl; LIGHT_SD_BENCH_DTYPE=bf16 for
// BF16, default F32; LIGHT_SD_BENCH_SIZE, default 512 / 1024), CUDA when
// present: the median of 6 steps (LIGHT_PROFILE_GPU traces the second).
// scripts/colab/sd_unet_profile.py times diffusers' UNet the same way.
func TestSDRealStepTimes(t *testing.T) {
	which := os.Getenv("LIGHT_SD_BENCH")
	if which == "" {
		t.Skip("LIGHT_SD_BENCH not set (sd15 or sdxl)")
	}
	dev := device.CPU()
	if device.CUDAAvailable() {
		var err error
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	wdt := dtype.F32
	if os.Getenv("LIGHT_SD_BENCH_DTYPE") == "bf16" {
		wdt = dtype.BF16
	}
	size := 512
	if which == "sdxl" {
		size = 1024
	}
	if s, err := strconv.Atoi(os.Getenv("LIGHT_SD_BENCH_SIZE")); err == nil {
		size = s
	}
	o := DefaultSDGenerateOpts("a photo of a corgi sitting on a wooden park bench, sunny day, detailed")
	o.Width, o.Height, o.NumInference, o.Seed = size, size, 6, 1
	var steps []float64
	o.OnStep = func(_, _, _ int, d time.Duration) { steps = append(steps, d.Seconds()) }
	releaseModelMemory(t)
	switch which {
	case "sd15":
		sd, err := LoadSD15FromHFWithDType("stable-diffusion-v1-5/stable-diffusion-v1-5", wdt, dev)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := sd.Generate(o, dev); err != nil {
			t.Fatal(err)
		}
	case "sdxl":
		sd, err := LoadSDXLFromHF("", wdt, dev)
		if err != nil {
			t.Fatal(err)
		}
		o.GuidanceScale = 5
		if _, err := sd.Generate(o, dev); err != nil {
			t.Fatal(err)
		}
	default:
		t.Fatalf("LIGHT_SD_BENCH=%q: want sd15 or sdxl", which)
	}
	slices.Sort(steps)
	t.Logf("%s %v %d² on %v: guided step median %.3f s (min %.3f)", which, wdt, size, dev, steps[len(steps)/2], steps[0])
}

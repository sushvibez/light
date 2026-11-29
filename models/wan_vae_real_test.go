package models

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"light/device"
	"light/dtype"
	"light/safetensors"
	"light/tensor"
)

// The real Wan2.1 (1.3B) and Wan2.2 (TI2V-5B) VAEs against diffusers on a
// 17-frame 256 x 256 clip (scripts/colab/wan_vae_check.py writes the
// folders and references): encoder moments and the decode of their mean,
// on CUDA when present (LIGHT_WAN_VAE_CPU=1: the CPU). Runs when
// LIGHT_WAN_VAE_REF names that folder; each VAE whose reference is missing
// is skipped.
func TestWanVAERealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_WAN_VAE_REF")
	if dir == "" {
		t.Skip("LIGHT_WAN_VAE_REF not set")
	}
	for _, name := range []string{"wan21", "wan22"} {
		t.Run(name, func(t *testing.T) {
			refPath := filepath.Join(dir, name+".ref.safetensors")
			if _, err := os.Stat(refPath); err != nil {
				t.Skip(err)
			}
			ref, _, err := safetensors.LoadFiles([]string{refPath}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			dev := device.CPU()
			if g, err := device.CUDA(0); err == nil && os.Getenv("LIGHT_WAN_VAE_CPU") != "1" {
				dev = g
			}
			v, err := LoadWanVAE(filepath.Join(dir, name), dev)
			if err != nil {
				t.Fatal(err)
			}
			clip, err := ref["clip"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			m, err := v.Encode(clip)
			if err != nil {
				t.Fatal(err)
			}
			t1 := time.Now()
			md := wanMaxDiff(t, m, ref["moments"])
			t.Logf("%v: encode %v -> %v in %v: max diff %.3g", dev, ref["clip"].Shape(), m.Shape(), t1.Sub(t0), md)
			if md > 5e-3 {
				t.Errorf("moments differ by %.3g", md)
			}
			mean, err := narrowContig(ref["moments"], 1, 0, v.Cfg.ZDim)
			if err != nil {
				t.Fatal(err)
			}
			if mean, err = mean.To(dev); err != nil {
				t.Fatal(err)
			}
			video, err := v.Decode(mean)
			if err != nil {
				t.Fatal(err)
			}
			if video, err = video.To(device.CPU()); err != nil {
				t.Fatal(err)
			}
			md = wanMaxDiff(t, video, ref["video"])
			mse := 0.0
			g, c := tensor.MustSlice[float32](video), tensor.MustSlice[float32](ref["clip"])
			for i := range c {
				mse += float64((g[i] - c[i]) * (g[i] - c[i]))
			}
			mse /= float64(len(c))
			t.Logf("decode -> %v in %v: max diff %.3g, reconstruction PSNR %.2f dB", video.Shape(),
				time.Since(t1), md, 10*math.Log10(4/mse))
			if md > 5e-3 {
				t.Errorf("video differs by %.3g", md)
			}

			// The same decode with BF16 convolutions (WanVAE.SetConv16).
			v.SetConv16(dtype.BF16)
			defer v.SetConv16(dtype.F32)
			t2 := time.Now()
			v16, err := v.Decode(mean)
			if err != nil {
				t.Fatal(err)
			}
			if v16, err = v16.To(device.CPU()); err != nil {
				t.Fatal(err)
			}
			var mean16 float64
			g16, want := tensor.MustSlice[float32](v16), tensor.MustSlice[float32](ref["video"])
			for i := range want {
				mean16 += math.Abs(float64(g16[i] - want[i]))
			}
			mean16 /= float64(len(want))
			md16 := wanMaxDiff(t, v16, ref["video"])
			t.Logf("decode with BF16 convolutions in %v: mean |diff| %.3g, max %.3g", time.Since(t2), mean16, md16)
			if mean16 > 0.01 {
				t.Errorf("BF16-convolution video differs: mean %.3g", mean16)
			}
		})
	}
}

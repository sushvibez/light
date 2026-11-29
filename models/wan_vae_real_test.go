package models

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"light/device"
	"light/safetensors"
	"light/tensor"
)

// The real Wan2.1 (1.3B) and Wan2.2 (TI2V-5B) VAEs against diffusers on a
// 17-frame 256 x 256 clip (scripts/colab/wan_vae_check.py writes the
// folders and references): encoder moments and the decode of their mean,
// on the CPU. Runs when LIGHT_WAN_VAE_REF names that folder; each VAE whose
// reference is missing is skipped.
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
			v, err := LoadWanVAE(filepath.Join(dir, name), device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			m, err := v.Encode(ref["clip"])
			if err != nil {
				t.Fatal(err)
			}
			t1 := time.Now()
			md := wanMaxDiff(t, m, ref["moments"])
			t.Logf("encode %v -> %v in %v: max diff %.3g", ref["clip"].Shape(), m.Shape(), t1.Sub(t0), md)
			if md > 5e-3 {
				t.Errorf("moments differ by %.3g", md)
			}
			mean, err := narrowContig(ref["moments"], 1, 0, v.Cfg.ZDim)
			if err != nil {
				t.Fatal(err)
			}
			video, err := v.Decode(mean)
			if err != nil {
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
		})
	}
}

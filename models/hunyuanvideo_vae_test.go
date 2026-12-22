package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestHunyuanVideoVAETinyMatchesDiffusers decodes 9 latent frames (three
// framewise chunks, blended) and 7 (a last single-frame chunk) and encodes one image with the tiny random VAE
// from scripts/verify/ref_hunyuanvideo_vae_tiny.py.
func TestHunyuanVideoVAETinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/hunyuanvideo-vae-tiny")
	ref, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		v, err := LoadHunyuanVideoVAE(dir+"/vae", dev)
		if err != nil {
			t.Fatal(err)
		}
		check := func(name string, got *tensor.Tensor) {
			t.Helper()
			c, err := got.To(device.CPU())
			if err == nil {
				c, err = c.Contiguous()
			}
			if err != nil {
				t.Fatal(err)
			}
			if !c.Shape().Equal(ref[name].Shape()) {
				t.Fatalf("%s %s: %v, want %v", dev, name, c.Shape(), ref[name].Shape())
			}
			g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](ref[name])
			worst := 0.0
			for i := range w {
				worst = math.Max(worst, math.Abs(float64(g[i]-w[i])))
			}
			t.Logf("%s %s: max |diff| %.3g", dev, name, worst)
			if worst > 1e-4 {
				t.Errorf("%s %s differs by %.3g", dev, name, worst)
			}
		}
		z, _ := ref["z"].To(dev)
		d, err := v.Decode(z)
		if err != nil {
			t.Fatal(err)
		}
		check("decoded", d)
		z7, _ := ref["z7"].To(dev)
		if d, err = v.Decode(z7); err != nil {
			t.Fatal(err)
		}
		check("decoded7", d)
		img, _ := ref["image"].To(dev)
		m, err := v.EncodeMean(img)
		if err != nil {
			t.Fatal(err)
		}
		check("mean", m)
	}
}

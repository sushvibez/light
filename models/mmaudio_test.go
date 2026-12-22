package models

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestMMAudioTinyMatchesDiffusers decodes latents to a mel spectrogram and
// a waveform with the tiny random MMAudio VAE and vocoder from
// scripts/verify/ref_mmaudio_tiny.py.
func TestMMAudioTinyMatchesDiffusers(t *testing.T) {
	const dir = "testdata/mmaudio-tiny"
	ref, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		d, err := LoadMMAudioDecoder(dir+"/audio_vae", dev)
		if err != nil {
			t.Fatal(err)
		}
		voc, err := LoadMMAudioVocoder(dir+"/vocoder", dev)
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
		mel, err := d.Decode(z)
		if err != nil {
			t.Fatal(err)
		}
		check("mel", mel)
		wav, err := voc.Decode(mel)
		if err != nil {
			t.Fatal(err)
		}
		check("wav", wav)
	}
}

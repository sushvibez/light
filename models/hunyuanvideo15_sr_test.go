package models

import (
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestHunyuanVideo15SRTinyMatchesRelease runs the tiny super-resolution
// pieces of scripts/verify/ref_hunyuanvideo15_sr_tiny.py: the release's two
// latent upsamplers, and a meanflow transformer with the 3C+2-channel SR
// input stored in the release's layout (names and config), against
// diffusers' model with the same weights.
func TestHunyuanVideo15SRTinyMatchesRelease(t *testing.T) {
	const dir = "testdata/hunyuanvideo15-sr-tiny"
	ref, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, dev := range hv15TestDevices(t) {
		on := func(name string) *tensor.Tensor {
			y, err := ref[name].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			return y
		}
		d := dev.String()
		for _, u := range []string{"up720", "up1080"} {
			m, err := LoadHunyuanVideo15Upsampler(dir+"/"+u, dev)
			if err != nil {
				t.Fatal(err)
			}
			got, err := m.Forward(on("up_in"))
			if err != nil {
				t.Fatal(err)
			}
			hv15Check(t, ref, u+"_out", d+" "+u, got, 1e-4)
		}
		cfg, err := ReadHunyuanVideo15Config(dir + "/transformer")
		if err != nil {
			t.Fatal(err)
		}
		if !cfg.Release || cfg.InChannels != 14 || cfg.HeadDim != 8 || cfg.TargetSize != 960 || !cfg.UseMeanflow {
			t.Fatalf("release config read as %+v", cfg)
		}
		m, err := LoadHunyuanVideo15Transformer(dir+"/transformer", dev)
		if err != nil {
			t.Fatal(err)
		}
		x := on("tr_in")
		got, err := m.Forward(x, &HunyuanVideo15Inputs{Text: on("text"), Text2: on("text2"), T: 700, R: 400})
		if err != nil {
			t.Fatal(err)
		}
		hv15Check(t, ref, "tr_t2v", d+" SR transformer t2v", got, 1e-4)
		if got, err = m.Forward(x, &HunyuanVideo15Inputs{Text: on("text"), Text2: on("text2"), Image: on("image"), T: 300}); err != nil {
			t.Fatal(err)
		}
		hv15Check(t, ref, "tr_i2v", d+" SR transformer i2v", got, 1e-4)
	}
}

package models

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

func hv15TestDevices(t *testing.T) []device.Device {
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	}
	return devs
}

func hv15Check(t *testing.T, ref map[string]*tensor.Tensor, name, what string, got *tensor.Tensor, tol float64) {
	t.Helper()
	c, err := got.To(device.CPU())
	if err == nil {
		c, err = c.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](ref[name])
	if len(g) != len(w) {
		t.Fatalf("%s: %v, want %v", what, c.Shape(), ref[name].Shape())
	}
	worst, scale := 0.0, 0.0
	for i := range w {
		worst = math.Max(worst, math.Abs(float64(g[i]-w[i])))
		scale = math.Max(scale, math.Abs(float64(w[i])))
	}
	t.Logf("%s: max |diff| %.3g (max |ref| %.3g)", what, worst, scale)
	if worst > tol*math.Max(1, scale) {
		t.Errorf("%s differs by %.3g", what, worst)
	}
}

// TestHunyuanVideo15TinyMatchesDiffusers runs the tiny random transformers
// of scripts/verify/ref_hunyuanvideo15_tiny.py against diffusers: text to
// video with glyph tokens (Light passes only the unpadded tokens), image to
// video, and the meanflow variant's second timestep.
func TestHunyuanVideo15TinyMatchesDiffusers(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"testdata/hunyuanvideo15-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, dev := range hv15TestDevices(t) {
		on := func(name string, n int) *tensor.Tensor {
			x := ref[name]
			if n > 0 {
				var err error
				if x, err = narrowContig(x, 1, 0, n); err != nil {
					t.Fatal(err)
				}
			}
			y, err := x.To(dev)
			if err != nil {
				t.Fatal(err)
			}
			return y
		}
		m, err := LoadHunyuanVideo15Transformer("testdata/hunyuanvideo15-tiny/transformer", dev)
		if err != nil {
			t.Fatal(err)
		}
		x := on("x", 0)
		got, err := m.Forward(x, &HunyuanVideo15Inputs{Text: on("text", 7), Text2: on("text2", 4), T: 700})
		if err != nil {
			t.Fatal(err)
		}
		hv15Check(t, ref, "t2v", dev.String()+" t2v", got, 1e-4)
		if got, err = m.Forward(x, &HunyuanVideo15Inputs{Text: on("text", 7), Image: on("image", 0), T: 700}); err != nil {
			t.Fatal(err)
		}
		hv15Check(t, ref, "i2v", dev.String()+" i2v", got, 1e-4)
		mf, err := LoadHunyuanVideo15Transformer("testdata/hunyuanvideo15-tiny/transformer_meanflow", dev)
		if err != nil {
			t.Fatal(err)
		}
		if got, err = mf.Forward(x, &HunyuanVideo15Inputs{Text: on("text", 7), Image: on("image", 0), T: 700, R: 400}); err != nil {
			t.Fatal(err)
		}
		hv15Check(t, ref, "meanflow", dev.String()+" meanflow", got, 1e-4)
	}
}

// TestHunyuanVideo15VAETinyMatchesDiffusers decodes and encodes with the
// tiny VAE, in one pass and in 64-pixel tiles.
func TestHunyuanVideo15VAETinyMatchesDiffusers(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"testdata/hunyuanvideo15-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, dev := range hv15TestDevices(t) {
		v, err := LoadHunyuanVideo15VAE("testdata/hunyuanvideo15-tiny/vae", dev)
		if err != nil {
			t.Fatal(err)
		}
		on := func(name string) *tensor.Tensor {
			y, err := ref[name].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			return y
		}
		d := dev.String()
		got, err := v.Decode(on("z"))
		if err != nil {
			t.Fatal(err)
		}
		hv15Check(t, ref, "decoded", d+" decode", got, 1e-4)
		if got, err = v.EncodeMean(on("clip")); err != nil {
			t.Fatal(err)
		}
		hv15Check(t, ref, "clip_mean", d+" encode clip", got, 1e-4)
		if got, err = v.EncodeMean(on("img")); err != nil {
			t.Fatal(err)
		}
		hv15Check(t, ref, "img_mean", d+" encode image", got, 1e-4)
		v.TileSample = 64
		if got, err = v.DecodeTiled(on("z")); err != nil {
			t.Fatal(err)
		}
		hv15Check(t, ref, "decoded_tiled", d+" tiled decode", got, 1e-4)
		if got, err = v.EncodeMeanTiled(on("img")); err != nil {
			t.Fatal(err)
		}
		hv15Check(t, ref, "img_mean_tiled", d+" tiled encode", got, 1e-4)
	}
}

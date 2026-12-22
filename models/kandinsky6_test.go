package models

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestKandinsky6TinyMatchesDiffusers runs the tiny random transformer from
// scripts/verify/ref_kandinsky6_tiny.py against diffusers' outputs: video +
// audio, with an appended reference frame (RoPE time 0, token type 1), and
// video only.
func TestKandinsky6TinyMatchesDiffusers(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"testdata/kandinsky6-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		m, err := LoadKandinsky6Transformer("testdata/kandinsky6-tiny/transformer", dev)
		if err != nil {
			t.Fatal(err)
		}
		on := func(name string) *tensor.Tensor {
			x, err := ref[name].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			return x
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
			g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](ref[name])
			if len(g) != len(w) {
				t.Fatalf("%s %v: %d values, want %d", dev, name, len(g), len(w))
			}
			worst := 0.0
			for i := range w {
				worst = math.Max(worst, math.Abs(float64(g[i]-w[i])))
			}
			t.Logf("%s %s: max |diff| %.3g", dev, name, worst)
			if worst > 2e-4 {
				t.Errorf("%s %s differs by %.3g", dev, name, worst)
			}
		}
		in := &Kandinsky6Inputs{Text: on("text"), Pooled: on("pooled"), T: 700}
		v, a, err := m.Forward(on("video"), on("audio"), in)
		if err != nil {
			t.Fatal(err)
		}
		check("out_video", v)
		check("out_audio", a)
		in2 := *in
		in2.RopeT, in2.TokenTypes = []int{0, 1, 2, 0}, []int{0, 0, 0, 1}
		if v, a, err = m.Forward(on("ref_video"), on("audio"), &in2); err != nil {
			t.Fatal(err)
		}
		check("out_ref_video", v)
		check("out_ref_audio", a)
		if v, _, err = m.Forward(on("video"), nil, in); err != nil {
			t.Fatal(err)
		}
		check("out_video_only", v)
	}
}

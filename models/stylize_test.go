package models

import (
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestStyleNetMatchesReference runs the conditional-instance-norm
// transformer (kewellcjj/pytorch-multiple-style-transfer's own layers, 3
// styles, tiny channels; scripts/verify/ref_realtime_style.py): one style,
// a 0.7 / 0.3 blend of two, and the same weights as a pytorch/examples
// single-style checkpoint. CPU and WebGPU.
func TestStyleNetMatchesReference(t *testing.T) {
	const dir = "testdata/cin-tiny/"
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, dev := range realtimeDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			n, err := LoadStyleNet(dir+"model.pth", dev)
			if err != nil {
				t.Fatal(err)
			}
			if n.Styles != 3 {
				t.Fatalf("%d styles, want 3", n.Styles)
			}
			x, err := ref["content"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			run := func(name string, want *tensor.Tensor) {
				t.Helper()
				y, err := n.Forward(x)
				if err != nil {
					t.Fatal(err)
				}
				relCompare(t, name, y, want, 1e-5)
			}
			if err := n.SetStyle(1); err != nil {
				t.Fatal(err)
			}
			run("style 1", ref["style1"])
			if err := n.SetMix([]float64{0.7, 0, 0.3}); err != nil {
				t.Fatal(err)
			}
			run("0.7 style 0 + 0.3 style 2", ref["mix02"])

			if n, err = LoadStyleNet(dir+"single.pth", dev); err != nil {
				t.Fatal(err)
			}
			if n.Styles != 1 {
				t.Fatalf("single-style checkpoint: %d styles", n.Styles)
			}
			run("single-style checkpoint", ref["style1"])
		})
	}
}

// TestStyleNetSavedModel loads a pytorch/examples fast_neural_style saved
// model (candy.pth ...: a torch 0.4 legacy file whose tensors use
// _rebuild_tensor, with deprecated InstanceNorm running stats beside the
// affine weights) and compares its output with the examples' own
// TransformerNet (scripts/verify/ref_fns_saved_model.py). Runs when
// LIGHT_FNS_MODEL names the .pth and LIGHT_FNS_REF the script's output.
func TestStyleNetSavedModel(t *testing.T) {
	model, refPath := os.Getenv("LIGHT_FNS_MODEL"), os.Getenv("LIGHT_FNS_REF")
	if model == "" || refPath == "" {
		t.Skip("LIGHT_FNS_MODEL / LIGHT_FNS_REF not set")
	}
	ref, _, err := safetensors.LoadFiles([]string{refPath}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, dev := range realtimeDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			n, err := LoadStyleNet(model, dev)
			if err != nil {
				t.Fatal(err)
			}
			if n.Styles != 1 {
				t.Fatalf("%d styles, want 1", n.Styles)
			}
			x, err := ref["content"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			y, err := n.Forward(x)
			if err != nil {
				t.Fatal(err)
			}
			relCompare(t, "saved model output", y, ref["output"], 1e-4)
		})
	}
}

// TestAdaINMatchesReference runs AdaIN (pytorch-AdaIN's vgg[:31] and
// decoder layer plans with tiny channels; scripts/verify/ref_realtime_style.py):
// the relu4_1 features of an odd-sized content image (ceil-mode pools), one
// style at alpha 0.8, and a 0.3 / 0.7 blend of two styles of other sizes.
// CPU and WebGPU.
func TestAdaINMatchesReference(t *testing.T) {
	const dir = "testdata/adain-tiny/"
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, dev := range realtimeDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			a, err := LoadAdaIN(dir+"vgg.pth", dir+"decoder.pth", dev)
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
			content, sa, sb := on("content"), on("style_a"), on("style_b")
			f, err := a.Encode(content)
			if err != nil {
				t.Fatal(err)
			}
			relCompare(t, "relu4_1", f, ref["content_feat"], 1e-5)

			if err := a.SetStyles([]*tensor.Tensor{sa}, []float64{1}); err != nil {
				t.Fatal(err)
			}
			a.Alpha = 0.8
			y, err := a.Forward(content)
			if err != nil {
				t.Fatal(err)
			}
			relCompare(t, "style a, alpha 0.8", y, ref["out_a"], 1e-5)

			if err := a.SetStyles([]*tensor.Tensor{sa, sb}, []float64{0.3, 0.7}); err != nil {
				t.Fatal(err)
			}
			a.Alpha = 1
			if y, err = a.Forward(content); err != nil {
				t.Fatal(err)
			}
			relCompare(t, "0.3 a + 0.7 b", y, ref["out_mix"], 1e-5)
		})
	}
}

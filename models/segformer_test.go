package models

import (
	"image"
	_ "image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// A tiny SegformerForSemanticSegmentation (scripts/verify/ref_segformer.py:
// two stages, sr ratios 4 and 1, 18 labels, the Hub checkpoints' tensor
// names) against transformers: the processed pixels, the logits, and the
// labels after upsampling to the image size; on the CPU, WebGPU and CUDA
// when present.
func TestSegformerTinyMatchesTransformers(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"testdata/segformer-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/segformer-tiny/image.png")
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadSegformer("testdata/segformer-tiny", dev)
			if err != nil {
				t.Fatal(err)
			}
			if m.Labels[4] != "Upper-clothes" || len(m.Labels) != 18 {
				t.Fatal(m.Labels)
			}
			p, err := PreprocessImage(img, m.Proc)
			if err != nil {
				t.Fatal(err)
			}
			want := tensor.MustSlice[float32](ref["pixels"])
			md := 0.0
			for i := range want {
				md = math.Max(md, math.Abs(float64(p.Pixels[i]-want[i])))
			}
			if md > 1e-5 {
				t.Errorf("pixels differ by %.3g", md)
			}
			px, err := tensor.New(want, []int{1, 3, 64, 64}, dev)
			if err != nil {
				t.Fatal(err)
			}
			lg, err := m.Forward(px)
			if err != nil {
				t.Fatal(err)
			}
			if lg, err = lg.To(device.CPU()); err != nil {
				t.Fatal(err)
			}
			g, w := tensor.MustSlice[float32](lg), tensor.MustSlice[float32](ref["logits"])
			md = 0
			for i := range w {
				md = math.Max(md, math.Abs(float64(g[i]-w[i])))
			}
			t.Logf("logits %v: max diff %.3g", lg.Shape(), md)
			if md > 1e-4 {
				t.Error("logits differ")
			}
			labels, wd, ht, err := m.Predict(img)
			if err != nil {
				t.Fatal(err)
			}
			wl := tensor.MustSlice[int64](ref["labels"])
			bad := 0
			for i := range wl {
				if int64(labels[i]) != wl[i] {
					bad++
				}
			}
			if wd != 80 || ht != 56 || bad > 0 {
				t.Errorf("%dx%d, %d of %d labels differ", wd, ht, bad, len(wl))
			}
		})
	}
}

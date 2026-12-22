package diffusion

import (
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestTripoSplatConditionRealMatchesUpstream compares TripoSplat's
// preprocessing and image tokens on the real weights with upstream
// (scripts/colab/triposplat_check.py's ref.safetensors in LIGHT_TSPLAT_REF;
// the weights folder in LIGHT_TSPLAT_DIR): the prepared 1024² image of the
// RGBA input and of its RGB copy on white (BiRefNet cut-out), and
// encode_image's DINOv3 / FLUX.2 VAE tokens for upstream's pixels and VAE
// noise, as light triposplat runs them (BF16 DINOv3 weights with F32
// compute, FP16 flash attention on CUDA; F32 VAE). Light's error against
// upstream in F32 must stay within upstream's own BF16 error.
func TestTripoSplatConditionRealMatchesUpstream(t *testing.T) {
	refDir, wDir := os.Getenv("LIGHT_TSPLAT_REF"), os.Getenv("LIGHT_TSPLAT_DIR")
	if refDir == "" || wDir == "" {
		t.Skip("LIGHT_TSPLAT_REF / LIGHT_TSPLAT_DIR not set")
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(refDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	p, err := LoadTripoSplatPipeline(wDir, dev, TripoSplatLoadOptions{Storage16: true, BiRefNet: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ file, key string }{{"input.png", "pixels"}, {"rgb.png", "prepared_rgb"}} {
		f, err := os.Open(filepath.Join(refDir, c.file))
		if err != nil {
			t.Fatal(err)
		}
		img, err := png.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		px, _, err := idolPreprocess(img, 1024, 1.2, p.BiRefNet.RemoveBackground)
		if err != nil {
			t.Fatal(err)
		}
		want := tensor.MustSlice[float32](ref[c.key])
		var sum, mx float64
		for i := range px {
			d := math.Abs(float64(px[i] - want[i]))
			sum += d
			mx = math.Max(mx, d)
		}
		t.Logf("preprocess %s: mean |diff| %.4f, max %.4f (of 1)", c.file, sum/float64(len(px)), mx)
		if sum/float64(len(px)) > 0.01 {
			t.Errorf("preprocess %s: mean diff %.4f", c.file, sum/float64(len(px)))
		}
	}
	f1, f2, err := p.Condition(tensor.MustSlice[float32](ref["pixels"]), 1024, tensor.MustSlice[float32](ref["eps"]))
	if err != nil {
		t.Fatal(err)
	}
	rel := func(a, b []float32) (rms, maxd float64) {
		var se, sw float64
		for i := range a {
			d := float64(a[i] - b[i])
			se += d * d
			sw += float64(b[i]) * float64(b[i])
			maxd = math.Max(maxd, math.Abs(d))
		}
		return math.Sqrt(se / sw), maxd
	}
	for _, c := range []struct {
		name string
		x    *tensor.Tensor
		key  string
	}{{"DINOv3 tokens", f1, "feature1"}, {"FLUX.2 VAE tokens", f2, "feature2"}} {
		h, err := c.x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		got := tensor.MustSlice[float32](h)
		f32, b16 := tensor.MustSlice[float32](ref[c.key+"_f32"]), tensor.MustSlice[float32](ref[c.key+"_f16"])
		if len(got) != len(f32) {
			t.Fatalf("%s: %d values, want %d", c.name, len(got), len(f32))
		}
		e32, m32 := rel(got, f32)
		upe, _ := rel(b16, f32)
		t.Logf("%s: rms rel err vs upstream f32 %.3g (max %.3g); upstream bf16 vs f32 %.3g", c.name, e32, m32, upe)
		if e32 > math.Max(upe, 1e-4) {
			t.Errorf("%s: error vs F32 %.3g exceeds upstream's own BF16 error %.3g", c.name, e32, upe)
		}
	}
}

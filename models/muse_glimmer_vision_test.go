package models

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The image path matches transformers' MuseGlimmerModel.get_image_features
// on tiny random weights (scripts/verify/ref_muse_glimmer_vision.py).
func TestMuseGlimmerVisionTinyMatchesTransformers(t *testing.T) {
	dir := "testdata/muse-glimmer-vision/"
	var c struct {
		Config struct {
			MuseGlimmerVisionTop
			Text struct {
				HiddenSize int     `json:"hidden_size"`
				RMSNormEps float64 `json:"rms_norm_eps"`
			} `json:"text_config"`
		}
		Grid [][3]int
	}
	raw, err := os.ReadFile(dir + "case.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	hf, _, err := safetensors.LoadFiles([]string{dir + "model.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	m, err := newMuseGlimmerVision(c.Config.MuseGlimmerVisionTop, c.Config.Text.HiddenSize, c.Config.Text.RMSNormEps, hf, "model.", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	pixels, _ := aceReadF32(t, dir+"pixels.npy")
	want, shape := aceReadF32(t, dir+"features.npy")
	px, err := tensor.New(pixels, []int{len(pixels) / m.Cfg.PatchDim(), m.Cfg.PatchDim()}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.Forward(px, c.Grid)
	if err != nil {
		t.Fatal(err)
	}
	if d := out.Shape().Dims(); d[0] != shape[0] || d[1] != shape[1] {
		t.Fatalf("shape %v, want %v", d, shape)
	}
	rel, worst := aceRel(tensor.MustSlice[float32](out), want)
	t.Logf("rel %.2e, max |diff| %.2e", rel, worst)
	if worst > 1e-4 {
		t.Errorf("max |diff| %.2e (limit 1e-4)", worst)
	}
}

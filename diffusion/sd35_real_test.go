package diffusion

import (
	"encoding/json"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// SD3.5 Medium / Large Turbo against diffusers BF16
// (scripts/colab/sd35_check.py writes <dir>/pipe, sd35.ref.* and
// sd35_t2i.png): the prompt / negative embeddings and pooled projections,
// text-to-image from the reference's noise, and image-to-image at the
// reference's strength on sd35_t2i.png with the same noise. Light runs BF16
// weights at F32 compute (Storage16), the encoders and transformer in turn.
// Writes <dir>/sd35_{t2i,i2i}_light.png. Runs when LIGHT_SD35_REF names <dir>.
func TestSD35RealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_SD35_REF")
	if dir == "" {
		t.Skip("LIGHT_SD35_REF not set")
	}
	var meta struct {
		Repo, Prompt string
		Negative     string `json:"negative_prompt"`
		Size, Steps  int
		Guidance     float32
		MaxSeqLen    int `json:"max_seq_len"`
		Strength     float32
	}
	raw, err := os.ReadFile(filepath.Join(dir, "sd35.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "sd35.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	compare := func(name string, got, want *tensor.Tensor) (mean, max float64) {
		t.Helper()
		c, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(c.Shape().Dims(), want.Shape().Dims()) {
			t.Fatalf("%s: %v, want %v", name, c.Shape(), want.Shape())
		}
		g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
		var ref float64
		for i := range w {
			d := math.Abs(float64(g[i] - w[i]))
			mean += d
			ref += math.Abs(float64(w[i]))
			max = math.Max(max, d)
		}
		t.Logf("%s %v: mean |diff| %.3g (mean |ref| %.3g), max %.3g", name, c.Shape(), mean/float64(len(w)), ref/float64(len(w)), max)
		return mean / float64(len(w)), max
	}
	t0 := time.Now()
	p, err := LoadSD3(filepath.Join(dir, "pipe"), dev, SD3LoadOptions{Storage16: true, Sequential: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %v (turbo %v)", time.Since(t0), p.Turbo)
	noise, err := ref["noise"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
	o := SD3Options{Prompt: meta.Prompt, NegativePrompt: meta.Negative, Width: meta.Size, Height: meta.Size,
		Steps: meta.Steps, Guidance: meta.Guidance, MaxSeqLen: meta.MaxSeqLen, Latents: noise}
	t0 = time.Now()
	res, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("text-to-image: %d steps, %v in all (encoders and transformer loaded in turn)", meta.Steps, time.Since(t0))
	if m, _ := compare("prompt embeds", res.PromptEmbeds, ref["embeds"]); m > 2e-2 {
		t.Errorf("prompt embeds differ")
	}
	compare("pooled", res.Pooled, ref["pooled"])
	if res.NegEmbeds != nil {
		compare("negative embeds", res.NegEmbeds, ref["neg_embeds"])
		compare("negative pooled", res.NegPooled, ref["neg_pooled"])
	}
	if m, _ := compare("text-to-image", res.Image, ref["t2i"]); m > 0.05 {
		t.Errorf("text-to-image differs: mean %.3g of the [0, 1] range", m)
	}
	if err := (Image{Pixels: res.Image}).SavePNG(filepath.Join(dir, "sd35_t2i_light.png")); err != nil {
		t.Fatal(err)
	}

	f, err := os.Open(filepath.Join(dir, "sd35_t2i.png"))
	if err != nil {
		t.Fatal(err)
	}
	init, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	o.Img2Img = Img2Img{Image: init, Strength: meta.Strength}
	t0 = time.Now()
	res, err = p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("image-to-image (strength %g): %v", meta.Strength, time.Since(t0))
	if m, _ := compare("image-to-image", res.Image, ref["i2i"]); m > 0.05 {
		t.Errorf("image-to-image differs: mean %.3g", m)
	}
	if err := (Image{Pixels: res.Image}).SavePNG(filepath.Join(dir, "sd35_i2i_light.png")); err != nil {
		t.Fatal(err)
	}
}

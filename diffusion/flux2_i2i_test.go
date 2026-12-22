package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
)

// FLUX.2 image-to-image (SDEdit) on both tiny pipelines
// (scripts/verify/ref_flux2_i2i.py: diffusers' Flux2KleinPipeline /
// Flux2Pipeline run from the VAE-encoded, scale_noise'd init image with the
// schedule cut at strength 0.6 of 4 steps) on the CPU and WebGPU.
func TestFlux2Img2ImgTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/flux2-tiny-i2i.json")
	if err != nil {
		t.Fatal(err)
	}
	type run struct {
		Noise      []float32 `json:"noise"`
		NoiseShape []int     `json:"noise_shape"`
		Image      []float32 `json:"image"`
	}
	var ref struct {
		Width, Height, Steps int
		Strength             float32
		Klein, Dev           run
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name, dir, tokRepo, tokFile string
		r                           run
		o                           Flux2Options
	}{
		{"klein", testfix.Path("testdata/flux2-tiny-pipe"), "black-forest-labs/FLUX.2-klein-4B", "tokenizer/tokenizer.json", ref.Klein,
			Flux2Options{Prompt: "a red cube on a blue table", Guidance: 3, MaxSeqLen: 40, Layers: []int{1, 2, 3}}},
		{"dev", testfix.Path("testdata/flux2dev-tiny-pipe"), "mistralai/Mistral-Small-3.1-24B-Instruct-2503", "tokenizer.json", ref.Dev,
			Flux2Options{Prompt: "a red cube on a blue table, studio light", Guidance: 4, MaxSeqLen: 96, Layers: []int{1, 2, 3}}},
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, c := range cases {
		tj, err := hub.Download(c.tokRepo, "main", c.tokFile)
		if err != nil {
			t.Skip(err)
		}
		for _, dev := range devs {
			t.Run(c.name+"/"+dev.String(), func(t *testing.T) {
				p, err := LoadFlux2(c.dir, dev, Flux2LoadOptions{TokenizerJSON: tj})
				if err != nil {
					t.Fatal(err)
				}
				noise, err := tensor.New(c.r.Noise, c.r.NoiseShape, dev)
				if err != nil {
					t.Fatal(err)
				}
				o := c.o
				o.Steps, o.Latents = ref.Steps, noise
				o.Img2Img = Img2Img{Image: refPNG(t), Strength: ref.Strength} // 80 x 64: the output size defaults to it
				res, err := p.Generate(o)
				if err != nil {
					t.Fatal(err)
				}
				if res.Image.Dim(2) != ref.Height || res.Image.Dim(3) != ref.Width {
					t.Fatalf("image %v, want %dx%d", res.Image.Shape(), ref.Width, ref.Height)
				}
				got := tensor.MustSlice[float32](res.Image)
				md := 0.0
				for i := range got {
					md = math.Max(md, math.Abs(float64(got[i]-c.r.Image[i])))
				}
				t.Logf("img2img image: max diff %.3g over %d values", md, len(got))
				if md > 1e-4 {
					t.Errorf("img2img image differs by %.3g", md)
				}
			})
		}
	}
}

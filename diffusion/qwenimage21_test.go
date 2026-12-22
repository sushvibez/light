package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image/png"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
)

// QwenImage21Pipeline text-to-image on a tiny pipeline
// (scripts/verify/ref_qwenimage21_pipe.py: tiny Qwen3-VL encoder with
// Qwen-Image-2.1's tokenizer, tiny transformer, tiny 16x RGBA VAE, the real
// scheduler config) against diffusers: the templated ids, the pre-norm
// prompt embeddings without the system tokens, the schedule and the image.
func TestQwenImage21PipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/qwenimage21-tiny-pipe.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt       string    `json:"prompt"`
		Height       int       `json:"height"`
		Width        int       `json:"width"`
		Steps        int       `json:"steps"`
		IDs          []int64   `json:"ids"`
		Embeds       []float32 `json:"embeds"`
		EmbedsShape  []int     `json:"embeds_shape"`
		Sigmas       []float32 `json:"sigmas"`
		Latents      []float32 `json:"latents"`
		LatentsShape []int     `json:"latents_shape"`
		Image        []float32 `json:"image"`
		ImageShape   []int     `json:"image_shape"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("Qwen/Qwen-Image-2.1", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	cmp := func(t *testing.T, name string, x *tensor.Tensor, want []float32, tol float64) {
		t.Helper()
		x, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		got := tensor.MustSlice[float32](x)
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		md := 0.0
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("%s: max diff %.3g over %d values", name, md, len(got))
		if md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	type run struct {
		dev, enc device.Device
		seq      bool
	}
	var runs []run
	for _, d := range devs {
		runs = append(runs, run{d, d, false})
	}
	if len(devs) > 1 {
		runs = append(runs, run{devs[1], device.CPU(), true})
	}
	for _, r := range runs {
		dev := r.dev
		t.Run(fmt.Sprintf("%v/encoder-%v/seq=%v", dev, r.enc, r.seq), func(t *testing.T) {
			p, err := LoadQwenImage21(testfix.Path("testdata/qwenimage21-tiny-pipe"), dev, QwenImage21LoadOptions{TokenizerJSON: tj, EncoderDevice: r.enc, Sequential: r.seq})
			if err != nil {
				t.Fatal(err)
			}
			lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			seen := 0
			res, err := p.Generate(QwenImage21Options{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height, Steps: ref.Steps, Latents: lat,
				OnStep: func(step int, x, v *tensor.Tensor) {
					if x == nil || v == nil || step != seen {
						t.Errorf("OnStep %d (call %d): latents %v, velocity %v", step, seen, x, v)
					}
					seen++
				}})
			if seen != ref.Steps {
				t.Errorf("OnStep ran %d times, want %d", seen, ref.Steps)
			}
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(res.IDs, ref.IDs) {
				t.Errorf("ids\n got %v\nwant %v", res.IDs, ref.IDs)
			}
			for i, s := range ref.Sigmas {
				if math.Abs(float64(res.Sigmas[i]-s)) > 2e-6 {
					t.Errorf("sigmas %v, want %v", res.Sigmas, ref.Sigmas)
					break
				}
			}
			if !slices.Equal(res.PromptEmbeds.Shape().Dims(), ref.EmbedsShape) {
				t.Fatalf("embeds %v, want %v", res.PromptEmbeds.Shape(), ref.EmbedsShape)
			}
			cmp(t, "prompt embeds", res.PromptEmbeds, ref.Embeds, 1e-5)
			if !slices.Equal(res.Image.Shape().Dims(), ref.ImageShape) {
				t.Fatalf("image %v, want %v", res.Image.Shape(), ref.ImageShape)
			}
			cmp(t, "image", res.Image, ref.Image, 1e-4)
		})
	}
}

// Qwen-Image 2.1 image-to-image (SDEdit) on the tiny pipeline
// (scripts/verify/ref_qwenimage21_i2i.py: an RGBA init image with an alpha
// ramp through the VAE encoder, scale_noise at strength 0.6 of 4 steps,
// QwenImage21Pipeline run from those latents): the normalised image latents
// and the final RGBA image, on the CPU and WebGPU.
func TestQwenImage21Img2ImgTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/qwenimage21-tiny-i2i.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Width, Height, Steps int
		Strength             float32
		Noise                []float32 `json:"noise"`
		NoiseShape           []int     `json:"noise_shape"`
		Z                    []float32 `json:"z"`
		Image                []float32 `json:"image"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("Qwen/Qwen-Image-2.1", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	f, err := os.Open("testdata/qwenimage21-i2i.png")
	if err != nil {
		t.Fatal(err)
	}
	init, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	cmp := func(t *testing.T, name string, x *tensor.Tensor, want []float32, tol float64) {
		t.Helper()
		x, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		got := tensor.MustSlice[float32](x)
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		md := 0.0
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("%s: max diff %.3g over %d values", name, md, len(got))
		if md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadQwenImage21(testfix.Path("testdata/qwenimage21-tiny-pipe"), dev, QwenImage21LoadOptions{TokenizerJSON: tj})
			if err != nil {
				t.Fatal(err)
			}
			z, err := p.imageLatents(init, ref.Width, ref.Height)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "image latents", z, ref.Z, 1e-4)
			noise, err := tensor.New(ref.Noise, ref.NoiseShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			res, err := p.Generate(QwenImage21Options{Prompt: "a red cube on a blue table, studio light", Steps: ref.Steps,
				Latents: noise, Img2Img: Img2Img{Image: init, Strength: ref.Strength}})
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "img2img image", res.Image, ref.Image, 1e-4)
		})
	}
}

// True classifier-free guidance and a transformer folder, on the tiny
// pipeline (CPU): the guided first-step velocity is neg + s * (cond - neg)
// of the two unguided ones (diffusers' QwenImage21Pipeline combines them
// so, without a norm rescale); TrueCFG 1 changes nothing; the transformer
// loaded from Components gives the repo's image.
func TestQwenImage21TrueCFGAndTransformerFolder(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("Qwen/Qwen-Image-2.1", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	var repo = testfix.Path("testdata/qwenimage21-tiny-pipe")
	dev := device.CPU()
	const C, H, W = 8, 64, 96
	noise := make([]float32, C*(H/16)*(W/16))
	for i := range noise {
		noise[i] = float32(math.Sin(float64(i)*0.37)) * 1.3
	}
	type out struct{ vel, img []float32 }
	run := func(p *QwenImage21, prompt, neg string, cfg float32) out {
		t.Helper()
		lat, err := tensor.New(slices.Clone(noise), []int{1, C, H / 16, W / 16}, dev)
		if err != nil {
			t.Fatal(err)
		}
		var o out
		res, err := p.Generate(QwenImage21Options{Prompt: prompt, Negative: neg, TrueCFG: cfg, Width: W, Height: H, Steps: 2, Latents: lat,
			OnStep: func(step int, _, v *tensor.Tensor) {
				if step == 0 {
					o.vel = slices.Clone(tensor.MustSlice[float32](v))
				}
			}})
		if err != nil {
			t.Fatal(err)
		}
		o.img = tensor.MustSlice[float32](res.Image)
		return o
	}
	maxDiff := func(a, b []float32) float64 {
		md := 0.0
		for i := range a {
			md = math.Max(md, math.Abs(float64(a[i]-b[i])))
		}
		return md
	}
	p, err := LoadQwenImage21(repo, dev, QwenImage21LoadOptions{TokenizerJSON: tj})
	if err != nil {
		t.Fatal(err)
	}
	const prompt, neg, s = "a red cube on a blue table", "blurry, low quality", 3.5
	cond, uncond, guided := run(p, prompt, "", 0), run(p, neg, "", 0), run(p, prompt, neg, s)
	want := make([]float32, len(cond.vel))
	for i := range want {
		want[i] = uncond.vel[i] + s*(cond.vel[i]-uncond.vel[i])
	}
	if d := maxDiff(guided.vel, want); d > 1e-5 {
		t.Errorf("guided velocity differs from neg + s (cond - neg) by %.3g", d)
	}
	if d := maxDiff(guided.vel, cond.vel); d < 1e-4 {
		t.Errorf("guidance %g changed the velocity by only %.3g", s, d)
	}
	if d := maxDiff(run(p, prompt, neg, 1).img, cond.img); d != 0 {
		t.Errorf("TrueCFG 1 changed the image by %.3g", d)
	}
	// an empty negative prompt reads as " ", as diffusers
	if d := maxDiff(run(p, prompt, "", s).img, run(p, prompt, " ", s).img); d != 0 {
		t.Errorf("empty and blank negative prompts differ by %.3g", d)
	}
	q, err := LoadQwenImage21(repo, dev, QwenImage21LoadOptions{TokenizerJSON: tj, Sequential: true,
		Components: map[string]string{"transformer": repo + "/transformer"}})
	if err != nil {
		t.Fatal(err)
	}
	if d := maxDiff(run(q, prompt, "", 0).img, cond.img); d != 0 {
		t.Errorf("the transformer from a folder changed the image by %.3g", d)
	}
	if _, err := LoadQwenImage21(repo, dev, QwenImage21LoadOptions{TokenizerJSON: tj,
		Components: map[string]string{"transformer": repo + "/missing"}}); err == nil {
		t.Error("a missing transformer folder loaded")
	}
}

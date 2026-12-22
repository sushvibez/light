package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// glmImageRef is scripts/verify/ref_glm_image.py's output.
type glmImageRef struct {
	Prompt     string   `json:"prompt"`
	EditPrompt string   `json:"edit_prompt"`
	Glyphs     []string `json:"glyph_prompts"`
	Height     int      `json:"height"`
	Width      int      `json:"width"`
	FP8        int      `json:"fp8_weights"`
	t          map[string]*tensor.Tensor
}

var glmImageDir = testfix.Path("testdata/glm-image-tiny")

func loadGLMImageRef(t *testing.T) *glmImageRef {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(glmImageDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	r := &glmImageRef{}
	if err := json.Unmarshal(raw, r); err != nil {
		t.Fatal(err)
	}
	if r.t, _, err = safetensors.LoadFiles([]string{filepath.Join(glmImageDir, "ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return r
}

func (r *glmImageRef) f32(t *testing.T, name string) []float32 {
	t.Helper()
	if r.t[name] == nil {
		t.Fatalf("no reference %q", name)
	}
	return tensor.MustSlice[float32](r.t[name])
}

// images are the edit's source images.
func (r *glmImageRef) images() []image.Image {
	var out []image.Image
	for _, n := range []string{"img0", "img1"} {
		x := r.t[n]
		out = append(out, rgbImage(tensor.MustSlice[uint8](x), x.Dim(1), x.Dim(0)))
	}
	return out
}

// check runs the reference's noise and compares the latents, the image and
// (with want) the decoder's tokens.
func (r *glmImageRef) check(t *testing.T, p *GLMImage, name, ids string, o GLMImageOptions, tolX, tolImg float64) *GLMImageResult {
	t.Helper()
	lat, err := r.t["latents"].To(p.Dev)
	if err != nil {
		t.Fatal(err)
	}
	var last *tensor.Tensor
	n := 0
	o.Width, o.Height, o.Steps, o.Latents, o.Greedy = r.Width, r.Height, 4, lat, true
	o.OnStep = func(i int, x, v *tensor.Tensor) {
		if i != n || v == nil {
			t.Errorf("OnStep %d, call %d", i, n)
		}
		last, n = x, n+1
	}
	res, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	if want := tensor.MustSlice[int64](r.t[ids+".ids"]); !slices.Equal(res.IDs, want) {
		t.Fatalf("%s: prompt tokens %v, want %v", name, res.IDs, want)
	}
	all := tensor.MustSlice[int64](r.t[ids+".tokens"])
	if want := all[len(all)-len(res.ImageTokens):]; !slices.Equal(res.ImageTokens, want) {
		t.Errorf("%s: image tokens %v, want %v", name, res.ImageTokens, want)
	}
	dx, di := imageMaxDiff(t, last, r.f32(t, name+".x")), imageMaxDiff(t, res.Image, r.f32(t, name+".image"))
	t.Logf("%s: final latents max diff %.3g, image %.3g", name, dx, di)
	if !(dx <= tolX && di <= tolImg) {
		t.Errorf("%s differs from diffusers: latents %.3g, image %.3g", name, dx, di)
	}
	return res
}

func (r *glmImageRef) tol(dev device.Device) (float64, float64) {
	if device.IsCUDA(dev) {
		return 8e-2, 3e-2 // BF16 compute under Storage16
	}
	return 1e-4, 4e-5
}

// GlmImagePipeline on a tiny pipeline against diffusers: text to image with
// and without guidance and an edit of two source images, in every way the
// models can be held.
func TestGLMImagePipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	r := loadGLMImageRef(t)
	for _, dev := range fp8PipeDevices() {
		tolX, tolI := r.tol(dev)
		for _, c := range []struct {
			name string
			o    GLMImageLoadOptions
		}{
			{"f32", GLMImageLoadOptions{}},
			{"bf16 storage, in turn", GLMImageLoadOptions{Storage16: true, Sequential: true}},
			{"streamed blocks", GLMImageLoadOptions{StreamBlocks: true, Storage16: true, Sequential: true}},
		} {
			t.Run(fmt.Sprintf("%v/%s", dev, c.name), func(t *testing.T) {
				p, err := LoadGLMImage(filepath.Join(glmImageDir, "pipe"), dev, c.o)
				if err != nil {
					t.Fatal(err)
				}
				res := r.check(t, p, "t2i", "t2i", GLMImageOptions{Prompt: r.Prompt}, tolX, tolI) // guidance 1.5 is the default
				if !slices.Equal(res.Timesteps, r.f32(t, "sched.timesteps")) {
					t.Errorf("timesteps %v, want %v", res.Timesteps, r.f32(t, "sched.timesteps"))
				}
				sg, _ := tensor.New(res.Sigmas, []int{len(res.Sigmas)}, device.CPU())
				if d := imageMaxDiff(t, sg, r.f32(t, "sched.sigmas")); d > 2e-7 {
					t.Errorf("sigmas differ by %.3g", d)
				}
				if d := imageMaxDiff(t, res.Glyphs, r.f32(t, "glyph1")); d > 2e-5 {
					t.Errorf("glyph states differ by %.3g", d)
				}
				r.check(t, p, "nocfg", "t2i", GLMImageOptions{Prompt: r.Prompt, Guidance: -1}, tolX, tolI)
				res = r.check(t, p, "edit", "edit", GLMImageOptions{Prompt: r.EditPrompt, Images: r.images()}, tolX, tolI)
				if got, want := slices.Concat(res.SourceTokens...), tensor.MustSlice[int64](r.t["edit.codes"]); !slices.Equal(got, want) {
					t.Errorf("source tokens %v, want %v", got, want)
				}
			})
		}
	}
}

// `light convert`'s FP8 transformer against diffusers on the same values.
func TestGLMImagePipelineTinyFP8(t *testing.T) {
	testfix.Need(t)
	r := loadGLMImageRef(t)
	src, tr := filepath.Join(glmImageDir, "pipe"), filepath.Join(testtmp.Dir(t), "tr")
	res, err := convert.FP8(convert.Options{Source: src, Component: convert.Transformer, Out: tr})
	if err != nil {
		t.Fatal(err)
	}
	if !res.Scaled {
		t.Error("the transformer is cast without scales")
	}
	for _, dev := range fp8PipeDevices() {
		tolX, tolI := r.tol(dev)
		for _, o := range []GLMImageLoadOptions{{KeepFP8: true}, {KeepFP8: true, Storage16: true, Sequential: true, StreamBlocks: true}, {}} {
			o.Components = map[string]string{"transformer": tr}
			p, err := LoadGLMImage(src, dev, o)
			if err != nil {
				t.Fatal(err)
			}
			if p.Transformer != nil {
				n := 0
				for _, b := range p.Transformer.Blocks {
					n += b.FP8Weights()
				}
				if want := r.FP8; (o.KeepFP8 && n != want) || (!o.KeepFP8 && n != 0) {
					t.Errorf("%d weights kept at 8 bits (KeepFP8 %v), want %d", n, o.KeepFP8, want)
				}
			}
			r.check(t, p, "fp8", "t2i", GLMImageOptions{Prompt: r.Prompt}, tolX, tolI)
		}
	}
}

// The glyph encoder's states of prompts without, with one and with two
// quoted texts, the VAE's encoder, and the schedule of a full-size image.
func TestGLMImageGlyphsVAESchedule(t *testing.T) {
	testfix.Need(t)
	r := loadGLMImageRef(t)
	for _, dev := range fp8PipeDevices() {
		p, err := LoadGLMImage(filepath.Join(glmImageDir, "pipe"), dev, GLMImageLoadOptions{Sequential: true})
		if err != nil {
			t.Fatal(err)
		}
		hs, err := p.glyphs(append(slices.Clone(r.Glyphs), "")...)
		if err != nil {
			t.Fatal(err)
		}
		for i, n := range []string{"glyph0", "glyph1", "glyph2", "glyph_none"} {
			d := imageMaxDiff(t, hs[i], r.f32(t, n))
			t.Logf("%v: %s: max diff %.3g over %v", dev, n, d, hs[i].Shape())
			if d > 2e-5 {
				t.Errorf("%v: %s differs by %.3g", dev, n, d)
			}
		}
		zero, _ := tensor.New(make([]float32, 16), []int{1, 16, 1, 1}, dev)
		one, _ := tensor.New(slices.Repeat([]float32{1}, 16), []int{1, 16, 1, 1}, dev)
		src, err := p.sources(r.images()[1:])
		if err != nil {
			t.Fatal(err)
		}
		z, err := p.encodeLatents(src[0], zero, one)
		if err != nil {
			t.Fatal(err)
		}
		if d := imageMaxDiff(t, z, r.f32(t, "vae.mean")); d > 2e-5 {
			t.Errorf("%v: the VAE's encoder differs by %.3g", dev, d)
		} else {
			t.Logf("%v: VAE encoder: max diff %.3g", dev, d)
		}
		ts, sg := glmImageSchedule(p.Scheduler, 50, 4096)
		if !slices.Equal(ts, r.f32(t, "sched50.timesteps")) {
			t.Errorf("timesteps %v, want %v", ts, r.f32(t, "sched50.timesteps"))
		}
		s, _ := tensor.New(sg, []int{len(sg)}, device.CPU())
		if d := imageMaxDiff(t, s, r.f32(t, "sched50.sigmas")); d > 2e-7 {
			t.Errorf("sigmas differ by %.3g", d)
		}
	}
}

// Sampling is the same for a seed and another for another; sizes and
// images the model cannot take are refused.
func TestGLMImageSamplingAndErrors(t *testing.T) {
	testfix.Need(t)
	r := loadGLMImageRef(t)
	p, err := LoadGLMImage(filepath.Join(glmImageDir, "pipe"), device.CPU(), GLMImageLoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	tokens := func(seed uint64) []int64 {
		res, err := p.Generate(GLMImageOptions{Prompt: r.Prompt, Width: 128, Height: 128, Steps: 1, Seed: seed})
		if err != nil {
			t.Fatal(err)
		}
		return res.ImageTokens
	}
	if a, b, c := tokens(1), tokens(1), tokens(2); !slices.Equal(a, b) || slices.Equal(a, c) {
		t.Errorf("image tokens %v, %v for seed 1, %v for seed 2", a, b, c)
	}
	for _, c := range []struct {
		o    GLMImageOptions
		want string
	}{
		{GLMImageOptions{Prompt: "x", Width: 100, Height: 64}, "multiples of 32"},
		{GLMImageOptions{Prompt: "a <|image|> b", Width: 64, Height: 64}, "in the prompt"},
		{GLMImageOptions{Prompt: "x", Images: []image.Image{image.NewRGBA(image.Rect(0, 0, 64, 320))}}, "four times"},
		{GLMImageOptions{Prompt: "x", Width: 64, Height: 64, ImageTokens: []int64{1}}, "want 4"},
	} {
		if _, err := p.Generate(c.o); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%+v: %v, want %q", c.o, err, c.want)
		}
	}
	// An edit takes the first image's size.
	res, err := p.Generate(GLMImageOptions{Prompt: r.EditPrompt, Images: r.images()[1:], Steps: 1})
	if err != nil {
		t.Fatal(err)
	}
	if res.Image.Dim(2) != 96 || res.Image.Dim(3) != 64 {
		t.Errorf("an edit of a 64 x 96 image is %v", res.Image.Shape())
	}
}

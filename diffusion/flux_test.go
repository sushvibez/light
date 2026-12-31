package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"image/png"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// The whole FluxPipeline on hf-internal-testing/tiny-flux-pipe (VAE swapped
// for a 32-group one; scripts/verify/ref_flux_pipe.py) against diffusers:
// CLIP / T5 token ids, T5 states, CLIP pooled, the sigma schedule and the
// final image after 2 Euler steps, on the CPU, WebGPU and Metal.
func TestFluxPipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/flux-tiny-pipe.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt       string    `json:"prompt"`
		Height       int       `json:"height"`
		Width        int       `json:"width"`
		Steps        int       `json:"steps"`
		MaxSeqLen    int       `json:"max_seq_len"`
		CLIPIDs      []int32   `json:"clip_ids"`
		T5IDs        []int64   `json:"t5_ids"`
		Latents      []float32 `json:"latents"`
		LatentsShape []int     `json:"latents_shape"`
		PromptEmbeds []float32 `json:"prompt_embeds"`
		Pooled       []float32 `json:"pooled"`
		Sigmas       []float32 `json:"sigmas"`
		Image        []float32 `json:"image"`
		I2IHeight    int       `json:"i2i_height"`
		I2IWidth     int       `json:"i2i_width"`
		I2ISteps     int       `json:"i2i_steps"`
		I2IStrength  float32   `json:"i2i_strength"`
		I2INoise     []float32 `json:"i2i_noise"`
		I2INoiseSh   []int     `json:"i2i_noise_shape"`
		I2IImage     []float32 `json:"i2i_image"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	maxDiff := func(t *testing.T, name string, x *tensor.Tensor, want []float32, tol float64) {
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
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	devs = devtest.AddMetal(devs)
	// Resident, and sequential with streamed transformer blocks (the
	// 12B path): same numbers either way.
	loads := map[string]FluxLoadOptions{"resident": {}, "streamed": {Sequential: true, StreamBlocks: true}}
	for _, dev := range devs {
		for name, lo := range loads {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				devtest.TraceFallbacks(t, dev)
				p, err := LoadFluxOpts(testfix.Path("testdata/flux-tiny-pipe"), dev, lo)
				if err != nil {
					t.Fatal(err)
				}
				if lo.Sequential && p.Transformer != nil {
					t.Fatal("sequential load kept the transformer resident")
				}
				if lo.Sequential {
					if err := p.loadEncoders(); err != nil {
						t.Fatal(err)
					}
				}
				if got := p.CLIPTok.Encode(ref.Prompt, p.CLIP.Cfg.MaxPosition); !slices.Equal(got, ref.CLIPIDs) {
					t.Errorf("CLIP ids\n got %v\nwant %v", got, ref.CLIPIDs)
				}
				if got, _ := p.t5IDs(ref.Prompt, ref.MaxSeqLen); !slices.Equal(got, ref.T5IDs) {
					t.Errorf("T5 ids\n got %v\nwant %v", got, ref.T5IDs)
				}
				lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
				if err != nil {
					t.Fatal(err)
				}
				res, err := p.Generate(FluxOptions{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height,
					Steps: ref.Steps, MaxSeqLen: ref.MaxSeqLen, Latents: lat})
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(res.Sigmas, ref.Sigmas) {
					t.Errorf("sigmas %v, want %v", res.Sigmas, ref.Sigmas)
				}
				maxDiff(t, "T5 states", res.PromptEmbeds, ref.PromptEmbeds, 1e-4)
				maxDiff(t, "CLIP pooled", res.Pooled, ref.Pooled, 1e-4)
				maxDiff(t, "image", res.Image, ref.Image, 1e-4)

				noise, err := tensor.New(ref.I2INoise, ref.I2INoiseSh, dev)
				if err != nil {
					t.Fatal(err)
				}
				res, err = p.Generate(FluxOptions{Prompt: ref.Prompt, Width: ref.I2IWidth, Height: ref.I2IHeight,
					Steps: ref.I2ISteps, MaxSeqLen: ref.MaxSeqLen, Noise: noise,
					Img2Img: Img2Img{Image: refPNG(t), Strength: ref.I2IStrength}})
				if err != nil {
					t.Fatal(err)
				}
				maxDiff(t, "img2img image", res.Image, ref.I2IImage, 1e-4)
			})
		}
	}
}

// refPNG is flux2-ref.png, the init / reference image of the pipeline tests.
func refPNG(t *testing.T) image.Image {
	t.Helper()
	f, err := os.Open("testdata/flux2-ref.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return img
}

// A PEFT LoRA on the tiny transformer (scripts/verify/ref_flux_lora.py:
// rank 2, alpha 3, every linear kind), at strength 0.7: diffusers folds
// alpha / rank into the scale and the file carries no alpha, so Light gets
// 0.7 · 3 / 2. Resident and streamed, CPU and CUDA.
func TestFluxPipelineTinyLoRA(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/flux-tiny-pipe.json")
	if err != nil {
		t.Fatal(err)
	}
	var base struct {
		Prompt       string    `json:"prompt"`
		Height       int       `json:"height"`
		Width        int       `json:"width"`
		Steps        int       `json:"steps"`
		MaxSeqLen    int       `json:"max_seq_len"`
		Latents      []float32 `json:"latents"`
		LatentsShape []int     `json:"latents_shape"`
	}
	if err := json.Unmarshal(raw, &base); err != nil {
		t.Fatal(err)
	}
	raw, err = os.ReadFile("testdata/flux-tiny-lora.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Strength float32   `json:"strength"`
		Alpha    float32   `json:"alpha"`
		Rank     float32   `json:"rank"`
		Image    []float32 `json:"image"`
		Modules  []string  `json:"modules"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	ad, err := models.LoadFluxLoRA("testdata/flux-tiny-lora.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if len(ad.Modules) != len(ref.Modules) || len(ad.Skipped) != 0 {
		t.Errorf("parsed %d modules (%d skipped), the file has %d", len(ad.Modules), len(ad.Skipped), len(ref.Modules))
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	lora := FluxLoRA{Path: "testdata/flux-tiny-lora.safetensors", Scale: ref.Strength * ref.Alpha / ref.Rank}
	loads := map[string]FluxLoadOptions{"resident": {Loras: []FluxLoRA{lora}}, "streamed": {Sequential: true, StreamBlocks: true, Loras: []FluxLoRA{lora}}}
	for _, dev := range devs {
		for name, lo := range loads {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				p, err := LoadFluxOpts(testfix.Path("testdata/flux-tiny-pipe"), dev, lo)
				if err != nil {
					t.Fatal(err)
				}
				lat, err := tensor.New(base.Latents, base.LatentsShape, dev)
				if err != nil {
					t.Fatal(err)
				}
				res, err := p.Generate(FluxOptions{Prompt: base.Prompt, Width: base.Width, Height: base.Height,
					Steps: base.Steps, MaxSeqLen: base.MaxSeqLen, Latents: lat})
				if err != nil {
					t.Fatal(err)
				}
				img, err := res.Image.To(device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				got := tensor.MustSlice[float32](img)
				md := 0.0
				for i := range got {
					md = math.Max(md, math.Abs(float64(got[i]-ref.Image[i])))
				}
				t.Logf("image with LoRA: max diff %.3g over %d values", md, len(got))
				if md > 1e-4 {
					t.Errorf("image differs by %.3g", md)
				}
			})
		}
	}
}

// The tiny transformer as a community-style FP8 single file (BFL layout,
// 2-D weights float8_e4m3fn, no scales; scripts/verify/make_flux_fp8.py)
// kept at 8 bits and widened per matmul matches diffusers running the
// widened weights. CPU and CUDA, resident and streamed.
func TestFluxPipelineTinyFP8(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/flux-tiny-pipe.json")
	if err != nil {
		t.Fatal(err)
	}
	var base struct {
		Prompt       string    `json:"prompt"`
		Height       int       `json:"height"`
		Width        int       `json:"width"`
		Steps        int       `json:"steps"`
		MaxSeqLen    int       `json:"max_seq_len"`
		Latents      []float32 `json:"latents"`
		LatentsShape []int     `json:"latents_shape"`
	}
	if err := json.Unmarshal(raw, &base); err != nil {
		t.Fatal(err)
	}
	raw, err = os.ReadFile("testdata/flux-tiny-fp8.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Image []float32 `json:"image"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	file := "testdata/flux-tiny-fp8.safetensors"
	comp := map[string]string{"transformer": file}
	loads := map[string]FluxLoadOptions{
		"resident": {KeepFP8: true, Components: comp},
		"streamed": {KeepFP8: true, Sequential: true, StreamBlocks: true, Components: comp},
		"widened":  {Components: comp}, // cast to F32 at load: the same numbers
	}
	for _, dev := range devs {
		for name, lo := range loads {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				p, err := LoadFluxOpts(testfix.Path("testdata/flux-tiny-pipe"), dev, lo)
				if err != nil {
					t.Fatal(err)
				}
				lat, err := tensor.New(base.Latents, base.LatentsShape, dev)
				if err != nil {
					t.Fatal(err)
				}
				res, err := p.Generate(FluxOptions{Prompt: base.Prompt, Width: base.Width, Height: base.Height,
					Steps: base.Steps, MaxSeqLen: base.MaxSeqLen, Latents: lat})
				if err != nil {
					t.Fatal(err)
				}
				if lo.KeepFP8 && !lo.Sequential {
					if w := p.Transformer.Double[0].Img.Q.W; w.DType() != dtype.F8E4M3 {
						t.Errorf("weights widened at load: %v", w.DType())
					}
				}
				img, err := res.Image.To(device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				got := tensor.MustSlice[float32](img)
				md := 0.0
				for i := range got {
					md = math.Max(md, math.Abs(float64(got[i]-ref.Image[i])))
				}
				t.Logf("FP8 image: max diff %.3g over %d values", md, len(got))
				if md > 1e-4 {
					t.Errorf("image differs by %.3g", md)
				}
			})
		}
	}
}

// FLUX.1 Fill (FluxFillPipeline) on a tiny pipeline (scripts/verify/
// ref_flux_fill.py: 2-channel 2x VAE, so the mask is pixel-shuffled 2 x 2,
// a guidance-embedding transformer over latents ⊕ masked-image latents ⊕
// mask) at guidance 30: the packed conditioning and the image at strength
// 1 and 0.6, on the CPU and WebGPU.
func TestFluxFillTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/flux-fill-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	type run struct {
		Strength   float32   `json:"strength"`
		Noise      []float32 `json:"noise"`
		NoiseShape []int     `json:"noise_shape"`
		Image      []float32 `json:"image"`
	}
	var ref struct {
		Prompt               string
		Width, Height, Steps int
		MaxSeqLen            int `json:"max_seq_len"`
		Guidance             float32
		Full                 run       `json:"full"`
		S06                  run       `json:"s06"`
		FillCond             []float32 `json:"fill_cond"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/flux-fill-mask.png")
	if err != nil {
		t.Fatal(err)
	}
	mask, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	base := testfix.Path("testdata/flux-tiny-pipe/")
	comps := map[string]string{"text_encoder": base + "text_encoder", "text_encoder_2": base + "text_encoder_2",
		"tokenizer": base + "tokenizer", "tokenizer_2": base + "tokenizer_2"}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	cmp := func(t *testing.T, name string, x *tensor.Tensor, want []float32) {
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
		if md > 1e-4 {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadFluxOpts(testfix.Path("testdata/flux-fill-tiny-pipe"), dev, FluxLoadOptions{Components: comps})
			if err != nil {
				t.Fatal(err)
			}
			c, err := p.fillCondition(refPNG(t), mask, ref.Width, ref.Height, 2, 24)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "fill conditioning", c, ref.FillCond)
			for _, r := range []run{ref.Full, ref.S06} {
				noise, err := tensor.New(r.Noise, r.NoiseShape, dev)
				if err != nil {
					t.Fatal(err)
				}
				res, err := p.Generate(FluxOptions{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height, Steps: ref.Steps,
					Guidance: ref.Guidance, MaxSeqLen: ref.MaxSeqLen, Noise: noise, Mask: mask,
					Img2Img: Img2Img{Image: refPNG(t), Strength: r.Strength}})
				if err != nil {
					t.Fatal(err)
				}
				cmp(t, fmt.Sprintf("fill image (strength %g)", r.Strength), res.Image, r.Image)
			}
		})
	}
}

// FLUX.1 ControlNet (FluxControlNetPipeline with an InstantX-style
// FluxControlNetModel; scripts/verify/ref_flux_controlnet.py: 2 double /
// 1 single ControlNet blocks spread over a 3 / 2-block transformer with
// guidance embeddings) at scale 0.7: the first step's residuals and the
// image, on the CPU and WebGPU.
func TestFluxControlNetTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/flux-cn-tiny.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt               string
		Width, Height, Steps int
		MaxSeqLen            int `json:"max_seq_len"`
		Guidance, Scale      float32
		Latents              []float32 `json:"latents"`
		LatentsShape         []int     `json:"latents_shape"`
		Image                []float32 `json:"image"`
		T0                   float32   `json:"t0"`
		Double, Single       [][]float32
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/flux-cn-control.png")
	if err != nil {
		t.Fatal(err)
	}
	ctl, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	cmp := func(t *testing.T, name string, x *tensor.Tensor, want []float32) {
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
		if md > 1e-4 {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadFluxOpts(testfix.Path("testdata/flux-tiny-pipe"), dev, FluxLoadOptions{Components: map[string]string{"transformer": testfix.Path("testdata/flux-cn-tiny/transformer")}})
			if err != nil {
				t.Fatal(err)
			}
			net, err := LoadFluxControlNet(testfix.Path("testdata/flux-cn-tiny/controlnet"), dev, false)
			if err != nil {
				t.Fatal(err)
			}
			noise, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			// The first step's residuals, through the pipeline's own inputs.
			o := FluxOptions{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height, Steps: ref.Steps, Guidance: ref.Guidance,
				MaxSeqLen: ref.MaxSeqLen, Noise: noise, Controls: []FluxControl{{Net: net, Image: ctl, Scale: ref.Scale}}}
			res, err := p.Generate(o)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "controlnet image", res.Image, ref.Image)
			z, err := imageLatents(p.VAE, ctl, ref.Width, ref.Height, dev)
			if err != nil {
				t.Fatal(err)
			}
			zp, err := packLatents(z)
			if err != nil {
				t.Fatal(err)
			}
			x, err := packLatents(noise)
			if err != nil {
				t.Fatal(err)
			}
			h, w := ref.Height/2, ref.Width/2
			imgIDs := make([]float32, h*w*3)
			for r := range h {
				for c := range w {
					imgIDs[(r*w+c)*3+1], imgIDs[(r*w+c)*3+2] = float32(r), float32(c)
				}
			}
			d, s, err := net.ControlNetForward(models.FluxInputs{Image: x, Text: res.PromptEmbeds, Pooled: res.Pooled,
				Timestep: []float32{ref.T0 / 1000}, Guidance: []float32{ref.Guidance}, ImgIDs: imgIDs,
				TxtIDs: make([]float32, ref.MaxSeqLen*3), Control: zp}, ref.Scale)
			if err != nil {
				t.Fatal(err)
			}
			if len(d) != len(ref.Double) || len(s) != len(ref.Single) {
				t.Fatalf("%d / %d residuals, want %d / %d", len(d), len(s), len(ref.Double), len(ref.Single))
			}
			for i := range d {
				cmp(t, fmt.Sprintf("double residual %d", i), d[i], ref.Double[i])
			}
			for i := range s {
				cmp(t, fmt.Sprintf("single residual %d", i), s[i], ref.Single[i])
			}
		})
	}
}

// A FLUX.1 IP-Adapter in XLabs' layout (scripts/verify/ref_flux_ip_adapter.py:
// 4 tokens, biased to_k_ip / to_v_ip on each of the 3 double blocks of
// flux-cn-tiny's transformer, the tiny CLIP vision encoder of
// models/testdata/ip-adapter-tiny) against FluxPipeline.load_ip_adapter:
// the image tokens (and a black image's), the image at IP scale 1, and at
// 0.7 under true CFG 3 with an empty negative prompt; afterwards the
// transformer runs without the adapter. CPU and WebGPU.
func TestFluxIPAdapterTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/flux-ip-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt               string
		Width, Height, Steps int
		MaxSeqLen            int `json:"max_seq_len"`
		Guidance             float32
		Latents              []float32 `json:"latents"`
		LatentsShape         []int     `json:"latents_shape"`
		Tokens               []float32 `json:"tokens"`
		NegTokens            []float32 `json:"neg_tokens"`
		Images               map[string][]float32
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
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
	img := refPNG(t)
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadFluxOpts(testfix.Path("testdata/flux-tiny-pipe"), dev, FluxLoadOptions{Components: map[string]string{"transformer": testfix.Path("testdata/flux-cn-tiny/transformer")}})
			if err != nil {
				t.Fatal(err)
			}
			ad, err := models.LoadIPAdapter("testdata/flux-ip-tiny.safetensors", "../models/testdata/ip-adapter-tiny/image_encoder", dev)
			if err != nil {
				t.Fatal(err)
			}
			tok, err := ad.EncodeTokens(img)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "tokens", tok, ref.Tokens, 1e-5)
			if tok, err = ad.EncodeTokens(image.NewGray(image.Rect(0, 0, ref.Width, ref.Height))); err != nil {
				t.Fatal(err)
			}
			cmp(t, "black image tokens", tok, ref.NegTokens, 1e-5)
			lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			for _, run := range []struct {
				name           string
				scale, trueCFG float32
			}{{"scale1", 1, 0}, {"scale07_truecfg3", 0.7, 3}} {
				res, err := p.Generate(FluxOptions{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height, Steps: ref.Steps,
					Guidance: ref.Guidance, MaxSeqLen: ref.MaxSeqLen, Noise: lat,
					IPAdapter: ad, IPImage: img, IPScale: run.scale, TrueCFG: run.trueCFG})
				if err != nil {
					t.Fatal(err)
				}
				cmp(t, "image "+run.name, res.Image, ref.Images[run.name], 1e-4)
			}
			if p.Transformer.HasIPAdapter() {
				t.Error("the adapter stayed attached after Generate")
			}
		})
	}
}

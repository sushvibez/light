package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// FLUX.2 LoRAs in each layout (scripts/verify/ref_flux2_lora.py: diffusers /
// PEFT with alpha metadata, ai-toolkit / ComfyUI BFL names, kohya with
// alpha) on the tiny klein pipeline against diffusers' load_lora_weights +
// fuse_lora at strength 0.7; also PEFT on 16-bit storage (and Mixed16) and
// on a kept-FP8 transformer against diffusers on the rounded weights,
// streamed blocks, two adapters stacked, and strength 0 = the base model.
// CPU and WebGPU.
func TestFlux2PipelineTinyLoRA(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/flux2-tiny-lora.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt       string    `json:"prompt"`
		Height       int       `json:"height"`
		Width        int       `json:"width"`
		Steps        int       `json:"steps"`
		MaxSeqLen    int       `json:"max_seq_len"`
		Layers       []int     `json:"layers"`
		Guidance     float32   `json:"guidance"`
		Strength     float32   `json:"strength"`
		Latents      []float32 `json:"latents"`
		LatentsShape []int     `json:"latents_shape"`
		PEFTModules  int       `json:"peft_modules"`
		Base         []float32 `json:"base"`
		PEFT         []float32 `json:"peft"`
		BFL          []float32 `json:"bfl"`
		Kohya        []float32 `json:"kohya"`
		PEFTBF16     []float32 `json:"peft_bf16"`
		PEFTFP8      []float32 `json:"peft_fp8"`
		Stack        []float32 `json:"stack"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	const dir = "testdata/flux2-tiny-lora/"
	ad, err := models.LoadFlux2LoRA(dir + "peft.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if len(ad.Modules) != ref.PEFTModules || len(ad.Skipped) != 0 {
		t.Errorf("parsed %d modules (%d skipped), the file has %d", len(ad.Modules), len(ad.Skipped), ref.PEFTModules)
	}
	if a := ad.Modules["proj_out"].Alpha; a != 5 {
		t.Errorf("proj_out alpha %v, want 5 (alpha_pattern)", a)
	}
	if a := ad.Modules["x_embedder"].Alpha; a != 3 {
		t.Errorf("x_embedder alpha %v, want 3 (lora_alpha)", a)
	}

	lora := func(f string, s float32) []FluxLoRA { return []FluxLoRA{{Path: dir + f, Scale: s}} }
	fp8 := map[string]string{"transformer": dir + "transformer-fp8"}
	cases := []struct {
		name string
		o    Flux2LoadOptions
		want []float32
	}{
		{"peft", Flux2LoadOptions{Loras: lora("peft.safetensors", ref.Strength)}, ref.PEFT},
		{"bfl", Flux2LoadOptions{Loras: lora("bfl.safetensors", ref.Strength)}, ref.BFL},
		{"kohya", Flux2LoadOptions{Loras: lora("kohya.safetensors", ref.Strength)}, ref.Kohya},
		{"strength0", Flux2LoadOptions{Loras: lora("peft.safetensors", 0)}, ref.Base},
		{"stack", Flux2LoadOptions{Loras: append(lora("peft.safetensors", 0.7), lora("kohya.safetensors", 0.5)...)}, ref.Stack},
		{"peft/streamed", Flux2LoadOptions{Sequential: true, StreamBlocks: true, Loras: lora("peft.safetensors", ref.Strength)}, ref.PEFT},
		{"peft/storage16", Flux2LoadOptions{Storage16: true, Loras: lora("peft.safetensors", ref.Strength)}, ref.PEFTBF16},
		{"peft/mixed16", Flux2LoadOptions{Storage16: true, Mixed16: true, Loras: lora("peft.safetensors", ref.Strength)}, ref.PEFTBF16},
		{"peft/fp8", Flux2LoadOptions{KeepFP8: true, Components: fp8, Loras: lora("peft.safetensors", ref.Strength)}, ref.PEFTFP8},
		{"peft/fp8-streamed", Flux2LoadOptions{KeepFP8: true, StreamBlocks: true, Components: fp8, Loras: lora("peft.safetensors", ref.Strength)}, ref.PEFTFP8},
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		for _, c := range cases {
			t.Run(dev.String()+"/"+c.name, func(t *testing.T) {
				o := c.o
				o.TokenizerJSON = tj
				p, err := LoadFlux2(testfix.Path("testdata/flux2-tiny-pipe"), dev, o)
				if err != nil {
					t.Fatal(err)
				}
				if o.KeepFP8 && p.Transformer.XEmbed.W.DType() != dtype.F8E4M3 {
					t.Errorf("FP8 transformer stored as %v", p.Transformer.XEmbed.W.DType())
				}
				lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
				if err != nil {
					t.Fatal(err)
				}
				res, err := p.Generate(Flux2Options{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height, Steps: ref.Steps,
					Guidance: ref.Guidance, MaxSeqLen: ref.MaxSeqLen, Layers: ref.Layers, Latents: lat})
				if err != nil {
					t.Fatal(err)
				}
				img, err := res.Image.To(device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				got := tensor.MustSlice[float32](img)
				if len(got) != len(c.want) {
					t.Fatalf("%d values, want %d", len(got), len(c.want))
				}
				md, mb := 0.0, 0.0
				for i := range got {
					md = math.Max(md, math.Abs(float64(got[i]-c.want[i])))
					mb = math.Max(mb, math.Abs(float64(got[i]-ref.Base[i])))
				}
				t.Logf("image: max diff %.3g vs diffusers (%.3g from the base model) over %d values", md, mb, len(got))
				if md > 2e-5 {
					t.Errorf("image differs by %.3g", md)
				}
			})
		}
	}
}

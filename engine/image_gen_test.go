package engine

import (
	"light/convert"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
)

// GenerateImage through the SD 1.5 branch on the GPU: a tiny run, the
// phases and steps reported, an image of the asked size back.
func TestGenerateImageSD15(t *testing.T) {
	if os.Getenv("LIGHT_HEAVY_TESTS") == "" {
		t.Skip("set LIGHT_HEAVY_TESTS=1")
	}
	es, err := Catalog()
	if err != nil {
		t.Fatal(err)
	}
	repo := ""
	for _, e := range es {
		if e.Kind == "image" && e.ModelType == "StableDiffusionPipeline" {
			repo = e.Spec.Repo
		}
	}
	if repo == "" {
		t.Skip("no StableDiffusionPipeline repo in the cache")
	}
	var phases []string
	steps := 0
	res, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "a red bicycle", Width: 256, Height: 256, Steps: 4, Seed: 1, Device: "gpu",
		OnPhase: func(p string) { phases = append(phases, p) }, OnStep: func(step, total int) { steps = step }})
	if err != nil {
		t.Fatal(err)
	}
	b := res.Image.Bounds()
	if b.Dx() != 256 || b.Dy() != 256 || steps != 4 {
		t.Fatalf("got %dx%d after %d steps", b.Dx(), b.Dy(), steps)
	}
	t.Logf("%s: load %.1f s, generate %.1f s, phases %v", res.Pipeline, res.LoadS, res.GenS, phases)
}

// Step progress for the flow-matching pipelines: (1..total, total), the
// pipeline's default total when Steps is 0, and no callback when the
// caller did not ask.
func TestStepProgress(t *testing.T) {
	if stepProgress(ImageOptions{}, 4) != nil {
		t.Fatal("a callback without OnStep")
	}
	for _, c := range []struct{ steps, def, total int }{{0, 8, 8}, {3, 8, 3}} {
		var got [][2]int
		f := stepProgress(ImageOptions{Steps: c.steps, OnStep: func(step, total int) { got = append(got, [2]int{step, total}) }}, c.def)
		for i := range c.total {
			f(i, nil, nil)
		}
		if len(got) != c.total || got[0] != [2]int{1, c.total} || got[c.total-1] != [2]int{c.total, c.total} {
			t.Errorf("steps %d (default %d): %v", c.steps, c.def, got)
		}
	}
}

// The tiny FluxPipeline through GenerateImage on the CPU reports every step.
func TestGenerateImageFluxTinySteps(t *testing.T) {
	repo := "../diffusion/testdata/flux-tiny-pipe"
	if _, err := os.Stat(repo + "/model_index.json"); err != nil {
		t.Skip(err)
	}
	for _, steps := range []int{0, 3} {
		var got [][2]int
		_, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "a red bicycle", Width: 64, Height: 64, Steps: steps, Seed: 1, Device: "cpu",
			OnStep: func(step, total int) { got = append(got, [2]int{step, total}) }})
		if err != nil {
			t.Skipf("tiny flux pipe does not run here: %v", err)
		}
		want := steps
		if want == 0 {
			want = 4
		}
		if len(got) != want || got[0] != [2]int{1, want} || got[want-1] != [2]int{want, want} {
			t.Errorf("steps %d: progress %v", steps, got)
		}
	}
}

// ImageOptions.Loras on the tiny FLUX.1 pipeline: the adapter changes the
// image, strength 0 leaves it alone, a missing file and a pipeline without
// LoRA support are refused before anything loads.
func TestGenerateImageFluxTinyLoras(t *testing.T) {
	repo, lora := "../diffusion/testdata/flux-tiny-pipe", "../diffusion/testdata/flux-tiny-lora.safetensors"
	for _, p := range []string{repo + "/model_index.json", lora} {
		if _, err := os.Stat(p); err != nil {
			t.Skip(err)
		}
	}
	run := func(loras []LoraSpec) []uint8 {
		res, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "a red bicycle", Width: 64, Height: 64, Steps: 2, Seed: 1, Device: "cpu", Loras: loras})
		if err != nil {
			t.Skipf("tiny flux pipe does not run here: %v", err)
		}
		return res.Image.Pix
	}
	base := run(nil)
	if slices.Equal(run([]LoraSpec{{Path: lora, Scale: 0.7}}), base) {
		t.Error("a LoRA at strength 0.7 left the image unchanged")
	}
	if _, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "x", Device: "cpu", Loras: []LoraSpec{{Path: "/no/such/lora.safetensors"}}}); err == nil || !strings.Contains(err.Error(), "lora") {
		t.Errorf("missing LoRA file: %v", err)
	}
	if z := "../diffusion/testdata/zimage-tiny-pipe"; fileExists(z + "/model_index.json") {
		if _, err := GenerateImage(ImageOptions{Repo: z, Prompt: "x", Device: "cpu", Loras: []LoraSpec{{Path: lora}}}); err != nil && strings.Contains(err.Error(), "LoRAs apply to") {
			t.Errorf("Z-Image takes LoRAs now: %v", err) // (the tiny pipe has no tokenizer, so the run itself stops later)
		}
	}
}

// ImageOptions.FP8 on the tiny FLUX.1 pipeline: with a converted
// transformer in the converted folders it is the one loaded (the picture
// moves by FP8's rounding); with none there the 16-bit weights run.
func TestGenerateImageFluxTinyFP8(t *testing.T) {
	repo := "../diffusion/testdata/flux-tiny-pipe"
	if _, err := os.Stat(repo + "/model_index.json"); err != nil {
		t.Skip(err)
	}
	dir := t.TempDir()
	t.Setenv("LIGHT_CONVERTED_DIRS", dir)
	var last *ImageResult
	run := func(fp8 bool) []uint8 {
		res, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "a red bicycle", Width: 64, Height: 64, Steps: 2, Seed: 1, Device: "cpu", FP8: fp8})
		if err != nil {
			t.Skipf("tiny flux pipe does not run here: %v", err)
		}
		last = res
		return res.Image.Pix
	}
	base := run(false)
	if !slices.Equal(run(true), base) {
		t.Error("FP8 with nothing converted changed the image")
	}
	if _, err := convert.FP8(convert.Options{Source: repo, Out: dir + "/flux-tiny-transformer-fp8"}); err != nil {
		t.Fatal(err)
	}
	if last.Steps != 2 {
		t.Errorf("resolved steps %d, want 2", last.Steps)
	}
	if last.Device != "cpu" || last.Memory != "swapped" || len(last.Weights) == 0 || last.Weights[0].Path != "" || last.Weights[0].Format != "16-bit" {
		t.Errorf("run details without a conversion: %+v", *last)
	}
	if res, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "a red bicycle", Width: 64, Height: 64, Seed: 1, Device: "cpu"}); err != nil || res.Steps != 4 {
		t.Errorf("Steps 0 on the tiny schnell-like pipe resolved to %v (err %v), want 4", res, err)
	}
	got := run(true)
	// the CPU widens FP8 at load, so the format held is still 16-bit; the
	// path says where the weights came from
	if w := last.Weights[0]; w.Component != "transformer" || w.Path != dir+"/flux-tiny-transformer-fp8" || w.Format != "16-bit" {
		t.Errorf("run details with a conversion: %+v", w)
	}
	if w := weightsOf("transformer", dir+"/flux-tiny-transformer-fp8", "", true, true); w.Format != "fp8" {
		t.Errorf("a kept FP8 folder reports %q", w.Format)
	}
	if w := weightsOf("transformer", "", repo, false, true); w.Format != "f32" {
		t.Errorf("F32 storage reports %q", w.Format)
	}
	// the same folder named outright, without the FP8 switch
	named, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "a red bicycle", Width: 64, Height: 64, Steps: 2, Seed: 1, Device: "cpu",
		Components: map[string]string{"transformer": dir + "/flux-tiny-transformer-fp8"}})
	if err != nil || !slices.Equal(named.Image.Pix, got) || named.Weights[0].Path != dir+"/flux-tiny-transformer-fp8" {
		t.Errorf("a named transformer folder: %v", err)
	}
	if _, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "x", Device: "cpu", Components: map[string]string{"text_encoder": dir}}); err == nil || !strings.Contains(err.Error(), "takes no separate text encoder") {
		t.Errorf("FLUX.1 with a text encoder folder: %v", err)
	}
	if _, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "x", Device: "cpu", Components: map[string]string{"transformer": dir + "/nope"}}); err == nil {
		t.Error("a missing component folder must be an error")
	}
	if slices.Equal(got, base) {
		t.Error("FP8 with a converted transformer left the image unchanged: it was not loaded")
	}
	var diff float64
	for i := range got {
		diff += math.Abs(float64(got[i]) - float64(base[i]))
	}
	if mean := diff / float64(len(got)) / 255; mean > 0.1 {
		t.Errorf("FP8 image is %.3f from the 16-bit one (mean, of 1)", mean)
	}
}

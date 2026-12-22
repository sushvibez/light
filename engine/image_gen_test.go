package engine

import (
	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"image"
	"math"
	"os"
	"path/filepath"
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
	repo := testfix.Path("../diffusion/testdata/flux-tiny-pipe")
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
	repo, lora := testfix.Path("../diffusion/testdata/flux-tiny-pipe"), "../diffusion/testdata/flux-tiny-lora.safetensors"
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
	if z := testfix.Path("../diffusion/testdata/zimage-tiny-pipe"); fileExists(z + "/model_index.json") {
		if _, err := GenerateImage(ImageOptions{Repo: z, Prompt: "x", Device: "cpu", Loras: []LoraSpec{{Path: lora}}}); err != nil && strings.Contains(err.Error(), "LoRAs apply to") {
			t.Errorf("Z-Image takes LoRAs now: %v", err) // (the tiny pipe has no tokenizer, so the run itself stops later)
		}
	}
}

// ImageOptions.FP8 on the tiny FLUX.1 pipeline: with a converted
// transformer in the converted folders it is the one loaded (the picture
// moves by FP8's rounding); with none there the 16-bit weights run.
func TestGenerateImageFluxTinyFP8(t *testing.T) {
	repo := testfix.Path("../diffusion/testdata/flux-tiny-pipe")
	if _, err := os.Stat(repo + "/model_index.json"); err != nil {
		t.Skip(err)
	}
	dir := testtmp.Dir(t)
	t.Setenv("LIGHT_CONVERTED_DIRS", dir)
	fp8Dir := filepath.Join(dir, "flux-tiny-transformer-fp8")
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
	if _, err := convert.FP8(convert.Options{Source: repo, Out: fp8Dir}); err != nil {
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
	if w := last.Weights[0]; w.Component != "transformer" || w.Path != fp8Dir || w.Format != "16-bit" {
		t.Errorf("run details with a conversion: %+v", w)
	}
	if w := weightsOf("transformer", fp8Dir, "", true, true); w.Format != "fp8" {
		t.Errorf("a kept FP8 folder reports %q", w.Format)
	}
	if w := weightsOf("transformer", "", repo, false, true); w.Format != "f32" {
		t.Errorf("F32 storage reports %q", w.Format)
	}
	// the same folder named outright, without the FP8 switch
	named, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "a red bicycle", Width: 64, Height: 64, Steps: 2, Seed: 1, Device: "cpu",
		Components: map[string]string{"transformer": fp8Dir}})
	if err != nil || !slices.Equal(named.Image.Pix, got) || named.Weights[0].Path != fp8Dir {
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

// The tiny Krea2Pipeline through GenerateImage: its own defaults (8 steps),
// step progress, the seed, the negative prompt under guidance, the
// converted FP8 components, a LoRA; a reference image is refused.
func TestGenerateImageKrea2Tiny(t *testing.T) {
	testfix.Need(t)
	repo := testfix.Path("../diffusion/testdata/krea2-tiny/pipe")
	dir := testtmp.Dir(t)
	t.Setenv("LIGHT_CONVERTED_DIRS", dir)
	run := func(o ImageOptions) *ImageResult {
		t.Helper()
		o.Repo, o.Prompt, o.Width, o.Height, o.Device = repo, "a red cube on a blue table", 64, 48, "cpu"
		res, err := GenerateImage(o)
		if err != nil {
			t.Fatal(err)
		}
		if b := res.Image.Bounds(); b.Dx() != 64 || b.Dy() != 48 {
			t.Fatalf("size %v", b)
		}
		return res
	}
	last := [2]int{}
	base := run(ImageOptions{OnStep: func(step, total int) { last = [2]int{step, total} }})
	if base.Pipeline != "Krea2Pipeline" || base.Steps != 8 || last != [2]int{8, 8} || base.Memory != "swapped" {
		t.Errorf("%s, %d steps, last %v, memory %s", base.Pipeline, base.Steps, last, base.Memory)
	}
	if !slices.Equal(run(ImageOptions{}).Image.Pix, base.Image.Pix) {
		t.Error("the same seed gave another image")
	}
	if slices.Equal(run(ImageOptions{Seed: 1}).Image.Pix, base.Image.Pix) {
		t.Error("seed 1 gave seed 0's image")
	}
	if !slices.Equal(run(ImageOptions{Negative: "blurry"}).Image.Pix, base.Image.Pix) {
		t.Error("the negative prompt acts without guidance")
	}
	if a, b := run(ImageOptions{Guidance: 3}), run(ImageOptions{Guidance: 3, Negative: "blurry"}); slices.Equal(a.Image.Pix, b.Image.Pix) || slices.Equal(a.Image.Pix, base.Image.Pix) {
		t.Error("guidance or the negative prompt changes nothing")
	}
	if slices.Equal(run(ImageOptions{Loras: []LoraSpec{{Path: testfix.Path("../diffusion/testdata/krea2-tiny/lora.orig.safetensors")}}}).Image.Pix, base.Image.Pix) {
		t.Error("the LoRA changes nothing")
	}
	for _, c := range []string{convert.Transformer, convert.TextEncoder} {
		if _, err := convert.FP8(convert.Options{Source: repo, Component: c, Out: filepath.Join(dir, c)}); err != nil {
			t.Fatal(err)
		}
	}
	fp8 := run(ImageOptions{FP8: true})
	if len(fp8.Weights) != 2 || fp8.Weights[0].Format != "fp8" || fp8.Weights[1].Format != "fp8" || fp8.Weights[0].Path != filepath.Join(dir, convert.Transformer) {
		t.Errorf("weights %+v", fp8.Weights)
	}
	if slices.Equal(fp8.Image.Pix, base.Image.Pix) {
		t.Error("the FP8 weights were not used")
	}
	if _, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "x", Device: "cpu", Refs: []image.Image{base.Image}}); err == nil || !strings.Contains(err.Error(), "reference") {
		t.Errorf("a reference image: %v", err)
	}
}

// The tiny QwenImage21Pipeline through GenerateImage: its defaults, true
// guidance, the converted FP8 components and a transformer that replaces the
// repo's.
func TestGenerateImageQwenImage21Tiny(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("Qwen/Qwen-Image-2.1", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	raw, err := os.ReadFile(tj)
	if err != nil {
		t.Fatal(err)
	}
	repo, dir := filepath.Join(testtmp.Dir(t), "pipe"), testtmp.Dir(t)
	if err := os.CopyFS(repo, os.DirFS(testfix.Path("../diffusion/testdata/qwenimage21-tiny-pipe"))); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(repo, "processor"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "processor", "tokenizer.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LIGHT_CONVERTED_DIRS", dir)
	run := func(o ImageOptions) *ImageResult {
		t.Helper()
		o.Repo, o.Prompt, o.Width, o.Height, o.Device = repo, "a red cube on a blue table", 64, 64, "cpu"
		if o.Steps == 0 {
			o.Steps = 2
		}
		res, err := GenerateImage(o)
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	base := run(ImageOptions{})
	if base.Pipeline != "QwenImage21Pipeline" || base.Steps != 2 || len(base.Weights) != 2 || base.Weights[0].Format != "16-bit" {
		t.Errorf("%+v", base)
	}
	if slices.Equal(run(ImageOptions{Guidance: 3, Negative: "blurry"}).Image.Pix, base.Image.Pix) {
		t.Error("guidance 3 changes nothing")
	}
	if slices.Equal(run(ImageOptions{NoShiftTerminal: true}).Image.Pix, base.Image.Pix) {
		t.Error("the schedule without its terminal stretch changes nothing")
	}
	img := []image.Image{image.NewNRGBA(image.Rect(0, 0, 64, 64))}
	init := run(ImageOptions{Refs: img, Strength: 0.5})
	edit := run(ImageOptions{Refs: img})
	if slices.Equal(init.Image.Pix, base.Image.Pix) || slices.Equal(edit.Image.Pix, base.Image.Pix) || slices.Equal(edit.Image.Pix, init.Image.Pix) {
		t.Error("an init image and a reference image do not act as such")
	}
	if _, err := GenerateImage(ImageOptions{Repo: testfix.Path("../diffusion/testdata/krea2-tiny/pipe"), Prompt: "x", Device: "cpu", NoShiftTerminal: true}); err == nil {
		t.Error("Krea 2 took NoShiftTerminal")
	}
	for _, c := range []string{convert.Transformer, convert.TextEncoder} {
		if _, err := convert.FP8(convert.Options{Source: repo, Component: c, Out: filepath.Join(dir, c)}); err != nil {
			t.Fatal(err)
		}
	}
	fp8 := run(ImageOptions{FP8: true})
	if len(fp8.Weights) != 2 || fp8.Weights[0].Format != "fp8" || fp8.Weights[1].Format != "fp8" || fp8.Weights[0].Path != filepath.Join(dir, convert.Transformer) {
		t.Errorf("weights %+v", fp8.Weights)
	}
	if slices.Equal(fp8.Image.Pix, base.Image.Pix) {
		t.Error("the FP8 weights were not used")
	}
	own := run(ImageOptions{Components: map[string]string{"transformer": filepath.Join(dir, convert.Transformer), "text_encoder": filepath.Join(dir, convert.TextEncoder)}})
	if !slices.Equal(own.Image.Pix, fp8.Image.Pix) {
		t.Error("the components named give another image than FP8")
	}
}

// The tiny MiniMax-H3-Image through GenerateImage: 6 steps, generated at the
// model's 2048 x 2048 pixels and resized to the size asked for.
func TestGenerateImageMiniMaxH3Tiny(t *testing.T) {
	testfix.Need(t)
	repo := testfix.Path("../diffusion/testdata/minimax-h3-image-tiny/pipe")
	last := [2]int{}
	res, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "a red cube", Width: 96, Height: 64, Device: "cpu",
		OnStep: func(step, total int) { last = [2]int{step, total} }})
	if err != nil {
		t.Fatal(err)
	}
	if b := res.Image.Bounds(); b.Dx() != 96 || b.Dy() != 64 || res.Steps != 6 || last != [2]int{6, 6} || res.Pipeline != "MiniMaxH3ImagePipeline" {
		t.Errorf("%v, %d steps, last %v, %s", res.Image.Bounds(), res.Steps, last, res.Pipeline)
	}
	if _, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "x", Device: "cpu", Guidance: 2}); err == nil {
		t.Error("guidance was accepted")
	}
}

// The tiny Ming-Image through GenerateImage: no model_index.json, generated
// at one of the model's sizes and resized; the catalog lists it.
func TestGenerateImageMingTiny(t *testing.T) {
	testfix.Need(t)
	repo := testfix.Path("../diffusion/testdata/ming-image-tiny/repo")
	last := [2]int{}
	res, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "a red cube", Width: 96, Height: 64, Steps: 2, Device: "cpu",
		OnStep: func(step, total int) { last = [2]int{step, total} }})
	if err != nil {
		t.Fatal(err)
	}
	if b := res.Image.Bounds(); b.Dx() != 96 || b.Dy() != 64 || res.Steps != 2 || last != [2]int{2, 2} || res.Pipeline != diffusion.MingImageClass || res.Memory != "streamed" {
		t.Errorf("%v, %d steps, last %v, %s, %s", b, res.Steps, last, res.Pipeline, res.Memory)
	}
	if _, err := GenerateImage(ImageOptions{Repo: repo, Prompt: "x", Device: "cpu", Negative: "y"}); err == nil {
		t.Error("a negative prompt was accepted")
	}
	root := testtmp.Dir(t)
	if err := os.CopyFS(filepath.Join(root, "models--org--ming", "snapshots", "0"), os.DirFS(repo)); err != nil {
		t.Fatal(err)
	}
	if e, ok := imageEntry(root, "models--org--ming", "org/ming"); !ok || e.ModelType != diffusion.MingImageClass || e.Kind != "image" {
		t.Errorf("catalog: %+v, %v", e, ok)
	}
}

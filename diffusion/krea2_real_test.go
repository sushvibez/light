package diffusion

import (
	"testing"

	"light/tensor"
)

// TestKrea2RealMatchesDiffusers replays scripts/verify/ref_krea2_real.py
// (diffusers' Krea2Pipeline on krea/Krea-2-Turbo, BF16 on CUDA) with Light
// on CUDA at BF16, from the reference's noise: the template's ids, the
// selected text states of the real tokens, the packed latents after every
// step, the image, time per step and peak memory (image_real_check_test.go).
// With LIGHT_REAL_VRAM_GB the transformer (26 GB at BF16) streams its
// blocks, as light does on a small card.
//
//	LIGHT_KREA2_REF=<out>/krea2 [LIGHT_KREA2_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestKrea2RealMatchesDiffusers -v -timeout 60m
func TestKrea2RealMatchesDiffusers(t *testing.T) {
	r := newImageReal(t, "krea2", "LIGHT_KREA2_REF", "LIGHT_KREA2_PIPE")
	o := Krea2LoadOptions{Storage16: true, Sequential: true, StreamBlocks: r.lowMem}
	if comp, ok := realComponents(); ok {
		o.Components, o.KeepFP8 = comp, true
	}
	p, err := LoadKrea2(r.repo, r.dev, o)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	res, err := p.Generate(Krea2Options{Prompt: r.meta.Prompt, Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
		Guidance: float32(r.meta.Guidance), Latents: r.Noise("noise"), OnStep: func(i int, x, _ *tensor.Tensor) { r.Step(i, x) }})
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.CompareIDs(res.IDs)
	r.Compare("text states", res.PromptStates, "prompt_embeds", realTolEmbeds)
	r.CompareSteps()
	r.Compare("image", res.Image, "image", realTolImage)
	r.Finish(res.Image)
}

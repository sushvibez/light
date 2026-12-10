package diffusion

import (
	"testing"

	"light/tensor"
)

// TestIdeogram4RealMatchesDiffusers replays scripts/verify/ref_ideogram4_real.py
// (diffusers' Ideogram4Pipeline on ideogram-ai/ideogram-4-fp8, BF16 on CUDA)
// with Light on CUDA at BF16 with the FP8 weights kept, from the
// reference's noise: the chat-formatted prompt's ids, the text features of
// the real tokens, the latents after every step, the image, time per step
// and peak memory (image_real_check_test.go). The text encoder and the two
// transformers load in turn; with LIGHT_REAL_VRAM_GB the transformers
// (9.3 GB each in FP8) stream their blocks, as light does on a 16 GB card.
//
//	LIGHT_IDEOGRAM4_REF=<out>/ideogram4 [LIGHT_IDEOGRAM4_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestIdeogram4RealMatchesDiffusers -v -timeout 120m
func TestIdeogram4RealMatchesDiffusers(t *testing.T) {
	r := newImageReal(t, "ideogram4", "LIGHT_IDEOGRAM4_REF", "LIGHT_IDEOGRAM4_PIPE")
	o := Ideogram4LoadOptions{Storage16: true, KeepFP8: true, Sequential: true, StreamBlocks: r.lowMem}
	if comp, ok := realComponents(); ok {
		o.Components = comp
	}
	p, err := LoadIdeogram4(r.repo, r.dev, o)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	res, err := p.Generate(Ideogram4Options{Prompt: r.meta.Prompt, Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
		Latents: r.Noise("noise"), OnStep: func(i int, x, _ *tensor.Tensor) { r.Step(i, x) }})
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.CompareIDs(res.IDs)
	r.Compare("text features", res.TextFeatures, "prompt_embeds", realTolEmbeds)
	r.CompareSteps()
	r.Compare("image", res.Image, "image", realTolImage)
	r.Finish(res.Image)
}

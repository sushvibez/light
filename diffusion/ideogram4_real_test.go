package diffusion

import (
	"testing"

	"github.com/sushvibez/light/tensor"
)

// TestIdeogram4RealMatchesDiffusers replays scripts/verify/ref_ideogram4_real.py
// (diffusers' Ideogram4Pipeline on ideogram-ai/ideogram-4-fp8, BF16 on CUDA)
// with Light on CUDA at BF16 with the FP8 weights kept, from the
// reference's noise: the chat-formatted prompt's ids, the text features of
// the real tokens, the latents after every step, the image, time per step
// and peak memory (image_real_check_test.go); with LIGHT_REAL_TEACHER=1 the
// cond-forced and teacher-forced passes too. The text encoder and the two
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
	r.Precision("f32", "mixed16")
	gen := func(onStep func(int, *tensor.Tensor, *tensor.Tensor)) (*Ideogram4Result, error) {
		return p.Generate(Ideogram4Options{Prompt: r.meta.Prompt, Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
			Latents: r.Noise("noise"), OnStep: onStep})
	}
	res, err := gen(func(i int, x, _ *tensor.Tensor) { r.Step(i, x) })
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.CompareIDs(res.IDs)
	r.CompareCond("text features", res.TextFeatures, "prompt_embeds")
	r.CompareSteps()
	r.CompareInfo("image", res.Image, "image", realTolImage)
	if r.Teacher() {
		// The unconditional transformer takes no text: the features are all the conditioning.
		cond := map[string]*tensor.Tensor{"features": r.RefLike("prompt_embeds", res.TextFeatures)}
		r.Teach(cond, nil, "image", "", func(tf *teacherForcing, onStep func(int, *tensor.Tensor, *tensor.Tensor)) (*tensor.Tensor, *tensor.Tensor, error) {
			p.teach = tf
			defer func() { p.teach = nil }()
			res, err := gen(onStep)
			if err != nil {
				return nil, nil, err
			}
			return res.Image, nil, nil
		})
	}
	r.Finish(res.Image)
}

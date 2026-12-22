package diffusion

import (
	"testing"

	"github.com/sushvibez/light/tensor"
)

// TestFlux3RealMatchesDiffusers replays scripts/verify/ref_flux3_real.py
// (diffusers' Flux3DistilledModularPipeline on
// black-forest-labs/flux-3-image-klein without the prompt upsampler, BF16 on
// CUDA, the VAE at F32) with Light on CUDA at BF16 (Mixed16), from the
// reference's noise: the prompt ids, the stacked Qwen3-VL states, the
// latents after every step, the image, time per step and peak memory
// (image_real_check_test.go).
//
//	LIGHT_FLUX3_REF=<out>/flux3 [LIGHT_FLUX3_PIPE=<folder or repo>] [LIGHT_REAL_TEACHER=1] \
//	  go test ./diffusion -run TestFlux3RealMatchesDiffusers -v -timeout 60m
func TestFlux3RealMatchesDiffusers(t *testing.T) {
	r := newImageReal(t, "flux3", "LIGHT_FLUX3_REF", "LIGHT_FLUX3_PIPE")
	o := Flux3LoadOptions{Storage16: true, Mixed16: true, Sequential: true}
	if comp, ok := realComponents(); ok {
		o.Components, o.KeepFP8 = comp, true
	}
	p, err := LoadFlux3(r.repo, r.dev, o)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	r.Precision("f32", "mixed16")
	gen := func(onStep func(int, *tensor.Tensor, *tensor.Tensor)) (*Flux3Result, error) {
		return p.Generate(Flux3Options{Prompt: r.meta.Prompt, Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
			Latents: r.Noise("noise"), OnStep: onStep})
	}
	res, err := gen(func(i int, x, _ *tensor.Tensor) { r.Step(i, x) })
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.CompareIDs(res.IDs)
	r.CompareCond("prompt embeddings", res.PromptEmbeds, "prompt_embeds")
	r.CompareSteps()
	r.CompareInfo("image", res.Image, "image", realTolImage)
	if r.Teacher() {
		cond := map[string]*tensor.Tensor{"embeds": r.RefLike("prompt_embeds", res.PromptEmbeds)}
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

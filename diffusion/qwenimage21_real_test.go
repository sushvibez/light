package diffusion

import (
	"testing"

	"github.com/sushvibez/light/tensor"
)

// TestQwenImage21RealMatchesDiffusers replays scripts/verify/ref_qwenimage21_real.py
// (diffusers' QwenImage21Pipeline on Qwen/Qwen-Image-2.1, BF16 on CUDA) with
// Light on CUDA at BF16 (Mixed16), from the reference's noise: the templated
// ids, the prompt embeddings, the latents after every step, the RGBA image,
// time per step and peak memory (image_real_check_test.go). The same test
// replays a Qwen/Qwen-Image-2.1-Turbo reference (the script's second
// argument; 8 steps, its sample_sigmas), and with ref_vf32.safetensors holds
// each teacher-forced step to the F32 yardstick.
//
//	LIGHT_QWENIMAGE21_REF=<out>/qwenimage21 [LIGHT_QWENIMAGE21_PIPE=<folder or repo>] [LIGHT_REAL_TEACHER=1] \
//	  go test ./diffusion -run TestQwenImage21RealMatchesDiffusers -v -timeout 60m
func TestQwenImage21RealMatchesDiffusers(t *testing.T) {
	r := newImageReal(t, "qwenimage21", "LIGHT_QWENIMAGE21_REF", "LIGHT_QWENIMAGE21_PIPE")
	// The text encoder (17 GB at BF16) streams its layers by itself when it
	// does not fit beside nothing.
	o := QwenImage21LoadOptions{Storage16: true, Mixed16: true, Sequential: true}
	if comp, ok := realComponents(); ok {
		o.Components, o.KeepFP8 = comp, true
	}
	p, err := LoadQwenImage21(r.repo, r.dev, o)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	r.Precision("f32", "mixed16")
	gen := func(onStep func(int, *tensor.Tensor, *tensor.Tensor)) (*QwenImage21Result, error) {
		return p.Generate(QwenImage21Options{Prompt: r.meta.Prompt, Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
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
	r.CompareInfo("image (RGBA)", res.Image, "image", realTolImage)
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

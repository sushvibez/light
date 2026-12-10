package diffusion

import (
	"testing"

	"light/tensor"
)

// TestMingImageRealMatchesReference replays scripts/verify/ref_ming_image_real.py
// (inclusionAI/Ming-Image's own code on inclusionAI/Ming-Image-0.2-Design,
// BF16 on CUDA) with Light on CUDA at BF16, from the reference's noise: the
// prompt ids, both conditions (the connector's over the learnable tokens and
// the projected prompt states), the latents after every step, the final
// latents and the VAE's RGBA output before rounding, time per step and peak
// memory (image_real_check_test.go). FitDevice keeps the language model
// resident only when it fits (on a 16 GB card its layers and experts stream).
//
//	LIGHT_MING_REF=<out>/ming_image [LIGHT_MING_PIPE=<folder or repo>] [LIGHT_REAL_TEACHER=1] \
//	  go test ./diffusion -run TestMingImageRealMatchesReference -v -timeout 60m
func TestMingImageRealMatchesReference(t *testing.T) {
	r := newImageReal(t, "ming_image", "LIGHT_MING_REF", "LIGHT_MING_PIPE")
	o := MingImageLoadOptions{Storage16: true, Sequential: true, FitDevice: true, Notes: func(s string) { t.Log(s) }}
	if comp, ok := realComponents(); ok {
		o.Components, o.KeepFP8 = comp, true
	}
	p, err := LoadMingImage(r.repo, r.dev, o)
	if err != nil {
		t.Fatal(err)
	}
	p.exactSize = true // the reference samples at the size it is given
	r.Loaded()
	// The language model, connector and projector load under store16(..., mixed): BF16 GEMMs.
	r.Precision("mixed16", "mixed16")
	gen := func(onStep func(int, *tensor.Tensor, *tensor.Tensor)) (*MingImageResult, error) {
		return p.Generate(MingImageOptions{Prompt: r.meta.Prompt, Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
			Guidance: float32(r.meta.Guidance), Latents: r.Noise("noise"), OnStep: onStep})
	}
	res, err := gen(func(i int, x, _ *tensor.Tensor) { r.Step(i, x) })
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.CompareIDs(res.IDs)
	r.CompareCond("condition (learnable tokens)", res.Cond, "cond1")
	r.CompareCond("condition (prompt states)", res.Direct, "cond2")
	r.CompareSteps()
	r.CompareInfo("final latents", res.Latents, "latents", realTolLatents)
	r.CompareInfo("decoded RGBA", res.Decoded, "image", realTolImage)
	if r.Teacher() {
		cond := map[string]*tensor.Tensor{"cond": r.RefLike("cond1", res.Cond), "direct": r.RefLike("cond2", res.Direct)}
		r.Teach(cond, nil, "image", "latents", func(tf *teacherForcing, onStep func(int, *tensor.Tensor, *tensor.Tensor)) (*tensor.Tensor, *tensor.Tensor, error) {
			p.teach = tf
			defer func() { p.teach = nil }()
			res, err := gen(onStep)
			if err != nil {
				return nil, nil, err
			}
			return res.Decoded, res.Latents, nil
		})
	}
	r.Finish(res.Decoded)
}

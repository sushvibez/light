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
//	LIGHT_MING_REF=<out>/ming_image [LIGHT_MING_PIPE=<folder or repo>] \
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
	res, err := p.Generate(MingImageOptions{Prompt: r.meta.Prompt, Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
		Guidance: float32(r.meta.Guidance), Latents: r.Noise("noise"), OnStep: func(i int, x, _ *tensor.Tensor) { r.Step(i, x) }})
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.CompareIDs(res.IDs)
	r.Compare("condition (learnable tokens)", res.Cond, "cond1", realTolEmbeds)
	r.Compare("condition (prompt states)", res.Direct, "cond2", realTolEmbeds)
	r.CompareSteps()
	r.Compare("final latents", res.Latents, "latents", realTolLatents)
	r.Compare("decoded RGBA", res.Decoded, "image", realTolImage)
	r.Finish(res.Decoded)
}

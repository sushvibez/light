package diffusion

import (
	"math"
	"testing"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// TestMOSSImageRealMatchesRelease replays scripts/verify/ref_moss_image_real.py
// (the release's pipeline_moss_image.py on OpenMOSS-Team/MOSS-Image-SFT, BF16
// on CUDA, F32 VAE) with Light on CUDA (BF16 weights; the text encoder in
// F32 arithmetic, the transformer's matmuls at BF16), from the reference's
// noise: the chat-formatted prompt's ids, the text states of the prompt and
// of the empty negative prompt, the latents after every step, the image,
// time per step and peak memory (image_real_check_test.go); with
// LIGHT_REAL_TEACHER=1 the cond-forced and teacher-forced passes too, held
// to the reference's F32 yardstick when it made one. The text encoder and
// the transformer load in turn, as `light image` does. Also checks that
// Light's own noise for the seed is the reference's (torch's CPU randn).
//
//	LIGHT_MOSS_IMAGE_REF=<out>/moss [LIGHT_MOSS_IMAGE_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestMOSSImageRealMatchesRelease -v -timeout 120m
func TestMOSSImageRealMatchesRelease(t *testing.T) {
	r := newImageReal(t, "moss_image", "LIGHT_MOSS_IMAGE_REF", "LIGHT_MOSS_IMAGE_PIPE")
	p, err := LoadMOSSImage(r.repo, r.dev, MOSSImageLoadOptions{Storage16: true, Sequential: true})
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	r.Precision("f32", "mixed16")
	if seed, ok := r.raw["seed"].(float64); ok {
		want := r.refF32("noise")
		got := models.TorchRandn(uint64(seed), len(want))
		worst := 0.0
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("noise for seed %d: max |Light - torch| %.3g", int(seed), worst)
		if worst > 1e-5 {
			t.Errorf("Light's noise for seed %d is not torch's: max diff %.3g", int(seed), worst)
		}
	}
	gen := func(onStep func(int, *tensor.Tensor, *tensor.Tensor)) (*MOSSImageResult, error) {
		return p.Generate(MOSSImageOptions{Prompt: r.meta.Prompt, Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
			Guidance: float32(r.meta.Guidance), Latents: r.Noise("noise"), OnStep: onStep})
	}
	res, err := gen(func(i int, x, _ *tensor.Tensor) { r.Step(i, x) })
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.CompareIDs(res.IDs)
	r.CompareCond("prompt states", res.States, "prompt_embeds")
	r.CompareCond("negative states", res.Negative, "neg_embeds")
	r.CompareSteps()
	r.CompareInfo("image", res.Image, "image", realTolImage)
	if r.Teacher() {
		cond := map[string]*tensor.Tensor{"pos": r.RefLike("prompt_embeds", res.States), "neg": r.RefLike("neg_embeds", res.Negative)}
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

package diffusion

import (
	"slices"
	"testing"

	"github.com/sushvibez/light/tensor"
)

// TestMiniMaxH3ImageRealMatchesDiffusers replays
// scripts/verify/ref_minimax_h3_image_real.py (diffusers' modular
// MiniMaxH3ImageBlocks on MiniMaxAI/MiniMax-H3-Image, BF16 on CUDA, the
// 32B conditioner and the 33B DiT in turn) with Light on CUDA at BF16, from
// the reference's noise: the conditioner state and its token tags, the
// generated rows after each of the six steps, the final latents, the image,
// time per step and peak memory (image_real_check_test.go). FitDevice
// streams the DiT's blocks when it does not fit; with LIGHT_REAL_VRAM_GB the
// conditioner streams its layers too. The H3 licence limits where its
// weights may run.
//
//	LIGHT_H3IMAGE_REF=<out>/minimax_h3_image [LIGHT_H3IMAGE_PIPE=<folder or repo>] [LIGHT_REAL_TEACHER=1] \
//	  go test ./diffusion -run TestMiniMaxH3ImageRealMatchesDiffusers -v -timeout 90m
func TestMiniMaxH3ImageRealMatchesDiffusers(t *testing.T) {
	r := newImageReal(t, "minimax_h3_image", "LIGHT_H3IMAGE_REF", "LIGHT_H3IMAGE_PIPE")
	o := MiniMaxH3ImageLoadOptions{Storage16: true, Sequential: true, FitDevice: true, StreamEncoder: r.lowMem, Notes: func(s string) { t.Log(s) }}
	if comp, ok := realComponents(); ok {
		o.Components, o.KeepFP8 = comp, true
	}
	p, err := LoadMiniMaxH3Image(r.repo, r.dev, o)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	r.Precision("f32", "mixed16")
	gen := func(onStep func(int, *tensor.Tensor, *tensor.Tensor)) (*MiniMaxH3ImageResult, error) {
		return p.Generate(MiniMaxH3ImageOptions{Prompt: r.meta.Prompt, Width: r.meta.Width, Height: r.meta.Height, MinArea: r.meta.MinArea,
			Latents: r.Noise("noise"), OnStep: onStep})
	}
	res, err := gen(func(i int, x, _ *tensor.Tensor) { r.Step(i, x) })
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	var refTags []int
	if tags, ok := r.ref["text_token_tags"]; ok {
		want := tensor.MustSlice[int64](tags)
		got := make([]int64, len(res.Tags))
		for i, g := range res.Tags {
			got[i] = int64(g)
		}
		if !slices.Equal(got, want) {
			t.Errorf("token tags: %d rows, reference %d", len(got), len(want))
		}
		for _, v := range want {
			refTags = append(refTags, int(v))
		}
	}
	r.CompareCond("conditioner state", res.Embeds, "prompt_embeds")
	r.CompareSteps()
	r.CompareInfo("final latents", res.Latents, "latents", realTolLatents)
	r.CompareInfo("image", res.Image, "image", realTolImage)
	if r.Teacher() {
		if refTags == nil {
			refTags = res.Tags
		}
		cond := map[string]*tensor.Tensor{"embeds": r.RefLike("prompt_embeds", res.Embeds)}
		r.Teach(cond, refTags, "image", "latents", func(tf *teacherForcing, onStep func(int, *tensor.Tensor, *tensor.Tensor)) (*tensor.Tensor, *tensor.Tensor, error) {
			p.teach = tf
			defer func() { p.teach = nil }()
			res, err := gen(onStep)
			if err != nil {
				return nil, nil, err
			}
			return res.Image, res.Latents, nil
		})
	}
	r.Finish(res.Image)
}

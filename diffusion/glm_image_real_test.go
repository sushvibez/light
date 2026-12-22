package diffusion

import (
	"errors"
	"image"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// TestGLMImageRealMatchesDiffusers replays scripts/verify/ref_glm_image_real.py
// (diffusers' GlmImagePipeline on zai-org/GLM-Image, BF16 on CUDA) with Light
// on CUDA at BF16: the decoder's prompt, the logits and the first greedy
// image tokens; then, from the reference's noise and image tokens (the two
// sides sample differently), the glyph states, the latents after every step,
// the image, time per step and peak memory (image_real_check_test.go). Last,
// light-own.png is an image of Light's own tokens and noise, to look at.
// The decoder takes 18 GB: with LIGHT_REAL_VRAM_GB its part is left out and
// the transformer streams its blocks.
//
//	LIGHT_GLM_IMAGE_REF=<out>/glm_image [LIGHT_GLM_IMAGE_PIPE=<folder or repo>] [LIGHT_REAL_TEACHER=1] \
//	  go test ./diffusion -run 'TestGLMImageReal(Edit)?MatchesDiffusers' -v -timeout 120m
func TestGLMImageRealMatchesDiffusers(t *testing.T) {
	glmImageReal(t, "LIGHT_GLM_IMAGE_REF")
}

// The same for the edit of the first picture, <out>/glm_image/edit: also
// the source image's tokens.
func TestGLMImageRealEditMatchesDiffusers(t *testing.T) {
	if d := os.Getenv("LIGHT_GLM_IMAGE_REF"); d != "" {
		t.Setenv("LIGHT_GLM_IMAGE_REF_EDIT", filepath.Join(d, "edit"))
	}
	glmImageReal(t, "LIGHT_GLM_IMAGE_REF_EDIT")
}

func glmImageReal(t *testing.T, refEnv string) {
	r := newImageReal(t, "glm_image", refEnv, "LIGHT_GLM_IMAGE_PIPE")
	o := GLMImageLoadOptions{Storage16: true, Sequential: true, StreamBlocks: r.lowMem}
	if comp, ok := realComponents(); ok {
		o.Components, o.KeepFP8 = comp, true
	}
	p, err := LoadGLMImage(r.repo, r.dev, o)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	r.Precision("f32", "mixed16")
	ints := func(key string) []int64 {
		if r.ref[key] == nil {
			t.Fatalf("no %q in the reference", key)
		}
		return tensor.MustSlice[int64](r.ref[key])
	}
	opts := GLMImageOptions{Prompt: r.meta.Prompt, Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
		Guidance: float32(r.meta.Guidance), ImageTokens: ints("tokens")}
	if x := r.ref["img0"]; x != nil { // stored as I64
		rgb := make([]uint8, x.NumElements())
		for i, v := range tensor.MustSlice[int64](x) {
			rgb[i] = uint8(v)
		}
		opts.Images = []image.Image{rgbImage(rgb, x.Dim(1), x.Dim(0))}
		srcs, err := p.sources(opts.Images)
		if err == nil {
			err = p.encodeSources(srcs)
		}
		if err != nil {
			t.Fatal(err)
		}
		equal := func(key string) (n int, want []int64) {
			want = ints(key)
			if len(srcs[0].tokens) != len(want) {
				t.Fatalf("%d source image tokens, the reference %d", len(srcs[0].tokens), len(want))
			}
			for i, id := range srcs[0].tokens {
				if id == want[i] {
					n++
				}
			}
			return n, want
		}
		// The nearest of 16384 codes moves with the tower's rounding: on the
		// real weights the reference's BF16 tower and its F32 one agree on
		// 766 of 1024, Light's F32 tower and the F32 one on 1022.
		n, want := equal("codes")
		t.Logf("source image tokens: %d of %d equal the reference's BF16 tower's (information)", n, len(want))
		if r.ref["codes_f32"] != nil {
			n32, _ := equal("codes_f32")
			t.Logf("source image tokens: %d of %d equal its F32 tower's (bar 99%%)", n32, len(want))
			if n32*100 < len(want)*99 {
				t.Errorf("only %d of %d source image tokens equal the reference's F32 tower's", n32, len(want))
			}
		} else {
			t.Log("no codes_f32 in the reference (made before it had them): the source tokens are not checked")
		}
		opts.SourceTokens = [][]int64{want}
		p.free()
	}
	if r.lowMem {
		t.Log("the image-token decoder is left out: it does not fit")
	} else {
		glmImageRealDecoder(t, r, p, opts, ints)
	}

	noise := r.Noise("noise")
	gen := func(onStep func(int, *tensor.Tensor, *tensor.Tensor)) (*GLMImageResult, error) {
		o := opts
		o.Latents, o.OnStep = noise, onStep
		return p.Generate(o)
	}
	res, err := gen(func(i int, x, _ *tensor.Tensor) { r.Step(i, x) })
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.CompareCond("glyph states", res.Glyphs, "prompt_embeds")
	r.CompareCond("negative glyph states", res.NoGlyphs, "negative_embeds")
	r.CompareSteps()
	r.CompareInfo("image", res.Image, "image", realTolImage)
	if r.Teacher() {
		cond := map[string]*tensor.Tensor{"states": r.RefLike("prompt_embeds", res.Glyphs), "neg": r.RefLike("negative_embeds", res.NoGlyphs)}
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
	if !r.lowMem {
		o := opts
		o.ImageTokens, o.SourceTokens, o.Seed = nil, nil, 1
		p.Notes = func(s string) { t.Log(s) }
		own, err := p.Generate(o)
		if err != nil {
			t.Fatal(err)
		}
		if err := (Image{Pixels: own.Image}).SavePNG(filepath.Join(r.dir, "light-own.png")); err != nil {
			t.Error(err)
		}
	}
}

// glmImageRealDecoder compares the decoder with the reference's greedy run:
// the first logits, and the tokens up to the first difference, which must
// be a near tie there.
func glmImageRealDecoder(t *testing.T, r *imageReal, p *GLMImage, o GLMImageOptions, ints func(string) []int64) {
	t.Helper()
	srcs, err := p.sources(o.Images)
	if err != nil {
		t.Fatal(err)
	}
	if len(srcs) > 0 {
		srcs[0].tokens = ints("codes")
	}
	if err := p.loadAR(); err != nil {
		t.Fatal(err)
	}
	in, grids, ids, err := p.arInput(o.Prompt, srcs, o.Height/glmImageToken, o.Width/glmImageToken)
	if err != nil {
		t.Fatal(err)
	}
	r.CompareIDs(ids)
	want, logits := ints("greedy"), r.refF32("greedy_logits")
	codes := len(logits) / len(want)
	stop := errors.New("enough")
	split := -1
	_, err = p.AR.Generate(in, grids, models.GLMImageGenerate{
		OnLogits: func(i int, row []float32) {
			if i >= len(want) || split >= 0 {
				return
			}
			row, ref := row[:codes], logits[i*codes:(i+1)*codes]
			if i == 0 {
				rel, mx, _ := relRMS(row, ref)
				t.Logf("first image token's logits: relative RMS %.3g, max |diff| %.3g (bar 5e-2)", rel, mx)
				if rel > 5e-2 {
					t.Errorf("the first image token's logits differ: relative RMS %.3g", rel)
				}
			}
			best := 0
			for j, v := range row {
				if v > row[best] {
					best = j
				}
			}
			if int64(best) != want[i] {
				split = i
				gap := ref[want[i]] - ref[best]
				t.Logf("greedy image tokens part at %d of %d, where the reference has %.3g between the two", i, len(want), gap)
				if gap > 0.5 {
					t.Errorf("not a near tie")
				}
			}
		},
		OnToken: func(done, _ int) error {
			if done >= len(want) || split >= 0 {
				return stop
			}
			return nil
		}})
	if err != nil && !errors.Is(err, stop) {
		t.Fatal(err)
	}
	if split < 0 {
		t.Logf("greedy image tokens: %d equal", len(want))
	}
	p.AR = nil
	p.free()
}

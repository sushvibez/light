package diffusion

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// TestViduS3RealMatchesReference replays scripts/verify/ref_vidu_s3_real.py
// (Vidu's own engine on GensPI/Vidu-S3, Editing Mini, BF16 on CUDA, one
// edit of the official example) with Light on CUDA at BF16: LoadViduS3
// (the backbone the reference ran: BF16 by default, the W8A8 export with
// backbone "int8"), T5Gemma's token ids (equal) and encoder states, then
// Edit on the reference's source pixels and reference images with its
// caption states and its backbone and refiner noise. Compared through
// Edit's Trace: the normalised source latents, every backbone chunk, every
// refined chunk and fed-back latent, then the decoded video; time per
// backbone chunk and peak memory (image_real_check_test.go). Writes
// light.json, light.png (the first frame) and light.mp4.
//
// Bars (relative RMS, BF16 on both sides): source latents 2e-2
// (realTolEmbeds); the first backbone chunk 3e-2
// (realTolStep1), the last backbone chunk, the last refined chunk and the
// video 8e-2 (realTolLatents / realTolImage); the other chunks and the
// fed-back latents are reported only. LIGHT_PORT_TOL_SCALE scales them all
// (the W8A8 refiner moves a whole int8 step where an activation sits on a
// rounding boundary, and the reference's VIDU_ATTENTION=native runs
// quantised Sage attention: expect more there). LIGHT_VIDU_S3_OWN_PROMPT=1
// edits with Light's own caption states instead of the reference's (by
// default both sides denoise on the reference's). LIGHT_VIDU_S3_F32=1
// runs Light's backbone and refiner at F32 (linears and attention) against
// the same BF16 reference, to see how much of a difference is rounding.
//
// With a reference that saved its per-chunk states (mid<i>, ref_latent<i>)
// a teacher-forced pass follows (viduS3Teach): every chunk from the
// reference's history, so its difference is that chunk's own error and
// not drift fed forward from earlier chunks.
//
// The caption states are reported only: T5Gemma 9B at BF16 is 4 % from
// itself at F32 in Vidu's own encoder (the error grows from layer 25 on),
// so two BF16 implementations land about 5 % apart. The encoder's bar is
// TestT5GemmaRealLayers (models), F32 against Vidu's F32 (measured
// 1.8e-5).
//
// The Vidu S3 Community License does not cover the EU, the UK, the US or
// South Korea: the test skips unless VIDU_LICENCE_OK=1. The backbone alone
// is 25 GB at BF16 and Light has no streaming path for it, so a
// LIGHT_REAL_VRAM_GB run skips too.
//
//	VIDU_LICENCE_OK=1 LIGHT_VIDU_S3_REF=<out>/vidu_s3 [LIGHT_VIDU_S3_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestViduS3RealMatchesReference -v -timeout 120m
func TestViduS3RealMatchesReference(t *testing.T) {
	if os.Getenv("LIGHT_VIDU_S3_REF") == "" {
		t.Skip("set LIGHT_VIDU_S3_REF to the folder of scripts/verify/ref_vidu_s3_real.py")
	}
	if os.Getenv("VIDU_LICENCE_OK") != "1" {
		t.Skip("Vidu S3's licence excludes the EU, UK, US and South Korea: set VIDU_LICENCE_OK=1 where it allows the run")
	}
	r := newImageReal(t, "vidu_s3", "LIGHT_VIDU_S3_REF", "LIGHT_VIDU_S3_PIPE")
	if r.lowMem {
		t.Skip("Vidu S3's 25 GB backbone has no streaming path in Light: no 16 GB run")
	}
	textRepo := r.RawString("text_encoder")
	if textRepo == "" {
		textRepo = ViduS3TextEncoder
	}
	p, err := LoadViduS3(r.repo, r.dev, ViduS3LoadOptions{Storage16: os.Getenv("LIGHT_VIDU_S3_F32") != "1", Quantized: r.RawString("backbone") == "int8",
		TextEncoder: textRepo})
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()

	// The caption: ids as EncodePrompt makes them, then its states.
	dir, err := viduS3FetchT5Gemma(textRepo)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ids []int32
	if te, ok := tok.(tokenizer.TemplateEncoder); ok {
		ids = te.EncodeWithSpecial(r.meta.Prompt)
	} else {
		ids = tok.Encode(r.meta.Prompt)
	}
	id64 := make([]int64, min(len(ids), viduS3MaxTextLen))
	for i := range id64 {
		id64[i] = int64(ids[i])
	}
	r.CompareIDs(id64)
	hidden, err := p.EncodePrompt(r.meta.Prompt)
	if err != nil {
		t.Fatal(err)
	}
	r.Compare("caption states", hidden, "prompt_embeds", 0) // BF16 rounding: see above
	prompt := r.Ref("prompt_embeds")
	if os.Getenv("LIGHT_VIDU_S3_OWN_PROMPT") == "1" {
		prompt = hidden
	}

	var refs []*tensor.Tensor
	for i := range 2 {
		if x := r.Ref(fmt.Sprintf("ref%d", i)); x != nil {
			refs = append(refs, x)
		}
	}
	T := r.meta.Steps
	chunk := func(name, prefix string) (int, bool) {
		i, err := strconv.Atoi(strings.TrimPrefix(name, prefix))
		return i, err == nil && strings.HasPrefix(name, prefix)
	}
	video, err := p.Edit(ViduS3Options{
		Source: r.Ref("pixels"), References: refs, Prompt: prompt, Seed: int64(r.RawInt("seed", 42)),
		BackboneNoise: func(i int) *tensor.Tensor { return r.Ref(fmt.Sprintf("bnoise%d", i)) },
		RefinerNoise:  func(i int) *tensor.Tensor { return r.Ref(fmt.Sprintf("rnoise%d", i)) },
		Trace: func(name string, x *tensor.Tensor) {
			if name == "source" {
				r.Compare("source latents", x, "source_latent", portTol(realTolEmbeds))
				return
			}
			if i, ok := chunk(name, "mid"); ok {
				if r.Ref(name) != nil {
					r.CompareInfo(fmt.Sprintf("backbone chunk %d at the last step", i), x, name, 0)
				}
				return
			}
			if i, ok := chunk(name, "low"); ok {
				r.Step(i, nil) // times the backbone chunks
				tol := 0.0
				switch i {
				case 0:
					tol = realTolStep1
				case T - 1:
					tol = realTolLatents
				}
				r.Compare(fmt.Sprintf("backbone chunk %d", i), x, name, portTol(tol))
				return
			}
			if i, ok := chunk(name, "refined"); ok {
				tol := 0.0
				if i == T-1 {
					tol = realTolLatents
				}
				r.Compare(fmt.Sprintf("refined chunk %d", i), x, name, portTol(tol))
				return
			}
			if i, ok := chunk(name, "feedback"); ok {
				r.Compare(fmt.Sprintf("fed-back latents %d", i), x, name, 0)
			}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	u, err := ops.Affine(video, 0.5, 0.5)
	if err == nil {
		u, err = ops.Clamp(u, 0, 1)
	}
	if err != nil {
		t.Fatal(err)
	}
	r.Compare("video", u, "video", portTol(realTolImage))
	if err := SaveViduS3Video(filepath.Join(r.dir, "light"+r.suffix+".mp4"), video); err != nil {
		t.Log(err)
	}
	first, err := u.Narrow(2, 0, 1)
	if err == nil {
		first, err = first.Contiguous()
	}
	if err == nil {
		first, err = first.Reshape(1, 3, u.Dim(3), u.Dim(4))
	}
	if err != nil {
		t.Fatal(err)
	}
	viduS3Teach(t, r, p, prompt, refs)
	r.Finish(first)
}

// viduS3Teach is the teacher-forced pass, run when the reference has its
// per-chunk states (mid<i>, ref_latent<i>) unless LIGHT_VIDU_S3_TEACHER=0:
// Edit again on the reference's source and reference latents, caption
// states and noise, with every chunk's KV cache built from the
// reference's own state (BackboneMid) and the refiner fed the reference's
// backbone frames and HR references. Each chunk's difference is then its
// own error, not the drift the free run carries from chunk to chunk.
// Reported only.
func viduS3Teach(t *testing.T, r *imageReal, p *ViduS3, prompt *tensor.Tensor, refs []*tensor.Tensor) {
	if os.Getenv("LIGHT_VIDU_S3_TEACHER") == "0" || r.Ref("mid0") == nil || r.Ref("ref_latent0") == nil {
		t.Log("teacher pass: skipped (LIGHT_VIDU_S3_TEACHER=0, or a reference without mid<i> / ref_latent<i>)")
		return
	}
	var latents []*tensor.Tensor
	for i := range 2 {
		if x := r.Ref(fmt.Sprintf("ref_latent%d", i)); x != nil {
			latents = append(latents, x)
		}
	}
	ref := func(prefix string, shift int) func(int) *tensor.Tensor {
		return func(i int) *tensor.Tensor { return r.Ref(fmt.Sprintf("%s%d", prefix, i+shift)) }
	}
	_, err := p.Edit(ViduS3Options{
		Source: r.Ref("pixels"), References: refs, Prompt: prompt, Seed: int64(r.RawInt("seed", 42)),
		SourceLatents: r.Ref("source_latent"), ReferenceLatents: latents,
		BackboneNoise: ref("bnoise", 0), RefinerNoise: ref("rnoise", 0),
		BackboneMid: ref("mid", 0), RefinerInput: ref("low", 0), RefinerReference: ref("feedback", -1),
		Trace: func(name string, x *tensor.Tensor) {
			for _, k := range []struct{ prefix, what string }{
				{"mid", "teacher: backbone chunk %d at the last step"}, {"low", "teacher: backbone chunk %d"},
				{"refined", "teacher: refined chunk %d"},
				{"forced", "teacher: backbone chunk %d, its last step alone"},
			} {
				key := name
				if k.prefix == "forced" {
					key = "low" + strings.TrimPrefix(name, k.prefix)
				}
				if strings.HasPrefix(name, k.prefix) && r.Ref(key) != nil {
					if i, err := strconv.Atoi(strings.TrimPrefix(name, k.prefix)); err == nil {
						r.CompareInfo(fmt.Sprintf(k.what, i), x, key, 0)
					}
				}
			}
		},
	})
	if err != nil {
		t.Errorf("teacher pass: %v", err)
	}
}

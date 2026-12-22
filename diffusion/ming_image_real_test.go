package diffusion

import (
	"fmt"
	"math"
	"os"
	"sort"
	"testing"

	"github.com/sushvibez/light/tensor"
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
	p.keepStates = true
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
	mingCompareStates(t, r, p.states, res.IDs)
	if os.Getenv("LIGHT_MING_DIAG") == "1" {
		mingDiagF32(t, r, p, res)
	}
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

// mingCompareStates reports Light's selected hidden states of the prompt
// against the reference's (the input of its proj_directvlm, "states":
// the layers joined along the features, masked): each layer's relative RMS
// and the tokens furthest off, to tell a masking or a layer-index
// difference (a few rows, or one layer, far off) from rounding (all rows
// a little). Information only.
func mingCompareStates(t *testing.T, r *imageReal, states []*tensor.Tensor, ids []int64) {
	t.Helper()
	want := r.refF32("states")
	if want == nil || len(states) == 0 {
		t.Log("states: the reference has none (from before the diagnostics)")
		return
	}
	n, H := states[0].Dim(0), states[0].Dim(1)
	L := len(states)
	if len(want) != n*H*L {
		t.Logf("states: the reference has %d values, Light %d x %d x %d", len(want), L, n, H)
		return
	}
	for l, s := range states {
		got, err := hostF32(s)
		if err != nil {
			t.Fatal(err)
		}
		var d2, w2 float64
		type row struct {
			i       int
			rel, wn float64
		}
		rows := make([]row, n)
		for i := range n {
			var rd, rw float64
			for j := range H {
				g, w := float64(got[i*H+j]), float64(want[i*H*L+l*H+j])
				rd += (g - w) * (g - w)
				rw += w * w
			}
			d2, w2 = d2+rd, w2+rw
			rows[i] = row{i, math.Sqrt(rd / math.Max(rw, 1e-30)), math.Sqrt(rw / float64(H))}
		}
		sort.Slice(rows, func(a, b int) bool { return rows[a].rel > rows[b].rel })
		msg := ""
		for _, w := range rows[:min(6, n)] {
			id := int64(-1)
			if w.i < len(ids) {
				id = ids[w.i]
			}
			msg += fmt.Sprintf(" [token %d id %d: %.3g, ref RMS %.3g]", w.i, id, w.rel, w.wn)
		}
		t.Logf("states, selected layer %d of %d: relative RMS %.3g; furthest tokens%s", l+1, L, math.Sqrt(d2/math.Max(w2, 1e-30)), msg)
	}
}

// mingDiagF32 (LIGHT_MING_DIAG=1) encodes the prompt again with the
// language model at F32 and reports its selected hidden states and
// conditions against the reference's (BF16) and against Light's mixed16
// run: if F32 and mixed16 Light differ about as much as either does from
// the reference, the gap is the model's sensitivity to rounding.
func mingDiagF32(t *testing.T, r *imageReal, p *MingImage, res *MingImageResult) {
	t.Helper()
	s16 := p.states
	d16, err := hostF32(res.Direct)
	if err != nil {
		t.Fatal(err)
	}
	c16, err := hostF32(res.Cond)
	if err != nil {
		t.Fatal(err)
	}
	p.encoderF32, p.prompt, p.direct, p.Encoder = true, promptCache{}, nil, nil
	defer func() { p.encoderF32 = false }()
	cond, direct, _, err := p.conditioning(r.meta.Prompt, newPhaseTimer())
	if err != nil {
		t.Fatalf("F32 encode: %v", err)
	}
	t.Log("diag: Light with the language model at F32 against the reference:")
	mingCompareStates(t, r, p.states, res.IDs)
	r.CompareInfo("diag F32: condition (learnable tokens)", cond, "cond1", 0.02)
	r.CompareInfo("diag F32: condition (prompt states)", direct, "cond2", 0.02)
	rel := func(a, b []float32) float64 {
		var d2, w2 float64
		for i := range a {
			d := float64(a[i] - b[i])
			d2, w2 = d2+d*d, w2+float64(b[i])*float64(b[i])
		}
		return math.Sqrt(d2 / math.Max(w2, 1e-30))
	}
	for l := range s16 {
		a, err := hostF32(s16[l])
		if err != nil {
			t.Fatal(err)
		}
		b, err := hostF32(p.states[l])
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("diag: selected layer %d, Light mixed16 against Light F32: relative RMS %.3g", l+1, rel(a, b))
	}
	df, err := hostF32(direct)
	if err != nil {
		t.Fatal(err)
	}
	cf, err := hostF32(cond)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("diag: Light mixed16 against Light F32: prompt states %.3g, learnable tokens %.3g", rel(d16, df), rel(c16, cf))

	// Every layer's output for the prompt against the reference's hs<i>.
	if _, ok := r.ref["hs1"]; !ok {
		t.Log("diag: the reference has no per-layer states (hs<i>)")
		return
	}
	if p.Encoder == nil {
		if err := p.loadEncoder(); err != nil {
			t.Fatal(err)
		}
	}
	if p.Projector == nil {
		if err := p.loadProjector(); err != nil {
			t.Fatal(err)
		}
	}
	all := make([]int, p.Encoder.Cfg.NumLayers+1)
	for i := range all {
		all[i] = i
	}
	states, _, err := p.Encoder.HiddenStates(res.IDs, p.Projector.Query, all)
	if err != nil {
		t.Fatal(err)
	}
	for i, s := range states {
		got, err := hostF32(s)
		if err != nil {
			t.Fatal(err)
		}
		want := r.refF32(fmt.Sprintf("hs%d", i))
		if len(want) != len(got) {
			t.Logf("diag: hs%d: %d values, the reference %d", i, len(got), len(want))
			continue
		}
		H := s.Dim(1)
		worst, at := 0.0, 0
		for tok := range s.Dim(0) {
			if e := rel(got[tok*H:(tok+1)*H], want[tok*H:(tok+1)*H]); e > worst {
				worst, at = e, tok
			}
		}
		msg := ""
		if w32 := r.refF32(fmt.Sprintf("hs%d_f32", i)); len(w32) == len(got) {
			msg = fmt.Sprintf("; against the reference at F32 %.3g, the reference's BF16 against its F32 %.3g", rel(got, w32), rel(want, w32))
		}
		t.Logf("diag: hidden state %d (F32 language model): relative RMS %.3g, worst token %d (id %d) %.3g%s", i, rel(got, want), at, res.IDs[at], worst, msg)
	}
}

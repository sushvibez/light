package models

import (
	"encoding/json"
	"fmt"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

func dimooRel(a, b []float32) float64 {
	var d, s float64
	for i, w := range b {
		e := float64(a[i] - w)
		d += e * e
		s += float64(w) * float64(w)
	}
	return math.Sqrt(d / max(s, 1e-30))
}

func dimooArgmaxEqual(a, b []float32, n int) float64 {
	rows := len(b) / n
	eq := 0
	for r := range rows {
		ia, ib := 0, 0
		for v := range n {
			if a[r*n+v] > a[r*n+ia] {
				ia = v
			}
			if b[r*n+v] > b[r*n+ib] {
				ib = v
			}
		}
		if ia == ib {
			eq++
		}
	}
	return float64(eq) / float64(max(rows, 1))
}

// TestDiMOORealMatchesRelease checks Lumina-DiMOO on real weights against
// the release's own code at BF16 on CUDA (scripts/verify/ref_dimoo_real.py
// <checkout> <release folder> <image> <out>), Light at its CLI's settings
// (16-bit weight storage, F32 compute): the prompts' token ids; the VQ
// tokenizer on a real image (codes against the release's TF32 and strict
// F32 runs, latents and decode); text to image teacher forced (each step
// starts from the release's canvas and replays its uniform draws): the
// image-code logits against the release's BF16 and its F32 yardstick, and
// the sampled codes; understanding teacher forced the same way (greedy, the
// release's 128 steps over 1024 tokens in blocks of 256), the tokens placed
// at every step. Runs when LIGHT_DIMOO_REPO names the release folder and
// LIGHT_DIMOO_REF the reference's <out>.
func TestDiMOORealMatchesRelease(t *testing.T) {
	repo, dir := os.Getenv("LIGHT_DIMOO_REPO"), os.Getenv("LIGHT_DIMOO_REF")
	if repo == "" || dir == "" {
		t.Skip("LIGHT_DIMOO_REPO / LIGHT_DIMOO_REF not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		T2I struct {
			Prompt               string
			Height, Width, Steps int
			CFG, Temperature     float64
			LogitSteps           []int   `json:"logit_steps"`
			CondIDs              []int64 `json:"cond_ids"`
			UncondIDs            []int64 `json:"uncond_ids"`
			Seq                  []int64
			CodeStart            int `json:"code_start"`
			NSteps               int `json:"n_steps"`
			Agree32              []float64
			GenS                 float64 `json:"gen_s"`
		}
		MMU struct {
			Question    string
			Steps       int
			GenLength   int     `json:"gen_length"`
			BlockLength int     `json:"block_length"`
			QuestionIDs []int64 `json:"question_ids"`
			Seq         []int64
			CodeStart   int     `json:"code_start"`
			NSteps      int     `json:"n_steps"`
			EarlyStop   *string `json:"early_stop"`
			Text        string
			GenS        float64 `json:"gen_s"`
		}
		VQTokensTF32 []int64 `json:"vq_tokens_tf32"`
		VQTokensF32  []int64 `json:"vq_tokens_f32"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	load := func(name string) map[string]*tensor.Tensor {
		m, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, name)}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	f32 := func(m map[string]*tensor.Tensor, name string) []float32 {
		x := m[name]
		if x == nil {
			t.Fatalf("no reference %q", name)
		}
		return tensor.MustSlice[float32](x)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("needs CUDA")
	}
	tok := DiMOOReleaseTokens()
	t0 := time.Now()
	tk, err := LoadDiMOOTokenizer(repo)
	if err != nil {
		t.Fatal(err)
	}
	vq, err := LoadDiMOOVQ(repo, dev)
	if err != nil {
		t.Fatal(err)
	}
	var lm *Llama
	if err = nn.WithWeightStorage16(dtype.BF16, func() error {
		var err error
		lm, err = LoadLLaDA(repo, dev, dtype.F32)
		return err
	}); err == nil {
		_, err = StoreWeights16(lm, dtype.BF16)
	}
	if err != nil {
		t.Fatal(err)
	}
	m, err := NewDiMOOModel(lm, tok)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.1f s", time.Since(t0).Seconds())

	// Token ids.
	c, u := DiMOOPrompts(DiMOOSystemT2I, meta.T2I.Prompt)
	q, _ := DiMOOPrompts(DiMOOSystemUnderstand, meta.MMU.Question)
	for _, x := range []struct {
		name      string
		got, want []int64
	}{{"t2i prompt", DiMOOEncode(tk, c), meta.T2I.CondIDs}, {"t2i unconditional", DiMOOEncode(tk, u), meta.T2I.UncondIDs},
		{"question", DiMOOEncode(tk, q), meta.MMU.QuestionIDs}} {
		if !slices.Equal(x.got, x.want) {
			t.Errorf("%s ids %v, want %v", x.name, x.got, x.want)
		} else {
			t.Logf("%s: %d ids equal", x.name, len(x.got))
		}
	}

	t.Run("vq", func(t *testing.T) {
		// VQ on a real image.
		f, err := os.Open(filepath.Join(dir, "input.png"))
		if err != nil {
			t.Fatal(err)
		}
		in, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		rgb, w, h := DiMOOCrop(in, 1024)
		if w != 1024 || h != 1024 {
			t.Fatalf("crop %d x %d", w, h)
		}
		x, _, _, err := vq.dimooPreprocess(rgb, w, h, dev)
		if err != nil {
			t.Fatal(err)
		}
		lat, err := vq.Latents(x)
		if err != nil {
			t.Fatal(err)
		}
		if lat, err = lat.To(device.CPU()); err == nil {
			lat, err = lat.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		vqr := load("vq.safetensors")
		l32, ltf := f32(vqr, "latents.f32"), f32(vqr, "latents.tf32")
		gl := tensor.MustSlice[float32](lat)
		t.Logf("VQ latents: rel %.2e to strict F32, %.2e to the release's TF32 (which is %.2e from F32)", dimooRel(gl, l32), dimooRel(gl, ltf), dimooRel(ltf, l32))
		img, gh, gw, err := vq.EncodeImage(in, tok)
		if err != nil {
			t.Fatal(err)
		}
		wrap := append(append([]int64{tok.BOI}, img...), tok.EOI)
		count := func(a, b []int64) int {
			n := 0
			for i := range min(len(a), len(b)) {
				if a[i] == b[i] {
					n++
				}
			}
			return n
		}
		nF, nT, nTF := count(wrap, meta.VQTokensF32), count(wrap, meta.VQTokensTF32), count(meta.VQTokensF32, meta.VQTokensTF32)
		t.Logf("VQ tokens (%d, grid %d x %d): %d equal to strict F32, %d to the release's TF32 (TF32 vs F32: %d)", len(wrap), gh, gw, nF, nT, nTF)
		if len(wrap) != len(meta.VQTokensF32) || float64(nF) < 0.995*float64(len(wrap)) {
			t.Errorf("VQ tokens: %d of %d equal to strict F32", nF, len(meta.VQTokensF32))
		}
		var codes []int64
		for _, t := range meta.VQTokensTF32 {
			if t >= tok.ImageOffset && t < tok.ImageOffset+int64(tok.Codebook) {
				codes = append(codes, t-tok.ImageOffset)
			}
		}
		px, err := vq.Decode(codes, 64, 64)
		if err != nil {
			t.Fatal(err)
		}
		if px, err = px.To(device.CPU()); err == nil {
			px, err = px.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		gp := tensor.MustSlice[float32](px)
		r32, rtf := f32(vqr, "recon.f32_of_tf32codes"), f32(vqr, "recon.tf32")
		var worst float64
		for i := range r32 {
			worst = max(worst, math.Abs(float64(gp[i]-r32[i])))
		}
		t.Logf("VQ decode of the release's codes: max |diff| %.2e, rel %.2e to strict F32; rel %.2e to the release's TF32", worst, dimooRel(gp, r32), dimooRel(gp, rtf))
		if worst > 2e-3 {
			t.Errorf("VQ decode: max |diff| %.3g to strict F32", worst)
		}

	})

	t.Run("t2i", func(t *testing.T) {
		// Text to image, teacher forced.
		T := meta.T2I
		seq := append(DiMOOEncode(tk, c), DiMOOImageCanvas(T.Height/vq.Scale, T.Width/vq.Scale, nil, tok)...)
		if !slices.Equal(seq, T.Seq) {
			t.Fatalf("t2i sequence differs from the release's (%d vs %d tokens)", len(seq), len(T.Seq))
		}
		lg, lg32 := load("t2i_logits.safetensors"), load("t2i_logits32.safetensors")
		var us []float32
		ui := 0
		var stepRef map[string]*tensor.Tensor
		var agree, total int
		var worstCond, worstCond32, worstRel32 float64
		o := DiMOOImageOpts{Steps: T.Steps, CFG: T.CFG, Temperature: T.Temperature,
			Uniform: func() float32 { v := us[ui]; ui++; return v },
			Force: func(step int, x []int64) {
				stepRef = load(fmt.Sprintf("t2i_step%d.safetensors", step))
				canvas := tensor.MustSlice[int64](stepRef["canvas"])
				copy(x, canvas)
				us = append(append([]float32(nil), f32(stepRef, "u_sample")...), f32(stepRef, "u_mask")...)
				ui = 0
			},
			OnLogits: func(step int, masked []int, cond, uncond []float32, sampled []int) {
				want := tensor.MustSlice[int64](stepRef["sampled"])
				n := 0
				for i, s := range sampled {
					if int64(s) == want[i] {
						n++
					}
				}
				agree += n
				total += len(sampled)
				if !slices.Contains(T.LogitSteps, step) {
					return
				}
				for _, k := range []struct {
					name string
					got  []float32
				}{{"cond", cond}, {"uncond", uncond}} {
					name := fmt.Sprintf("%s.%d", k.name, step)
					r, r32 := f32(lg, name), f32(lg32, name)
					a, a32, b32 := dimooRel(k.got, r), dimooRel(k.got, r32), dimooRel(r, r32)
					t.Logf("t2i step %d %s logits (%d rows): rel %.4f to the release, %.4f to F32 (the release's BF16 %.4f); argmax equal to F32 %.4f (the release's %.4f)",
						step, k.name, len(masked), a, a32, b32, dimooArgmaxEqual(k.got, r32, tok.Codebook), dimooArgmaxEqual(r, r32, tok.Codebook))
					if k.name == "cond" {
						worstCond, worstCond32, worstRel32 = max(worstCond, a), max(worstCond32, a32), max(worstRel32, b32)
					}
				}
				// The F32 yardstick's own pick from the same draws: Gumbel-max on
				// the guided F32 logits.
				c32, u32 := f32(lg32, fmt.Sprintf("cond.%d", step)), f32(lg32, fmt.Sprintf("uncond.%d", step))
				uS := f32(stepRef, "u_sample")
				a, b := float32(1+T.CFG), float32(T.CFG)
				tau := float32(T.Temperature)
				yl, yr := 0, 0
				for r := range sampled {
					best, bv := 0, float32(math.Inf(-1))
					for v := range tok.Codebook {
						i := r*tok.Codebook + v
						l := float32(a*c32[i]) - float32(b*u32[i])
						s := float32(l/tau) + dimooGumbel(uS[i])
						if s > bv {
							best, bv = v, s
						}
					}
					if best == sampled[r] {
						yl++
					}
					if int64(best) == want[r] {
						yr++
					}
				}
				t.Logf("t2i step %d: sampled codes equal to the release's %d of %d (F32 Gumbel-max on its own BF16 logits: %.4f); the F32 yardstick's picks: %d equal to Light's, %d to the release's",
					step, n, len(sampled), T.Agree32[step], yl, yr)
				if yl < len(sampled)*99/100 {
					t.Errorf("t2i step %d: Light picks the F32 yardstick's code for %d of %d", step, yl, len(sampled))
				}
			}}
		t1 := time.Now()
		if _, err := m.GenerateImage(append([]int64(nil), seq...), T.CodeStart, DiMOOEncode(tk, u), nil, o); err != nil {
			t.Fatal(err)
		}
		var a32 float64
		for _, v := range T.Agree32 {
			a32 += v
		}
		t.Logf("t2i teacher forced, %d steps in %.1f s (the release free running: %.1f s): sampled codes equal %d of %d (%.4f); the release's own F32-vs-BF16 Gumbel-max agreement %.4f",
			T.NSteps, time.Since(t1).Seconds(), T.GenS, agree, total, float64(agree)/float64(total), a32/float64(len(T.Agree32)))
		if worstCond32 > 2*worstRel32+1e-3 {
			t.Errorf("t2i cond logits: worst rel to F32 %.4f, the release's BF16 %.4f", worstCond32, worstRel32)
		}

	})

	t.Run("mmu", func(t *testing.T) {
		// Understanding, teacher forced.
		M := meta.MMU
		qi := DiMOOEncode(tk, q)
		// The release's image tokens (its encoder runs with TF32 convolutions
		// and picks other codes for some latents; Light's are strict F32's),
		// so the sequence is the release's.
		rel := meta.VQTokensTF32[1 : len(meta.VQTokensTF32)-1]
		gh := 0
		for _, x := range rel {
			if x == tok.Newline {
				gh++
			}
		}
		gw := (len(rel) - gh) / gh
		mseq, cs := DiMOOUnderstandSequence(qi, rel, gh, gw, M.GenLength, tok)
		if cs != M.CodeStart || !slices.Equal(mseq, M.Seq) {
			t.Fatalf("mmu sequence differs from the release's (code start %d vs %d, %d vs %d tokens)", cs, M.CodeStart, len(mseq), len(M.Seq))
		}
		mr := load("mmu.safetensors")
		cv := tensor.MustSlice[int64](mr["canvases"])
		G := M.GenLength
		k := 0
		nPlaced, nDiff, firstDiff, nDiff32, steps32 := 0, 0, -1, 0, 0
		// The F32 yardstick: each step at F32 from the release's canvas.
		var cv32 []int64
		if m32, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "mmu32.safetensors")}, device.CPU()); err == nil {
			cv32 = tensor.MustSlice[int64](m32["canvases32"])
		}
		spb := M.Steps / (M.GenLength / M.BlockLength)
		to := DiMOOTextOpts{GenLength: M.GenLength, BlockLength: M.BlockLength, Steps: M.Steps, StopAtEOS: M.EarlyStop != nil,
			Force: func(b, s int, x []int64) {
				k = b*spb + s
				if k < M.NSteps {
					copy(x[cs:cs+G], cv[k*G:(k+1)*G])
				}
			},
			OnStep: func(b, s int, x []int64) {
				if k+1 > M.NSteps {
					return
				}
				want := cv[(k+1)*G : (k+2)*G]
				prev := cv[k*G : (k+1)*G]
				for i := range G {
					if prev[i] == tok.Mask && want[i] != tok.Mask {
						nPlaced++
					}
					if x[cs+i] != want[i] {
						nDiff++
						if firstDiff < 0 {
							firstDiff = k
							t.Logf("mmu step %d: position %d is %d, the release's %d", k, i, x[cs+i], want[i])
						}
					}
				}
				if (k+1)*G <= len(cv32) {
					steps32++
					for i, w := range cv32[k*G : (k+1)*G] {
						if x[cs+i] != w {
							nDiff32++
						}
					}
				}
			}}
		t2 := time.Now()
		gen, err := m.GenerateText(append([]int64(nil), mseq...), cs, to)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("mmu teacher forced, %d steps in %.1f s (the release: %.1f s): %d tokens placed by the release, %d positions differ (first at step %d); release early stop: %v",
			M.NSteps, time.Since(t2).Seconds(), M.GenS, nPlaced, nDiff, firstDiff, M.EarlyStop)
		var ids []int32
		for _, t := range gen {
			if t < 126080 || t > 126345 {
				ids = append(ids, int32(t))
			}
		}
		t.Logf("mmu: Light (forced) %q; the release %q", tk.Decode(ids), M.Text)
		t.Logf("mmu: against the F32 yardstick (%d steps from the release's canvases): %d positions differ", steps32, nDiff32)
		if steps32 == 0 && nDiff > 0 {
			t.Errorf("mmu: %d positions differ from the release's canvases (no F32 yardstick)", nDiff)
		}
		if nDiff32 > 0 {
			t.Errorf("mmu: %d positions differ from the F32 yardstick's", nDiff32)
		}
	})
}

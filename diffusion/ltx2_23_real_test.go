package diffusion

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"light/device"
	"light/tensor"
)

// TestLTX23RealMatchesDiffusers replays scripts/verify/ref_ltx2_23_real.py
// (diffusers' LTX2Pipeline on diffusers/LTX-2.3-Distilled-Diffusers, BF16
// on CUDA, the distilled 8-step recipe without guidance) with Light on
// CUDA at BF16 from the reference's noise: the prompt's token ids (equal),
// the connectors' video and audio text states, the packed video and audio
// latents after every step, the video and (reported only) the waveform,
// time per step and peak memory (image_real_check_test.go). Writes
// light.json, light.png (the first frame) and light.mp4 (+ .wav).
//
// Bars (relative RMS, BF16 on both sides, as the image checks): text
// states 2e-2, the first step 3e-2, the last step and the video 8e-2, the
// audio latents the same as the video's; LIGHT_PORT_TOL_SCALE scales them.
// With LIGHT_REAL_VRAM_GB the transformer (38 GB at BF16) streams every
// block and Gemma 3 12B runs on the CPU.
//
// Then a teacher pass (ltx23Teacher; on the whole card, unless
// LIGHT_REAL_TEACHER=0): every step again from the reference's latents
// before it, which tells one step's error (a bug) from the free run's
// growth (BF16 drift carried by the steps).
//
//	LIGHT_LTX2_23_REF=<out>/ltx2_23 [LIGHT_LTX2_23_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestLTX23RealMatchesDiffusers -v -timeout 120m
func TestLTX23RealMatchesDiffusers(t *testing.T) {
	ltx23Real(t, newImageReal(t, "ltx2_23", "LIGHT_LTX2_23_REF", "LIGHT_LTX2_23_PIPE"), "one")
}

// TestLTX23TwoStageRealMatchesDiffusers is the spatial two-stage recipe
// (scripts/verify/ref_ltx2_23_up_real.py: the distilled pass at half the
// size, Lightricks' ltx-2.3-spatial-upscaler-x2 converted to diffusers, 3
// refinement steps at full size from re-noised latents) through
// GenerateTwoStage with the reference's noise for both stages; steps of
// both stages are numbered on (8, then 3). Bars as
// TestLTX23RealMatchesDiffusers.
//
//	LIGHT_LTX2_23_UP_REF=<out>/ltx2_23_up go test ./diffusion -run TestLTX23TwoStageRealMatchesDiffusers -v -timeout 120m
func TestLTX23TwoStageRealMatchesDiffusers(t *testing.T) {
	ltx23Real(t, newImageReal(t, "ltx2_23_up", "LIGHT_LTX2_23_UP_REF", "LIGHT_LTX2_23_PIPE"), "spatial")
}

// TestLTX23TemporalTwoStageRealMatchesDiffusers is the temporal recipe
// (scripts/verify/ref_ltx2_23_tup_real.py: the distilled pass at half the
// frames and frame rate, the temporal upscaler x2 converted to diffusers,
// the refinement at the full rate). Bars as TestLTX23RealMatchesDiffusers.
//
//	LIGHT_LTX2_23_TUP_REF=<out>/ltx2_23_tup go test ./diffusion -run TestLTX23TemporalTwoStageRealMatchesDiffusers -v -timeout 120m
func TestLTX23TemporalTwoStageRealMatchesDiffusers(t *testing.T) {
	ltx23Real(t, newImageReal(t, "ltx2_23_tup", "LIGHT_LTX2_23_TUP_REF", "LIGHT_LTX2_23_PIPE"), "temporal")
}

// ltx23Teacher is the teacher pass after the free run: the same options,
// every step started from the reference's video and audio latents before
// it (pre<2k> and pre<2k+1>: the recorder sees the video scheduler's step,
// then the audio one's, k numbered on through both stages), no decode.
// Per step it reports Light's velocities against the reference's (v<2k>,
// v<2k+1>: the velocity the scheduler stepped with, after the pipeline's
// x0 round trip), the latents after the step against step<k> /
// audio_step<k>, and the update error (|after - ref after| / |ref after -
// before|). With no bug the velocity error stays near the first step's at
// every step; the free run's errors instead grow with the step sizes (the
// distilled schedule's are 0.00625 four times, then 0.066, 0.18, 0.30 and
// 0.42). Fails a step whose video or audio velocity error is above
// realTeacherFactor times the first step's (at least realTolTeacherFloor),
// as the image checks' teacher pass does. ltx23Diag (ltx2_23_diag_test.go)
// then maps the error and, with the reference's LTX_REF_DIAG=1 pass, says
// which side carries it and from which block.
func ltx23Teacher(t *testing.T, r *imageReal, o LTX2Options, run func(LTX2Options) error, offset func() int) {
	t.Helper()
	type stepRec struct{ pv, pa, v, a, x, ax []float32 }
	steps := map[int]*stepRec{}
	o.SkipVideoDecode, o.DecodeAudio = true, false
	diag := newLTX23Diag(t, r)
	o.teach = &ltx2Teach{
		block: func(i, bi int, x, ax *tensor.Tensor) { diag.block(offset()+i, bi, x, ax) },
		before: func(i int, x, ax []float32) error {
			g := offset() + i
			kv, ka := fmt.Sprintf("pre%d", 2*g), fmt.Sprintf("pre%d", 2*g+1)
			pv, pa := r.refF32(kv), r.refF32(ka)
			if pv == nil || pa == nil {
				return fmt.Errorf("the reference has no %s / %s (written by ref_ltx2_23*_real.py since the teacher pass)", kv, ka)
			}
			if len(pv) != len(x) || len(pa) != len(ax) {
				return fmt.Errorf("%s / %s hold %d / %d values, Light's latents %d / %d", kv, ka, len(pv), len(pa), len(x), len(ax))
			}
			copy(x, pv)
			copy(ax, pa)
			steps[g] = &stepRec{pv: pv, pa: pa}
			return nil
		},
		vel: func(i int, v, a []float32) {
			if s := steps[offset()+i]; s != nil {
				s.v, s.a = slices.Clone(v), slices.Clone(a)
			}
		},
	}
	o.OnStep = func(i int, v, a *tensor.Tensor) {
		s := steps[offset()+i]
		if s == nil {
			return
		}
		var err error
		if s.x, err = hostF32(v); err == nil {
			s.ax, err = hostF32(a)
		}
		if err != nil {
			t.Errorf("teacher step %d: %v", offset()+i+1, err)
		}
	}
	if err := run(o); err != nil {
		t.Logf("teacher pass: %v", err)
		return
	}
	update := func(got, want, pre []float32) float64 {
		var d2, u2 float64
		for j := range want {
			d, u := float64(got[j])-float64(want[j]), float64(want[j])-float64(pre[j])
			d2, u2 = d2+d*d, u2+u*u
		}
		return math.Sqrt(d2 / math.Max(u2, 1e-30))
	}
	n := len(steps)
	velV, velA := make([]float64, n), make([]float64, n)
	sum := map[string]any{}
	r.teacher = sum
	for g := range n {
		s := steps[g]
		if s == nil || s.v == nil || s.x == nil {
			t.Errorf("teacher: step %d did not run", g+1)
			return
		}
		res := map[string]float64{}
		wv, wa := r.refF32(fmt.Sprintf("v%d", 2*g)), r.refF32(fmt.Sprintf("v%d", 2*g+1))
		if len(wv) == len(s.v) && len(wa) == len(s.a) {
			velV[g], _, _ = relRMS(s.v, wv)
			velA[g], _, _ = relRMS(s.a, wa)
			res["velocity_relative_rms"], res["audio_velocity_relative_rms"] = velV[g], velA[g]
		} else {
			velV[g], velA[g] = math.NaN(), math.NaN()
		}
		key, akey := fmt.Sprintf("step%d", g), fmt.Sprintf("audio_step%d", g)
		r.compare(fmt.Sprintf("teacher: latents after step %d", g+1), s.x, nil, key, "teacher/"+key, 0, false)
		r.compare(fmt.Sprintf("teacher: audio latents after step %d", g+1), s.ax, nil, akey, "teacher/"+akey, 0, false)
		uv, ua := math.NaN(), math.NaN()
		if w := r.refF32(key); len(w) == len(s.x) {
			uv = update(s.x, w, s.pv)
			res["update_relative_rms"] = uv
		}
		if w := r.refF32(akey); len(w) == len(s.ax) {
			ua = update(s.ax, w, s.pa)
			res["audio_update_relative_rms"] = ua
		}
		r.results[fmt.Sprintf("teacher/v%d", g)] = res
		t.Logf("teacher: step %d velocity relative RMS video %.3g, audio %.3g; update relative RMS video %.3g, audio %.3g",
			g+1, velV[g], velA[g], uv, ua)
	}
	diag.report(n, func(g int) ([]float32, []float32) { return steps[g].v, steps[g].a })
	for _, c := range []struct {
		what string
		errs []float64
	}{{"video", velV}, {"audio", velA}} {
		e1 := c.errs[0]
		if math.IsNaN(e1) {
			t.Logf("teacher: the reference has no %s velocities (v<i>): no bar", c.what)
			continue
		}
		bar := math.Max(realTeacherFactor*e1, realTolTeacherFloor)
		worst, at := 0.0, 0
		for g, e := range c.errs {
			if e > worst {
				worst, at = e, g
			}
			if !(e <= bar) {
				t.Errorf("teacher: step %d %s velocity error %.3g > %.3g (%g x step 1's %.3g, at least %g): more than BF16 drift",
					g+1, c.what, e, bar, realTeacherFactor, e1, realTolTeacherFloor)
			}
		}
		t.Logf("teacher: %s velocity error step 1 %.3g, worst step %d %.3g, bar %.3g", c.what, e1, at+1, worst, bar)
		sum[c.what+"_step1"], sum[c.what+"_worst"], sum[c.what+"_worst_step"], sum[c.what+"_bar"] = e1, worst, at+1, bar
	}
	if !math.IsNaN(velV[0]) && !math.IsNaN(velA[0]) {
		sum["velocity_video"], sum["velocity_audio"] = velV, velA
	}
}

func ltx23Real(t *testing.T, r *imageReal, mode string) {
	if got := r.RawString("mode"); got != mode {
		t.Fatalf("%s is a %q reference, not %q", r.dir, got, mode)
	}
	lo := LTX2LoadOptions{Storage16: true, Sequential: true}
	if r.lowMem {
		lo.StreamBlocks, lo.EncoderDevice = true, device.CPU()
	}
	if up := r.RawString("upsampler"); up != "" {
		if mode == "temporal" {
			lo.TemporalUpsampler = filepath.Join(r.dir, up)
		} else {
			lo.Upsampler = filepath.Join(r.dir, up)
		}
	}
	p, err := LoadLTX2(r.repo, r.dev, lo)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	L := r.RawInt("max_seq", 1024)
	ids, err := p.tokenize(r.meta.Prompt, L)
	if err != nil {
		t.Fatal(err)
	}
	r.CompareIDs(ids)

	audio := map[int][]float32{}
	offset := 0
	stage1 := r.RawInt("stage1_steps", len(LTX2DistilledSigmas))
	o := LTX2Options{PromptIDs: ids, Width: r.meta.Width, Height: r.meta.Height, Frames: r.RawInt("frames", 49),
		FPS: r.RawFloat("fps", 24), Sigmas: LTX2DistilledSigmas, NoShift: true, Guidance: 1, Modality: 1,
		MaxSequenceLength: L, Latents: r.Ref("noise"), AudioLatents: r.Ref("audio_noise"), DecodeAudio: true,
		OnStep: func(i int, v, a *tensor.Tensor) {
			r.Step(offset+i, v)
			if h, err := hostF32(a); err == nil {
				audio[offset+i] = h
			}
		}}
	run := func(o LTX2Options) (*LTX2Result, error) {
		offset = 0
		if mode == "one" {
			return p.Generate(o)
		}
		return p.GenerateTwoStage(o, LTX2TwoStage{Temporal: mode == "temporal", Noise: r.Ref("noise2"),
			AudioNoise: r.Ref("audio_noise2"), OnStage: func(s int) {
				if s == 2 {
					offset = stage1
				}
			}})
	}
	res, err := run(o)
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	if p.prompt.video != nil {
		r.Compare("connector video states", p.prompt.video, "conn_video", portTol(realTolEmbeds))
		r.Compare("connector audio states", p.prompt.audio, "conn_audio", portTol(realTolEmbeds))
	} else {
		t.Log("the connector states were released: not compared")
	}
	r.CompareStepsTol(portTol(realTolStep1), portTol(realTolLatents))
	n := len(r.marks)
	for i := range n {
		a, ok := audio[i]
		if !ok {
			continue
		}
		tol := 0.0
		switch i {
		case 0:
			tol = realTolStep1
		case n - 1:
			tol = realTolLatents
		}
		r.CompareF32(fmt.Sprintf("audio latents after step %d", i+1), a, nil, fmt.Sprintf("audio_step%d", i), portTol(tol))
	}
	r.Compare("video", res.Video, "video", portTol(realTolImage))
	if res.Audio != nil {
		r.Compare("waveform", res.Audio, "wav", 0)
	}
	if _, err := SaveLTX2(filepath.Join(r.dir, "light"+r.suffix+".mp4"), res, o.FPS); err != nil {
		t.Log(err)
	}
	if r.lowMem || os.Getenv("LIGHT_REAL_TEACHER") == "0" {
		t.Log("teacher pass: off (LIGHT_REAL_TEACHER=0 or LIGHT_REAL_VRAM_GB)")
	} else {
		// The teacher's text states: the reference's connector outputs
		// (the transformer alone is under test), unless
		// LIGHT_LTX2_TEACHER_TEXT=light; Generate reuses the cached prompt.
		if os.Getenv("LIGHT_LTX2_TEACHER_TEXT") != "light" && mode == "one" && p.prompt.video != nil {
			cv, err1 := r.refAs("conn_video", p.prompt.video)
			ca, err2 := r.refAs("conn_audio", p.prompt.audio)
			if err1 == nil && err2 == nil {
				p.prompt.video, p.prompt.audio = cv, ca
				t.Log("teacher pass: on the reference's connector states (LIGHT_LTX2_TEACHER_TEXT=light for Light's)")
			} else {
				t.Logf("teacher pass: Light's connector states (%v, %v)", err1, err2)
			}
		} else {
			t.Log("teacher pass: on Light's connector states")
		}
		ltx23Teacher(t, r, o, func(o LTX2Options) error { _, err := run(o); return err }, func() int { return offset })
	}
	first, err := res.Video.Narrow(2, 0, 1)
	if err == nil {
		first, err = first.Contiguous()
	}
	if err == nil {
		first, err = first.Reshape(1, 3, res.Video.Dim(3), res.Video.Dim(4))
	}
	if err != nil {
		t.Fatal(err)
	}
	r.Finish(first)
}

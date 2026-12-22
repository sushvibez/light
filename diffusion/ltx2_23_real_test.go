package diffusion

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// Teacher-pass bars against diffusers with F32 activations (relative RMS
// of the velocity per step; LIGHT_PORT_TOL_SCALE scales them). The real
// run measured Light at 0.3 to 1.9 % (video) and 0.14 to 0.34 % (audio).
const (
	ltx23TolTeacherF32Video = 3e-2
	ltx23TolTeacherF32Audio = 1e-2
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
//
// With the reference's LTX_REF_DIAG=1 pass (ref_diag.safetensors) the
// yardstick is diffusers with F32 activations: the teacher pass's
// per-step velocities against its per-step calls (vf32_<g>, avf32_<g>) at
// ltx23TolTeacherF32Video / Audio, and the free run (ltx23FreeRun)
// against its F32-activation free runs, with Light in the same arithmetic
// (ltx23ActEnv): LIGHT_LTX2_F32_ACT=1 against f32_*, =exact against
// x32_*, at the usual bars, on the reference's connector states. Light's
// default arithmetic (BF16 flash attention) holds only step 1 there. The
// BF16 numbers are then logged only: per step the BF16 reference is 1.5
// to 14 % off its own F32-activation pass, Light 0.3 to 4 % (video) and
// 0.15 to 0.6 % (audio).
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
// which side carries it and from which block. With exact (Light's
// LIGHT_LTX2_F32_ACT=exact arithmetic: unrounded linear inputs) the
// F32-activation bars are information only: those calls round the
// linears' inputs, which alone moves a step's velocity by up to 3 %; the
// exact free run against x32_* holds the bars instead.
func ltx23Teacher(t *testing.T, r *imageReal, o LTX2Options, run func(LTX2Options) error, offset func() int, exact bool) {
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
	vel := func(g int) ([]float32, []float32) { return steps[g].v, steps[g].a }
	diag.report(n, vel)
	if f32V, f32A := ltx23TeacherF32(r, n, vel); f32V != nil {
		// The F32-activation yardstick: diffusers' BF16 run is itself 1.5 to
		// 14 % off it per step (Light 0.3 to 1.9 %), so the bars hold
		// against it and the BF16 errors above are information.
		for _, c := range []struct {
			what     string
			errs, bf []float64
			bar      float64
		}{{"video", f32V, velV, portTol(ltx23TolTeacherF32Video)}, {"audio", f32A, velA, portTol(ltx23TolTeacherF32Audio)}} {
			worst, at := 0.0, 0
			for g, e := range c.errs {
				if e > worst {
					worst, at = e, g
				}
				if !(e <= c.bar) && !exact {
					t.Errorf("teacher: step %d %s velocity %.3g from diffusers with F32 activations > %.3g (the BF16 reference: %.3g)",
						g+1, c.what, e, c.bar, c.bf[g])
				}
			}
			note := "BF16 reference: information only"
			if exact {
				note = "information only: Light's linears take unrounded inputs, these calls rounded ones"
			}
			t.Logf("teacher: %s velocity against diffusers with F32 activations: step 1 %.3g, worst step %d %.3g, bar %.3g (%s)",
				c.what, c.errs[0], at+1, worst, c.bar, note)
			sum[c.what+"_f32_step1"], sum[c.what+"_f32_worst"], sum[c.what+"_f32_worst_step"], sum[c.what+"_f32_bar"] = c.errs[0], worst, at+1, c.bar
			sum["velocity_"+c.what+"_f32"] = c.errs
		}
		sum["bars_against"] = "f32_activations"
		if !math.IsNaN(velV[0]) && !math.IsNaN(velA[0]) {
			sum["velocity_video"], sum["velocity_audio"] = velV, velA
		}
		return
	}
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

// ltx23ActEnv reads the free run's arithmetic and text states (the text
// states only in mode "one": the two-stage checks always use Light's):
//
//	LIGHT_LTX2_F32_ACT=""     Light's default: 16-bit linears on BF16-rounded
//	                          inputs (F32 accumulate), self-attention in the BF16
//	                          flash kernel, everything else F32
//	LIGHT_LTX2_F32_ACT=1      the attention at F32 too: diffusers' F32-activation
//	                          pass (LTX_REF_DIAG=1, f32_*) operation for operation
//	LIGHT_LTX2_F32_ACT=exact  also the linears' inputs unrounded (the BF16
//	                          weights widened in the matmul): the reference's
//	                          exact free run (x32_*)
//	LIGHT_LTX2_FREE_TEXT=ref|light  the free run's connector states: the
//	                          reference's or Light's (default: the reference's
//	                          with LIGHT_LTX2_F32_ACT set, else Light's)
//
// A non-default choice tags the outputs (light<suffix>.json and so on).
func ltx23ActEnv(t *testing.T, r *imageReal, mode string) (act string, freeRef bool) {
	switch v := os.Getenv("LIGHT_LTX2_F32_ACT"); v {
	case "", "0":
	case "1", "f32":
		act = "f32"
	case "exact":
		act = "exact"
	default:
		t.Fatalf("LIGHT_LTX2_F32_ACT=%q: want 1 or exact", v)
	}
	switch v := os.Getenv("LIGHT_LTX2_FREE_TEXT"); v {
	case "":
		freeRef = act != ""
	case "ref":
		freeRef = true
	case "light":
	default:
		t.Fatalf("LIGHT_LTX2_FREE_TEXT=%q: want ref or light", v)
	}
	if mode != "one" {
		freeRef = false // the reference's text states feed the one-pass run only
	}
	if act != "" {
		r.suffix += "-" + act
	}
	if freeRef != (act != "") {
		if freeRef {
			r.suffix += "-reftext"
		} else {
			r.suffix += "-lighttext"
		}
	}
	t.Logf("arithmetic: %s; free run text states: %s", map[string]string{"": "default (BF16 flash attention, BF16-rounded linear inputs)",
		"f32":   "F32 attention, BF16-rounded linear inputs (LIGHT_LTX2_F32_ACT=1)",
		"exact": "F32 attention, unrounded linear inputs (LIGHT_LTX2_F32_ACT=exact)"}[act],
		map[bool]string{true: "the reference's", false: "Light's"}[freeRef])
	return act, freeRef
}

// ltx23FreeRun compares the free run (the latents after every step, the
// video, the waveform) with the reference's runs. Without the reference's
// LTX_REF_DIAG=1 pass the bars hold against its BF16 run. With it, the
// yardstick is the reference's run in Light's arithmetic: f32_* for
// LIGHT_LTX2_F32_ACT=1, x32_* for exact (f32_* when the reference has no
// exact run), held to the usual bars (step 1 realTolStep1, the last step
// and the video realTolLatents / realTolImage); every other run is logged
// with the same numbers as information bars. Light's default arithmetic
// (BF16 flash attention) has no free-run yardstick of its own, so then
// only step 1 against f32_* is held. Against f32_* (LIGHT_LTX2_F32_ACT=1)
// a step or the video is held only where f32_* and x32_* agree within its
// bar: the two differ by the linears' input rounding alone, and where that
// moves diffusers' own trajectory past the bar (LTX-2.5's last steps: 10 %)
// the bar cannot tell a bug from rounding; exact against x32_* holds it
// instead. Per step it then logs one line per run, and the references' own
// distances (BF16 vs F32, F32 vs exact), so a step where Light leaves a
// trajectory the references keep shows.
func ltx23FreeRun(t *testing.T, r *imageReal, mode, act string, res *LTX2Result, audio map[int][]float32) {
	n := len(r.marks)
	stepTol := func(i int) float64 {
		switch i {
		case 0:
			return realTolStep1
		case n - 1:
			return realTolLatents
		}
		return 0
	}
	diag := ltx23LoadDiag(t, r) > 0 && r.Ref("f32_step0") != nil
	hasX32 := diag && r.Ref("x32_step0") != nil
	type run struct{ prefix, name string }
	runs := []run{{"", "BF16 reference"}}
	if diag {
		runs = append(runs, run{"f32_", "F32-activation reference"})
	}
	if hasX32 {
		runs = append(runs, run{"x32_", "exact-F32 reference"})
	}
	yard := ""
	switch {
	case !diag:
		if mode == "one" {
			t.Log("free run: bars against the BF16 reference (no f32_* free run: LTX_REF_DIAG=1 for ref_ltx2_23_real.py)")
		}
	case act == "exact" && hasX32:
		yard = "x32_"
	case act == "exact":
		yard = "f32_"
		t.Log("free run: the reference has no exact-F32 free run (x32_*): bars against f32_*, which rounds the linears' inputs")
	case act == "f32":
		yard = "f32_"
	default:
		yard = "f32_"
		t.Log("free run: Light's default arithmetic (BF16 flash attention): only step 1 is held to f32_*, the rest is information (LIGHT_LTX2_F32_ACT=1 or exact for the bars)")
	}
	if diag {
		t.Logf("free run: bars against %s*; the other references' numbers are information", yard)
	}
	// chaotic reports, for the f32_* yardstick, whether rounding alone
	// (f32_* vs x32_*) already moves the reference past bar at key.
	chaotic := func(key string, bar float64) bool {
		if yard != "f32_" || act != "f32" || !hasX32 || bar <= 0 {
			return false
		}
		a, b := r.refF32("f32_"+key), r.refF32("x32_"+key)
		if len(a) == 0 || len(a) != len(b) {
			return false
		}
		d, _, _ := relRMS(a, b)
		if d > bar {
			t.Logf("free run: %s not held to f32_*: diffusers' own F32-activation and exact runs already differ by %.3g there (bar %.3g)", key, d, bar)
			return true
		}
		return false
	}
	for _, rn := range runs {
		enforce := (!diag && rn.prefix == "") || (diag && rn.prefix == yard)
		holdAll := enforce && (act != "" || !diag)
		what := ""
		if rn.prefix != "" {
			what = rn.name + ": "
		}
		vs, as := make([]float64, n), make([]float64, n)
		for i := range n {
			vs[i], as[i] = math.NaN(), math.NaN()
			bar := portTol(stepTol(i))
			hold := enforce && (holdAll || i == 0)
			holdV := hold && !chaotic(fmt.Sprintf("step%d", i), bar)
			holdA := hold && !chaotic(fmt.Sprintf("audio_step%d", i), bar)
			if v, ok := r.steps[i]; ok {
				if e, ok := r.compare(fmt.Sprintf("%slatents after step %d", what, i+1), v, nil, fmt.Sprintf("%sstep%d", rn.prefix, i),
					fmt.Sprintf("%sstep%d", rn.prefix, i), bar, holdV); ok {
					vs[i] = e
				}
			}
			if a, ok := audio[i]; ok {
				if e, ok := r.compare(fmt.Sprintf("%saudio latents after step %d", what, i+1), a, nil, fmt.Sprintf("%saudio_step%d", rn.prefix, i),
					fmt.Sprintf("%saudio_step%d", rn.prefix, i), bar, holdA); ok {
					as[i] = e
				}
			}
		}
		if g, err := hostF32(res.Video); err == nil {
			holdVideo := holdAll && !(enforce && chaotic("video", portTol(realTolImage)))
			r.compare(what+"video", g, res.Video.Shape().Dims(), rn.prefix+"video", rn.prefix+"video", portTol(realTolImage), holdVideo)
		} else {
			t.Fatal(err)
		}
		if res.Audio != nil {
			r.Compare(what+"waveform", res.Audio, rn.prefix+"wav", 0)
		}
		if diag {
			t.Logf("free run vs %s by step: video %.3g, audio %.3g", rn.name, vs, as)
			r.results["free_run_by_step/"+rn.name] = map[string]any{"video": vs, "audio": as}
		}
	}
	if !diag {
		return
	}
	// The references' own distances per step: how far their arithmetic
	// alone moves the trajectory.
	for _, pair := range [][2]run{{runs[0], runs[1]}, {runs[1], runs[len(runs)-1]}} {
		if pair[0] == pair[1] {
			continue
		}
		vs, as := make([]float64, n), make([]float64, n)
		for i := range n {
			vs[i], as[i] = math.NaN(), math.NaN()
			if a, b := r.refF32(fmt.Sprintf("%sstep%d", pair[0].prefix, i)), r.refF32(fmt.Sprintf("%sstep%d", pair[1].prefix, i)); len(a) == len(b) && len(a) > 0 {
				vs[i], _, _ = relRMS(a, b)
			}
			if a, b := r.refF32(fmt.Sprintf("%saudio_step%d", pair[0].prefix, i)), r.refF32(fmt.Sprintf("%saudio_step%d", pair[1].prefix, i)); len(a) == len(b) && len(a) > 0 {
				as[i], _, _ = relRMS(a, b)
			}
		}
		t.Logf("free run: the %s vs the %s by step (reference only): video %.3g, audio %.3g", pair[0].name, pair[1].name, vs, as)
		r.results["reference_by_step/"+pair[0].name+" vs "+pair[1].name] = map[string]any{"video": vs, "audio": as}
		if pair[0].prefix == "" {
			r.results["reference_bf16_vs_f32_last_step"] = vs[n-1]
		}
	}
}

func ltx23Real(t *testing.T, r *imageReal, mode string) {
	if got := r.RawString("mode"); got != mode {
		t.Fatalf("%s is a %q reference, not %q", r.dir, got, mode)
	}
	act, freeRef := ltx23ActEnv(t, r, mode)
	lo := LTX2LoadOptions{Storage16: true, Sequential: true, F32Attention: act != "", ExactLinears: act == "exact"}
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
	if freeRef {
		// The free run on the reference's connector states, as the teacher
		// pass: Light's own are compared first, then replaced in the prompt
		// cache Generate reuses.
		if p.TextEncoder == nil {
			if err := p.loadEncoder(); err != nil {
				t.Fatal(err)
			}
		}
		v, a, err := p.EncodeIDs(ids, L)
		if err != nil {
			t.Fatal(err)
		}
		r.Compare("connector video states", v, "conn_video", portTol(realTolEmbeds))
		r.Compare("connector audio states", a, "conn_audio", portTol(realTolEmbeds))
		cv, err1 := r.refAs("conn_video", v)
		ca, err2 := r.refAs("conn_audio", a)
		if err1 != nil || err2 != nil {
			t.Fatalf("free run on the reference's text states: %v, %v", err1, err2)
		}
		p.prompt = ltx2Prompt{video: cv, audio: ca, ids: ids, posKey: fmt.Sprint(ids, "|", L),
			key: fmt.Sprint(ids, "|", []int64(nil), "|", L), encodes: 1}
		t.Log("free run: on the reference's connector states (LIGHT_LTX2_FREE_TEXT=light for Light's)")
	}
	res, err := run(o)
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	switch {
	case freeRef:
	case p.prompt.video != nil:
		r.Compare("connector video states", p.prompt.video, "conn_video", portTol(realTolEmbeds))
		r.Compare("connector audio states", p.prompt.audio, "conn_audio", portTol(realTolEmbeds))
	default:
		t.Log("the connector states were released: not compared")
	}
	ltx23FreeRun(t, r, mode, act, res, audio)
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
		ltx23Teacher(t, r, o, func(o LTX2Options) error { _, err := run(o); return err }, func() int { return offset }, act == "exact")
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

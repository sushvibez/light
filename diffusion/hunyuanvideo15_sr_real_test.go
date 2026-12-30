package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestHunyuanVideo15SRRealMatchesRelease replays
// scripts/verify/ref_hunyuanvideo15_sr_real.py (diffusers' 480p text-to-video
// pipeline at the release's settings, then the release's super-resolution
// loop to 720p, BF16) with Light on CUDA: LIGHT_HV15_MODEL is the pipeline
// folder, LIGHT_HV15_SR the release folder (transformer/720p_sr_distilled,
// upsampler/720p_sr_distilled), LIGHT_HV15_SRREF the script's output. The
// weights' licence does not cover the EU, the UK or South Korea.
//
// 1. The SR stage on the reference's base latents and noise: the
// upsampler (on F32-resized latents, against the reference's F32 path),
// each step teacher-forced (the update against the reference's), then a
// free run. 2. Light's whole clip from the reference's base noise: its own
// prompt states, base stage and SR stage (the reference's SR noise),
// written to LIGHT_HV15_SRREF/light_base.mp4 and light_sr.mp4 beside the
// reference's base.mp4 and sr.mp4.
func TestHunyuanVideo15SRRealMatchesRelease(t *testing.T) {
	modelDir, srDir, refDir := os.Getenv("LIGHT_HV15_MODEL"), os.Getenv("LIGHT_HV15_SR"), os.Getenv("LIGHT_HV15_SRREF")
	if modelDir == "" || srDir == "" || refDir == "" {
		t.Skip("set LIGHT_HV15_MODEL, LIGHT_HV15_SR and LIGHT_HV15_SRREF")
	}
	if !device.CUDAAvailable() {
		t.Skip("needs CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Prompt  string `json:"prompt"`
		Frames  int    `json:"frames"`
		Steps   int    `json:"steps"`
		SR      string `json:"sr"`
		SRSteps int    `json:"sr_steps"`
		SRW     int    `json:"sr_width"`
		SRH     int    `json:"sr_height"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(refDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f := func(n string) []float32 {
		x, ok := ref[n]
		if !ok {
			t.Fatalf("no %s in the reference", n)
		}
		return tensor.MustSlice[float32](x)
	}
	relRMS := func(got, want []float32) float64 {
		var num, den float64
		for i := range want {
			d := float64(got[i]) - float64(want[i])
			num += d * d
			den += float64(want[i]) * float64(want[i])
		}
		return math.Sqrt(num / max(den, 1e-30))
	}
	rel := func(what string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Errorf("%s: %d values, want %d", what, len(got), len(want))
			return
		}
		r := relRMS(got, want)
		t.Logf("%s: relative RMS %.3g", what, r)
		if r > tol {
			t.Errorf("%s differs (relative RMS %.3g > %.3g)", what, r, tol)
		}
	}
	start := time.Now()
	p, err := LoadHunyuanVideo15(modelDir, dev, HunyuanVideo15LoadOptions{Storage16: true})
	if err != nil {
		t.Fatal(err)
	}
	sr, err := LoadHunyuanVideo15SR(srDir, c.SR, nil)
	if err != nil {
		t.Fatal(err)
	}
	sr.Keep = true // three runs below
	t.Logf("loaded in %.1f s", time.Since(start).Seconds())
	const W, H = 848, 480
	T, h, w := (c.Frames-1)/4+1, H/16, W/16
	if sw, sh := HunyuanVideo15SRSize(W, H, sr.Size); sw != c.SRW || sh != c.SRH {
		t.Errorf("SR size %dx%d, want %dx%d", sw, sh, c.SRW, c.SRH)
	}
	e, err := p.Encode(HunyuanVideo15Options{Prompt: c.Prompt}, W, H, p.Guidance > 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("prompt: %d Qwen tokens (template included), glyph text %v", len(e.IDs), e.Glyph != nil)

	// 1. The SR stage on the reference's base latents.
	traj := func(i int) []float32 {
		if i == 0 {
			return f("sr_noise")
		}
		return f("sr_step" + strconv.Itoa(i-1))
	}
	so := HunyuanVideo15SROptions{Steps: c.SRSteps, Noise: f("sr_noise"), LQNoise: f("lq_noise")}
	so.OnUpsampled = func(up []float32) {
		rel("upsampler (F32-resized input) vs the reference's F32 path", up, f("up_f32"), 1e-3)
		t.Logf("upsampler: Light %.3g from the release's path (BF16 resize)", relRMS(up, f("up")))
	}
	so.OnStep = func(i int, v []float32) {
		x, want := traj(i), f("sr_step"+strconv.Itoa(i))
		d, dw := make([]float32, len(v)), make([]float32, len(v))
		for j := range v {
			d[j], dw[j] = v[j]-x[j], want[j]-x[j]
		}
		rel("SR step "+strconv.Itoa(i+1)+" update, teacher-forced", d, dw, 0.1)
		copy(v, want)
	}
	t0 := time.Now()
	if _, _, _, err := p.SuperResolve(sr, f("base"), T, h, w, e, so); err != nil {
		t.Fatal(err)
	}
	t.Logf("SR teacher-forced: %.1f s", time.Since(t0).Seconds())
	so.OnUpsampled, so.OnStep = nil, func(i int, v []float32) {
		t.Logf("SR step %d (free): latents %.3g from the reference's", i+1, relRMS(v, f("sr_step"+strconv.Itoa(i))))
	}
	t0 = time.Now()
	x, _, _, err := p.SuperResolve(sr, f("base"), T, h, w, e, so)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("SR free run: %.1f s", time.Since(t0).Seconds())
	rel("SR final latents (free run on the reference's base)", x, f("sr"), 0.15)

	// 2. Light's whole clip from the same noise.
	so.OnStep = nil
	var first, last time.Time
	gen := time.Now()
	r, err := p.Generate(HunyuanVideo15Options{Prompt: c.Prompt, Width: W, Height: H, Frames: c.Frames, Steps: c.Steps,
		Noise: f("noise"), Embeds: e, SR: sr, SROptions: so, BaseVideo: true,
		OnStep: func(i int, _ []float32) {
			if i == 0 {
				first = time.Now()
			}
			last = time.Now()
		}})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("whole clip in %.1f s (base %.2f s a step, steps 2..%d)", time.Since(gen).Seconds(),
		last.Sub(first).Seconds()/float64(max(c.Steps-1, 1)), c.Steps)
	t.Logf("base latents: Light %.3g from the reference's (both BF16, %d steps with guidance %.0f)",
		relRMS(r.BaseLatents, f("base")), c.Steps, p.Guidance)
	t.Logf("SR latents: Light's clip %.3g from the reference's", relRMS(r.Latents, f("sr")))
	if r.Width != c.SRW || r.Height != c.SRH {
		t.Errorf("clip %dx%d, want %dx%d", r.Width, r.Height, c.SRW, c.SRH)
	}
	for name, v := range map[string]*tensor.Tensor{"light_base.mp4": r.BaseVideo, "light_sr.mp4": r.Video} {
		if err := SaveWanVideo(filepath.Join(refDir, name), v, 24); err != nil {
			t.Error(err)
		}
	}
}

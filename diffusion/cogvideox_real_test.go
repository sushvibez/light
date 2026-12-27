package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

// CogVideoX-5B and -2B on real weights against diffusers' CogVideoXPipeline
// (scripts/verify/ref_cogvideox_real.py <zai-org/CogVideoX-5b or -2b folder>
// <out>), both with the release's 16-bit weights (BF16 for the 5B, FP16 for
// the 2B; the keys named _bf16 hold that run). Each stage is fed the
// reference's own input:
//   - the T5 ids, and the prompt states (bar: twice diffusers' own 16-bit
//     error from F32, plus 1e-3)
//   - the transformer at three steps of the run on the run's own latents
//     (bar: twice diffusers' 16-bit error from its F32 call, plus 5e-3)
//   - the DDIM step with dynamic CFG on the reference's predictions (1e-2:
//     the reference rounds its latents to 16 bits after every step)
//   - the VAE decode of the reference's final latents against diffusers'
//     F32 decode (mean 2e-3); tiled as diffusers' enable_tiling() when the
//     reference was ("tiled": CogVideoX 1.5 at 1360x768), and then Light's
//     whole decode is tried too, its peak device memory logged against
//     the estimate that picks tiling
//
// Then Light's own 50-step loop from the reference noise and text states.
// Over 50 guided steps the release's 16-bit run itself drifts far from the
// same run at F32 (scripts/verify/ref_cogvideox_real_f32.py <folder> <out>:
// the 5B's latents 0.42, frames 0.092 on average), so Light's final latents and
// frames are held to that F32 run: no further from it than half the 16-bit
// run's distance. Runs when LIGHT_COGVIDEOX_REF names <out>;
// writes <out>/cog_light.mp4.
func TestCogVideoXRealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_COGVIDEOX_REF")
	if dir == "" {
		t.Skip("LIGHT_COGVIDEOX_REF not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "cog.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Pipe, Prompt                 string
		Width, Height, Frames, Steps int
		Guidance, FPS                float64
		Timesteps                    []int
		TFSteps                      []int `json:"tf_steps"`
		Timing                       map[string]float64
		VAETiling                    bool `json:"vae_tiling"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "cog.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("needs CUDA")
	}
	p, err := LoadCogVideoX(meta.Pipe, dev)
	if err != nil {
		t.Fatal(err)
	}
	if os.Getenv("LIGHT_COGVIDEOX_F32") == "1" { // a diagnostic run: T5 and the transformer at F32
		p.Storage16 = false
		t.Log("T5 and the transformer at F32 (LIGHT_COGVIDEOX_F32)")
	}
	if got := p.Sched.Timesteps(meta.Steps); !slices.Equal(got, meta.Timesteps) {
		t.Fatalf("timesteps %v, want %v", got, meta.Timesteps)
	}
	host := func(x *tensor.Tensor) []float32 {
		t.Helper()
		c, err := toF32Dev(x, device.CPU())
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	relRMS := func(name string, got *tensor.Tensor, want []float32) float64 {
		t.Helper()
		g := host(got)
		if len(g) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(g), len(want))
		}
		var d, s float64
		for i, w := range want {
			e := float64(g[i] - w)
			d += e * e
			s += float64(w) * float64(w)
		}
		return math.Sqrt(d / s)
	}
	meanAbs := func(name string, got *tensor.Tensor, want []float32) float64 {
		t.Helper()
		g := host(got)
		if len(g) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(g), len(want))
		}
		var s float64
		for i, w := range want {
			s += math.Abs(float64(g[i] - w))
		}
		return s / float64(len(want))
	}
	f32 := func(k string) []float32 {
		x, ok := ref[k]
		if !ok {
			t.Fatalf("reference has no %s", k)
		}
		return tensor.MustSlice[float32](x)
	}
	on := func(k string) *tensor.Tensor {
		x, err := ref[k].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	check := func(what string, d, bar float64) {
		t.Helper()
		if !(d <= bar) {
			t.Errorf("%s: %.4g, bar %.4g", what, d, bar)
		} else {
			t.Logf("%s: %.4g (bar %.4g)", what, d, bar)
		}
	}

	// T5.
	if ids := CogVideoXPromptIDs(p.Tok, meta.Prompt, CogVideoXMaxText); !slices.Equal(ids, tensor.MustSlice[int64](ref["ids"])) {
		t.Errorf("prompt ids differ")
	}
	if ids := CogVideoXPromptIDs(p.Tok, "", CogVideoXMaxText); !slices.Equal(ids, tensor.MustSlice[int64](ref["neg_ids"])) {
		t.Errorf("negative prompt ids differ")
	}
	start := time.Now()
	pos, neg, err := p.encode(CogVideoXOptions{Prompt: meta.Prompt, Guidance: meta.Guidance})
	if err != nil {
		t.Fatal(err)
	}
	theirs := relRMS("diffusers' 16-bit states", ref["pos_bf16"], f32("pos_f32"))
	t.Logf("T5 in %.0f s; prompt states %.4g from diffusers' 16-bit, negative %.4g", time.Since(start).Seconds(),
		relRMS("pos", pos, f32("pos_bf16")), relRMS("neg", neg, f32("neg_bf16")))
	check(fmt.Sprintf("prompt states from F32 (diffusers' 16-bit: %.4g)", theirs), relRMS("pos", pos, f32("pos_f32")), 2*theirs+1e-3)
	pos, neg = nil, nil
	releaseMemory()

	// The transformer at the teacher-forced steps.
	start = time.Now()
	if err := p.LoadTransformer(); err != nil {
		t.Fatal(err)
	}
	t.Logf("transformer loaded in %.0f s (weights %v, T5 %v)", time.Since(start).Seconds(), p.TransformerDType, p.EncoderDType)
	posR, negR := on("pos_bf16"), on("neg_bf16")
	st := newCogStepper(p.Sched, meta.Steps, false, nil)
	for _, i := range meta.TFSteps {
		ts := meta.Timesteps[i]
		x := on(fmt.Sprintf("x_%d", i))
		start := time.Now()
		c, err := p.Transformer.Forward(x, float32(ts), posR)
		if err != nil {
			t.Fatal(err)
		}
		u, err := p.Transformer.Forward(x, float32(ts), negR)
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(start).Seconds() / 2
		theirs := relRMS("diffusers' 16-bit call", ref[fmt.Sprintf("cond_%d", i)], f32(fmt.Sprintf("cond32_%d", i)))
		t.Logf("step %d (t = %d, %.1f s a call): cond %.4g, uncond %.4g from diffusers' 16-bit", i, ts, el,
			relRMS("cond", c, f32(fmt.Sprintf("cond_%d", i))), relRMS("uncond", u, f32(fmt.Sprintf("uncond_%d", i))))
		check(fmt.Sprintf("step %d cond call from diffusers' F32 (its 16-bit: %.4g)", i, theirs),
			relRMS("cond", c, f32(fmt.Sprintf("cond32_%d", i))), 2*theirs+5e-3)

		// The guided DDIM step on the reference's own predictions.
		rc, ru := on(fmt.Sprintf("cond_%d", i)), on(fmt.Sprintf("uncond_%d", i))
		d, err := ops.Sub(rc, ru)
		if err != nil {
			t.Fatal(err)
		}
		v, err := lin(1, ru, CogVideoXGuidance(meta.Guidance, ts, meta.Steps, true), d)
		if err != nil {
			t.Fatal(err)
		}
		next, err := st.step(v, ts, -1, x)
		if err != nil {
			t.Fatal(err)
		}
		want := "latents"
		if i+1 < meta.Steps {
			want = fmt.Sprintf("x_%d", i+1)
		}
		check(fmt.Sprintf("step %d DDIM step to %s", i, want), relRMS("step", next, f32(want)), 1e-2)
	}
	posR, negR = nil, nil
	releaseMemory()

	// Light's own loop from the reference noise and text states.
	start = time.Now()
	tiling := "off"
	if meta.VAETiling {
		tiling = "on"
	}
	r, err := p.Generate(CogVideoXOptions{Prompt: meta.Prompt, Width: meta.Width, Height: meta.Height, Frames: meta.Frames, VAETiling: tiling,
		Steps: meta.Steps, Guidance: meta.Guidance, Latents: on("noise"), PromptStates: on("pos_bf16"), NegativeStates: on("neg_bf16"),
		OnStep: func(s, n int) {
			if s%10 == 0 {
				t.Logf("step %d/%d at %.0f s", s, n, time.Since(start).Seconds())
			}
		}})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d steps and the decode in %.0f s (diffusers: loop %.0f s, 16-bit decode %.0f s)", meta.Steps,
		time.Since(start).Seconds(), meta.Timing["loop_s"], meta.Timing["decode_bf16_s"])
	want16, err := npy.ReadFile(filepath.Join(dir, "frames_bf16.npy"), device.CPU()) // (1, 3, F, H, W)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Video.Shape().Equal(want16.Shape()) {
		t.Fatalf("video %v, want %v", r.Video.Shape(), want16.Shape())
	}
	w16 := tensor.MustSlice[float32](want16)
	t.Logf("whole run from diffusers' 16-bit run: latents %.4g, frames %.4g on average",
		relRMS("latents", r.Latents, f32("latents")), meanAbs("frames", r.Video, w16))
	ref32, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "cog.ref32.safetensors")}, device.CPU())
	if err != nil {
		t.Fatalf("no F32 run (scripts/verify/ref_cogvideox_real_f32.py): %v", err)
	}
	run32, err := npy.ReadFile(filepath.Join(dir, "frames_f32run.npy"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	l32, f32run := tensor.MustSlice[float32](ref32["latents"]), tensor.MustSlice[float32](run32)
	dl, df := relRMS("bf16 latents", ref["latents"], l32), meanAbs("bf16 frames", want16, f32run)
	check(fmt.Sprintf("whole run's latents from diffusers' F32 run (its 16-bit run: %.4g)", dl), relRMS("latents", r.Latents, l32), 0.5*dl)
	check(fmt.Sprintf("whole run's frames from diffusers' F32 run, mean absolute (its 16-bit run: %.4g)", df),
		meanAbs("frames", r.Video, f32run), 0.5*df)
	if f, err := os.Create(filepath.Join(dir, "light_latents.npy")); err == nil {
		if c, err := toF32Dev(r.Latents, device.CPU()); err == nil {
			_ = npy.Write(f, c)
		}
		f.Close()
	}
	out := filepath.Join(dir, "cog_light.mp4")
	if !video.HaveFFmpeg() {
		out = filepath.Join(dir, "cog_light.avi")
	}
	if err := SaveWanVideo(out, r.Video, meta.FPS); err != nil {
		t.Fatal(err)
	}
	r = nil
	releaseMemory()

	// The VAE on the reference's final latents (without CogVideoX 1.5's
	// padding frames).
	fl := on("latents")
	lat, err := fl.Narrow(1, fl.Dim(1)-((meta.Frames-1)/4+1), (meta.Frames-1)/4+1)
	if err == nil {
		lat, err = lat.Permute(0, 2, 1, 3, 4)
	}
	if err == nil {
		lat, err = lat.Contiguous()
	}
	if err == nil {
		lat, err = ops.Affine(lat, float64(float32(1/p.VAE.Cfg.ScalingFactor)), 0)
	}
	if err != nil {
		t.Fatal(err)
	}
	start = time.Now()
	var vid *tensor.Tensor
	peak := devicePeak(func() {
		if meta.VAETiling {
			vid, err = p.VAE.DecodeTiled(lat, p.VAE.Tiling())
		} else {
			vid, err = p.VAE.Decode(lat)
		}
	})
	t.Logf("VAE decode (tiled %v) peak device memory %.1f GB; Light's estimate for the whole decode %.1f GB",
		meta.VAETiling, float64(peak)/1e9, float64(p.VAE.DecodeNeed(lat.Dim(2), lat.Dim(3), lat.Dim(4)))/1e9)
	if err == nil {
		vid, err = toUnitRange(vid)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("VAE decode in %.0f s (diffusers F32: %.0f s); %.4g from diffusers' 16-bit decode on average",
		time.Since(start).Seconds(), meta.Timing["decode_f32_s"], meanAbs("vae", vid, w16))
	if want32, err := npy.ReadFile(filepath.Join(dir, "frames_f32.npy"), device.CPU()); err != nil {
		t.Logf("no F32 decode in the reference: %v", err)
	} else {
		check("VAE decode from diffusers' F32, mean absolute", meanAbs("vae", vid, tensor.MustSlice[float32](want32)), 2e-3)
	}
	if !meta.VAETiling {
		return
	}
	// Light's whole decode at the same size: does it fit, and how far is
	// the tiled clip from it?
	tiledVid := vid
	vid = nil
	releaseMemory()
	start = time.Now()
	peak = devicePeak(func() { vid, err = p.VAE.Decode(lat) })
	if err != nil {
		t.Logf("whole VAE decode: %v (peak %.1f GB before failing)", err, float64(peak)/1e9)
		return
	}
	if vid, err = toUnitRange(vid); err != nil {
		t.Fatal(err)
	}
	t.Logf("whole VAE decode in %.0f s, peak device memory %.1f GB; the tiled clip %.4g from it on average",
		time.Since(start).Seconds(), float64(peak)/1e9, meanAbs("tiled", tiledVid, host(vid)))
}

// devicePeak runs f and returns the most device memory in use above what
// was in use before (the driver's free memory sampled every 10 ms, the
// allocator's cache drained first).
func devicePeak(f func()) int64 {
	releaseMemory()
	free0, _, err := cudart.MemInfo()
	if err != nil {
		f()
		return 0
	}
	minFree := free0
	done := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		tk := time.NewTicker(10 * time.Millisecond)
		defer tk.Stop()
		for {
			select {
			case <-done:
				return
			case <-tk.C:
				if fr, _, err := cudart.MemInfo(); err == nil && fr < minFree {
					minFree = fr
				}
			}
		}
	}()
	f()
	close(done)
	wg.Wait()
	return int64(free0) - int64(minFree)
}

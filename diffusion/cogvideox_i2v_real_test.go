package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

func loadImageFile(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	return img, err
}

// cogRealRef is one ref_cogvideox_i2v_real.py output folder.
type cogRealRef struct {
	t   *testing.T
	dir string
	dev device.Device
	ref map[string]*tensor.Tensor
	m   struct {
		Pipe, Prompt, Image, Scheduler string
		Width, Height, Frames, Steps   int
		Guidance, FPS                  float64
		Timesteps                      []int
		TFSteps                        []int `json:"tf_steps"`
		Draws                          int
		Timing                         map[string]float64
		VAETiling                      bool     `json:"vae_tiling"`
		Ofs                            *float64 // CogVideoX 1.5-I2V's ofs embedding value
	}
}

func loadCogRealRef(t *testing.T, env string) *cogRealRef {
	t.Helper()
	dir := os.Getenv(env)
	if dir == "" {
		t.Skip(env + " not set")
	}
	r := &cogRealRef{t: t, dir: dir}
	raw, err := os.ReadFile(filepath.Join(dir, "cog.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &r.m); err != nil {
		t.Fatal(err)
	}
	if r.ref, _, err = safetensors.LoadFiles([]string{filepath.Join(dir, "cog.ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	if r.dev, err = device.CUDA(0); err != nil {
		t.Skip("needs CUDA")
	}
	return r
}

func (r *cogRealRef) host(x *tensor.Tensor) []float32 {
	r.t.Helper()
	c, err := toF32Dev(x, device.CPU())
	if err == nil {
		c, err = c.Contiguous()
	}
	if err != nil {
		r.t.Fatal(err)
	}
	return tensor.MustSlice[float32](c)
}

func (r *cogRealRef) f32(k string) []float32 {
	r.t.Helper()
	x, ok := r.ref[k]
	if !ok {
		r.t.Fatalf("reference has no %s", k)
	}
	return tensor.MustSlice[float32](x)
}

func (r *cogRealRef) on(k string) *tensor.Tensor {
	r.t.Helper()
	x, ok := r.ref[k]
	if !ok {
		r.t.Fatalf("reference has no %s", k)
	}
	y, err := x.To(r.dev)
	if err != nil {
		r.t.Fatal(err)
	}
	return y
}

// rel is the relative RMS distance of got from want.
func (r *cogRealRef) rel(name string, got *tensor.Tensor, want []float32) float64 {
	r.t.Helper()
	g := r.host(got)
	if len(g) != len(want) {
		r.t.Fatalf("%s: %d values, want %d", name, len(g), len(want))
	}
	var d, s float64
	for i, w := range want {
		e := float64(g[i] - w)
		d += e * e
		s += float64(w) * float64(w)
	}
	return math.Sqrt(d / s)
}

func (r *cogRealRef) meanAbs(name string, got *tensor.Tensor, want []float32) float64 {
	r.t.Helper()
	g := r.host(got)
	if len(g) != len(want) {
		r.t.Fatalf("%s: %d values, want %d", name, len(g), len(want))
	}
	var s float64
	for i, w := range want {
		s += math.Abs(float64(g[i] - w))
	}
	return s / float64(len(want))
}

func (r *cogRealRef) check(what string, d, bar float64) {
	r.t.Helper()
	if !(d <= bar) {
		r.t.Errorf("%s: %.4g, bar %.4g", what, d, bar)
	} else {
		r.t.Logf("%s: %.4g (bar %.4g)", what, d, bar)
	}
}

// pipeline loads the reference's pipeline and checks the T5 ids and the
// schedule.
func (r *cogRealRef) pipeline() *CogVideoX {
	t := r.t
	t.Helper()
	p, err := LoadCogVideoX(r.m.Pipe, r.dev)
	if err != nil {
		t.Fatal(err)
	}
	if !p.I2V {
		t.Fatalf("%s is not an image-to-video pipeline", r.m.Pipe)
	}
	if p.Cfg.Ofs() != (r.m.Ofs != nil) {
		t.Fatalf("ofs embedding %v, the reference's %v", p.Cfg.Ofs(), r.m.Ofs)
	}
	if os.Getenv("LIGHT_COGVIDEOX_F32") == "1" { // a diagnostic run: the transformer at F32
		p.Storage16 = false
		t.Log("the transformer at F32 (LIGHT_COGVIDEOX_F32)")
	}
	if got := p.Sched.Timesteps(r.m.Steps); !slices.Equal(got, r.m.Timesteps) {
		t.Fatalf("timesteps %v, want %v", got, r.m.Timesteps)
	}
	if ids := CogVideoXPromptIDs(p.Tok, r.m.Prompt, CogVideoXMaxText); !slices.Equal(ids, tensor.MustSlice[int64](r.ref["ids"])) {
		t.Errorf("prompt ids differ")
	}
	if ids := CogVideoXPromptIDs(p.Tok, "", CogVideoXMaxText); !slices.Equal(ids, tensor.MustSlice[int64](r.ref["neg_ids"])) {
		t.Errorf("negative prompt ids differ")
	}
	return p
}

func (r *cogRealRef) loadTransformer(p *CogVideoX) {
	r.t.Helper()
	start := time.Now()
	if err := p.LoadTransformer(); err != nil {
		r.t.Fatal(err)
	}
	if o := r.m.Ofs; o != nil && float64(p.Transformer.Ofs) != *o {
		r.t.Fatalf("ofs %v, the reference's %v", p.Transformer.Ofs, *o)
	}
	r.t.Logf("transformer loaded in %.0f s (16-bit %v)", time.Since(start).Seconds(), p.Storage16)
}

// guided is the reference's guided prediction at step i.
func (r *cogRealRef) guided(i int) *tensor.Tensor {
	r.t.Helper()
	rc, ru := r.on(fmt.Sprintf("cond_%d", i)), r.on(fmt.Sprintf("uncond_%d", i))
	d, err := ops.Sub(rc, ru)
	if err != nil {
		r.t.Fatal(err)
	}
	v, err := lin(1, ru, CogVideoXGuidance(r.m.Guidance, r.m.Timesteps[i], r.m.Steps, true), d)
	if err != nil {
		r.t.Fatal(err)
	}
	return v
}

// next is the name of the latents after step i.
func (r *cogRealRef) next(i int) string {
	if i+1 < r.m.Steps {
		return fmt.Sprintf("x_%d", i+1)
	}
	return "latents"
}

func (r *cogRealRef) save(name string, x *tensor.Tensor) {
	if f, err := os.Create(filepath.Join(r.dir, name)); err == nil {
		if c, err := toF32Dev(x, device.CPU()); err == nil {
			_ = npy.Write(f, c)
		}
		f.Close()
	}
}

// TestCogVideoXI2VRealMatchesDiffusers checks CogVideoX-5B-I2V and
// 1.5-5B-I2V on real weights against diffusers'
// CogVideoXImageToVideoPipeline (scripts/verify/ref_cogvideox_i2v_real.py
// <zai-org/CogVideoX-5b-I2V or CogVideoX1.5-5B-I2V folder> <image> <out>
// [steps [WxHxframes] [tiled]]), both with BF16 weights; 1.5's latent
// frames padded at the front to whole temporal patches, its ofs embedding
// on. Each stage is fed the reference's own input:
//   - the T5 ids; the image resized and normalised (mean 2e-3)
//   - the VAE encoder on the reference's pixels (bar: twice diffusers'
//     BF16 error from its F32 encode, plus 1e-3), and the image latents
//     from it with the reference's posterior noise draw (2e-2: the
//     reference's are BF16), the image frame's also against those of
//     diffusers' F32 encode with the same draw (bar: twice diffusers'
//     BF16 distance, plus 1e-3)
//   - the transformer at four steps of the run on the run's own input
//     (bar: twice diffusers' BF16 error from its F32 call, plus 5e-3)
//   - the DDIM step with dynamic CFG on the reference's predictions (1e-2)
//   - the VAE decode of the reference's final latents (without 1.5's
//     padding frames) against diffusers' F32 decode (mean 2e-3), in
//     diffusers' tiles when the reference tiled ("tiled")
//
// Then Light's own run from the reference noise, pixels,
// posterior noise and text states, held to diffusers' F32 run of the same
// (scripts/verify/ref_cogvideox_i2v_real_f32.py <folder> <out>): no further
// from it than half the BF16 run's distance. Runs when
// LIGHT_COGVIDEOX_I2V_REF names <out>; writes <out>/cog_light.mp4.
// LIGHT_COGVIDEOX_F32=1 runs the transformer at F32 (a diagnostic).
func TestCogVideoXI2VRealMatchesDiffusers(t *testing.T) {
	r := loadCogRealRef(t, "LIGHT_COGVIDEOX_I2V_REF")
	p := r.pipeline()
	W, H := r.m.Width, r.m.Height

	// The image.
	if img, err := loadImageFile(r.m.Image); err != nil {
		t.Logf("image %s: %v (skipping the resize check)", r.m.Image, err)
	} else {
		px, err := wanImagePixels(img, W, H, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		r.check("image pixels from diffusers', mean absolute", r.meanAbs("pixels", px, r.f32("pixels")), 2e-3)
	}

	// The VAE encoder and the image latents.
	enc, err := models.LoadCogVideoXVAEEncoder(filepath.Join(p.Dir, "vae"), r.dev)
	if err != nil {
		t.Fatal(err)
	}
	px, err := r.on("pixels").Reshape(1, 3, 1, H, W)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	mom, err := enc.Encode(px)
	if err != nil {
		t.Fatal(err)
	}
	theirs := r.rel("diffusers' BF16 encode", r.ref["mom_bf16"], r.f32("mom_f32"))
	t.Logf("VAE encode in %.1f s", time.Since(start).Seconds())
	r.check(fmt.Sprintf("VAE encoder from diffusers' F32 (its BF16: %.4g)", theirs), r.rel("moments", mom, r.f32("mom_f32")), 2*theirs+1e-3)
	enc, mom = nil, nil
	F := (r.m.Frames-1)/4 + 1
	if pt := p.Cfg.PatchT(); F%pt != 0 { // CogVideoX 1.5's front padding
		F += pt - F%pt
	}
	il, err := p.imageLatents(CogVideoXOptions{Width: W, Height: H, ImagePixels: r.on("pixels"), ImageNoise: r.on("image_eps")}, F, nil)
	if err != nil {
		t.Fatal(err)
	}
	r.check("image latents from diffusers' (BF16)", r.rel("image latents", il, r.f32("image_latents")), 2e-2)
	// The image frame against the one diffusers' F32 encode gives with the
	// same draw (bar: twice diffusers' BF16 distance from it, plus 1e-3).
	first := func(x *tensor.Tensor) *tensor.Tensor {
		y, err := x.Narrow(1, 0, 1)
		if err == nil {
			y, err = y.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return y
	}
	sf := p.VAE.Cfg.ScalingFactor
	if p.VAE.Cfg.InvertScale {
		sf = 1 / sf
	}
	l32, err := models.CogVideoXPosteriorSample(r.on("mom_f32"), r.on("image_eps"))
	if err == nil {
		l32, err = ops.Affine(l32, float64(float32(sf)), 0)
	}
	if err == nil {
		l32, err = l32.Reshape(1, 1, l32.Dim(1), l32.Dim(3), l32.Dim(4))
	}
	if err != nil {
		t.Fatal(err)
	}
	w32 := r.host(l32)
	theirs = r.rel("diffusers' BF16 image latents", first(r.on("image_latents")), w32)
	r.check(fmt.Sprintf("image frame's latents from diffusers' F32 encode's (its BF16: %.4g)", theirs),
		r.rel("image latents", first(il), w32), 2*theirs+1e-3)
	il, l32 = nil, nil
	releaseMemory()

	// The transformer at the teacher-forced steps, and the DDIM step.
	r.loadTransformer(p)
	posR, negR := r.on("pos_bf16"), r.on("neg_bf16")
	st := newCogStepper(p.Sched, r.m.Steps, false, nil)
	for _, i := range r.m.TFSteps {
		ts := r.m.Timesteps[i]
		in := r.on(fmt.Sprintf("in_%d", i))
		start := time.Now()
		c, err := p.Transformer.Forward(in, float32(ts), posR)
		if err != nil {
			t.Fatal(err)
		}
		u, err := p.Transformer.Forward(in, float32(ts), negR)
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(start).Seconds() / 2
		theirs := r.rel("diffusers' BF16 call", r.ref[fmt.Sprintf("cond_%d", i)], r.f32(fmt.Sprintf("cond32_%d", i)))
		t.Logf("step %d (t = %d, %.1f s a call): cond %.4g, uncond %.4g from diffusers' BF16", i, ts, el,
			r.rel("cond", c, r.f32(fmt.Sprintf("cond_%d", i))), r.rel("uncond", u, r.f32(fmt.Sprintf("uncond_%d", i))))
		r.check(fmt.Sprintf("step %d cond call from diffusers' F32 (its BF16: %.4g)", i, theirs),
			r.rel("cond", c, r.f32(fmt.Sprintf("cond32_%d", i))), 2*theirs+5e-3)
		nx, err := st.step(r.guided(i), ts, -1, r.on(fmt.Sprintf("x_%d", i)))
		if err != nil {
			t.Fatal(err)
		}
		r.check(fmt.Sprintf("step %d DDIM step to %s", i, r.next(i)), r.rel("step", nx, r.f32(r.next(i))), 1e-2)
	}
	posR, negR = nil, nil
	releaseMemory()

	// Light's own run.
	start = time.Now()
	tiling := "off"
	if r.m.VAETiling {
		tiling = "on"
	}
	res, err := p.Generate(CogVideoXOptions{Prompt: r.m.Prompt, Width: W, Height: H, Frames: r.m.Frames, Steps: r.m.Steps, VAETiling: tiling,
		Guidance: r.m.Guidance, Latents: r.on("noise"), PromptStates: r.on("pos_bf16"), NegativeStates: r.on("neg_bf16"),
		ImagePixels: r.on("pixels"), ImageNoise: r.on("image_eps"),
		OnStep: func(s, n int) {
			if s%10 == 0 {
				t.Logf("step %d/%d at %.0f s", s, n, time.Since(start).Seconds())
			}
		}})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d steps and the decode in %.0f s (diffusers: loop %.0f s, BF16 decode %.0f s)", r.m.Steps,
		time.Since(start).Seconds(), r.m.Timing["loop_s"], r.m.Timing["decode_bf16_s"])
	want16, err := npy.ReadFile(filepath.Join(r.dir, "frames_bf16.npy"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if !res.Video.Shape().Equal(want16.Shape()) {
		t.Fatalf("video %v, want %v", res.Video.Shape(), want16.Shape())
	}
	w16 := tensor.MustSlice[float32](want16)
	t.Logf("whole run from diffusers' BF16 run: latents %.4g, frames %.4g on average",
		r.rel("latents", res.Latents, r.f32("latents")), r.meanAbs("frames", res.Video, w16))
	r.save("light_latents.npy", res.Latents)
	out := filepath.Join(r.dir, "cog_light.mp4")
	if !video.HaveFFmpeg() {
		out = filepath.Join(r.dir, "cog_light.avi")
	}
	if err := SaveWanVideo(out, res.Video, r.m.FPS); err != nil {
		t.Fatal(err)
	}
	if ref32, _, err := safetensors.LoadFiles([]string{filepath.Join(r.dir, "cog.ref32.safetensors")}, device.CPU()); err != nil {
		t.Errorf("no F32 run (scripts/verify/ref_cogvideox_i2v_real_f32.py): %v", err)
	} else if run32, err := npy.ReadFile(filepath.Join(r.dir, "frames_f32run.npy"), device.CPU()); err != nil {
		t.Error(err)
	} else {
		l32, f32run := tensor.MustSlice[float32](ref32["latents"]), tensor.MustSlice[float32](run32)
		dl, df := r.rel("bf16 latents", r.ref["latents"], l32), r.meanAbs("bf16 frames", want16, f32run)
		r.check(fmt.Sprintf("whole run's latents from diffusers' F32 run (its BF16 run: %.4g)", dl), r.rel("latents", res.Latents, l32), 0.5*dl)
		r.check(fmt.Sprintf("whole run's frames from diffusers' F32 run, mean absolute (its BF16 run: %.4g)", df),
			r.meanAbs("frames", res.Video, f32run), 0.5*df)
	}
	res = nil
	releaseMemory()

	// The VAE on the reference's final latents (without 1.5's padding
	// frames).
	fl := r.on("latents")
	lat, err := fl.Narrow(1, fl.Dim(1)-((r.m.Frames-1)/4+1), (r.m.Frames-1)/4+1)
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
	if r.m.VAETiling {
		vid, err = p.VAE.DecodeTiled(lat, p.VAE.Tiling())
	} else {
		vid, err = p.VAE.Decode(lat)
	}
	if err == nil {
		vid, err = toUnitRange(vid)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("VAE decode (tiled %v) in %.0f s (diffusers F32: %.0f s)", r.m.VAETiling, time.Since(start).Seconds(), r.m.Timing["decode_f32_s"])
	if want32, err := npy.ReadFile(filepath.Join(r.dir, "frames_f32.npy"), device.CPU()); err != nil {
		t.Errorf("no F32 decode in the reference: %v", err)
	} else {
		r.check("VAE decode from diffusers' F32, mean absolute", r.meanAbs("vae", vid, tensor.MustSlice[float32](want32)), 2e-3)
	}
}

// TestCogVideoXI2VDPMRealMatchesDiffusers checks CogVideoXDPMScheduler on
// the real weights (ref_cogvideox_i2v_real.py ... dpm: the I2V pipeline
// with the DPM scheduler on the release's config, its noise draws
// recorded): the solver's steps on the reference's predictions, previous
// x0 and draws (1e-2: the reference rounds its latents to BF16 after
// every step), then Light's own run with the same draws, reported against
// diffusers' BF16 run (held to 0.6: no F32 DPM run). Runs when
// LIGHT_COGVIDEOX_I2V_DPM_REF names the output folder.
func TestCogVideoXI2VDPMRealMatchesDiffusers(t *testing.T) {
	r := loadCogRealRef(t, "LIGHT_COGVIDEOX_I2V_DPM_REF")
	if r.m.Scheduler != "CogVideoXDPMScheduler" {
		t.Fatalf("reference scheduler %s", r.m.Scheduler)
	}
	p := r.pipeline()
	draw := func(k int) func() (*tensor.Tensor, error) {
		return func() (*tensor.Tensor, error) {
			if k >= r.m.Draws {
				return nil, fmt.Errorf("draw %d of %d", k, r.m.Draws)
			}
			k++
			return r.on(fmt.Sprintf("draw_%d", k-1)), nil
		}
	}
	for _, i := range r.m.TFSteps {
		first := 0
		if i > 0 {
			first = 1 + 2*(i-1)
		}
		st := newCogStepper(p.Sched, r.m.Steps, true, draw(first))
		if _, ok := r.ref[fmt.Sprintf("old_%d", i)]; ok {
			st.old = r.on(fmt.Sprintf("old_%d", i))
		}
		back := -1
		if i > 0 {
			back = r.m.Timesteps[i-1]
		}
		nx, err := st.step(r.guided(i), r.m.Timesteps[i], back, r.on(fmt.Sprintf("x_%d", i)))
		if err != nil {
			t.Fatal(err)
		}
		r.check(fmt.Sprintf("step %d DPM step to %s", i, r.next(i)), r.rel("step", nx, r.f32(r.next(i))), 1e-2)
	}
	r.loadTransformer(p)
	used := 0
	next := draw(0)
	start := time.Now()
	res, err := p.Generate(CogVideoXOptions{Prompt: r.m.Prompt, Width: r.m.Width, Height: r.m.Height, Frames: r.m.Frames,
		Steps: r.m.Steps, Guidance: r.m.Guidance, Scheduler: "dpm", Latents: r.on("noise"), PromptStates: r.on("pos_bf16"),
		NegativeStates: r.on("neg_bf16"), ImagePixels: r.on("pixels"), ImageNoise: r.on("image_eps"),
		StepNoise: func() (*tensor.Tensor, error) { used++; return next() }})
	if err != nil {
		t.Fatal(err)
	}
	if used != r.m.Draws {
		t.Errorf("Light drew %d noises, diffusers %d", used, r.m.Draws)
	}
	t.Logf("%d DPM steps and the decode in %.0f s (diffusers' loop: %.0f s)", r.m.Steps, time.Since(start).Seconds(), r.m.Timing["loop_s"])
	want16, err := npy.ReadFile(filepath.Join(r.dir, "frames_bf16.npy"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	r.check("whole DPM run's latents from diffusers' BF16 run", r.rel("latents", res.Latents, r.f32("latents")), 0.6)
	t.Logf("whole DPM run's frames from diffusers' BF16 run: %.4g on average", r.meanAbs("frames", res.Video, tensor.MustSlice[float32](want16)))
	out := filepath.Join(r.dir, "cog_light.mp4")
	if !video.HaveFFmpeg() {
		out = filepath.Join(r.dir, "cog_light.avi")
	}
	if err := SaveWanVideo(out, res.Video, r.m.FPS); err != nil {
		t.Fatal(err)
	}
}

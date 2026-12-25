package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// The real-weight image checks (Qwen-Image 2.1, FLUX 3 Image Klein, Krea 2,
// MiniMax-H3-Image, Ming-Image, Ideogram 4) share this: each reads the folder its
// scripts/verify/ref_<model>_real.py wrote (ref.json, ref.safetensors: the
// starting noise in Light's layout, the latents before and after every
// step and the model output of every step in the pipeline's layout, the
// prompt conditioning, the final latents and the decoded image; and
// ref_f32.safetensors, the conditioning of an F32 text encoder, when the
// reference made one), runs Light on CUDA from that noise, reports relative
// RMS against each, the time per step and the peak device memory, and
// writes Light's image and numbers beside the reference (light.png,
// light.json). scripts/verify/run_real_image_checks.sh runs them all and
// explains the bars.
//
// Three runs tell a bug from BF16 drift (LIGHT_REAL_TEACHER=1 adds the
// last two; not with LIGHT_REAL_VRAM_GB):
//
//   - free: Light's own conditioning and trajectory, as a user runs it.
//   - cond-forced: the reference's conditioning in place of Light's text
//     side, Light's own trajectory: what is left is the transformer's error
//     and how the steps carry it.
//   - teacher: the reference's conditioning, and every step started from
//     the reference's latents before that step: each step's error alone,
//     which should stay near the first step's at every step when there is
//     no bug (the errors of the free run grow with the steps instead).
//
// LIGHT_REAL_VRAM_GB=16 holds back the rest of the card in one allocation,
// so that Light sees a 16 GB device (its placement decisions too) and the
// run takes the model's low-memory options; files then end in -16gb.

// Relative RMS bars for BF16 runs against a BF16 reference (both round
// differently, and a few-step sampler carries the difference to the end).
const (
	// The conditioning: enforced only where the reference's text side
	// computes in the precision Light's does (ref.json's precision, or the
	// REF_TEXT_F32 pass); else information (a BF16 encoder against an F32
	// one differs by 1-10% on these models).
	realTolEmbeds = 2e-2
	// The latents after the first step: the same noise on both sides, so
	// this one is teacher-forced already; enforced.
	realTolStep1 = 3e-2
	// The image checks' free-run last step, final latents and image:
	// information only, drift (the port checks, port_real_check_test.go,
	// still hold their runs to these and to the two above).
	realTolLatents = 8e-2
	realTolImage   = 8e-2
	// The teacher pass: a step's velocity error may be at most
	// realTeacherFactor times the first step's, and realTolTeacherFloor
	// whatever the first step's.
	realTeacherFactor   = 3.0
	realTolTeacherFloor = 1e-2
	// With an F32 yardstick (v<i>_f32: the reference's transformer at F32
	// on the same inputs, exact timesteps), each step's velocity is held
	// to that instead: Light's error against it may be at most
	// realTeacherF32Factor times the BF16 reference's own error against
	// it at that step, which replaces the factor-of-the-first-step bar.
	realTeacherF32Factor = 1.0
	// realVelocityConvention: a first-step velocity error above this
	// means the two sides' model outputs are not the same quantity (a
	// sign or scale convention): the teacher bar then uses the step's
	// update (latents after minus before) instead.
	realVelocityConvention = 0.25
)

type imageRealMeta struct {
	Repo         string    `json:"repo"`
	Prompt       string    `json:"prompt"`
	Width        int       `json:"width"`
	Height       int       `json:"height"`
	Steps        int       `json:"steps"`
	Guidance     float64   `json:"guidance"`
	MinArea      int       `json:"min_area"`
	StepS        []float64 `json:"step_s"`
	SteadyStepS  float64   `json:"steady_step_s"`
	PeakGiB      float64   `json:"peak_gib"`
	PeakStepsGiB float64   `json:"peak_steps_gib"`
	GenerateS    float64   `json:"generate_s"`
	// Precision is the dtype the reference's parts computed in
	// (text_encoder, transformer, vae: "bf16", "f32").
	Precision map[string]string `json:"precision"`
}

type imageReal struct {
	t      *testing.T
	name   string
	dir    string
	repo   string
	meta   imageRealMeta
	raw    map[string]any
	ref    map[string]*tensor.Tensor
	dev    device.Device
	lowMem bool
	suffix string

	ballast uintptr
	total   uintptr
	t0      time.Time
	loaded  time.Time
	end     time.Time
	marks   []time.Time
	steps   map[int][]float32
	mu      sync.Mutex
	peak    uintptr // device memory in use, without the ballast
	live    uintptr // the same without the allocator's cached blocks
	stop    chan struct{}
	done    chan struct{}
	results map[string]any

	precision map[string]string // Light's: text_encoder, transformer
	cond      map[string]any    // the conditioning comparisons, by reference key
	teacher   map[string]any    // the teacher passes' summary

	diagTried bool // ltx23LoadDiag ran: diagN tensors of ref_diag.safetensors merged into ref
	diagN     int
}

// newImageReal skips unless refEnv names a reference folder and CUDA is
// there; pipeEnv overrides the reference's repo (a local folder or Hub id).
func newImageReal(t *testing.T, name, refEnv, pipeEnv string) *imageReal {
	t.Helper()
	dir := os.Getenv(refEnv)
	if dir == "" {
		t.Skipf("set %s to the folder of scripts/verify/ref_%s_real.py", refEnv, name)
	}
	if !device.CUDAAvailable() {
		t.Skip("needs CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device: ", err)
	}
	r := &imageReal{t: t, name: name, dir: dir, dev: dev, steps: map[int][]float32{}, results: map[string]any{},
		cond: map[string]any{}}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &r.meta); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &r.raw); err != nil {
		t.Fatal(err)
	}
	if r.ref, _, err = safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"ref_f32.safetensors", "ref_vf32.safetensors"} {
		f := filepath.Join(dir, name)
		if !fileExists(f) {
			continue
		}
		extra, _, err := safetensors.LoadFiles([]string{f}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		for k, v := range extra {
			r.ref[k] = v
		}
	}
	r.repo = r.meta.Repo
	if p := os.Getenv(pipeEnv); p != "" {
		r.repo = p
	}
	t.Logf("%s: %s, %dx%d, %d steps, %q", name, r.repo, r.meta.Width, r.meta.Height, r.meta.Steps, r.meta.Prompt)
	r.holdBack()
	r.t0 = time.Now()
	r.sampleLoop()
	t.Cleanup(r.release)
	return r
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// Precision records the precision Light computes the text side and the
// transformer in, and logs it beside the reference's: "f32" (BF16-stored
// weights, F32 arithmetic: nn.WithWeightStorage16), "mixed16" (BF16 GEMMs
// with F32 accumulation, F32 elsewhere: nn.WithWeightStorage16Mixed) or
// "bf16". A LIGHT_REAL_TRANSFORMER / LIGHT_REAL_TEXT_ENCODER folder makes
// that part "component" (an FP8 one, say): never the reference's.
func (r *imageReal) Precision(text, transformer string) {
	if os.Getenv("LIGHT_REAL_TEXT_ENCODER") != "" {
		text = "component"
	}
	if os.Getenv("LIGHT_REAL_TRANSFORMER") != "" {
		transformer = "component"
	}
	r.precision = map[string]string{"text_encoder": text, "transformer": transformer}
	f32 := "none"
	if j, ok := r.raw["text_f32"].(map[string]any); ok {
		switch {
		case j["keys"] != nil:
			f32 = fmt.Sprintf("%v (out %v)", j["keys"], j["out_dtype"])
		case j["skipped"] != nil:
			f32 = fmt.Sprint(j["skipped"])
		}
	}
	r.t.Logf("precision: text side reference %s, Light %s; transformer reference %s, Light %s; reference VAE %s; F32 text pass: %s",
		r.refPrecision("text_encoder"), text, r.refPrecision("transformer"), transformer, r.refPrecision("vae"), f32)
}

// refPrecision is the reference's precision of part, "?" when ref.json
// does not say (a reference from before it recorded them).
func (r *imageReal) refPrecision(part string) string {
	if p := r.meta.Precision[part]; p != "" {
		return p
	}
	return "?"
}

// holdBack takes all but LIGHT_REAL_VRAM_GB of the device.
func (r *imageReal) holdBack() {
	free, total, err := cudart.MemInfo()
	if err != nil {
		r.t.Fatal(err)
	}
	r.total = total
	gb, _ := strconv.ParseFloat(os.Getenv("LIGHT_REAL_VRAM_GB"), 64)
	if gb <= 0 {
		return
	}
	r.lowMem, r.suffix = true, fmt.Sprintf("-%.0fgb", gb)
	want := uintptr(gb * (1 << 30))
	used := total - free // the context and whatever else runs
	if want >= total || want <= used {
		r.t.Logf("LIGHT_REAL_VRAM_GB=%g: the device has %.1f GB, %.1f GB in use; nothing held back", gb, gib(total), gib(used))
		return
	}
	n := free - (want - used)
	p, err := cudart.Malloc(n)
	if err != nil {
		r.t.Fatalf("holding back %.1f GB: %v", gib(n), err)
	}
	// A 16 GB card's allocator keeps a quarter of it cached.
	r.ballast, ballastBytes, storage.PoolCapBytes = p, n, int(want/4)
	r.t.Logf("held back %.1f GB: %.1f GB of %.1f GB left as on a %g GB card", gib(n), gib(want-used), gib(total), gb)
}

// ballastBytes is the device memory holdBack took, which the samples leave out.
var ballastBytes uintptr

func (r *imageReal) release() {
	if r.stop != nil {
		close(r.stop)
		<-r.done
		r.stop = nil
	}
	if r.ballast != 0 {
		_ = cudart.Free(r.ballast)
		r.ballast, ballastBytes, storage.PoolCapBytes = 0, 0, 0
	}
}

// sample notes the device memory in use now.
func (r *imageReal) sample() {
	free, total, err := cudart.MemInfo()
	if err != nil {
		return
	}
	used := total - free - ballastBytes
	live := used - min(used, uintptr(storage.CUDAPoolCachedBytes()))
	r.mu.Lock()
	r.peak, r.live = max(r.peak, used), max(r.live, live)
	r.mu.Unlock()
}

func (r *imageReal) sampleLoop() {
	r.stop, r.done = make(chan struct{}), make(chan struct{})
	go func() {
		defer close(r.done)
		tick := time.NewTicker(100 * time.Millisecond)
		defer tick.Stop()
		for {
			select {
			case <-r.stop:
				return
			case <-tick.C:
				r.sample()
			}
		}
	}()
}

// Loaded marks the end of the pipeline's load.
func (r *imageReal) Loaded() {
	r.loaded = time.Now()
	r.t.Logf("loaded in %v", r.loaded.Sub(r.t0).Round(100*time.Millisecond))
}

// Step is an OnStep: it times the step (after a device sync) and keeps a
// host copy of the latents for the comparison after the run.
func (r *imageReal) Step(i int, x *tensor.Tensor) {
	_ = cudart.DeviceSynchronize()
	r.marks = append(r.marks, time.Now())
	r.sample()
	if x == nil {
		return
	}
	if v, err := hostF32(x); err == nil {
		r.steps[i] = v
	} else {
		r.t.Errorf("step %d latents: %v", i, err)
	}
}

// Noise is the reference's starting noise on the device.
func (r *imageReal) Noise(key string) *tensor.Tensor {
	r.t.Helper()
	x, ok := r.ref[key]
	if !ok {
		r.t.Fatalf("no %s in the reference", key)
	}
	x, err := x.To(r.dev)
	if err != nil {
		r.t.Fatal(err)
	}
	return x
}

func hostF32(x *tensor.Tensor) ([]float32, error) {
	c, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if c.DType() != dtype.F32 {
		if c, err = ops.Cast(c, dtype.F32); err != nil {
			return nil, err
		}
	}
	if c, err = c.Contiguous(); err != nil {
		return nil, err
	}
	return slices.Clone(tensor.MustSlice[float32](c)), nil
}

// refF32 is the reference tensor key on the host, nil when it has none.
func (r *imageReal) refF32(key string) []float32 {
	r.t.Helper()
	ref, ok := r.ref[key]
	if !ok {
		return nil
	}
	w, err := hostF32(ref)
	if err != nil {
		r.t.Fatal(err)
	}
	return w
}

// RefLike is the reference tensor key in like's shape, dtype and device
// (the same values in the same order, as the comparisons take them).
func (r *imageReal) RefLike(key string, like *tensor.Tensor) *tensor.Tensor {
	r.t.Helper()
	y, err := r.refAs(key, like)
	if err != nil {
		r.t.Fatal(err)
	}
	return y
}

func (r *imageReal) refAs(key string, like *tensor.Tensor) (*tensor.Tensor, error) {
	ref, ok := r.ref[key]
	if !ok {
		return nil, fmt.Errorf("no %q in the reference", key)
	}
	if like == nil {
		return nil, fmt.Errorf("%q: nothing of Light's to shape it like", key)
	}
	if ref.NumElements() != like.NumElements() {
		return nil, fmt.Errorf("reference %q is %v, Light's %v", key, ref.Shape(), like.Shape())
	}
	y, err := ref.Contiguous()
	if err == nil {
		y, err = y.Reshape(like.Shape().Dims()...)
	}
	if err == nil && y.DType() != like.DType() {
		y, err = ops.Cast(y, like.DType())
	}
	if err == nil {
		y, err = y.To(like.Device())
	}
	return y, err
}

// relRMS is the relative RMS of g against w, the max and mean |diff|.
func relRMS(g, w []float32) (rel, mx, mean float64) {
	var d2, w2, sum float64
	for i := range w {
		d := float64(g[i]) - float64(w[i])
		d2, w2, sum = d2+d*d, w2+float64(w[i])*float64(w[i]), sum+math.Abs(d)
		mx = math.Max(mx, math.Abs(d))
	}
	return math.Sqrt(d2 / math.Max(w2, 1e-30)), mx, sum / float64(max(len(w), 1))
}

// Compare reports got against the reference tensor key (relative RMS, max
// and mean |diff|) and fails above tol (0: report only). A missing key is
// logged and skipped.
func (r *imageReal) Compare(what string, got *tensor.Tensor, key string, tol float64) {
	r.t.Helper()
	r.compareT(what, got, key, key, tol, tol > 0)
}

// CompareInfo is Compare against an information bar: above it is logged,
// not failed.
func (r *imageReal) CompareInfo(what string, got *tensor.Tensor, key string, bar float64) {
	r.t.Helper()
	r.compareT(what, got, key, key, bar, false)
}

func (r *imageReal) compareT(what string, got *tensor.Tensor, key, as string, bar float64, enforce bool) (float64, bool) {
	r.t.Helper()
	if got == nil {
		r.t.Errorf("%s: Light returned nothing", what)
		return 0, false
	}
	g, err := hostF32(got)
	if err != nil {
		r.t.Fatal(err)
	}
	return r.compare(what, g, got.Shape().Dims(), key, as, bar, enforce)
}

func (r *imageReal) CompareF32(what string, g []float32, shape []int, key string, tol float64) {
	r.t.Helper()
	r.compare(what, g, shape, key, key, tol, tol > 0)
}

// compare reports g against the reference's key, keeps the numbers in
// light.json under as, and above bar fails (enforce) or notes it. ok is
// false when the reference has no key or the sizes differ.
func (r *imageReal) compare(what string, g []float32, shape []int, key, as string, bar float64, enforce bool) (rel float64, ok bool) {
	r.t.Helper()
	w := r.refF32(key)
	if w == nil {
		r.t.Logf("%s: no %q in the reference", what, key)
		return 0, false
	}
	if len(g) != len(w) {
		r.t.Errorf("%s: Light %v (%d values), reference %v (%d)", what, shape, len(g), r.ref[key].Shape(), len(w))
		return 0, false
	}
	rel, mx, mean := relRMS(g, w)
	note := ""
	switch {
	case bar > 0 && enforce:
		note = fmt.Sprintf(" (bar %.3g)", bar)
	case bar > 0 && rel > bar:
		note = fmt.Sprintf(" (over the information bar %.3g, not a failure)", bar)
	}
	r.t.Logf("%s %v: relative RMS %.3g, max |diff| %.3g, mean |diff| %.3g%s", what, r.ref[key].Shape(), rel, mx, mean, note)
	r.results[as] = map[string]float64{"relative_rms": rel, "max_abs": mx, "mean_abs": mean}
	if enforce && bar > 0 && !(rel <= bar) {
		r.t.Errorf("%s differs: relative RMS %.3g > %.3g", what, rel, bar)
	}
	return rel, true
}

// CompareCond compares a conditioning tensor with the reference's key, and
// with key_f32 (the reference's F32 text encoder pass) when there is one.
// The bar realTolEmbeds holds only where the reference computed in Light's
// text precision; otherwise the number is information.
func (r *imageReal) CompareCond(what string, got *tensor.Tensor, key string) {
	r.t.Helper()
	light, ref := r.precision["text_encoder"], r.refPrecision("text_encoder")
	same := light != "" && light == ref
	tag := fmt.Sprintf("%s (reference %s, Light %s: %s)", what, ref, light, map[bool]string{true: "enforced", false: "information"}[same])
	rel, ok := r.compareT(tag, got, key, key, realTolEmbeds, same)
	c := map[string]any{"what": what, "reference_precision": ref, "light_precision": light, "enforced": same}
	if ok {
		c["relative_rms"] = rel
	}
	if _, has := r.ref[key+"_f32"]; has {
		same32 := light == "f32"
		tag := fmt.Sprintf("%s against the F32 text encoder (Light %s: %s)", what, light, map[bool]string{true: "enforced", false: "information"}[same32])
		if rel, ok := r.compareT(tag, got, key+"_f32", key+"_f32", realTolEmbeds, same32); ok {
			c["relative_rms_f32"], c["enforced_f32"] = rel, same32
		}
		if a, b := r.refF32(key), r.refF32(key+"_f32"); len(a) == len(b) {
			d, _, _ := relRMS(a, b)
			r.t.Logf("%s: the reference's BF16 against its F32 text encoder: relative RMS %.3g", what, d)
			c["reference_bf16_vs_f32"] = d
		}
	}
	r.cond[key] = c
}

// CompareIDs checks token ids against the reference's "ids", when it has them.
func (r *imageReal) CompareIDs(got []int64) {
	r.t.Helper()
	ref, ok := r.ref["ids"]
	if !ok {
		return
	}
	want := tensor.MustSlice[int64](ref)
	if !slices.Equal(got, want) {
		r.t.Errorf("prompt ids differ: %d tokens, reference %d\n got %v\nwant %v", len(got), len(want), got, want)
		return
	}
	r.t.Logf("prompt ids: %d, equal", len(got))
}

// CompareSteps compares the kept latents of every step with the reference's
// step<i>: the first against realTolStep1 (enforced), the rest as
// information, the last against the information bar realTolLatents.
func (r *imageReal) CompareSteps() {
	r.t.Helper()
	r.compareTrajectory("latents after step", r.steps, len(r.marks), "")
}

func (r *imageReal) compareTrajectory(what string, steps map[int][]float32, n int, prefix string) {
	r.t.Helper()
	for i := range n {
		v, ok := steps[i]
		if !ok {
			continue
		}
		bar, enforce := 0.0, false
		switch i {
		case 0:
			bar, enforce = realTolStep1, true
		case n - 1:
			bar = realTolLatents
		}
		key := fmt.Sprintf("step%d", i)
		r.compare(fmt.Sprintf("%s %d", what, i+1), v, nil, key, prefix+key, bar, enforce)
	}
}

// Teacher reports whether the teacher-forced passes run:
// LIGHT_REAL_TEACHER=1, on the whole card (not with LIGHT_REAL_VRAM_GB).
func (r *imageReal) Teacher() bool {
	if os.Getenv("LIGHT_REAL_TEACHER") != "1" {
		return false
	}
	if r.lowMem {
		r.t.Log("teacher passes: not in a LIGHT_REAL_VRAM_GB run")
		return false
	}
	return true
}

// teacherRun runs the pipeline once with tf set on it and onStep as its
// OnStep; it returns the image and the final latents (nil where the
// pipeline has none to compare).
type teacherRun func(tf *teacherForcing, onStep func(i int, x, v *tensor.Tensor)) (img, latents *tensor.Tensor, err error)

// Teach runs the two teacher-forced passes after the free run (see the
// top of the file) and compares them: cond is the reference's
// conditioning by the pipeline's names (RefLike), tags MiniMax-H3-Image's,
// imageKey / latentsKey the reference keys of the image and the final
// latents ("" for none).
func (r *imageReal) Teach(cond map[string]*tensor.Tensor, tags []int, imageKey, latentsKey string, run teacherRun) {
	r.t.Helper()
	n := r.meta.Steps
	sum := map[string]any{}
	r.teacher = sum

	// 1. The reference's conditioning, Light's own trajectory.
	forced := map[int][]float32{}
	img, lat, err := run(&teacherForcing{cond: cond, tags: tags}, func(i int, x, _ *tensor.Tensor) {
		if x == nil {
			return
		}
		if v, err := hostF32(x); err == nil {
			forced[i] = v
		} else {
			r.t.Errorf("cond-forced step %d: %v", i, err)
		}
	})
	if err != nil {
		r.t.Errorf("cond-forced run: %v", err)
		return
	}
	r.compareTrajectory("cond-forced: latents after step", forced, n, "forced/")
	if latentsKey != "" && lat != nil {
		r.compareT("cond-forced: final latents", lat, latentsKey, "forced/"+latentsKey, realTolLatents, false)
	}
	if imageKey != "" && img != nil {
		r.compareT("cond-forced: image", img, imageKey, "forced/"+imageKey, realTolImage, false)
	}
	if v, ok := r.results[fmt.Sprintf("forced/step%d", n-1)].(map[string]float64); ok {
		sum["forced_last_step"] = v["relative_rms"]
	}
	if v, ok := r.results["forced/"+imageKey].(map[string]float64); ok {
		sum["forced_image"] = v["relative_rms"]
	}
	if img != nil {
		if err := (Image{Pixels: img}).SavePNG(filepath.Join(r.dir, "light-forced.png")); err != nil {
			r.t.Log(err)
		}
	}

	// 2. Every step from the reference's latents before it.
	pre, out, vel := map[int][]float32{}, map[int][]float32{}, map[int][]float32{}
	source := map[int]string{}
	before := func(i int, x *tensor.Tensor) (*tensor.Tensor, error) {
		key := fmt.Sprintf("pre%d", i)
		if _, ok := r.ref[key]; !ok && i > 0 {
			key = fmt.Sprintf("step%d", i-1) // a reference from before pre<i>: its output
		}
		y := x
		if _, ok := r.ref[key]; ok {
			var err error
			if y, err = r.refAs(key, x); err != nil {
				return nil, err
			}
			source[i] = key
		} else {
			source[i] = "Light's noise"
		}
		h, err := hostF32(y)
		pre[i] = h
		return y, err
	}
	_, _, err = run(&teacherForcing{cond: cond, tags: tags, before: before}, func(i int, x, v *tensor.Tensor) {
		if x != nil {
			if h, err := hostF32(x); err == nil {
				out[i] = h
			}
		}
		if v != nil {
			if h, err := hostF32(v); err == nil {
				vel[i] = h
			}
		}
	})
	if err != nil {
		r.t.Errorf("teacher run: %v", err)
		return
	}
	r.compareTeacher(n, pre, out, vel, source, sum)
}

// compareTeacher reports every teacher-forced step: the latents after it
// against the reference's (the first one enforced against realTolStep1),
// the velocity against the reference's model output (sign-blind: the
// pipelines differ in which way they write the update) and the update
// (after minus before) against the reference's; and fails a step whose
// velocity error is above realTeacherFactor times the first step's, or
// realTolTeacherFloor when that is more.
func (r *imageReal) compareTeacher(n int, pre, out, vel map[int][]float32, source map[int]string, sum map[string]any) {
	r.t.Helper()
	velErr, updErr := map[int]float64{}, map[int]float64{}
	first := -1
	for i := range n {
		g, ok := out[i]
		if !ok {
			continue
		}
		if first < 0 {
			first = i
		}
		bar, enforce := 0.0, false
		if i == first {
			bar, enforce = realTolStep1, true
		}
		key := fmt.Sprintf("step%d", i)
		r.compare(fmt.Sprintf("teacher: latents after step %d (from %s)", i+1, source[i]), g, nil, key, "teacher/"+key, bar, enforce)
		res := map[string]float64{}
		if w := r.refF32(fmt.Sprintf("v%d", i)); w != nil && len(w) == len(vel[i]) {
			e, flipped := signBlindRel(vel[i], w)
			velErr[i], res["velocity_relative_rms"] = e, e
			if flipped {
				res["velocity_sign_flipped"] = 1
			}
		}
		if w := r.refF32(key); len(w) == len(g) && len(pre[i]) == len(g) {
			var d2, u2 float64
			for j := range w {
				d := float64(g[j]) - float64(w[j])
				u := float64(w[j]) - float64(pre[i][j])
				d2, u2 = d2+d*d, u2+u*u
			}
			if u2 > 1e-12*float64(len(w)) { // a step that moves (Ming-Image's last does not)
				updErr[i] = math.Sqrt(d2 / u2)
				res["update_relative_rms"] = updErr[i]
			}
		}
		if len(res) > 0 {
			r.results["teacher/v"+strconv.Itoa(i)] = res
			r.t.Logf("teacher: step %d velocity relative RMS %s, update relative RMS %s", i+1, fmtOpt(velErr, i), fmtOpt(updErr, i))
		}
	}
	if first < 0 {
		r.t.Error("teacher run: no steps")
		return
	}
	// The velocity is the transformer's own error, free of the step size
	// and of the reference's BF16 rounding of its latents; the update
	// stands in when the reference has no model outputs or they are not
	// the same quantity as Light's.
	errs, metric := velErr, "velocity"
	if e, ok := velErr[first]; !ok || e > realVelocityConvention {
		if ok {
			r.t.Logf("teacher: first-step velocity error %.3g: the model outputs are not the same quantity; the bar uses the update", e)
		}
		errs, metric = updErr, "update"
	}
	e1, ok := errs[first]
	if !ok {
		r.t.Log("teacher: no per-step error to hold to a bar (a reference without pre<i> / v<i>: run it again)")
		return
	}
	bar := math.Max(realTeacherFactor*e1, realTolTeacherFloor)
	yard := r.teacherF32(n, vel, sum)
	worst, worstAt := 0.0, first
	for i := range n {
		if e, ok := errs[i]; ok && e > worst {
			worst, worstAt = e, i
		}
	}
	for i := range n {
		if e, ok := errs[i]; ok && !(e <= bar) && !yard {
			r.t.Errorf("teacher: step %d %s error %.3g > %.3g (%g x step %d's %.3g, at least %g): more than BF16 drift",
				i+1, metric, e, bar, realTeacherFactor, first+1, e1, realTolTeacherFloor)
		}
	}
	worstOut := 0.0
	for i := range n {
		if v, ok := r.results[fmt.Sprintf("teacher/step%d", i)].(map[string]float64); ok {
			worstOut = math.Max(worstOut, v["relative_rms"])
		}
	}
	r.t.Logf("teacher: %s error step %d %.3g, worst step %d %.3g (%.1fx), bar %.3g; worst latents after a step %.3g",
		metric, first+1, e1, worstAt+1, worst, worst/math.Max(e1, 1e-30), bar, worstOut)
	sum["metric"], sum["step1"], sum["worst"], sum["worst_step"], sum["bar"], sum["worst_latents"] =
		metric, e1, worst, worstAt+1, bar, worstOut
}

// teacherF32 holds every teacher-forced step's velocity to the reference's
// F32 yardstick (v<i>_f32), when the reference made one: Light's relative
// RMS against it at most realTeacherF32Factor times the BF16 reference's
// own (v<i> against v<i>_f32). It reports whether the yardstick was there
// for every step (the first-step-factor bar is then information only).
func (r *imageReal) teacherF32(n int, vel map[int][]float32, sum map[string]any) bool {
	r.t.Helper()
	worst, worstAt := 0.0, -1
	for i := range n {
		w, ref := r.refF32(fmt.Sprintf("v%d_f32", i)), r.refF32(fmt.Sprintf("v%d", i))
		if w == nil || ref == nil || len(w) != len(vel[i]) || len(ref) != len(w) {
			if i == 0 {
				return false
			}
			r.t.Errorf("teacher: step %d has no F32 yardstick while step 1 has", i+1)
			return false
		}
		light, _ := signBlindRel(vel[i], w)
		theirs, _, _ := relRMS(ref, w)
		wt := -1.0 // none
		if tb := r.refF32(fmt.Sprintf("v%d_f32_tbf16", i)); len(tb) == len(w) {
			wt, _, _ = relRMS(tb, w)
		}
		bar := realTeacherF32Factor * theirs
		r.results["teacher/v"+strconv.Itoa(i)+"_f32"] = map[string]float64{"light": light, "reference_bf16": theirs,
			"reference_f32_bf16_timestep": wt, "bar": bar}
		r.t.Logf("teacher: step %d velocity from F32: Light %.3g, diffusers' BF16 %.3g (F32 with its BF16 timestep %.3g)",
			i+1, light, theirs, wt)
		if !(light <= bar) {
			r.t.Errorf("teacher: step %d velocity %.3g from the F32 yardstick > %.3g (%g x diffusers' BF16 %.3g)",
				i+1, light, bar, realTeacherF32Factor, theirs)
		}
		if ratio := light / math.Max(theirs, 1e-30); ratio > worst {
			worst, worstAt = ratio, i
		}
	}
	sum["f32_worst_ratio"], sum["f32_worst_step"] = worst, worstAt+1
	return true
}

// signBlindRel is the relative RMS of g against w or against -w, whichever
// is smaller, and whether that was -w.
func signBlindRel(g, w []float32) (float64, bool) {
	var dp, dm, w2 float64
	for i := range w {
		a, b := float64(g[i]), float64(w[i])
		dp, dm, w2 = dp+(a-b)*(a-b), dm+(a+b)*(a+b), w2+b*b
	}
	w2 = math.Max(w2, 1e-30)
	if dm < dp {
		return math.Sqrt(dm / w2), true
	}
	return math.Sqrt(dp / w2), false
}

func fmtOpt(m map[int]float64, i int) string {
	if v, ok := m[i]; ok {
		return fmt.Sprintf("%.3g", v)
	}
	return "-"
}

// Generated marks the end of the run (before the comparisons) and stops the
// memory samples.
func (r *imageReal) Generated() {
	r.end = time.Now()
	r.sample()
	r.release()
}

// Finish logs the timing and memory against the reference's and writes
// light<suffix>.json (with the comparisons) and the image.
func (r *imageReal) Finish(img *tensor.Tensor) {
	r.t.Helper()
	if r.end.IsZero() {
		r.Generated()
	}
	end := r.end
	rep := map[string]any{"model": r.name, "repo": r.repo, "low_memory": r.lowMem, "device_gib": gib(r.total),
		"load_s": r.loaded.Sub(r.t0).Seconds(), "peak_gib": gib(r.peak), "peak_live_gib": gib(r.live), "compare": r.results,
		"precision": map[string]any{"light": r.precision, "reference": r.meta.Precision}, "conditioning": r.cond}
	if r.teacher != nil {
		rep["teacher"] = r.teacher
	}
	if n := len(r.marks); n > 0 {
		gen := end.Sub(r.loaded)
		first := r.marks[0].Sub(r.loaded)
		var steps []float64
		for i := 1; i < n; i++ {
			steps = append(steps, r.marks[i].Sub(r.marks[i-1]).Seconds())
		}
		steady := 0.0
		if len(steps) > 0 {
			steady = r.marks[n-1].Sub(r.marks[0]).Seconds() / float64(len(steps))
		}
		decode := end.Sub(r.marks[n-1])
		rep["generate_s"], rep["first_step_s"], rep["step_s"], rep["steady_step_s"], rep["decode_s"] =
			gen.Seconds(), first.Seconds(), steps, steady, decode.Seconds()
		r.t.Logf("timing: load %v, encode + first step %v, %.2f s / step (diffusers %.2f), decode %v, generate %v (diffusers %.1f s)",
			r.loaded.Sub(r.t0).Round(100*time.Millisecond), first.Round(10*time.Millisecond), steady, r.meta.SteadyStepS,
			decode.Round(10*time.Millisecond), gen.Round(100*time.Millisecond), r.meta.GenerateS)
	}
	r.t.Logf("memory: peak %.1f GB in use on the device (%.1f GB without the allocator's cache) of %.1f GB; diffusers %.1f GB allocated (%.1f GB during the steps)",
		gib(r.peak), gib(r.live), gib(r.total), r.meta.PeakGiB, r.meta.PeakStepsGiB)
	if img != nil {
		if err := (Image{Pixels: img}).SavePNG(filepath.Join(r.dir, "light"+r.suffix+".png")); err != nil {
			r.t.Log(err)
		}
	}
	raw, _ := json.MarshalIndent(rep, "", " ")
	if err := os.WriteFile(filepath.Join(r.dir, "light"+r.suffix+".json"), raw, 0o644); err != nil {
		r.t.Log(err)
	}
}

// components are the folders LIGHT_REAL_TRANSFORMER / LIGHT_REAL_TEXT_ENCODER
// put in place of the repo's (an FP8 folder of light convert, for one).
func realComponents() (map[string]string, bool) {
	c := map[string]string{}
	if d := os.Getenv("LIGHT_REAL_TRANSFORMER"); d != "" {
		c["transformer"] = d
	}
	if d := os.Getenv("LIGHT_REAL_TEXT_ENCODER"); d != "" {
		c["text_encoder"] = d
	}
	if len(c) == 0 {
		return nil, false
	}
	return c, true
}

func gib(b uintptr) float64 { return float64(b) / (1 << 30) }

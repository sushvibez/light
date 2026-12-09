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

	"light/device"
	"light/dtype"
	"light/internal/cudart"
	"light/ops"
	"light/safetensors"
	"light/storage"
	"light/tensor"
)

// The real-weight image checks (Qwen-Image 2.1, FLUX 3 Image Klein, Krea 2,
// MiniMax-H3-Image, Ming-Image) share this: each reads the folder its
// scripts/verify/ref_<model>_real.py wrote (ref.json, ref.safetensors: the
// starting noise in Light's layout, the latents after every step in the
// pipeline's, the prompt conditioning, the final latents and the decoded
// image), runs Light on CUDA from that noise, reports relative RMS against
// each, the time per step and the peak device memory, and writes Light's
// image and numbers beside the reference (light.png, light.json).
// scripts/verify/run_real_image_checks.sh runs them all.
//
// LIGHT_REAL_VRAM_GB=16 holds back the rest of the card in one allocation,
// so that Light sees a 16 GB device (its placement decisions too) and the
// run takes the model's low-memory options; files then end in -16gb.

// Relative RMS bars for BF16 runs against diffusers at BF16 (both round
// differently, and a few-step sampler carries the difference to the end).
const (
	realTolEmbeds  = 2e-2 // prompt conditioning
	realTolStep1   = 3e-2 // latents after the first step
	realTolLatents = 8e-2 // after the last step
	realTolImage   = 8e-2 // decoded pixels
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
	r := &imageReal{t: t, name: name, dir: dir, dev: dev, steps: map[int][]float32{}, results: map[string]any{}}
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

// Compare reports got against the reference tensor key (relative RMS, max
// and mean |diff|) and fails above tol (0: report only). A missing key is
// logged and skipped.
func (r *imageReal) Compare(what string, got *tensor.Tensor, key string, tol float64) {
	r.t.Helper()
	if got == nil {
		r.t.Errorf("%s: Light returned nothing", what)
		return
	}
	g, err := hostF32(got)
	if err != nil {
		r.t.Fatal(err)
	}
	r.CompareF32(what, g, got.Shape().Dims(), key, tol)
}

func (r *imageReal) CompareF32(what string, g []float32, shape []int, key string, tol float64) {
	r.t.Helper()
	ref, ok := r.ref[key]
	if !ok {
		r.t.Logf("%s: no %q in the reference", what, key)
		return
	}
	w, err := hostF32(ref)
	if err != nil {
		r.t.Fatal(err)
	}
	if len(g) != len(w) {
		r.t.Errorf("%s: Light %v (%d values), reference %v (%d)", what, shape, len(g), ref.Shape(), len(w))
		return
	}
	var d2, w2, sum, mx float64
	for i := range w {
		d := float64(g[i]) - float64(w[i])
		d2, w2, sum = d2+d*d, w2+float64(w[i])*float64(w[i]), sum+math.Abs(d)
		mx = math.Max(mx, math.Abs(d))
	}
	rel := math.Sqrt(d2 / math.Max(w2, 1e-30))
	r.t.Logf("%s %v: relative RMS %.3g, max |diff| %.3g, mean |diff| %.3g", what, ref.Shape(), rel, mx, sum/float64(len(w)))
	r.results[key] = map[string]float64{"relative_rms": rel, "max_abs": mx, "mean_abs": sum / float64(len(w))}
	if tol > 0 && !(rel <= tol) {
		r.t.Errorf("%s differs: relative RMS %.3g > %.3g", what, rel, tol)
	}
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
// step<i> (the first and the last with bars).
func (r *imageReal) CompareSteps() {
	r.t.Helper()
	n := len(r.marks)
	for i := range n {
		v, ok := r.steps[i]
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
		r.CompareF32(fmt.Sprintf("latents after step %d", i+1), v, nil, fmt.Sprintf("step%d", i), tol)
	}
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
		"load_s": r.loaded.Sub(r.t0).Seconds(), "peak_gib": gib(r.peak), "peak_live_gib": gib(r.live), "compare": r.results}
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

package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

// StreamDiffusionV2 on real weights against the release's own code
// (scripts/verify/ref_streamdiffusionv2_real.py): the 1.3B generator
// (jerryfeng/StreamDiffusionV2 wan_causal_dmd_v2v/model.pt) with
// Wan2.1-T2V-1.3B-Diffusers' tokenizer and VAE, a 480 x 832 clip in the
// default stream batch mode (2 steps, 6 cache frames, 3 sinks, adaptive sink
// refresh) and one noise-only chunk to drain it. Teacher-forced, stage by
// stage: the prompt's token ids, the VAE's streaming encode of every chunk,
// every DiT call from the reference's inputs with Light's own KV cache built
// from them, and the streaming decode of every output's latents. Then Light's
// own run from the recorded noise and the reference's prompt states: every
// chunk's motion-aware noise level and timestep, each output's latents and
// frames against the F32 reference, with the release's own BF16 run's drift
// from it logged alongside. Runs when LIGHT_SDV2_REF names the reference's
// output folder; LIGHT_SDV2_WAN is the Diffusers pipeline (folder or repo,
// default Wan-AI/Wan2.1-T2V-1.3B-Diffusers; its text encoder is not loaded)
// and LIGHT_SDV2_GEN the generator (default: downloaded). LIGHT_SDV2_FREE_ONLY skips
// the teacher-forced stages. CUDA when present, else the CPU. Writes <ref>/sdv2_light.mp4.
func TestStreamDiffusionV2RealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_SDV2_REF")
	if dir == "" {
		t.Skip("LIGHT_SDV2_REF not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "sdv2.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Prompt    string
		Frames    int
		Bf16Drift []struct {
			LatentsRelRMS float64 `json:"latents_rel_rms"`
			FramesMeanAbs float64 `json:"frames_mean_abs"`
			FramesMaxAbs  float64 `json:"frames_max_abs"`
		} `json:"bf16_drift"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	files := []string{filepath.Join(dir, "sdv2.ref.safetensors")}
	if f := filepath.Join(dir, "sdv2_bf16.ref.safetensors"); fileExists(f) { // the release's BF16 run, when made
		files = append(files, f)
	}
	ref, _, err := safetensors.LoadFiles(files, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	get := func(name string) *tensor.Tensor {
		t.Helper()
		x, ok := ref[name]
		if !ok {
			t.Fatalf("reference has no %s", name)
		}
		return x
	}
	dev := device.CPU()
	if g, err := device.CUDA(0); err == nil {
		dev = g
	}
	wanRepo := os.Getenv("LIGHT_SDV2_WAN")
	if wanRepo == "" {
		wanRepo = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
	}
	start := time.Now()
	gen := os.Getenv("LIGHT_SDV2_GEN")
	if gen == "" {
		if gen, err = hub.Download(StreamDiffusionV2Repo, "main", "wan_causal_dmd_v2v/model.pt"); err != nil {
			t.Fatal(err)
		}
	}
	w, err := LoadWan(wanRepo, dev, WanLoadOptions{Transformer: gen, Sequential: true})
	if err != nil {
		t.Fatal(err)
	}
	if err := w.loadTransformer(); err != nil {
		t.Fatal(err)
	}
	p := &StreamDiffusionV2{Transformer: w.Transformer, VAE: w.VAE, Wan: w, Cfg: StreamDiffusionV2Defaults(), Dev: dev}
	t.Logf("loaded on %v in %.0f s", dev, time.Since(start).Seconds())

	// The prompt's token ids.
	ids, err := w.tokenize(meta.Prompt, p.Cfg.TextLen)
	if err != nil {
		t.Fatal(err)
	}
	ntok := int(tensor.MustSlice[int64](get("ntok"))[0])
	if want := tensor.MustSlice[int64](get("ids"))[:ntok]; !slices.Equal(ids, want) {
		t.Errorf("prompt ids %v, want %v", ids, want)
	}
	text := get("prompt_embeds")

	// The clip (1, 3, T, H, W) in [-1, 1].
	vid := get("video")
	T, H, W := vid.Dim(2), vid.Dim(3), vid.Dim(4)
	px := tensor.MustSlice[float32](vid)
	clip := func(f0, n int) *tensor.Tensor {
		out := make([]float32, 0, 3*n*H*W)
		for c := range 3 {
			out = append(out, px[(c*T+f0)*H*W:(c*T+f0+n)*H*W]...)
		}
		x, err := tensor.New(out, []int{1, 3, n, H, W}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	counts := tensor.MustSlice[int64](get("counts")) // chunks, outputs, draws, DiT calls, sink checks, refreshes, realigned
	nIn := 1 + (T-5)/4                               // chunks read from the clip

	nOut := int(counts[1])
	if os.Getenv("LIGHT_SDV2_FREE_ONLY") == "" { // the teacher-forced stages (set to skip them)
		// 1. The VAE's streaming encode of every chunk.
		enc := p.VAE.NewEncodeSession()
		encWorst := 0.0
		for ci := range nIn {
			f0, n := 0, 5
			if ci > 0 {
				f0, n = 5+4*(ci-1), 4
			}
			c, err := clip(f0, n).To(dev)
			if err != nil {
				t.Fatal(err)
			}
			lat, err := enc.Encode(c)
			if err != nil {
				t.Fatal(err)
			}
			d := sdv2RelRMS(t, lat, tensor.MustSlice[float32](get("chunk"+strconv.Itoa(ci)+".latents")), false)
			encWorst = math.Max(encWorst, d)
		}
		t.Logf("teacher-forced VAE encode: %d chunks, worst latents rel RMS %.3g", nIn, encWorst)
		if !(encWorst <= 1e-3) {
			t.Errorf("VAE encode %.3g off, bar 1e-3", encWorst)
		}
		enc = nil

		// 2. Every DiT call from the reference's inputs, Light's KV cache built
		// from them.
		textDev, err := text.To(dev)
		if err != nil {
			t.Fatal(err)
		}
		cross, err := p.Transformer.NewCrossKV(textDev)
		if err != nil {
			t.Fatal(err)
		}
		lh, lw := get("call0.x").Dim(3), get("call0.x").Dim(4)
		fsl := (lh / 2) * (lw / 2)
		cfg := p.Cfg
		kv, err := p.Transformer.NewKVCache(1, fsl, cfg.CacheFrames, cfg.SinkFrames, cfg.AdaptSink, len(cfg.Steps), dev)
		if err != nil {
			t.Fatal(err)
		}
		ditWorst := 0.0
		dit := time.Now()
		for k := range int(counts[3]) {
			pre := "call" + strconv.Itoa(k) + "."
			x := sdv2FromBFC(t, get(pre+"x"), dev) // (B, F, C, h, w) to (B, C, F, h, w)
			B := x.Dim(0)
			if B > kv.Batch() {
				if err := kv.Expand(B); err != nil {
					t.Fatal(err)
				}
			}
			ts := tensor.MustSlice[int64](get(pre + "t"))
			tf := make([]float32, B)
			starts := make([]int, B)
			for i := range B {
				tf[i] = float32(ts[i])
				starts[i] = int(tensor.MustSlice[int64](get(pre + "start"))[i])
			}
			v, err := p.Transformer.ForwardCached(x, tf, cross, kv, starts)
			if err != nil {
				t.Fatal(err)
			}
			rows := make([]*tensor.Tensor, B)
			for i := range B {
				xi, vi := x, v
				if B > 1 {
					if xi, err = narrowRows(x, i, 1); err == nil {
						vi, err = narrowRows(v, i, 1)
					}
					if err != nil {
						t.Fatal(err)
					}
				}
				if rows[i], err = axpy(xi, float32(-wanDMDSigma(ts[i])), vi); err != nil {
					t.Fatal(err)
				}
			}
			x0 := rows[0]
			if B > 1 {
				if x0, err = ops.Concat(rows, 0); err != nil {
					t.Fatal(err)
				}
			}
			d := sdv2RelRMS(t, x0, tensor.MustSlice[float32](get(pre+"x0")), true)
			t.Logf("DiT call %d (batch %d, t %v, starts %v): x0 rel RMS %.3g", k, B, ts, starts, d)
			ditWorst = math.Max(ditWorst, d)
		}
		t.Logf("teacher-forced DiT: %d calls in %.1f s, worst x0 rel RMS %.3g; sink checks %d, refreshes %d, realigned %d",
			counts[3], time.Since(dit).Seconds(), ditWorst, kv.SinkChecks, kv.SinkRefreshes, kv.Realigned)
		if !(ditWorst <= 1e-3) {
			t.Errorf("DiT calls %.3g off, bar 1e-3", ditWorst)
		}
		if kv.SinkChecks != int(counts[4]) || kv.SinkRefreshes != int(counts[5]) || kv.Realigned != int(counts[6]) {
			t.Errorf("sink checks %d, refreshes %d, realigned %d; want %d, %d, %d", kv.SinkChecks, kv.SinkRefreshes,
				kv.Realigned, counts[4], counts[5], counts[6])
		}
		kv, cross = nil, nil
		releaseMemory()

		// 3. The streaming decode of every output's latents.
		ds := &SDV2Stream{p: p, dec: p.VAE.NewDecodeSession()}
		for k := range nOut {
			pre := "out" + strconv.Itoa(k) + "."
			fr, err := ds.decode(sdv2FromBFC(t, get(pre+"latents"), dev))
			if err != nil {
				t.Fatal(err)
			}
			mean, mx := sdv2FrameDiff(t, fr, get(pre+"frames"))
			t.Logf("teacher-forced decode %d: frames mean abs %.3g, max %.3g", k, mean, mx)
			if !(mean <= 1e-3 && mx <= 0.05) {
				t.Errorf("decode %d: frames mean abs %.3g max %.3g, bars 1e-3 and 0.05", k, mean, mx)
			}
		}
		ds = nil
		releaseMemory()

	}

	// 4. Light's own run from the recorded noise.
	draw := 0
	p.Noise = func(shape []int) (*tensor.Tensor, error) {
		r := get("noise" + strconv.Itoa(draw))
		draw++
		C, F, HW := shape[1], shape[2], shape[3]*shape[4]
		src := tensor.MustSlice[float32](r)
		if len(src) != C*F*HW {
			t.Fatalf("draw %d: %v for %v", draw-1, r.Shape(), shape)
		}
		dst := make([]float32, len(src))
		for f := range F {
			for c := range C {
				copy(dst[(c*F+f)*HW:(c*F+f+1)*HW], src[(f*C+c)*HW:(f*C+c+1)*HW])
			}
		}
		return tensor.New(dst, shape, device.CPU())
	}
	var frames []*tensor.Tensor
	outs := 0
	check := func(o *tensor.Tensor, s *SDV2Stream) {
		pre := "out" + strconv.Itoa(outs) + "."
		lat := tensor.MustSlice[float32](get(pre + "latents"))
		d := sdv2RelRMS(t, sdv2ToBFC(t, s.Latents), lat, false)
		mean, mx := sdv2FrameDiff(t, o, get(pre+"frames"))
		t.Logf("output %d: latents rel RMS %.3g, frames mean abs %.3g max %.3g", outs, d, mean, mx)
		if l16, ok := ref[pre+"latents_bf16"]; ok && outs < len(meta.Bf16Drift) {
			drift := meta.Bf16Drift[outs]
			t.Logf("  the release at BF16, from F32: latents %.3g, frames mean abs %.3g max %.3g; Light from it: latents %.3g",
				drift.LatentsRelRMS, drift.FramesMeanAbs, drift.FramesMaxAbs, sdv2RelRMS(t, sdv2ToBFC(t, s.Latents), tensor.MustSlice[float32](l16), false))
		}
		if !(d <= 1e-2) || !(mean <= 2e-3) {
			t.Errorf("output %d: latents %.3g, frames mean abs %.3g off; bars 1e-2, 2e-3", outs, d, mean)
		}
		frames = append(frames, o)
		outs++
	}
	run := time.Now()
	s, o, err := p.Start(text, clip(0, 5))
	if err != nil {
		t.Fatal(err)
	}
	check(o, s)
	for ci := 1; ci < nIn; ci++ {
		o, err := s.Push(clip(5+4*(ci-1), 4))
		if err != nil {
			t.Fatalf("chunk %d: %v", ci, err)
		}
		ns := tensor.MustSlice[float64](get("chunk" + strconv.Itoa(ci) + ".noise_scale"))[0]
		step := tensor.MustSlice[int64](get("chunk" + strconv.Itoa(ci) + ".current_step"))[0]
		if math.Abs(s.NoiseScale-ns) > 1e-6 || int64(s.CurrentStep) != step {
			t.Errorf("chunk %d: noise scale %.7f step %d, want %.7f %d", ci, s.NoiseScale, s.CurrentStep, ns, step)
		}
		if o != nil {
			check(o, s)
		}
	}
	rest, err := s.Flush()
	if err != nil {
		t.Fatal(err)
	}
	for _, o := range rest {
		check(o, s)
	}
	tm := s.Times
	t.Logf("Light's run: %d chunks, %d frames in %.1f s (encode %.1f s, DiT %.1f s, decode %.1f s)", tm.Chunks, tm.Frames,
		time.Since(run).Seconds(), tm.Encode.Seconds(), tm.DiT.Seconds(), tm.Decode.Seconds())
	if outs != nOut || draw != int(counts[2]) {
		t.Errorf("%d outputs from %d draws, want %d from %d", outs, draw, nOut, counts[2])
	}
	if c := s.Cache(); c.SinkChecks != int(counts[4]) || c.SinkRefreshes != int(counts[5]) || c.Realigned != int(counts[6]) {
		t.Errorf("free run: sink checks %d, refreshes %d, realigned %d; want %d, %d, %d", c.SinkChecks, c.SinkRefreshes,
			c.Realigned, counts[4], counts[5], counts[6])
	}
	all, err := ops.Concat(frames, 2)
	if err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "sdv2_light.mp4")
	if !video.HaveFFmpeg() {
		out = filepath.Join(dir, "sdv2_light.avi")
	}
	if err := SaveWanVideo(out, all, 16); err != nil {
		t.Fatal(err)
	}
}

// sdv2FromBFC is a reference tensor (B, F, C, h, w) as (B, C, F, h, w) on dev.
func sdv2FromBFC(t *testing.T, x *tensor.Tensor, dev device.Device) *tensor.Tensor {
	t.Helper()
	B, F, C, HW := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)*x.Dim(4)
	src := tensor.MustSlice[float32](x)
	dst := make([]float32, len(src))
	for b := range B {
		for f := range F {
			for c := range C {
				copy(dst[((b*C+c)*F+f)*HW:((b*C+c)*F+f+1)*HW], src[((b*F+f)*C+c)*HW:((b*F+f)*C+c+1)*HW])
			}
		}
	}
	y, err := tensor.New(dst, []int{B, C, F, x.Dim(3), x.Dim(4)}, dev)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

// sdv2ToBFC is Light's (B, C, F, h, w) as (B, F, C, h, w) on the CPU.
func sdv2ToBFC(t *testing.T, x *tensor.Tensor) *tensor.Tensor {
	t.Helper()
	c, err := x.To(device.CPU())
	if err == nil {
		c, err = c.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	B, C, F, HW := c.Dim(0), c.Dim(1), c.Dim(2), c.Dim(3)*c.Dim(4)
	src := tensor.MustSlice[float32](c)
	dst := make([]float32, len(src))
	for b := range B {
		for f := range F {
			for ch := range C {
				copy(dst[((b*F+f)*C+ch)*HW:((b*F+f)*C+ch+1)*HW], src[((b*C+ch)*F+f)*HW:((b*C+ch)*F+f+1)*HW])
			}
		}
	}
	y, err := tensor.New(dst, []int{B, F, C, c.Dim(3), c.Dim(4)}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return y
}

// sdv2RelRMS is ‖got − want‖ / ‖want‖, got in want's layout, or in Light's
// (B, C, F, h, w) when bfc (want in (B, F, C, h, w)).
func sdv2RelRMS(t *testing.T, got *tensor.Tensor, want []float32, bfc bool) float64 {
	t.Helper()
	if bfc {
		got = sdv2ToBFC(t, got)
	}
	c, err := got.To(device.CPU())
	if err == nil {
		c, err = c.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	g := tensor.MustSlice[float32](c)
	if len(g) != len(want) {
		t.Fatalf("%v: %d values, want %d", c.Shape(), len(g), len(want))
	}
	var d, s float64
	for i, w := range want {
		e := float64(g[i] - w)
		d += e * e
		s += float64(w) * float64(w)
	}
	return math.Sqrt(d / s)
}

// sdv2FrameDiff is the mean and max |got − want| of frames got (1, 3, f, H,
// W) against want (f, H, W, 3), both in [0, 1].
func sdv2FrameDiff(t *testing.T, got, want *tensor.Tensor) (float64, float64) {
	t.Helper()
	c, err := got.To(device.CPU())
	if err == nil {
		c, err = c.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	gs, ws := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
	F, HW := c.Dim(2), c.Dim(3)*c.Dim(4)
	if want.Dim(0) != F || len(ws) != len(gs) {
		t.Fatalf("frames %v, want %v", c.Shape(), want.Shape())
	}
	var sum, mx float64
	for f := range F {
		for ch := range 3 {
			for i := range HW {
				d := math.Abs(float64(gs[(ch*F+f)*HW+i] - ws[(f*HW+i)*3+ch]))
				sum += d
				mx = math.Max(mx, d)
			}
		}
	}
	return sum / float64(len(gs)), mx
}

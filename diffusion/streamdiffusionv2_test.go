package diffusion

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"strconv"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// sdv2TinyVAEConfig is ref_streamdiffusionv2.py's tiny WanVAE_.
func sdv2TinyVAEConfig() models.WanVAEConfig {
	return models.WanVAEConfig{BaseDim: 8, ZDim: 4, DimMult: []int{1, 2, 2, 2}, NumResBlocks: 1,
		TemperalDownsample: []bool{false, true, true}, InChannels: 3, OutChannels: 3,
		LatentsMean: []float32{0, 0.1, 0.2, 0.3}, LatentsStd: []float32{1, 1.1, 1.2, 1.3}}
}

// StreamDiffusionV2 on the tiny causal Wan and Wan2.1 VAE against its own
// code (scripts/verify/ref_streamdiffusionv2.py), from the release's file
// formats (model.pt under "generator", Wan2.1_VAE.pth) and the recorded
// noise: every chunk's motion-aware noise level and timestep, the denoised
// latents of every output and the decoded frames of the first and last.
// "batch" is the stream batch (2 steps, the default config's 6 cache frames,
// 3 sinks and adaptive sink refresh, a RoPE rewind at frame 20 with key
// realignment, 24 chunks); "wo" runs every step per chunk (3 steps, 5 cache
// frames, 2 sinks, 6 chunks). The KV cache carries across all chunks. CPU,
// WebGPU and CUDA when present.
func TestStreamDiffusionV2TinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	dir := testfix.Path("testdata/sdv2-tiny/")
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	runs := []struct {
		name string
		cfg  StreamDiffusionV2Config
	}{
		{"batch", StreamDiffusionV2Config{Steps: []int{700, 500}, CacheFrames: 6, SinkFrames: 3, AdaptSink: 0.2,
			NoiseScale: 0.8, Refresh: 20, TextLen: 16}},
		{"wo", StreamDiffusionV2Config{Steps: []int{700, 500, 400}, CacheFrames: 5, SinkFrames: 2, AdaptSink: -1,
			NoiseScale: 0.7, Refresh: 50, NoBatch: true, TextLen: 16}},
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			tr, err := models.LoadWanTransformerOpts(dir+"model.pt", dev, models.WanTransformerLoadOptions{ConfigDir: dir})
			if err != nil {
				t.Fatal(err)
			}
			vae, err := models.LoadWanVAEOriginal(dir+"Wan2.1_VAE.pth", sdv2TinyVAEConfig(), dev)
			if err != nil {
				t.Fatal(err)
			}
			for _, run := range runs {
				t.Run(run.name, func(t *testing.T) {
					sdv2CheckRun(t, dir+run.name+".ref.safetensors", &StreamDiffusionV2{Transformer: tr, VAE: vae, Cfg: run.cfg, Dev: dev})
				})
			}
		})
	}
}

func sdv2CheckRun(t *testing.T, refPath string, p *StreamDiffusionV2) {
	ref, _, err := safetensors.LoadFiles([]string{refPath}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	get := func(name string) *tensor.Tensor {
		x, ok := ref[name]
		if !ok {
			t.Fatalf("reference has no %s", name)
		}
		return x
	}
	counts := tensor.MustSlice[int64](get("counts")) // chunks, outputs, draws, sink checks, refreshes, realigned slots
	// The recorded draws in order, from the reference's (f, c, h, w) order
	// to (1, c, f, h, w).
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
	// The video: 8-bit pixels (1, 3, T, H, W) to [-1, 1].
	px := get("pixels")
	raw := tensor.MustSlice[uint8](px)
	vid := make([]float32, len(raw))
	for i, v := range raw {
		vid[i] = float32(v)/127.5 - 1
	}
	T, H, W := px.Dim(2), px.Dim(3), px.Dim(4)
	clip := func(f0, n int) *tensor.Tensor {
		out := make([]float32, 0, 3*n*H*W)
		for c := range 3 {
			out = append(out, vid[(c*T+f0)*H*W:(c*T+f0+n)*H*W]...)
		}
		x, err := tensor.New(out, []int{1, 3, n, H, W}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	worst := 0.0
	// rel is max |got − want| / max |want|, got (1, C, F, h, w) against want
	// in (1, F, C, h, w) order.
	checkLatents := func(k int, got *tensor.Tensor) {
		want := get("out" + strconv.Itoa(k) + ".latents")
		g, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if g, err = g.Contiguous(); err != nil {
			t.Fatal(err)
		}
		gs, ws := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
		C, F, HW := g.Dim(1), g.Dim(2), g.Dim(3)*g.Dim(4)
		if len(ws) != len(gs) {
			t.Fatalf("output %d: latents %v, want %v", k, g.Shape(), want.Shape())
		}
		md, mw := 0.0, 0.0
		for f := range F {
			for c := range C {
				for i := range HW {
					w := float64(ws[(f*C+c)*HW+i])
					md = math.Max(md, math.Abs(float64(gs[(c*F+f)*HW+i])-w))
					mw = math.Max(mw, math.Abs(w))
				}
			}
		}
		rel := md / mw
		worst = math.Max(worst, rel)
		if rel > 1e-4 {
			t.Errorf("output %d: latents off by %.3g (relative to %.3g)", k, rel, mw)
		}
	}
	checkFrames := func(k int, got *tensor.Tensor) {
		want, ok := ref["out"+strconv.Itoa(k)+".frames"] // (f, H, W, 3) in [0, 1]
		if !ok {
			return
		}
		g, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if g, err = g.Contiguous(); err != nil {
			t.Fatal(err)
		}
		gs, ws := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
		F := g.Dim(2)
		if want.Dim(0) != F || len(ws) != len(gs) {
			t.Fatalf("output %d: frames %v, want %v", k, g.Shape(), want.Shape())
		}
		md := 0.0
		for f := range F {
			for c := range 3 {
				for i := range H * W {
					md = math.Max(md, math.Abs(float64(gs[(c*F+f)*H*W+i]-ws[(f*H*W+i)*3+c])))
				}
			}
		}
		t.Logf("output %d: frames max diff %.3g", k, md)
		// The latents go to the VAE rounded to BF16, as the release does: a
		// value within the latents' 1e-6 error of a rounding midpoint moves
		// by one BF16 step (0.4 %), so allow a little more than F32 noise.
		if md > 3e-3 {
			t.Errorf("output %d: frames off by %.3g", k, md)
		}
	}
	s, out, err := p.Start(get("prompt_embeds"), clip(0, 5))
	if err != nil {
		t.Fatal(err)
	}
	checkLatents(0, s.Latents)
	checkFrames(0, out)
	outs := 1
	for ci := 1; ci < int(counts[0]); ci++ {
		o, err := s.Push(clip(5+4*(ci-1), 4))
		if err != nil {
			t.Fatalf("chunk %d: %v", ci, err)
		}
		ns := tensor.MustSlice[float64](get("chunk" + strconv.Itoa(ci) + ".noise_scale"))[0]
		step := tensor.MustSlice[int64](get("chunk" + strconv.Itoa(ci) + ".current_step"))[0]
		if math.Abs(s.NoiseScale-ns) > 1e-6 || int64(s.CurrentStep) != step {
			t.Errorf("chunk %d: noise scale %.7f step %d, want %.7f %d", ci, s.NoiseScale, s.CurrentStep, ns, step)
		}
		if o == nil {
			continue
		}
		checkLatents(outs, s.Latents)
		checkFrames(outs, o)
		outs++
	}
	if outs != int(counts[1]) || draw != int(counts[2]) {
		t.Errorf("%d outputs from %d draws, want %d from %d", outs, draw, counts[1], counts[2])
	}
	if s.kv.SinkChecks != int(counts[3]) || s.kv.SinkRefreshes != int(counts[4]) || s.kv.Realigned != int(counts[5]) {
		t.Errorf("sink checks %d, refreshes %d, realigned %d; want %d, %d, %d", s.kv.SinkChecks, s.kv.SinkRefreshes,
			s.kv.Realigned, counts[3], counts[4], counts[5])
	}
	t.Logf("%d outputs, worst latent error %.3g; %d sink checks, %d refreshes, %d realigned", outs, worst,
		s.kv.SinkChecks, s.kv.SinkRefreshes, s.kv.Realigned)
}

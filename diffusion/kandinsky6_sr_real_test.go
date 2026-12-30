package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestKandinsky6SRRealMatchesRelease replays
// scripts/verify/ref_kandinsky6_sr_real.py (Kandinsky6SRPipeline on the
// released bundle, BF16, plus an F32 yardstick; NABLA as the compiled
// kernel runs it) with Light on CUDA: LIGHT_K6SR_MODEL is the bundle
// folder, LIGHT_K6SR_REF the script's output folder. Light runs F32
// (LIGHT_K6SR_BF16=1: the transformer's linears in BF16 storage). The
// stages are teacher-forced from the BF16 reference's inputs (encode, the
// x2 latent upscaler, the transformer at both steps with its NABLA masks,
// the PiFlow step, decode), then the whole x2 run from the reference's
// noise; each is measured against the F32 yardstick next to diffusers' own
// BF16 gap to it and must not be more than 1.5 x that gap (+1e-3) away.
// The x2.25 run (4 tiles) is compared with diffusers' BF16 output. Light's
// frames go to LIGHT_K6SR_REF/light_x2/ and light_x225/.
func TestKandinsky6SRRealMatchesRelease(t *testing.T) {
	modelDir, refDir := os.Getenv("LIGHT_K6SR_MODEL"), os.Getenv("LIGHT_K6SR_REF")
	if modelDir == "" || refDir == "" {
		t.Skip("set LIGHT_K6SR_MODEL and LIGHT_K6SR_REF")
	}
	dev := device.CPU() // LIGHT_K6SR_CPU=1: a dry run on the tiny bundle
	if os.Getenv("LIGHT_K6SR_CPU") != "1" {
		if !device.CUDAAvailable() {
			t.Skip("needs CUDA")
		}
		var err error
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	type run struct {
		Seconds float64
		PeakGB  float64 `json:"peak_gb"`
		Tiles   int
	}
	var meta struct {
		Frames, Size int
		LoadPeakGB   float64 `json:"load_peak_gb"`
		X2           run     `json:"x2"`
		X225         run     `json:"x225"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(refDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	get := func(n string) *tensor.Tensor {
		t.Helper()
		x, ok := ref[n]
		if !ok {
			t.Fatalf("no %s in the reference", n)
		}
		c, err := toF32(x)
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	host := func(x *tensor.Tensor) []float32 {
		t.Helper()
		c, err := toF32(x)
		if err == nil {
			c, err = c.To(device.CPU())
		}
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	rel := func(a, b []float32) float64 {
		if len(a) != len(b) {
			t.Fatalf("%d values vs %d", len(a), len(b))
		}
		var num, den float64
		for i := range b {
			d := float64(a[i]) - float64(b[i])
			num += d * d
			den += float64(b[i]) * float64(b[i])
		}
		return math.Sqrt(num / max(den, 1e-30))
	}
	psnr := func(a, b []float32) float64 {
		var se float64
		for i := range b {
			d := float64(a[i]) - float64(b[i])
			se += d * d
		}
		return 10 * math.Log10(1/max(se/float64(len(b)), 1e-20))
	}
	stage := func(what string, got []float32, bf16, f32 string) {
		t.Helper()
		g16, g32, gap := rel(got, host(get(bf16))), rel(got, host(get(f32))), rel(host(get(bf16)), host(get(f32)))
		t.Logf("%s: vs diffusers BF16 %.3g, vs F32 %.3g (diffusers BF16 vs F32 %.3g)", what, g16, g32, gap)
		if g32 > 1.5*gap+1e-3 {
			t.Errorf("%s: %.3g from the F32 yardstick, diffusers' BF16 is %.3g", what, g32, gap)
		}
	}
	// frames01 turns Light's clip (1, 3, F, H, W) in [−1, 1] into diffusers'
	// output layout (1, F, 3, H, W) in [0, 1].
	frames01 := func(x *tensor.Tensor) []float32 {
		g := host(x)
		F, H, W := x.Dim(2), x.Dim(3), x.Dim(4)
		o := make([]float32, len(g))
		for c := range 3 {
			for f := range F {
				src, dst := g[(c*F+f)*H*W:][:H*W], o[(f*3+c)*H*W:][:H*W]
				for i := range src {
					dst[i] = min(max(src[i]/2+0.5, 0), 1)
				}
			}
		}
		return o
	}
	save := func(dir string, x *tensor.Tensor) {
		t.Helper()
		fr, err := Kandinsky6SRToFrames(x)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Join(refDir, dir), 0o755); err != nil {
			t.Fatal(err)
		}
		for i, im := range fr {
			if err := savePNGTest(filepath.Join(refDir, dir, fmt.Sprintf("%05d.png", i)), im); err != nil {
				t.Fatal(err)
			}
		}
	}

	bf16 := os.Getenv("LIGHT_K6SR_BF16") == "1"
	free0, _, _ := cudart.MemInfo()
	start := time.Now()
	p, err := LoadKandinsky6SR(modelDir, dev, Kandinsky6SRLoadOptions{Storage16: bf16, Scales: []int{2}})
	if err != nil {
		t.Fatal(err)
	}
	freeL, _, _ := cudart.MemInfo()
	t.Logf("loaded in %.0f s (BF16 storage %v), %.1f GB on the device; diffusers BF16 load peak %.1f GB",
		time.Since(start).Seconds(), bf16, float64(int64(free0)-int64(freeL))/1e9, meta.LoadPeakGB)

	clip := get("clip")
	z, err := p.EncodeVideo(clip)
	if err != nil {
		t.Fatal(err)
	}
	stage("encode", host(z), "lat", "lat32")
	lat, err := get("lat").To(dev)
	if err != nil {
		t.Fatal(err)
	}
	lq, err := p.UpscaleLatents(lat, 2)
	if err != nil {
		t.Fatal(err)
	}
	stage("latent upscaler x2", host(lq), "lq", "lq32")
	releaseMemory()

	T, h, w := lq.Dim(2), lq.Dim(3), lq.Dim(4)
	for s := range 2 {
		var masks [][]bool
		p.Transformer.OnMask = func(layer, heads, nb int, keep []bool) { masks = append(masks, append([]bool(nil), keep...)) }
		t0 := time.Now()
		u, err := p.TransformerOutput(host(get(fmt.Sprintf("in_%d", s))), T, h, w, p.Sched.Timesteps[s])
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(t0).Seconds()
		p.Transformer.OnMask = nil
		stage(fmt.Sprintf("transformer step %d (%.1f s)", s, el), u, fmt.Sprintf("out_%d", s), fmt.Sprintf("out32_%d", s))
		m16, m32 := host(get(fmt.Sprintf("mask_%d", s))), host(get(fmt.Sprintf("mask32_%d", s)))
		dl, d16, kept := 0, 0, 0
		i := 0
		for _, layer := range masks {
			for _, k := range layer {
				if k != (m32[i] != 0) {
					dl++
				}
				if (m16[i] != 0) != (m32[i] != 0) {
					d16++
				}
				if k {
					kept++
				}
				i++
			}
		}
		if i != len(m32) {
			t.Fatalf("step %d: %d mask entries, the reference has %d", s, i, len(m32))
		}
		t.Logf("step %d NABLA masks: %.2f%% of blocks kept; Light vs diffusers F32: %d of %d differ (diffusers BF16 vs F32: %d)",
			s, 100*float64(kept)/float64(i), dl, i, d16)
		if dl > d16+i/1000 {
			t.Errorf("step %d NABLA masks: %d entries differ from the F32 yardstick, diffusers' BF16 %d", s, dl, d16)
		}
		// The PiFlow step on the F32 yardstick's output.
		x := host(get(fmt.Sprintf("in_%d", s)))
		if err := p.Sched.Step(host(get(fmt.Sprintf("out32_%d", s))), x, p.Transformer.Cfg.InVisualDim, s); err != nil {
			t.Fatal(err)
		}
		stage(fmt.Sprintf("piflow step %d", s), x, fmt.Sprintf("x_%d", s), fmt.Sprintf("x32_%d", s))
		releaseMemory()
	}
	fin, err := fromChannelLast(host(get("x_1")), p.Transformer.Cfg.InVisualDim, T, h, w, dev)
	if err != nil {
		t.Fatal(err)
	}
	d, err := p.DecodeLatents(fin)
	if err != nil {
		t.Fatal(err)
	}
	stage("decode", host(d), "dec", "dec32")
	releaseMemory()

	noise := host(get("noise"))
	opts := Kandinsky6SROptions{Scale: 2, Noise: func(tile, n int) ([]float32, error) { return noise, nil }}
	if _, err := p.Upscale(clip, opts); err != nil { // warm-up
		t.Fatal(err)
	}
	var out *tensor.Tensor
	start = time.Now()
	peak := devicePeak(func() { out, err = p.Upscale(clip, opts) })
	if err != nil {
		t.Fatal(err)
	}
	el := time.Since(start).Seconds()
	got := frames01(out)
	stage("whole x2", got, "final", "final32")
	t.Logf("whole x2: PSNR %.1f dB vs diffusers BF16, %.1f dB vs F32 (diffusers BF16 vs F32 %.1f dB)",
		psnr(got, host(get("final"))), psnr(got, host(get("final32"))), psnr(host(get("final")), host(get("final32"))))
	t.Logf("x2 speed (%d frames, %dx%d in): Light %.1f s (+%.1f GB over the weights), diffusers BF16 %.1f s (peak %.1f GB allocated)",
		meta.Frames, meta.Size, meta.Size, el, float64(peak)/1e9, meta.X2.Seconds, meta.X2.PeakGB)
	save("light_x2", out)
	releaseMemory()

	if meta.X225.Tiles > 0 {
		o225 := Kandinsky6SROptions{Scale: 2.25, Noise: func(tile, n int) ([]float32, error) {
			return host(get(fmt.Sprintf("noise225_%d", tile))), nil
		}}
		start = time.Now()
		peak = devicePeak(func() { out, err = p.Upscale(clip, o225) })
		if err != nil {
			t.Fatal(err)
		}
		el = time.Since(start).Seconds()
		got = frames01(out)
		t.Logf("whole x2.25 (%d tiles): PSNR %.1f dB vs diffusers BF16, rel %.3g", meta.X225.Tiles, psnr(got, host(get("out225"))), rel(got, host(get("out225"))))
		t.Logf("x2.25 speed: Light %.1f s (+%.1f GB over the weights), diffusers BF16 %.1f s (peak %.1f GB allocated)",
			el, float64(peak)/1e9, meta.X225.Seconds, meta.X225.PeakGB)
		save("light_x225", out)
	}
}

package cli

import (
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/realtime"
	"github.com/sushvibez/light/tensor"
)

// Real-time image networks (ROADMAP 1.4): per-frame upscalers (here) and
// multi-style transfer, each with a -bench mode that times frames back to
// back at 1920x1080 against a real-time budget.

// upscaleWeightFiles are the released file names LoadUpscaler's models
// are looked up under when -weights is not given.
var upscaleWeightFiles = map[string]string{
	"fsrcnn-x2": "fsrcnn_x2.pth", "fsrcnn-x3": "fsrcnn_x3.pth", "fsrcnn-x4": "fsrcnn_x4.pth",
	"espcn-x2": "espcn_x2.pth", "espcn-x3": "espcn_x3.pth", "espcn-x4": "espcn_x4.pth",
	"realesr-animevideov3": "realesr-animevideov3.pth", "realesr-general-x4v3": "realesr-general-x4v3.pth",
}

func cmdUpscale(args []string) error {
	fs := flag.NewFlagSet("upscale", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	model := fs.String("model", "fsrcnn-x2", "fsrcnn-x2|x3|x4, espcn-x2|x3|x4, realesr-animevideov3, realesr-general-x4v3 or srvgg; temporal (frame-recurrent): tecogan-bd|bi, frvsr-bd|bi; diffusion: kandinsky-imagesr (images), kandinsky-6-vsr (video)")
	weights := fs.String("weights", "", "the model's state dict, .pth or .safetensors (default: its released file name in the current folder)")
	bench := fs.Int("bench", 0, "time N frames back to back on a synthetic frame (-bench-size) after warm-up, instead of upscaling an image")
	benchSize := fs.String("bench-size", "1920x1080", "input frame size for -bench, WxH")
	replay := fs.Bool("replay", false, "with -bench on webgpu: also record the forward once (realtime.Record) and time replayed frames (one submit, no per-op host work)")
	warmup := fs.Int("warmup", 5, "temporal models: first run frames N..1 (reflect padding, as TecoGAN-PyTorch's test does) to settle the recurrence; their outputs are dropped")
	conv16 := fs.String("conv16", "", "temporal models on CUDA: f16 or bf16 runs the convolutions at 16 bits on tensor cores (faster, approximate; default F32)")
	list := fs.Bool("list", false, "list the models and where their weights come from, then exit")
	ksr := kandinskyImageSRFlags(fs)
	k6 := kandinsky6VSRFlags(fs)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light upscale -model fsrcnn-x2 [flags] <in.png> <out.png>\n       light upscale -model tecogan-bd [flags] <frames folder> <out folder>\n       light upscale -model fsrcnn-x2 -bench 100 -device webgpu\n       light upscale -model kandinsky-imagesr -scale 4 -creativity 4 <in.png> <out.png>\n       light upscale -model kandinsky-6-vsr -vsr-scale 2.25 <in.mp4 | frames folder> <out.mp4 | folder>\n\nPer-frame super-resolution: FSRCNN and ESPCN on the luma channel (the chroma resized\nbicubic, as yjn870's reference scripts do), or Real-ESRGAN's compact SRVGG networks on RGB.\nTemporal: TecoGAN / FRVSR (4x) warp their last output onto each new frame with\nestimated motion and refine it; give a folder of frames (PNG / JPEG, name order).\nWith -bench, times frames on the device and prints ms per frame against a 1-2 ms\nupscale budget.\nkandinsky-imagesr: Kandinsky ImageSR 2.0 (4B one-step diffusion, x1 / x2 / x4, 1024-pixel\ntiles); -weights is its folder or Hub repo (default kandinskylab/Kandinsky-ImageSR-2.0).\nkandinsky-6-vsr: Kandinsky 6.0 VSR 2.0 (1.4B DiT, 2 PiFlow steps per tile, K-VAE latents,\nx2 / x2.25 / x4 of a 1 + 4k frame clip); -weights is its folder or Hub repo (default\nkandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers, 17 GB).\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *list {
		for _, m := range models.UpscalerModels {
			fmt.Printf("%-22s %-7s %s\n", m.Name, m.Arch, m.Weights)
		}
		for _, m := range models.TemporalUpscalerModels {
			fmt.Printf("%-22s %-7s %s\n", m.Name, "frnet", m.Weights)
		}
		fmt.Printf("%-22s %-7s %s\n", "kandinsky-imagesr", "dit", kandinskyImageSRRepo)
		fmt.Printf("%-22s %-7s %s\n", "kandinsky-6-vsr", "dit", kandinsky6VSRRepo)
		return nil
	}
	if *model == "kandinsky-imagesr" {
		return runKandinskyImageSR(fs, ksr, *weights, *dev)
	}
	if *model == "kandinsky-6-vsr" {
		return runKandinsky6VSR(fs, k6, *weights, *dev)
	}
	if isTemporalUpscaler(*model) {
		return runTemporalUpscale(fs, *model, *weights, *dev, *bench, *benchSize, *warmup, *conv16)
	}
	if *bench == 0 && fs.NArg() != 2 {
		fs.Usage()
		return fmt.Errorf("want an input and an output image (or -bench N)")
	}
	path := *weights
	if path == "" {
		path = upscaleWeightFiles[*model]
		if path == "" {
			return fmt.Errorf("give -weights for %s", *model)
		}
		if _, err := os.Stat(path); err != nil {
			return fmt.Errorf("no -weights and no %s here (light upscale -list says where each comes from)", path)
		}
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	t0 := time.Now()
	u, err := models.LoadUpscaler(*model, path, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%s: x%d, %d channel(s), loaded in %.2f s on %v\n", *model, u.Scale, u.Channels, time.Since(t0).Seconds(), d)
	if *bench > 0 {
		w, h, err := parseSize(*benchSize)
		if err != nil {
			return err
		}
		x, err := randomFrame(u.Channels, h, w, 1, d)
		if err != nil {
			return err
		}
		desc := fmt.Sprintf("%s, %dx%d -> %dx%d", *model, w, h, w*u.Scale, h*u.Scale)
		if err := benchFrames(desc, d, *bench, 2, func() (*tensor.Tensor, error) { return u.Forward(x) }); err != nil {
			return err
		}
		if !*replay {
			return nil
		}
		return benchReplay(desc, d, *bench, 2, func() (*tensor.Tensor, error) { return u.Forward(x) })
	}
	img, err := engine.LoadImage(fs.Arg(0))
	if err != nil {
		return err
	}
	t1 := time.Now()
	out, err := u.UpscaleImage(img)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%dx%d -> %dx%d in %.3f s\n", img.Bounds().Dx(), img.Bounds().Dy(), out.Bounds().Dx(), out.Bounds().Dy(), time.Since(t1).Seconds())
	if err := writePNG(fs.Arg(1), out); err != nil {
		return err
	}
	fmt.Println(fs.Arg(1))
	return nil
}

// benchReplay records one forward (realtime.Record) and times replayed
// frames: one submit, no per-op host work. WebGPU only.
func benchReplay(desc string, d device.Device, n int, budgetMS float64, forward func() (*tensor.Tensor, error)) error {
	if !device.IsWebGPU(d) {
		return fmt.Errorf("-replay needs -device webgpu")
	}
	var y *tensor.Tensor
	plan, err := realtime.Record(func() (err error) {
		y, err = forward()
		return err
	})
	if err != nil {
		return err
	}
	defer plan.Release()
	st := plan.Stats()
	fmt.Printf("recorded plan: %d dispatches, %d copies, %d clears (%d dropped), %d buffers (%.1f MB), %d parameter bytes\n",
		st.Dispatches, st.Copies, st.Clears, st.ClearsDropped, st.Buffers, float64(st.BufferBytes)/(1<<20), st.ParamBytes)
	return benchFrames(desc+", replayed", d, n, budgetMS, func() (*tensor.Tensor, error) { return y, plan.Run() })
}

func parseSize(s string) (w, h int, err error) {
	a, b, ok := strings.Cut(strings.ToLower(s), "x")
	if ok {
		w, err = strconv.Atoi(a)
		if err == nil {
			h, err = strconv.Atoi(b)
		}
	}
	if !ok || err != nil || w <= 0 || h <= 0 {
		return 0, 0, fmt.Errorf("size %q: want WxH", s)
	}
	return w, h, nil
}

// randomFrame is a (1, C, H, W) F32 frame of uniform values in [0, scale)
// on dev.
func randomFrame(C, H, W int, scale float32, dev device.Device) (*tensor.Tensor, error) {
	r := rand.New(rand.NewPCG(1, 2))
	v := make([]float32, C*H*W)
	for i := range v {
		v[i] = r.Float32() * scale
	}
	x, err := tensor.New(v, []int{1, C, H, W}, device.CPU())
	if err != nil {
		return nil, err
	}
	return x.To(dev)
}

// syncDevice waits for the device's queued work (a no-op on the CPU).
func syncDevice(d device.Device) error {
	switch {
	case device.IsWebGPU(d):
		return webgpuSync()
	case device.IsCUDA(d):
		return cudart.DeviceSynchronize()
	}
	return nil
}

// benchFrames runs frame n times back to back after warm-up and prints
// ms per frame: "frame" waits for the device after each one; "host" is the
// time until frame returns (recording and submitting the work), so a host
// time close to the frame time means per-op overhead dominates, a much
// smaller one that the GPU's compute does. Device buffers of each frame
// are collected between frames, outside the timing.
func benchFrames(desc string, d device.Device, n int, budgetMS float64, frame func() (*tensor.Tensor, error)) error {
	const warm = 3
	run := func() (host, total time.Duration, err error) {
		t0 := time.Now()
		y, err := frame()
		if err != nil {
			return 0, 0, err
		}
		host = time.Since(t0)
		if err := syncDevice(d); err != nil {
			return 0, 0, err
		}
		total = time.Since(t0)
		runtime.KeepAlive(y)
		return host, total, nil
	}
	for range warm {
		if _, _, err := run(); err != nil {
			return err
		}
		runtime.GC()
	}
	s0, d0, c0 := webgpuCounters()
	var hosts, totals []float64
	var gc time.Duration
	for range n {
		h, t, err := run()
		if err != nil {
			return err
		}
		hosts, totals = append(hosts, ms(h)), append(totals, ms(t))
		g0 := time.Now()
		runtime.GC()
		gc += time.Since(g0)
	}
	s1, d1, c1 := webgpuCounters()
	name := d.String()
	if device.IsWebGPU(d) {
		name += " [" + webgpuName() + "]"
	}
	fmt.Printf("%s on %s: %d frames after %d warm-up\n", desc, name, n, warm)
	slices.Sort(totals)
	fmt.Printf("  frame: median %.2f ms, mean %.2f, min %.2f, max %.2f  (%.0f fps; budget %.0f ms: %s)\n",
		totals[len(totals)/2], mean(totals), totals[0], totals[len(totals)-1], 1000/mean(totals), budgetMS, verdict(mean(totals), budgetMS))
	fmt.Printf("  host:  mean %.2f ms per frame to record and submit\n", mean(hosts))
	if device.IsWebGPU(d) {
		fn := float64(n)
		fmt.Printf("  webgpu: %.0f dispatches, %.0f buffer clears, %.1f submits per frame; %.0f us of host time per dispatch\n",
			float64(d1-d0)/fn, float64(c1-c0)/fn, float64(s1-s0)/fn, 1000*mean(hosts)/max(float64(d1-d0)/fn, 1))
	}
	fmt.Printf("  gc between frames: %.2f ms (not counted)\n", ms(gc)/float64(n))
	return nil
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

func mean(v []float64) float64 {
	s := 0.0
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

func verdict(got, budget float64) string {
	if got <= budget {
		return "within"
	}
	return fmt.Sprintf("%.1fx over", got/budget)
}

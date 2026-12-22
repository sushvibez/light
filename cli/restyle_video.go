package cli

import (
	"errors"
	"flag"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

// isStreamDiffusionV2 reports whether restyle's -model picks the streaming
// video restyler.
func isStreamDiffusionV2(args []string) bool {
	for i, a := range args {
		a = strings.TrimLeft(a, "-")
		if v, ok := strings.CutPrefix(a, "model="); ok {
			return isSDV2Name(v)
		}
		if a == "model" && i+1 < len(args) {
			return isSDV2Name(args[i+1])
		}
	}
	return false
}

func isSDV2Name(v string) bool {
	v = strings.ToLower(v)
	return v == "streamdiffusionv2" || v == "streamdiffusionv2-14b" || strings.EqualFold(v, diffusion.StreamDiffusionV2Repo)
}

// cmdRestyleVideo is `light restyle -model streamdiffusionv2`: a video
// restyled chunk by chunk through StreamDiffusionV2's causal Wan2.1 (ROADMAP
// 1.4 item 6).
func cmdRestyleVideo(args []string) error {
	fs := flag.NewFlagSet("restyle", flag.ContinueOnError)
	model := fs.String("model", "streamdiffusionv2", "streamdiffusionv2 (1.3B, 2 steps) or streamdiffusionv2-14b (1 step)")
	prompt := fs.String("prompt", "", "style prompt")
	gen := fs.String("transformer", "", "the causal generator's model.pt (default: downloaded from "+diffusion.StreamDiffusionV2Repo+")")
	wanRepo := fs.String("wan", "", "Wan2.1 repo for UMT5, tokenizer, VAE and the DiT config (default: Wan-AI/Wan2.1-T2V-1.3B-Diffusers, or 14B)")
	steps := fs.Int("steps", 0, "denoising steps, the first N of 700, 500, 400, 200 (default 2; 14B 1)")
	noise := fs.Float64("noise-scale", 0.8, "noise mixed into the input latents (lower keeps more of the input)")
	width := fs.Int("width", 832, "output width (multiple of 16)")
	height := fs.Int("height", 480, "output height (multiple of 16)")
	fps := fs.Float64("fps", 16, "frames per second read from the input and written")
	maxFrames := fs.Int("frames", 0, "frames to read (0: all)")
	noBatch := fs.Bool("no-batch", false, "run every step of a chunk in turn instead of the stream batch (no lag; len(steps) DiT calls a chunk)")
	cacheFrames := fs.Int("cache", 6, "KV cache length in latent frames")
	sinks := fs.Int("sinks", 3, "sink frames in the cache")
	adapt := fs.Float64("adapt-sink", 0.2, "refresh a sink frame below this similarity to the new frame (-1: off)")
	seed := fs.Uint64("seed", 0, "noise seed")
	bench := fs.Int("bench", 0, "time this many 4-frame chunks after the first (the input loops) and report ms per chunk and per output frame; no output written")
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light restyle -model streamdiffusionv2 [flags] <in video> [out video]\n\nRestyles a video 4 frames at a time with StreamDiffusionV2 (causal Wan2.1, Apache 2.0), e.g.\n  light restyle -model streamdiffusionv2 -prompt \"a watercolor painting\" in.mp4 out.mp4\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() < 1 || fs.NArg() > 2 {
		fs.Usage()
		return errors.New("want an input video and optionally an output video")
	}
	in, out := fs.Arg(0), fs.Arg(1)
	if out == "" {
		out = strings.TrimSuffix(in, filepath.Ext(in)) + "_restyled.mp4"
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	need := 5
	if *bench > 0 {
		need = 9
	}
	frames, err := video.ReadFrames(in, *fps, *maxFrames)
	if err != nil {
		return err
	}
	if len(frames) < need {
		return fmt.Errorf("%s: %d frames, need at least %d", in, len(frames), need)
	}
	o := diffusion.StreamDiffusionV2LoadOptions{Generator: *gen, WanRepo: *wanRepo}
	if strings.HasSuffix(strings.ToLower(*model), "14b") && o.Generator == "" {
		o.Generator = "14b"
	}
	t0 := time.Now()
	p, err := diffusion.LoadStreamDiffusionV2(d, o)
	if err != nil {
		return err
	}
	p.Seed = *seed
	p.Cfg.NoiseScale, p.Cfg.NoBatch = *noise, *noBatch
	p.Cfg.CacheFrames, p.Cfg.SinkFrames, p.Cfg.AdaptSink = *cacheFrames, *sinks, *adapt
	if *steps > 0 {
		all := []int{700, 500, 400, 200}
		if *steps > len(all) {
			return fmt.Errorf("at most %d steps", len(all))
		}
		p.Cfg.Steps = all[:*steps]
	}
	fmt.Fprintf(os.Stderr, "loaded in %.1f s on %s\n", time.Since(t0).Seconds(), devName(d))
	text, err := p.EncodePrompt(*prompt)
	if err != nil {
		return err
	}
	clip := func(fr []image.Image) (*tensor.Tensor, error) {
		return diffusion.StreamDiffusionV2Clip(fr, *width, *height)
	}
	first, err := clip(frames[:5])
	if err != nil {
		return err
	}
	s, o0, err := p.Start(text, first)
	if err != nil {
		return err
	}
	if *bench > 0 {
		// Warm up to a steady state (the stream batch full), then time.
		n := len(frames) - 5
		chunkAt := func(k int) (*tensor.Tensor, error) {
			k = k % (n / 4)
			return clip(frames[5+4*k : 9+4*k])
		}
		chunks := make([]*tensor.Tensor, 0, *bench)
		for k := range *bench + len(p.Cfg.Steps) {
			c, err := chunkAt(k)
			if err != nil {
				return err
			}
			chunks = append(chunks, c)
		}
		k := 0
		for ; k < len(p.Cfg.Steps); k++ {
			if _, err := s.Push(chunks[k]); err != nil {
				return err
			}
		}
		s.Times = diffusion.SDV2Timings{}
		t1 := time.Now()
		for ; k < len(chunks); k++ {
			o, err := s.Push(chunks[k])
			if err != nil {
				return err
			}
			if o != nil {
				if _, err := o.To(device.CPU()); err != nil { // wait for the device
					return err
				}
			}
		}
		el := time.Since(t1)
		tm := s.Times
		ms := func(x time.Duration) float64 { return float64(x.Microseconds()) / 1000 }
		fmt.Printf("%d chunks of 4 frames at %dx%d, %d steps (%s) on %s: %.1f ms per chunk, %.1f ms per output frame (%.1f fps); encode %.1f, DiT %.1f, decode %.1f ms per chunk\n",
			tm.Chunks, *width, *height, len(p.Cfg.Steps), map[bool]string{true: "no batch", false: "stream batch"}[*noBatch], devName(d),
			ms(el)/float64(max(1, tm.Chunks)), ms(el)/float64(max(1, tm.Frames)), 1000*float64(tm.Frames)/ms(el),
			ms(tm.Encode)/float64(max(1, tm.Chunks)), ms(tm.DiT)/float64(max(1, tm.Chunks)), ms(tm.Decode)/float64(max(1, tm.Chunks)))
		return nil
	}
	w, err := video.Create(out, *width, *height, *fps)
	if err != nil {
		return err
	}
	write := func(c *tensor.Tensor) error {
		imgs, err := diffusion.WanFrames(c)
		if err != nil {
			return err
		}
		for _, im := range imgs {
			if err := w.AddFrame(im); err != nil {
				return err
			}
		}
		return nil
	}
	if err := write(o0); err != nil {
		w.Close()
		return err
	}
	t1 := time.Now()
	for k := 5; k+4 <= len(frames); k += 4 {
		c, err := clip(frames[k : k+4])
		if err != nil {
			w.Close()
			return err
		}
		o, err := s.Push(c)
		if err != nil {
			w.Close()
			return err
		}
		if o != nil {
			if err := write(o); err != nil {
				w.Close()
				return err
			}
		}
	}
	rest, err := s.Flush()
	if err != nil {
		w.Close()
		return err
	}
	for _, o := range rest {
		if err := write(o); err != nil {
			w.Close()
			return err
		}
	}
	if err := w.Close(); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s: %d frames, %.1f ms per frame after the first chunk\n", out, s.Times.Frames,
		float64(time.Since(t1).Microseconds())/1000/float64(max(1, s.Times.Frames-5)))
	return nil
}

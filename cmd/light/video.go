package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"light/device"
	"light/diffusion"
	"light/engine"
	"light/tensor"
	"light/video"
)

// cmdVideo generates a clip with a Wan2.1 text-to-video pipeline
// (diffusers' WanPipeline layout) and writes it as .mp4 (through ffmpeg),
// .avi (MJPEG, pure Go) or .gif.
func cmdVideo(args []string) error {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov (ffmpeg on PATH; else an .avi is written), .avi or .gif")
	neg := fs.String("negative", "", "negative prompt (classifier-free guidance)")
	width := fs.Int("width", 832, "width in pixels, a multiple of 16")
	height := fs.Int("height", 480, "height in pixels, a multiple of 16")
	frames := fs.Int("frames", 81, "frames, 1 + 4k (81 is 5 s at 16 fps)")
	steps := fs.Int("steps", 50, "denoising steps")
	guidance := fs.Float64("guidance", 5, "classifier-free guidance scale (<= 1: none)")
	seed := fs.Uint64("seed", 0, "noise seed")
	fps := fs.Float64("fps", 16, "frames per second of the file (Wan2.1: 16)")
	bf16 := fs.Bool("bf16", false, "BF16 weights; on CUDA the DiT computes at BF16 on tensor cores, ~5x faster (L4, 832x480x17: 1.5 s a step vs 7.4 s), half as far from F32 as diffusers' BF16 (default: F32 weights and compute)")
	vae := fs.String("vae", "auto", "VAE convolution precision: f32, bf16 (F32 accumulation; 2.2x faster on CUDA, clip mean |diff| 8e-4), or auto (bf16 on CUDA, else f32)")
	encDev := fs.String("encoder-device", "cpu", "UMT5 text encoder device (it is 22 GB at F32, 11 GB with -bf16)")
	keep := fs.Bool("keep-loaded", false, "hold the text encoder, DiT and VAE together (default: load the encoder and DiT in turn)")
	tok := fs.String("tokenizer", "", "tokenizer.json to use instead of the pipeline's tokenizer/")
	separate := fs.Bool("separate-cfg", false, "run the conditional and unconditional DiT passes one after the other (default: one batch of two)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <org/repo or folder> <prompt>\n\nText-to-video with a Wan2.1 WanPipeline, e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 2 {
		fs.Usage()
		return errors.New("need a pipeline repo and a prompt")
	}
	repo, prompt := fs.Arg(0), fs.Arg(1)
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	ed, err := engine.PickDevice(*encDev)
	if err != nil {
		return err
	}
	conv16 := false
	switch strings.ToLower(*vae) {
	case "auto":
		conv16 = device.IsCUDA(d)
	case "bf16":
		conv16 = true
	case "f32":
	default:
		return fmt.Errorf("-vae %q: f32, bf16 or auto", *vae)
	}
	path := *out
	if e := strings.ToLower(filepath.Ext(path)); (e == ".mp4" || e == ".mkv" || e == ".mov") && !video.HaveFFmpeg() {
		path = strings.TrimSuffix(path, filepath.Ext(path)) + ".avi"
		fmt.Fprintf(os.Stderr, "ffmpeg not found: writing %s instead\n", path)
	}
	t0 := time.Now()
	p, err := diffusion.LoadWan(repo, d, diffusion.WanLoadOptions{TokenizerJSON: *tok, Storage16: *bf16, EncoderDevice: ed, Sequential: !*keep, VAEConv16: conv16})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(t0).Seconds())
	var w video.Writer
	var tStep, tDecode time.Time
	n := 0
	t1 := time.Now()
	_, err = p.Generate(diffusion.WanOptions{Prompt: prompt, NegativePrompt: *neg, Width: *width, Height: *height,
		Frames: *frames, Steps: *steps, Guidance: float32(*guidance), Seed: *seed, SeparateCFG: *separate,
		OnStep: func(i int, _ *tensor.Tensor) {
			now := time.Now()
			if i == 0 {
				fmt.Fprintf(os.Stderr, "step 1/%d  %.1f s (with the prompt encoding)\n", *steps, now.Sub(t1).Seconds())
			} else {
				fmt.Fprintf(os.Stderr, "step %d/%d  %.1f s\n", i+1, *steps, now.Sub(tStep).Seconds())
			}
			tStep, tDecode = now, now
		},
		OnFrames: func(clip *tensor.Tensor) error {
			imgs, err := diffusion.WanFrames(clip)
			if err != nil {
				return err
			}
			if w == nil {
				b := imgs[0].Bounds()
				if w, err = video.Create(path, b.Dx(), b.Dy(), *fps); err != nil {
					return err
				}
			}
			for _, im := range imgs {
				if err := w.AddFrame(im); err != nil {
					return err
				}
			}
			n += len(imgs)
			fmt.Fprintf(os.Stderr, "\rdecoded %d/%d frames", n, *frames)
			return nil
		}})
	if n > 0 {
		fmt.Fprintln(os.Stderr)
	}
	if w != nil {
		if cerr := w.Close(); err == nil {
			err = cerr
		}
	}
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "decoded in %.1f s; generated in %.1f s\n", time.Since(tDecode).Seconds(), time.Since(t1).Seconds())
	abs, _ := filepath.Abs(path)
	fmt.Fprintln(os.Stderr, "wrote", abs)
	return nil
}

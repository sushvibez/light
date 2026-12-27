package cli

import (
	"errors"
	"flag"
	"fmt"
	"image"
	"io"
	"os"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
)

type cogVideoXFlags struct {
	fs                    *flag.FlagSet
	dev, encDev, out, neg *string
	sched, image, tiling  *string
	width, height, frames *int
	steps                 *int
	fps, guidance         *float64
	dynamic, bf16         *bool
	seed                  *int64
}

func newCogVideoXFlags() *cogVideoXFlags {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	f := &cogVideoXFlags{fs: fs,
		dev:      fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)"),
		encDev:   fs.String("encoder-device", "", "device for the T5-XXL text encoder (default: -device)"),
		out:      fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov (ffmpeg on PATH), .avi or .gif"),
		neg:      fs.String("negative", "", "negative prompt (default: empty, as the pipeline's)"),
		sched:    fs.String("scheduler", "", "ddim or dpm (default: the pipeline's, DDIM for CogVideoX-5b)"),
		image:    fs.String("image", "", "first frame, for image to video with zai-org/CogVideoX-5b-I2V or CogVideoX1.5-5B-I2V (resized to -width x -height; the 5B-I2V takes 720x480 only)"),
		width:    fs.Int("width", 0, "width in pixels, a multiple of 16 (default: the model's, 720; 1360 for CogVideoX 1.5)"),
		height:   fs.Int("height", 0, "height in pixels, a multiple of 16 (default: the model's, 480; 768 for CogVideoX 1.5)"),
		frames:   fs.Int("frames", 0, "frames, 4k + 1 (default: the model's, 49 (6 s at 8 fps); 81 for CogVideoX 1.5 (5 s at 16 fps))"),
		fps:      fs.Float64("fps", 0, "frame rate of the file (default: 8; 16 for CogVideoX 1.5)"),
		steps:    fs.Int("steps", 50, "denoising steps"),
		guidance: fs.Float64("guidance", 6, "classifier-free guidance (1: none)"),
		dynamic:  fs.Bool("dynamic-cfg", true, "the pipeline's use_dynamic_cfg (guidance ramped up over the steps), as CogVideo's 5B demo runs it"),
		seed:     fs.Int64("seed", 0, "noise seed"),
		tiling:   fs.String("vae-tiling", "auto", "VAE decode in diffusers' overlapping tiles: on, off, or auto (tiles when the whole decode would not fit in free memory)"),
		bf16:     fs.Bool("bf16", true, "on a GPU, keep T5 and the transformer 16-bit as the checkpoint stores them (BF16, FP16 for the 2B; 16-bit matmuls), as diffusers runs them; false: F32"),
	}
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <zai-org/CogVideoX-5b or folder> <prompt>\n       light video -image <file> [flags] zai-org/CogVideoX-5b-I2V <prompt>\n\nText to video with CogVideoX-5B, -2B or 1.5-5B (CogVideoX licence): an\nexpert transformer with full 3D attention, conditioned on T5-XXL, and its\n3D VAE; image to video with CogVideoX-5B-I2V or 1.5-5B-I2V from a first\nframe.\n\nflags:")
		fs.PrintDefaults()
	}
	return f
}

// isCogVideoXVideo reports whether `light video` args name a CogVideoX
// pipeline.
func isCogVideoXVideo(args []string) bool {
	if describing != nil {
		return false
	}
	f := newCogVideoXFlags()
	f.fs.SetOutput(io.Discard)
	f.fs.Usage = func() {}
	if err := f.fs.Parse(args); err != nil || f.fs.NArg() < 1 {
		return false
	}
	c := pipelineClassOf(f.fs.Arg(0))
	return c == diffusion.CogVideoXClass || c == diffusion.CogVideoXI2VClass
}

// cmdVideoCogVideoX is `light video` for CogVideoX.
func cmdVideoCogVideoX(args []string) error {
	f := newCogVideoXFlags()
	if err := parseFlags(f.fs, args); err != nil {
		return err
	}
	if f.fs.NArg() != 2 {
		f.fs.Usage()
		return errors.New("need a pipeline repo and a prompt")
	}
	repo, prompt := f.fs.Arg(0), f.fs.Arg(1)
	d, err := engine.PickDevice(*f.dev)
	if err != nil {
		return err
	}
	start := time.Now()
	p, err := diffusion.LoadCogVideoX(repo, d)
	if err != nil {
		return err
	}
	if *f.encDev != "" {
		if p.EncoderDev, err = engine.PickDevice(*f.encDev); err != nil {
			return err
		}
	}
	p.Storage16 = p.Storage16 && *f.bf16
	var img image.Image
	if *f.image != "" {
		if !p.I2V {
			return fmt.Errorf("-image needs an image-to-video pipeline (zai-org/CogVideoX-5b-I2V)")
		}
		if img, err = engine.LoadImage(*f.image); err != nil {
			return err
		}
	} else if p.I2V {
		return fmt.Errorf("%s is an image-to-video pipeline: pass -image", repo)
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(start).Seconds())
	gen := time.Now()
	r, err := p.Generate(diffusion.CogVideoXOptions{Prompt: prompt, Negative: *f.neg, Width: *f.width, Height: *f.height,
		Frames: *f.frames, Steps: *f.steps, Guidance: *f.guidance, StaticCFG: !*f.dynamic, Scheduler: *f.sched,
		Seed: uint64(*f.seed), Image: img, VAETiling: *f.tiling, OnStep: func(i, n int) { fmt.Fprintf(os.Stderr, "\rstep %d/%d", i, n) }})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "\ngenerated in %.1f s\n", time.Since(gen).Seconds())
	fps := *f.fps
	if fps == 0 {
		fps = r.FPS
	}
	return diffusion.SaveWanVideo(*f.out, r.Video, fps)
}

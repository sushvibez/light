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

type pan2Flags struct {
	fs                    *flag.FlagSet
	dev, encDev, out, img *string
	neg                   *string
	width, height, frames *int
	steps                 *int
	fps, guidance         *float64
	seed                  *int64
	bf16                  *bool
}

func newPAN2Flags() *pan2Flags {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	f := &pan2Flags{fs: fs,
		dev:      fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)"),
		encDev:   fs.String("encoder-device", "", "device for the Qwen3.5-9B text encoder (default: -device)"),
		out:      fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov (ffmpeg on PATH), .avi or .gif"),
		img:      fs.String("image", "", "first frame (image-to-video; resized to cover the size and centre-cropped)"),
		neg:      fs.String("negative", "", "negative prompt (default: PAN 2's, its time ranges set to the clip)"),
		width:    fs.Int("width", 1248, "width in pixels, a multiple of 32"),
		height:   fs.Int("height", 704, "height in pixels, a multiple of 32"),
		frames:   fs.Int("frames", 121, "frames, 4k + 1 (121 is 5 s at 24 fps; the release's default is 313)"),
		fps:      fs.Float64("fps", 24, "frame rate"),
		steps:    fs.Int("steps", 50, "Euler steps"),
		guidance: fs.Float64("guidance", 2.5, "classifier-free guidance (1: none)"),
		seed:     fs.Int64("seed", 0, "noise seed"),
		bf16:     fs.Bool("bf16", true, "on a GPU, keep the transformer in BF16 with BF16 matmuls (as diffusers runs it); false: F32"),
	}
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <IFM/PAN2 or folder> <prompt>\n\nText (or first frame, -image) to video with PAN 2 (Apache 2.0): a 29B\njoint-attention transformer (about 67 GB) conditioned on Qwen3.5-9B,\nWan 2.2's VAE. The prompt can be plain text or PAN 2's structured JSON\ncaption. The release's guardrail is not ported.\n\nflags:")
		fs.PrintDefaults()
	}
	return f
}

// isPAN2Video reports whether `light video` args name a PAN 2 pipeline.
func isPAN2Video(args []string) bool {
	if describing != nil {
		return false
	}
	f := newPAN2Flags()
	f.fs.SetOutput(io.Discard)
	f.fs.Usage = func() {}
	if err := f.fs.Parse(args); err != nil || f.fs.NArg() < 1 {
		return false
	}
	return pipelineClassOf(f.fs.Arg(0)) == diffusion.PAN2Class
}

// cmdVideoPAN2 is `light video` for PAN 2.
func cmdVideoPAN2(args []string) error {
	f := newPAN2Flags()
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
	var first image.Image
	if *f.img != "" {
		if first, err = engine.LoadImage(*f.img); err != nil {
			return err
		}
	}
	start := time.Now()
	p, err := diffusion.LoadPAN2(repo, d)
	if err != nil {
		return err
	}
	if *f.encDev != "" {
		if p.EncoderDev, err = engine.PickDevice(*f.encDev); err != nil {
			return err
		}
	}
	p.Storage16 = p.Storage16 && *f.bf16
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(start).Seconds())
	gen := time.Now()
	r, err := p.Generate(diffusion.PAN2Options{Prompt: prompt, Negative: *f.neg, Image: first,
		Width: *f.width, Height: *f.height, Frames: *f.frames, FPS: *f.fps, Steps: *f.steps,
		Guidance: float32(*f.guidance), Seed: uint64(*f.seed),
		OnStep: func(i, n int) { fmt.Fprintf(os.Stderr, "\rstep %d/%d", i, n) }})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "\ngenerated in %.1f s\n", time.Since(gen).Seconds())
	return diffusion.SaveWanVideo(*f.out, r.Video, *f.fps)
}

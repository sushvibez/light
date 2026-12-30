package cli

import (
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
)

// Kandinsky ImageSR 2.0 on light upscale: one-step diffusion
// super-resolution in 1024-pixel tiles.

const kandinskyImageSRRepo = "kandinskylab/Kandinsky-ImageSR-2.0"

type ksrFlags struct {
	scale, creativity *int
	t                 *float64
	overlap           *float64
	bf16              *bool
}

func kandinskyImageSRFlags(fs *flag.FlagSet) *ksrFlags {
	return &ksrFlags{
		scale:      fs.Int("scale", 4, "kandinsky-imagesr: upscale factor, 1 (enhance at the same size), 2 or 4"),
		creativity: fs.Int("creativity", 4, "kandinsky-imagesr: 0 to 8, how freely detail is redrawn (picks the calibrated timestep; 4 is the release's default)"),
		t:          fs.Float64("t", 0, "kandinsky-imagesr: raw one-step timestep in place of -creativity (must be one the bundle baked, e.g. 0.05 / 0.15 / 0.244)"),
		overlap:    fs.Float64("overlap", 0, "kandinsky-imagesr: tile overlap fraction (0: the bundle's, 0.25)"),
		bf16:       fs.Bool("bf16", true, "kandinsky-imagesr: keep the transformer's weights in BF16 as released (F32 compute); false loads F32 (about 16 GB)"),
	}
}

func runKandinskyImageSR(fs *flag.FlagSet, f *ksrFlags, weights, devName string) error {
	if fs.NArg() != 2 {
		fs.Usage()
		return fmt.Errorf("want an input and an output image")
	}
	repo := weights
	if repo == "" {
		repo = kandinskyImageSRRepo
	}
	d, err := engine.PickDevice(devName)
	if err != nil {
		return err
	}
	o := diffusion.KandinskyImageSROptions{Factor: *f.scale, T: *f.t, Overlap: *f.overlap}
	if *f.t == 0 {
		o.Creativity = f.creativity
	}
	img, err := engine.LoadImageUpright(fs.Arg(0))
	if err != nil {
		return err
	}
	px, err := diffusion.ImageToKandinskyImageSR(img)
	if err != nil {
		return err
	}
	t0 := time.Now()
	p, err := diffusion.LoadKandinskyImageSR(repo, d, diffusion.KandinskyImageSRLoadOptions{Storage16: *f.bf16})
	if err != nil {
		return err
	}
	ts, err := p.Timestep(o)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "kandinsky-imagesr: loaded in %.1f s on %v; x%d, t %g\n", time.Since(t0).Seconds(), d, *f.scale, ts)
	o.Progress = func(done, total int) { fmt.Fprintf(os.Stderr, "\rtile %d / %d", done, total) }
	t1 := time.Now()
	out, err := p.Upscale(px, o)
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	res, err := diffusion.KandinskyImageSRToImage(out)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%dx%d -> %dx%d in %.2f s\n", img.Bounds().Dx(), img.Bounds().Dy(), res.Bounds().Dx(), res.Bounds().Dy(), time.Since(t1).Seconds())
	if err := writePNG(fs.Arg(1), res); err != nil {
		return err
	}
	fmt.Println(fs.Arg(1))
	return nil
}

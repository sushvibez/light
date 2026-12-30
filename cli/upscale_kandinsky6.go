package cli

import (
	"flag"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/video"
)

// Kandinsky 6.0 VSR on light upscale: diffusion video super-resolution
// (x2, x2.25, x4) of a video file or a folder of frames.

const kandinsky6VSRRepo = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"

type k6vsrFlags struct {
	factor  *float64
	seed    *int64
	frames  *int
	fps     *float64
	bf16    *bool
	overlap *float64
}

func kandinsky6VSRFlags(fs *flag.FlagSet) *k6vsrFlags {
	return &k6vsrFlags{
		factor:  fs.Float64("vsr-scale", 2.25, "kandinsky-6-vsr: total upscale, 2, 2.25 (1.125x bilinear, then x2) or 4"),
		seed:    fs.Int64("seed", 0, "kandinsky-6-vsr: seed of the noise mixed into the tiles"),
		frames:  fs.Int("frames", 0, "kandinsky-6-vsr: at most this many frames (0: all); the clip is cut to 1 + 4k frames"),
		fps:     fs.Float64("fps", 0, "kandinsky-6-vsr: output frame rate (0: the input's, or 24 for a frames folder)"),
		bf16:    fs.Bool("vsr-bf16", true, "kandinsky-6-vsr: keep the transformer's linears in BF16 as released (F32 compute)"),
		overlap: fs.Float64("vsr-overlap", 0.2, "kandinsky-6-vsr: minimum tile overlap fraction"),
	}
}

// readClipFrames reads a video file (ffmpeg) or a folder of PNG / JPEG
// frames (name order).
func readClipFrames(path string, max int) ([]image.Image, float64, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, 0, err
	}
	if !st.IsDir() {
		fps := 24.0
		if info, err := video.Probe(path); err == nil && info.FPS > 0 {
			fps = info.FPS
		}
		fr, err := video.ReadFrames(path, 0, max)
		return fr, fps, err
	}
	entries, err := os.ReadDir(path)
	if err != nil {
		return nil, 0, err
	}
	var names []string
	for _, e := range entries {
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if !e.IsDir() && (ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
			names = append(names, e.Name())
		}
	}
	slices.Sort(names)
	if max > 0 && len(names) > max {
		names = names[:max]
	}
	var out []image.Image
	for _, n := range names {
		im, err := engine.LoadImage(filepath.Join(path, n))
		if err != nil {
			return nil, 0, err
		}
		out = append(out, im)
	}
	if len(out) == 0 {
		return nil, 0, fmt.Errorf("%s: no PNG or JPEG frames", path)
	}
	return out, 24, nil
}

// fitFrames resizes frames down to multiples of snap (16) (Lanczos, as diffusers'
// VideoProcessor does) when they are not.
func fitFrames(frames []image.Image, snap int) []image.Image {
	b := frames[0].Bounds()
	w, h := b.Dx()/snap*snap, b.Dy()/snap*snap
	if w == b.Dx() && h == b.Dy() {
		return frames
	}
	out := make([]image.Image, len(frames))
	for i, f := range frames {
		fb := f.Bounds()
		src := make([]uint8, 0, 3*fb.Dx()*fb.Dy())
		for y := fb.Min.Y; y < fb.Max.Y; y++ {
			for x := fb.Min.X; x < fb.Max.X; x++ {
				r, g, bb, _ := f.At(x, y).RGBA()
				src = append(src, uint8(r>>8), uint8(g>>8), uint8(bb>>8))
			}
		}
		px := models.ResizeRGBLanczos(src, fb.Dx(), fb.Dy(), w, h)
		im := image.NewNRGBA(image.Rect(0, 0, w, h))
		for j := range w * h {
			im.Pix[4*j], im.Pix[4*j+1], im.Pix[4*j+2], im.Pix[4*j+3] = px[3*j], px[3*j+1], px[3*j+2], 255
		}
		out[i] = im
	}
	return out
}

func runKandinsky6VSR(fs *flag.FlagSet, f *k6vsrFlags, weights, devName string) error {
	if fs.NArg() != 2 {
		fs.Usage()
		return fmt.Errorf("want an input video (or frames folder) and an output video (.mp4, .gif, ...) or folder")
	}
	repo := weights
	if repo == "" {
		repo = kandinsky6VSRRepo
	}
	d, err := engine.PickDevice(devName)
	if err != nil {
		return err
	}
	frames, fps, err := readClipFrames(fs.Arg(0), *f.frames)
	if err != nil {
		return err
	}
	if n := (len(frames)-1)/4*4 + 1; n != len(frames) {
		fmt.Fprintf(os.Stderr, "kandinsky-6-vsr: %d frames cut to %d (1 + 4k)\n", len(frames), n)
		frames = frames[:n]
	}
	if *f.fps > 0 {
		fps = *f.fps
	}
	t0 := time.Now()
	p, err := diffusion.LoadKandinsky6SR(repo, d, diffusion.Kandinsky6SRLoadOptions{Storage16: *f.bf16})
	if err != nil {
		return err
	}
	in := frames[0].Bounds()
	frames = fitFrames(frames, p.VAE.SpatialScale())
	clip, err := diffusion.Kandinsky6SRFrames(frames)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "kandinsky-6-vsr: loaded in %.1f s on %v; x%g, %d frames\n", time.Since(t0).Seconds(), d, *f.factor, len(frames))
	t1 := time.Now()
	out, err := p.Upscale(clip, diffusion.Kandinsky6SROptions{Scale: *f.factor, Seed: *f.seed, MinOverlap: *f.overlap,
		Progress: func(done, total int) { fmt.Fprintf(os.Stderr, "\rtile %d / %d", done, total) }})
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	res, err := diffusion.Kandinsky6SRToFrames(out)
	if err != nil {
		return err
	}
	ob := res[0].Bounds()
	fmt.Fprintf(os.Stderr, "%dx%d -> %dx%d, %d frames in %.1f s\n", in.Dx(), in.Dy(), ob.Dx(), ob.Dy(), len(res), time.Since(t1).Seconds())
	dst := fs.Arg(1)
	if filepath.Ext(dst) == "" {
		if err := os.MkdirAll(dst, 0o755); err != nil {
			return err
		}
		for i, im := range res {
			if err := writePNG(filepath.Join(dst, fmt.Sprintf("%05d.png", i)), im); err != nil {
				return err
			}
		}
	} else if err := video.Save(dst, res, fps); err != nil {
		return err
	}
	fmt.Println(dst)
	return nil
}

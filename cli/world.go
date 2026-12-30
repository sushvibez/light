package cli

import (
	"errors"
	"flag"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/video"
)

// cmdWorld is `light world`: Matrix-Game 4.0 re-rendering a game's low-poly
// frames, from a recording (-control) or from an action script played in
// a toy low-poly courtyard (ROADMAP 1.3 #37).
func cmdWorld(args []string) error {
	fs := flag.NewFlagSet("world", flag.ContinueOnError)
	scene := fs.String("scene", "castle", "castle, ancient-egypt or racing (the scene's checkpoint, caption, sink image and sink policy)")
	control := fs.String("control", "", "the game engine's clean low-poly RGB recording (instead of an action script)")
	ckpt := fs.String("checkpoint", "", "the scene's model.safetensors (default: downloaded from "+diffusion.MatrixGameRepo+", 10 GB)")
	base := fs.String("base", "", "folder with models_t5_umt5-xxl-enc-bf16.pth, Wan2.2_VAE.pth and google/umt5-xxl/tokenizer.json (default: downloaded from "+diffusion.MatrixGameBaseRepo+", 14 GB)")
	sinkPath := fs.String("sink", "", "identity sink image (default: the scene's sink.png)")
	prompt := fs.String("prompt", "", "caption (default: the scene's fixed one)")
	steps := fs.String("steps", "1000,500", "denoising steps from 1000 (1000,500 the quality preset, 1000 the realtime one)")
	fps := fs.Float64("fps", 24, "frames per second of the actions, the recording read and the output")
	maxFrames := fs.Int("frames", 0, "frames to render (0: all)")
	lowpoly := fs.String("lowpoly", "", "also write the low-poly input video here")
	lowpolyPNG := fs.String("lowpoly-frames", "", "also write the low-poly input frames as PNGs into this folder")
	renderOnly := fs.Bool("render-only", false, "only write the low-poly input (-lowpoly / -lowpoly-frames); no model")
	seed := fs.Uint64("seed", 0, "noise seed")
	f32 := fs.Bool("f32", false, "F32 weights (default BF16)")
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, `usage: light world [flags] <actions.txt | -control lowpoly.mp4> [out.mp4]

Renders a game with Matrix-Game 4.0 (Skywork, Apache 2.0): a causal
Wan2.2-Fun-5B-Control re-rendering low-poly game frames as a realistic
video, 4 frames per latent chunk. The model does not read keys: a game
engine turns them into low-poly frames. Give the engine's recording with
-control, or an action script, played here in a toy low-poly courtyard:

  # keys held (joined by +), then frames
  w 24
  w+right 16
  space 8
  idle 8

keys: w a s d (move), left right (turn), up down (look), space (jump), idle.

flags:`)
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	var actionsPath, out string
	switch {
	case *control != "" && fs.NArg() <= 1:
		out = fs.Arg(0)
	case *control == "" && (fs.NArg() == 1 || fs.NArg() == 2):
		actionsPath, out = fs.Arg(0), fs.Arg(1)
	default:
		fs.Usage()
		return errors.New("want an action script or -control, and optionally an output video")
	}
	if out == "" {
		out = "world.mp4"
	}
	var st []int
	for _, f := range strings.Split(*steps, ",") {
		v, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || v < 1 || v > 1000 || (len(st) == 0 && v != 1000) || (len(st) > 0 && v >= st[len(st)-1]) {
			return fmt.Errorf("-steps %q: decreasing from 1000", *steps)
		}
		st = append(st, v)
	}
	cfg := diffusion.MatrixGameDefaults()
	var frames []image.Image
	if *control != "" {
		var err error
		if frames, err = video.ReadFrames(*control, *fps, *maxFrames); err != nil {
			return err
		}
	} else {
		f, err := os.Open(actionsPath)
		if err != nil {
			return err
		}
		acts, err := diffusion.ParseWorldActions(f)
		f.Close()
		if err != nil {
			return err
		}
		frames, _ = diffusion.RenderActions(acts, cfg.Width, cfg.Height, *fps, *seed)
		if *maxFrames > 0 && len(frames) > *maxFrames {
			frames = frames[:*maxFrames]
		}
	}
	if len(frames) == 0 {
		return errors.New("no frames")
	}
	// The release pads the last incomplete chunk with its last frame and
	// trims the output.
	valid := len(frames)
	for (len(frames)-1)%4 != 0 {
		frames = append(frames, frames[len(frames)-1])
	}
	if *lowpoly != "" {
		if err := writeFrames(*lowpoly, frames[:valid], cfg.Width, cfg.Height, *fps); err != nil {
			return err
		}
	}
	if *lowpolyPNG != "" {
		if err := os.MkdirAll(*lowpolyPNG, 0o755); err != nil {
			return err
		}
		for i, im := range frames {
			if err := savePNG(filepath.Join(*lowpolyPNG, fmt.Sprintf("frame_%04d.png", i)), im); err != nil {
				return err
			}
		}
	}
	if *renderOnly {
		fmt.Fprintf(os.Stderr, "wrote %d low-poly frames (%d chunks)\n", len(frames), 1+(len(frames)-1)/4)
		return nil
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	t0 := time.Now()
	p, err := diffusion.LoadMatrixGame(d, diffusion.MatrixGameLoadOptions{Scene: *scene, Checkpoint: *ckpt, BaseDir: *base, Storage16: !*f32})
	if err != nil {
		return err
	}
	p.Cfg.Steps, p.Cfg.FirstSteps = st, st
	p.Seed = *seed
	text, err := p.EncodePrompt(*prompt)
	if err != nil {
		return err
	}
	p.FreeText()
	sp := *sinkPath
	if sp == "" {
		if sp, err = diffusion.MatrixGameSinkImage(*scene); err != nil {
			return err
		}
	}
	simg, err := engine.LoadImageUpright(sp)
	if err != nil {
		return err
	}
	sink, err := p.EncodeSink(simg)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded in %.1f s on %s; %d frames (%d chunks)\n", time.Since(t0).Seconds(), devName(d), valid, 1+(len(frames)-1)/4)
	s, err := p.Start(text, sink)
	if err != nil {
		return err
	}
	w, err := video.Create(out, cfg.Width, cfg.Height, *fps)
	if err != nil {
		return err
	}
	written := 0
	t1 := time.Now()
	for k := 0; k < len(frames); {
		n := 4
		if k == 0 {
			n = 1
		}
		x, err := diffusion.MatrixGamePixels(frames[k:k+n], cfg.Width, cfg.Height, false)
		if err != nil {
			w.Close()
			return err
		}
		o, err := s.Push(x)
		if err != nil {
			w.Close()
			return err
		}
		imgs, err := diffusion.WanFrames(o)
		if err != nil {
			w.Close()
			return err
		}
		for _, im := range imgs {
			if written < valid {
				if err := w.AddFrame(im); err != nil {
					w.Close()
					return err
				}
				written++
			}
		}
		k += n
	}
	if err := w.Close(); err != nil {
		return err
	}
	el := time.Since(t1).Seconds()
	tm := s.Times
	fmt.Fprintf(os.Stderr, "wrote %s: %d frames in %.1f s (%.2f fps); per chunk encode %.0f ms, DiT %.0f ms, decode %.0f ms\n",
		out, written, el, float64(written)/el,
		float64(tm.Encode.Milliseconds())/float64(tm.Chunks), float64(tm.DiT.Milliseconds())/float64(tm.Chunks),
		float64(tm.Decode.Milliseconds())/float64(tm.Chunks))
	return nil
}

// writeFrames writes images as a video.
func writeFrames(path string, frames []image.Image, w, h int, fps float64) error {
	vw, err := video.Create(path, w, h, fps)
	if err != nil {
		return err
	}
	for _, im := range frames {
		if err := vw.AddFrame(im); err != nil {
			vw.Close()
			return err
		}
	}
	return vw.Close()
}

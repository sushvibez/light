package cli

import (
	"errors"
	"flag"
	"fmt"
	"image"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/video"
)

type kandinsky6Flags struct {
	fs                    *flag.FlagSet
	dev, encDev, out, img *string
	neg                   *string
	width, height, frames *int
	steps                 *int
	fps, guidance         *float64
	seed                  *int64
	bf16, noAudio         *bool
}

func newKandinsky6Flags() *kandinsky6Flags {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	f := &kandinsky6Flags{fs: fs,
		dev:      fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)"),
		encDev:   fs.String("encoder-device", "", "device for the Qwen2.5-VL and CLIP text encoders (default: -device)"),
		out:      fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov with the soundtrack (ffmpeg on PATH); .avi or .gif get a .wav beside them"),
		img:      fs.String("image", "", "first frame (image-to-video; resized to cover the size and centre-cropped)"),
		neg:      fs.String("negative", "", "negative prompt (with -guidance above 1; default: the pipeline's)"),
		width:    fs.Int("width", 864, "width in pixels, a multiple of 16"),
		height:   fs.Int("height", 480, "height in pixels, a multiple of 16"),
		frames:   fs.Int("frames", 121, "frames, 4k + 1 (121 is 5 s at 24 fps)"),
		fps:      fs.Float64("fps", 24, "frame rate (also sets the soundtrack's length)"),
		steps:    fs.Int("steps", 10, "PiFlow steps (the distilled checkpoints are made for 10)"),
		guidance: fs.Float64("guidance", 1, "classifier-free guidance (1: none, as the distilled checkpoints are used)"),
		seed:     fs.Int64("seed", 0, "noise seed"),
		bf16:     fs.Bool("bf16", true, "keep the transformer and text encoder in BF16 (the released weights; F32 compute)"),
		noAudio:  fs.Bool("no-audio", false, "video only (the transformer still runs its video branch)"),
	}
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers or folder> <prompt>\n\nText (or first frame, -image) to video with a soundtrack with Kandinsky 6.0\n(MIT): Pro distilled (29B transformer, about 60 GB in BF16) or Lite\ndistilled, 10 PiFlow steps. Put speech between <S> and <E> and sound\ndescriptions between <AUDCAP> and <ENDAUDCAP> in the prompt.\n\nflags:")
		fs.PrintDefaults()
	}
	return f
}

// isKandinsky6Video reports whether `light video` args name a Kandinsky 6
// pipeline.
func isKandinsky6Video(args []string) bool {
	if describing != nil {
		return false
	}
	f := newKandinsky6Flags()
	f.fs.SetOutput(io.Discard)
	f.fs.Usage = func() {}
	if err := f.fs.Parse(args); err != nil || f.fs.NArg() < 1 {
		return false
	}
	return pipelineClassOf(f.fs.Arg(0)) == "Kandinsky6TI2VAPipeline"
}

// cmdVideoKandinsky6 is `light video` for Kandinsky 6.
func cmdVideoKandinsky6(args []string) error {
	f := newKandinsky6Flags()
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
	lo := diffusion.Kandinsky6LoadOptions{Storage16: *f.bf16}
	if *f.encDev != "" {
		if lo.EncoderDevice, err = engine.PickDevice(*f.encDev); err != nil {
			return err
		}
	}
	var first image.Image
	if *f.img != "" {
		if first, err = engine.LoadImage(*f.img); err != nil {
			return err
		}
	}
	start := time.Now()
	p, err := diffusion.LoadKandinsky6(repo, d, lo)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(start).Seconds())
	gen := time.Now()
	r, err := p.Generate(diffusion.Kandinsky6Options{Prompt: prompt, Negative: *f.neg, Image: first,
		Width: *f.width, Height: *f.height, Frames: *f.frames, FPS: *f.fps, Steps: *f.steps,
		Guidance: *f.guidance, Seed: *f.seed, NoAudio: *f.noAudio})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s\n", time.Since(gen).Seconds())
	return writeKandinsky6(*f.out, r, *f.fps)
}

func writeKandinsky6(path string, r *diffusion.Kandinsky6Result, fps float64) error {
	if r.Audio == nil {
		return diffusion.SaveWanVideo(path, r.Video, fps)
	}
	ext := strings.ToLower(filepath.Ext(path))
	container := ext == ".mp4" || ext == ".mkv" || ext == ".mov"
	mux := container && video.HaveFFmpeg()
	if container && !mux {
		path = strings.TrimSuffix(path, filepath.Ext(path)) + ".avi"
		fmt.Fprintf(os.Stderr, "ffmpeg not found: writing %s and a .wav instead\n", path)
	}
	wavPath, vidPath := strings.TrimSuffix(path, filepath.Ext(path))+".wav", path
	if mux {
		tmp, err := os.MkdirTemp("", "light-kandinsky6")
		if err != nil {
			return err
		}
		defer os.RemoveAll(tmp)
		wavPath, vidPath = filepath.Join(tmp, "audio.wav"), filepath.Join(tmp, "video"+ext)
	}
	if err := diffusion.SaveWanVideo(vidPath, r.Video, fps); err != nil {
		return err
	}
	wf, err := os.Create(wavPath)
	if err != nil {
		return err
	}
	if err := audio.WriteWAV16Channels(wf, [][]float32{r.Audio}, r.SampleRate); err != nil {
		wf.Close()
		return err
	}
	if err := wf.Close(); err != nil {
		return err
	}
	if mux {
		if err := video.MuxAudio(vidPath, wavPath, path); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote %s\n", path)
		return nil
	}
	fmt.Fprintf(os.Stderr, "wrote %s and %s\n", path, wavPath)
	return nil
}

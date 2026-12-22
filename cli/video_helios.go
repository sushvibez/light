package cli

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

type heliosFlags struct {
	fs                             *flag.FlagSet
	dev, encDev, out, img, vid     *string
	neg, steps, vae, stream        *string
	tok, transformer, lora         *string
	width, height, frames, slots   *int
	seconds, fps, guidance         *float64
	inputNoise, loraScale          *float64
	seed                           *uint64
	bf16, nfp, separate, skipFirst *bool
}

func newHeliosFlags() *heliosFlags {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	f := &heliosFlags{fs: fs,
		dev:         fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)"),
		encDev:      fs.String("encoder-device", "cpu", "UMT5 text encoder device (it is 11 GB with -bf16)"),
		out:         fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov (ffmpeg on PATH; else an .avi is written), .avi or .gif"),
		img:         fs.String("image", "", "start from this picture (image-to-video; resized to -width x -height)"),
		vid:         fs.String("video", "", "continue this video (its last 33 frames or more; needs ffmpeg); only the new frames are written"),
		neg:         fs.String("negative", diffusion.HeliosNegative, "negative prompt (with -guidance above 1)"),
		width:       fs.Int("width", 640, "width in pixels, a multiple of 16 (Helios-Mid and -Distilled: 64)"),
		height:      fs.Int("height", 384, "height in pixels, a multiple of 16 (Helios-Mid and -Distilled: 64)"),
		frames:      fs.Int("frames", 0, "length in frames, rounded up to whole chunks of 33 (default 132: 5.4 s)"),
		seconds:     fs.Float64("seconds", 0, "length in seconds instead of -frames"),
		fps:         fs.Float64("fps", 24, "frames per second of the file (and read from -video)"),
		steps:       fs.String("steps", "", "denoising steps per 33 frames (default Base 50; Mid 20 and Distilled 2 for each of its three stages; or three numbers such as 10,20,20)"),
		guidance:    fs.Float64("guidance", 0, "classifier-free guidance scale (default 5; Distilled runs without)"),
		seed:        fs.Uint64("seed", 0, "noise seed"),
		bf16:        fs.Bool("bf16", true, "BF16 weights, and compute on CUDA (F32 is 57 GB)"),
		nfp:         nativeFPFlag(fs),
		vae:         fs.String("vae", "auto", "VAE convolution precision: f32, bf16, or auto (bf16 on CUDA, else f32)"),
		stream:      fs.String("stream", "auto", "DiT blocks streamed per step: auto (CUDA: only when they do not fit), off, or N = blocks kept resident"),
		slots:       fs.Int("stream-slots", 2, "with streaming: blocks in flight (one running, the next uploading)"),
		separate:    fs.Bool("separate-cfg", false, "run the conditional and unconditional DiT passes one after the other (less memory)"),
		transformer: fs.String("transformer", "", "folder or .safetensors replacing the pipeline's transformer/, e.g. an FP8 one from scripts/verify/make_wan_fp8_real.py"),
		lora:        fs.String("lora", "", "a LoRA (.safetensors) for the transformer"),
		loraScale:   fs.Float64("lora-scale", 1, "strength of -lora"),
		tok:         fs.String("tokenizer", "", "tokenizer.json to use instead of the pipeline's tokenizer/"),
		inputNoise:  fs.Float64("input-noise", 0, "noise mixed into -image or -video (default 0.111 to 0.135; more gives more motion, less follows the input closer)"),
		skipFirst:   fs.Bool("skip-first-chunk", false, "remember the first frame of the second 33 frames instead of the input's, when -image or -video starts too still"),
	}
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <Helios repo or folder> <prompt>\n\nLong videos, 33 frames at a time, with Helios (14B, on Wan2.1, Apache 2.0):\nBestWishYsh/Helios-Base (best quality), BestWishYsh/Helios-Mid or\nBestWishYsh/Helios-Distilled (2 steps per stage, the fastest). From text, a\npicture (-image) or the end of a video (-video).\n\nflags:")
		fs.PrintDefaults()
	}
	return f
}

// isHeliosVideo reports whether `light video` args name a Helios pipeline.
func isHeliosVideo(args []string) bool {
	if describing != nil {
		return false
	}
	f := newHeliosFlags()
	f.fs.SetOutput(io.Discard)
	f.fs.Usage = func() {}
	if err := f.fs.Parse(args); err != nil || f.fs.NArg() < 1 {
		return false
	}
	return diffusion.IsHeliosClass(pipelineClassOf(f.fs.Arg(0)))
}

// cmdVideoHelios is `light video` for Helios.
func cmdVideoHelios(args []string) error {
	f := newHeliosFlags()
	if err := parseFlags(f.fs, args); err != nil {
		return err
	}
	if f.fs.NArg() != 2 {
		f.fs.Usage()
		return errors.New("need a pipeline repo and a prompt")
	}
	repo, prompt := f.fs.Arg(0), f.fs.Arg(1)
	if *f.frames < 0 || *f.seconds < 0 || *f.fps <= 0 || *f.inputNoise < 0 || *f.inputNoise > 1 {
		return errors.New("-frames, -seconds, -fps or -input-noise out of range")
	}
	o := diffusion.HeliosOptions{Prompt: prompt, NegativePrompt: *f.neg, Width: *f.width, Height: *f.height, Frames: *f.frames,
		Guidance: float32(*f.guidance), Seed: *f.seed, SeparateCFG: *f.separate, SecondChunkFrame: *f.skipFirst,
		NoiseMin: *f.inputNoise, NoiseMax: *f.inputNoise}
	if *f.seconds > 0 {
		if *f.frames > 0 {
			return errors.New("-seconds or -frames, not both")
		}
		o.Frames = int(math.Ceil(*f.seconds * *f.fps))
	}
	if o.Frames == 0 {
		o.Frames = 132
	}
	if *f.steps != "" {
		for _, s := range strings.Split(*f.steps, ",") {
			n, err := strconv.Atoi(strings.TrimSpace(s))
			if err != nil || n < 1 {
				return fmt.Errorf("-steps %q: one number, or one per stage separated by commas", *f.steps)
			}
			o.Steps = append(o.Steps, n)
		}
	}
	d, err := engine.PickDevice(*f.dev)
	if err != nil {
		return err
	}
	useNativeFP(*f.nfp, d)
	ed, err := engine.PickDevice(*f.encDev)
	if err != nil {
		return err
	}
	conv16, err := vaeConv16(*f.vae, d)
	if err != nil {
		return err
	}
	switch {
	case *f.img != "" && *f.vid != "":
		return errors.New("-image or -video, not both")
	case *f.img != "":
		if o.Image, err = engine.LoadImage(*f.img); err != nil {
			return err
		}
	case *f.vid != "":
		if o.Video, err = video.ReadFrames(*f.vid, *f.fps, 0); err != nil {
			return err
		}
	}
	path := playablePath(*f.out)
	lo := diffusion.WanLoadOptions{TokenizerJSON: *f.tok, Storage16: *f.bf16, EncoderDevice: ed, Sequential: true, VAEConv16: conv16,
		Transformer: *f.transformer, KeepFP8: true, StreamSlots: *f.slots, Notes: os.Stderr}
	if *f.lora != "" {
		lo.LoRAs = []models.WanLoRA{{Path: *f.lora, Scale: float32(*f.loraScale)}}
	}
	t0 := time.Now()
	p, err := diffusion.LoadHelios(repo, d, lo)
	if err != nil {
		return err
	}
	if n := p.ChunkFrames(); len(o.Video) > 3*n+1 {
		// The model looks back at no more than 19 latent frames (under three
		// chunks) and the video's first frame.
		o.Video = append(o.Video[:1:1], o.Video[len(o.Video)-3*n:]...)
	}
	g := o.Guidance
	if g == 0 {
		g = p.DefaultGuidance()
	}
	if err := planWanStream(p.Wan, d, &lo, *f.stream, o.Width, o.Height, diffusion.HeliosActivationFrames, o.SeparateCFG, g > 1); err != nil {
		return err
	}
	if err := p.SetLoadOptions(lo); err != nil {
		return err
	}
	total := p.OutFrames(o.Frames)
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s: %v, %d frames (%.1f s) in %d chunks\n", repo, time.Since(t0).Seconds(), p, total, float64(total) / *f.fps, p.Chunks(o.Frames))

	var w video.Writer
	start := time.Now()
	last, n := start, 0
	o.OnStep = func(s diffusion.HeliosStep, _ *tensor.Tensor) {
		now := time.Now()
		note := ""
		if s.Step == 0 && s.Chunk == 0 {
			note = " (with the prompt encoding)"
		}
		fmt.Fprintf(os.Stderr, "chunk %d/%d  step %d/%d  %.1f s%s\n", s.Chunk+1, s.Chunks, s.Step+1, s.Steps, now.Sub(last).Seconds(), note)
		last = now
	}
	o.OnFrames = func(clip *tensor.Tensor) error {
		imgs, err := diffusion.WanFrames(clip)
		if err != nil {
			return err
		}
		if w == nil {
			b := imgs[0].Bounds()
			if w, err = video.Create(path, b.Dx(), b.Dy(), *f.fps); err != nil {
				return err
			}
		}
		for _, im := range imgs {
			if err := w.AddFrame(im); err != nil {
				return err
			}
		}
		if n += len(imgs); n%p.ChunkFrames() == 0 || n == total { // a chunk is done
			now := time.Now()
			fmt.Fprintf(os.Stderr, "decoded %d/%d frames  %.1f s\n", n, total, now.Sub(last).Seconds())
			last = now
		}
		return nil
	}
	_, err = p.Generate(o)
	if w != nil {
		if cerr := w.Close(); err == nil {
			err = cerr
		}
	}
	if err != nil {
		return err
	}
	el := time.Since(start).Seconds()
	fmt.Fprintf(os.Stderr, "generated in %.1f s (%.2f frames a second)\n", el, float64(n)/el)
	abs, _ := filepath.Abs(path)
	fmt.Fprintln(os.Stderr, "wrote", abs)
	return nil
}

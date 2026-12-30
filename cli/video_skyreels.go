package cli

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

// skyReelsAliases are short model names for `light video`.
var skyReelsAliases = map[string]string{
	"skyreels-v2":     "Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers",
	"skyreels-v2-14b": "Skywork/SkyReels-V2-DF-14B-540P-Diffusers",
}

type skyReelsFlags struct {
	fs                            *flag.FlagSet
	dev, encDev, out, img, neg    *string
	vae, tok                      *string
	width, height, frames, base   *int
	overlap, arStep, block, steps *int
	condFPS                       *int
	guidance, shift, addNoise     *float64
	fps                           *float64
	seed                          *uint64
	bf16, nfp, separate, keep     *bool
	latentHistory                 *bool
}

func newSkyReelsFlags() *skyReelsFlags {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	f := &skyReelsFlags{fs: fs,
		dev:           fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)"),
		encDev:        fs.String("encoder-device", "cpu", "UMT5 text encoder device (22 GB at F32, 11 GB with -bf16)"),
		out:           fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov (ffmpeg on PATH; else an .avi is written), .avi or .gif"),
		img:           fs.String("image", "", "first frame (image-to-video with a DF model; resized to -width x -height)"),
		neg:           fs.String("negative", "", "negative prompt (classifier-free guidance)"),
		width:         fs.Int("width", 960, "width in pixels, a multiple of 16"),
		height:        fs.Int("height", 544, "height in pixels, a multiple of 16"),
		frames:        fs.Int("frames", 97, "frames, 1 + 4k (97: 4 s at 24 fps); past -base-frames the clip is extended window by window (needs -overlap)"),
		base:          fs.Int("base-frames", 0, "frames the model denoises at once (default 97; 121 above 960 x 544)"),
		overlap:       fs.Int("overlap", 17, "with -frames past -base-frames: frames each new window continues from (17 or 37)"),
		addNoise:      fs.Float64("addnoise", 20, "with extension: noise on the continued frames, as a timestep (20 recommended, at most 50; 0: none)"),
		arStep:        fs.Int("ar-step", 0, "asynchronous diffusion forcing: steps each causal block lags the one before (0: all frames together; 5 with -causal-block 5)"),
		block:         fs.Int("causal-block", 0, "latent frames per causal block (default the model's, 1)"),
		condFPS:       fs.Int("fps-cond", 24, "frame rate the clip is conditioned on (16 or 24)"),
		fps:           fs.Float64("fps", 24, "frames per second of the file"),
		steps:         fs.Int("steps", 0, "denoising steps (default 30; the plain T2V models 50)"),
		guidance:      fs.Float64("guidance", 0, "classifier-free guidance scale (default 6; image-to-video 5)"),
		shift:         fs.Float64("shift", 0, "flow shift (default 8; image-to-video 5)"),
		seed:          fs.Uint64("seed", 0, "noise seed"),
		bf16:          fs.Bool("bf16", false, "BF16 weights; on CUDA the DiT computes at BF16 on tensor cores (default F32; 14B: always BF16)"),
		nfp:           nativeFPFlag(fs),
		vae:           fs.String("vae", "auto", "VAE convolution precision: f32, bf16, or auto (bf16 on CUDA, else f32)"),
		tok:           fs.String("tokenizer", "", "tokenizer.json to use instead of the pipeline's tokenizer/"),
		separate:      fs.Bool("separate-cfg", false, "run the conditional and unconditional DiT passes one after the other (less memory)"),
		latentHistory: fs.Bool("latent-history", false, "extend as diffusers does (the history's latents as they are) instead of as the Skywork release does (the history decoded and encoded again); diffusers' way breaks up into noise after the first window with the 1.3B model"),
		keep:          fs.Bool("keep-loaded", false, "hold the text encoder, DiT and VAE together (default: load the encoder and DiT in turn)"),
	}
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <skyreels-v2 | skyreels-v2-14b | SkyReels-V2 repo or folder> <prompt>\n\nSkyReels-V2 (Skywork Community licence) on Wan2.1 with diffusion forcing:\none noise level per latent frame, long videos extended window by window\n(-frames past -base-frames, -overlap), image-to-video with -image.\nskyreels-v2 is Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers, skyreels-v2-14b\nthe DF-14B-540P; the plain T2V repos (SkyReels-V2-T2V-14B-*) also run.\n\nflags:")
		fs.PrintDefaults()
	}
	return f
}

// isSkyReelsVideo reports whether `light video` args name SkyReels-V2.
func isSkyReelsVideo(args []string) bool {
	if describing != nil {
		return false
	}
	f := newSkyReelsFlags()
	f.fs.SetOutput(io.Discard)
	f.fs.Usage = func() {}
	if err := f.fs.Parse(args); err != nil || f.fs.NArg() < 1 {
		return false
	}
	if _, ok := skyReelsAliases[f.fs.Arg(0)]; ok {
		return true
	}
	return diffusion.IsSkyReelsClass(pipelineClassOf(f.fs.Arg(0)))
}

// cmdVideoSkyReels is `light video` for SkyReels-V2.
func cmdVideoSkyReels(args []string) error {
	f := newSkyReelsFlags()
	if err := parseFlags(f.fs, args); err != nil {
		return err
	}
	if f.fs.NArg() != 2 {
		f.fs.Usage()
		return errors.New("need a model and a prompt")
	}
	repo, prompt := f.fs.Arg(0), f.fs.Arg(1)
	if r, ok := skyReelsAliases[repo]; ok {
		repo = r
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
	o := diffusion.SkyReelsOptions{Prompt: prompt, NegativePrompt: *f.neg, Width: *f.width, Height: *f.height, Frames: *f.frames,
		BaseFrames: *f.base, ARStep: *f.arStep, CausalBlockSize: *f.block, FPS: *f.condFPS, Steps: *f.steps,
		Guidance: float32(*f.guidance), Shift: *f.shift, Seed: *f.seed, SeparateCFG: *f.separate}
	if *f.img != "" {
		if o.Image, err = engine.LoadImage(*f.img); err != nil {
			return err
		}
	}
	path := playablePath(*f.out)
	lo := diffusion.WanLoadOptions{TokenizerJSON: *f.tok, Storage16: *f.bf16, EncoderDevice: ed, Sequential: !*f.keep,
		VAEConv16: conv16, Notes: os.Stderr}
	t0 := time.Now()
	p, err := diffusion.LoadSkyReels(repo, d, lo)
	if err != nil {
		return err
	}
	if c, err := models.ReadWanConfig(p.ExpertConfigDir(1)); err == nil && c.NumHeads*c.HeadDim > 2048 && !lo.Storage16 {
		if !lo.Sequential {
			return errors.New("14B: -keep-loaded needs -bf16")
		}
		fmt.Fprintln(os.Stderr, "14B: BF16 weights (F32 would be 57 GB)")
		lo.Storage16 = true
		if err := p.SetLoadOptions(lo); err != nil {
			return err
		}
	}
	base := o.BaseFrames
	if base == 0 {
		base = 97
		if o.Width*o.Height > 960*544 {
			base = 121
		}
	}
	if o.Frames > base {
		o.OverlapHistory, o.AddNoiseCondition, o.PixelHistory = *f.overlap, *f.addNoise, !*f.latentHistory
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(t0).Seconds())
	var w video.Writer
	n := 0
	t1 := time.Now()
	last := t1
	o.OnStep = func(s diffusion.SkyReelsStep) {
		now := time.Now()
		win := ""
		if s.Windows > 1 {
			win = fmt.Sprintf("window %d/%d  ", s.Window+1, s.Windows)
		}
		fmt.Fprintf(os.Stderr, "%sstep %d/%d  %.1f s\n", win, s.Step+1, s.Steps, now.Sub(last).Seconds())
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
		n += len(imgs)
		fmt.Fprintf(os.Stderr, "\rdecoded %d frames", n)
		return nil
	}
	_, err = p.Generate(o)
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
	fmt.Fprintf(os.Stderr, "generated in %.1f s\n", time.Since(t1).Seconds())
	abs, _ := filepath.Abs(path)
	fmt.Fprintln(os.Stderr, "wrote", abs)
	return nil
}

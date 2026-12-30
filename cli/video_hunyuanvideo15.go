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

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
)

// hv15Name is the short name `light video` takes for HunyuanVideo 1.5; with
// -variant it picks one of hunyuanvideo-community's Diffusers repos.
const hv15Name = "hunyuanvideo-1.5"

type hv15Flags struct {
	fs                    *flag.FlagSet
	dev, encDev, out, img *string
	neg, variant          *string
	width, height, frames *int
	steps                 *int
	fps, guidance         *float64
	seed                  *int64
	bf16, noTiling        *bool
	sr, srRepo            *string
	srSteps               *int
	preSR                 *bool
	rewrite, rewriteDev   *string
	rewriteOnly           *bool
}

func newHV15Flags() *hv15Flags {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	f := &hv15Flags{fs: fs,
		dev:         fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)"),
		encDev:      fs.String("encoder-device", "", "device for the Qwen2.5-VL, ByT5 and SigLIP encoders (default: -device)"),
		out:         fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov (ffmpeg on PATH; else an .avi is written), .avi or .gif"),
		img:         fs.String("image", "", "first frame (image-to-video variants; resized to cover the size and centre-cropped)"),
		neg:         fs.String("negative", "", "negative prompt (with -guidance above 1)"),
		variant:     fs.String("variant", "", "with the name "+hv15Name+": 480p_t2v (default, as the release's), 480p_t2v_distilled, 720p_t2v, 480p_i2v (default with -image), 480p_i2v_distilled, 480p_i2v_step_distilled, 720p_i2v_distilled, 720p_i2v"),
		width:       fs.Int("width", 0, "width in pixels, a multiple of 16 (default: the model's 480p / 720p bucket for 16:9 or the image)"),
		height:      fs.Int("height", 0, "height in pixels, a multiple of 16"),
		frames:      fs.Int("frames", 121, "frames, 4k + 1 (121 is 5 s at 24 fps)"),
		fps:         fs.Float64("fps", 24, "frames per second of the file"),
		steps:       fs.Int("steps", 0, "denoising steps (default 50; 12 for the step-distilled variant)"),
		guidance:    fs.Float64("guidance", 0, "classifier-free guidance (default the variant's: 6, or 1 (none) for the distilled ones)"),
		seed:        fs.Int64("seed", 0, "noise seed"),
		bf16:        fs.Bool("bf16", true, "keep the transformer and text encoder in BF16 (BF16 compute on CUDA)"),
		noTiling:    fs.Bool("no-tiling", false, "decode whole frames (default: 256-pixel tiles, as the release's examples)"),
		sr:          fs.String("sr", "auto", "super-resolution stage, as the release runs by default: auto (480p models to 720p, 720p ones to 1080p), 720p, 1080p or off; its weights ("+diffusion.HunyuanVideo15SRRepo+" transformer/<version> and upsampler/<version>, 33 GB) download on first use"),
		srRepo:      fs.String("sr-repo", diffusion.HunyuanVideo15SRRepo, "where the super-resolution weights come from: the release's Hub repo or a folder in its layout"),
		srSteps:     fs.Int("sr-steps", 0, "super-resolution steps (default the release's: 6 for 720p, 8 for 1080p)"),
		preSR:       fs.Bool("save-pre-sr", false, "also write the clip before super-resolution, as <out>_pre_sr.<ext>"),
		rewrite:     fs.String("rewrite", "", "expand the prompt with this chat model first (a `light list` name, Hub repo or folder; e.g. Qwen/Qwen3-8B), with the release's own rewriter instructions (fetched from its repository), greedily; the rewrite is printed. The release stresses that long, detailed prompts matter a great deal for quality"),
		rewriteDev:  fs.String("rewrite-device", "", "the -rewrite chat model's device (default: as light run: CUDA when present, else cpu)"),
		rewriteOnly: fs.Bool("rewrite-only", false, "print the -rewrite result and stop (no video)"),
	}
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <"+hv15Name+" | hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-<variant> | folder> <prompt>\n\nText (or first frame, -image) to video with HunyuanVideo 1.5 (Tencent, 8.3B;\nTencent Hunyuan Community licence, which does not cover the EU, the UK or\nSouth Korea). Quoted text in the prompt is drawn with the ByT5 glyph encoder.\n\nflags:")
		fs.PrintDefaults()
	}
	return f
}

// hv15Repo is the pipeline repo for a `light video` model argument: the
// short name maps to a hunyuanvideo-community repo by variant.
func hv15Repo(arg, variant string, image bool) string {
	if !strings.EqualFold(arg, hv15Name) && !strings.EqualFold(arg, "hunyuanvideo15") {
		return arg
	}
	if variant == "" {
		variant = "480p_t2v"
		if image {
			variant = "480p_i2v"
		}
	}
	return "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-" + variant
}

// isHV15Video reports whether `light video` args name a HunyuanVideo 1.5
// pipeline.
func isHV15Video(args []string) bool {
	if describing != nil {
		return false
	}
	f := newHV15Flags()
	f.fs.SetOutput(io.Discard)
	f.fs.Usage = func() {}
	if err := f.fs.Parse(args); err != nil || f.fs.NArg() < 1 {
		return false
	}
	a := f.fs.Arg(0)
	if strings.EqualFold(a, hv15Name) || strings.EqualFold(a, "hunyuanvideo15") {
		return true
	}
	c := pipelineClassOf(a)
	return c == "HunyuanVideo15Pipeline" || c == "HunyuanVideo15ImageToVideoPipeline"
}

// cmdVideoHV15 is `light video` for HunyuanVideo 1.5.
func cmdVideoHV15(args []string) error {
	f := newHV15Flags()
	if err := parseFlags(f.fs, args); err != nil {
		return err
	}
	if f.fs.NArg() != 2 {
		f.fs.Usage()
		return errors.New("need a pipeline repo and a prompt")
	}
	repo, prompt := hv15Repo(f.fs.Arg(0), *f.variant, *f.img != ""), f.fs.Arg(1)
	if *f.rewriteOnly && *f.rewrite == "" {
		return errors.New("-rewrite-only needs -rewrite MODEL")
	}
	if *f.rewrite != "" {
		i2v := *f.img != ""
		rw := &promptRewriter{class: "HunyuanVideo15Pipeline", device: *f.rewriteDev, tokens: 1024, msg: os.Stderr,
			style: func(bool) (engine.RewriteStyle, error) { return hv15RewriteStyle(i2v) }}
		if err := rw.setModel(*f.rewrite); err != nil {
			return fmt.Errorf("-rewrite: %w", err)
		}
		p, err := rw.rewrite(prompt, i2v)
		if err != nil {
			return err
		}
		if *f.rewriteOnly {
			fmt.Println(p)
			return nil
		}
		prompt = p
	}
	d, err := engine.PickDevice(*f.dev)
	if err != nil {
		return err
	}
	lo := diffusion.HunyuanVideo15LoadOptions{Storage16: *f.bf16, NoTiling: *f.noTiling}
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
	p, err := diffusion.LoadHunyuanVideo15(repo, d, lo)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(start).Seconds())
	o := diffusion.HunyuanVideo15Options{Prompt: prompt, Negative: *f.neg, Image: first,
		Width: *f.width, Height: *f.height, Frames: *f.frames, Steps: *f.steps, Guidance: *f.guidance, Seed: *f.seed,
		BaseVideo: *f.preSR}
	if v, err := hv15SRVersion(*f.sr, p.Cfg.TargetSize); err != nil {
		return err
	} else if v != "" {
		t0 := time.Now()
		if o.SR, err = diffusion.LoadHunyuanVideo15SR(*f.srRepo, v, nil); err != nil {
			return err
		}
		o.SROptions.Steps = *f.srSteps
		fmt.Fprintf(os.Stderr, "super-resolution %s ready in %.1f s\n", v, time.Since(t0).Seconds())
	}
	gen := time.Now()
	r, err := p.Generate(o)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated %dx%d in %.1f s\n", r.Width, r.Height, time.Since(gen).Seconds())
	if r.BaseVideo != nil {
		ext := filepath.Ext(*f.out)
		pre := strings.TrimSuffix(*f.out, ext) + "_pre_sr" + ext
		if err := diffusion.SaveWanVideo(pre, r.BaseVideo, *f.fps); err != nil {
			return err
		}
	}
	return diffusion.SaveWanVideo(*f.out, r.Video, *f.fps)
}

// hv15SRVersion is the -sr flag's super-resolution version for a base
// stage of a bucket size ("": none).
func hv15SRVersion(flag string, targetSize int) (string, error) {
	switch strings.ToLower(flag) {
	case "off", "none", "false", "0":
		return "", nil
	case "", "auto", "on", "true", "1":
		v := diffusion.HunyuanVideo15SRVersion(targetSize)
		if v == "" {
			return "", fmt.Errorf("-sr: no super-resolution stage follows a base stage of bucket size %d (use -sr off)", targetSize)
		}
		return v, nil
	case "720p", "1080p":
		return strings.ToLower(flag) + "_sr_distilled", nil
	}
	return "", fmt.Errorf("-sr %q: auto, 720p, 1080p or off", flag)
}

package cli

import (
	"errors"
	"flag"
	"fmt"
	"image"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

type viduS3Flags struct {
	fs                          *flag.FlagSet
	dev, encDev, out            *string
	src, img, promptFile        *string
	wanVAE, textEncoder         *string
	voice, wav2vec              *string
	refs                        stringList
	frames, resolution          *int
	duration                    *float64
	seed                        *int64
	bf16, quantized, keepLoaded *bool
}

func newViduS3Flags() *viduS3Flags {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	f := &viduS3Flags{fs: fs,
		dev:         fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)"),
		encDev:      fs.String("encoder-device", "", "device for the T5Gemma 9B text encoder (default: -device)"),
		out:         fs.String("o", "edit.mp4", "output .mp4 / .mkv / .mov (ffmpeg on PATH; else an .avi), .avi or .gif, 24 fps"),
		src:         fs.String("video", "", "source video to edit (read with ffmpeg at 24 fps)"),
		img:         fs.String("image", "", "a still image to edit instead of -video, held for -frames frames; with -audio, the avatar's portrait"),
		voice:       fs.String("audio", "", "Avatar Mini: the voice track (.wav; other formats through ffmpeg) that -image speaks; the video is as long as it (or -duration)"),
		wav2vec:     fs.String("wav2vec", "", "Avatar Mini: the wav2vec2 folder or repo (default "+diffusion.ViduS3Wav2Vec+", 378 MB)"),
		promptFile:  fs.String("prompt-file", "", "read the edit prompt from this UTF-8 file instead of the argument"),
		wanVAE:      fs.String("wan-vae", "", "Wan2.2_VAE.pth (default: downloaded from Wan-AI/Wan2.2-TI2V-5B, 2.8 GB)"),
		textEncoder: fs.String("text-encoder", "", "T5Gemma folder or repo (default "+diffusion.ViduS3TextEncoder+", gated; its encoder shards only)"),
		frames:      fs.Int("frames", 49, "frames made from -image (2 s at 24 fps)"),
		resolution:  fs.Int("resolution", diffusion.ViduS3Resolution, "backbone area preset (side of a square of the same area); the output is twice the size"),
		duration:    fs.Float64("duration", 0, "seconds of the source to edit, or of -audio to speak (rounded up to 0.5 s; default: all of it)"),
		seed:        fs.Int64("seed", 42, "noise seed"),
		bf16:        fs.Bool("bf16", true, "keep the linears in BF16, as Vidu runs (F32 doubles the 38 GB)"),
		quantized:   fs.Bool("quantized", false, "the backbone's W8A8 export instead of BF16 (the refiner is W8A8 only)"),
		keepLoaded:  fs.Bool("keep-loaded", false, "hold the text encoder, backbone and refiner together (default: one at a time)"),
	}
	fs.Var(&f.refs, "ref", "reference image, <Image1> in the prompt; repeat for <Image2> (at most two)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <GensPI/Vidu-S3 or folder> <edit prompt>\n       light video -image portrait.png -audio voice.wav [flags] <GensPI/Vidu-S3 or folder> <caption>\n\nVideo editing with Vidu S3 Editing Mini (12.8B backbone + 6.5B refiner,\nVidu S3 Community License: not for use in the EU, UK, US or South Korea):\nchange outfits, props or the background of -video (or -image) from a text\nprompt and up to two -ref images. The edit prompt is a caption of the\nedited video; Vidu's prompt-writing guide is .agents/skills/s3-editing-\nprompt-writing in github.com/shengshu-ai/Vidu-S3.\n\nWith -audio, Vidu S3 Avatar Mini: the -image portrait speaks the voice\ntrack (lip sync, expression and motion from the audio and the caption),\nat twice the -resolution, 24 fps, with the voice muxed in. Its prompt guide\nis .agents/skills/s3-avatar-prompt-writing.\n\nflags:")
		fs.PrintDefaults()
	}
	return f
}

// isViduS3Video reports whether `light video` args name Vidu S3 (the
// GensPI/Vidu-S3 repo or a local copy of its layout).
func isViduS3Video(args []string) bool {
	if describing != nil {
		return false
	}
	f := newViduS3Flags()
	f.fs.SetOutput(io.Discard)
	f.fs.Usage = func() {}
	if err := f.fs.Parse(args); err != nil || f.fs.NArg() < 1 {
		return false
	}
	repo := f.fs.Arg(0)
	for _, sub := range []string{"editing-mini", "avatar-mini"} {
		if st, err := os.Stat(filepath.Join(repo, sub, "model_index.json")); err == nil && !st.IsDir() {
			return true
		}
	}
	return strings.Contains(strings.ToLower(repo), "vidu-s3")
}

const viduS3License = "Vidu S3 Community License: not licensed for use in the EU, UK, US or South Korea."

// cmdVideoViduS3 is `light video` for Vidu S3 Editing Mini.
func cmdVideoViduS3(args []string) error {
	f := newViduS3Flags()
	if err := parseFlags(f.fs, args); err != nil {
		return err
	}
	if f.fs.NArg() < 1 || f.fs.NArg() > 2 {
		f.fs.Usage()
		return errors.New("need the Vidu S3 repo and an edit prompt")
	}
	repo := f.fs.Arg(0)
	prompt := f.fs.Arg(1)
	if *f.promptFile != "" {
		b, err := os.ReadFile(*f.promptFile)
		if err != nil {
			return err
		}
		prompt = string(b)
	}
	if strings.TrimSpace(prompt) == "" {
		return errors.New("vidu s3: a prompt is needed (argument or -prompt-file)")
	}
	if *f.voice != "" {
		return cmdVideoViduS3Avatar(f, repo, prompt)
	}
	if (*f.src == "") == (*f.img == "") {
		return errors.New("vidu s3: give one of -video or -image")
	}
	if len(f.refs) > 2 {
		return errors.New("vidu s3: at most two -ref images")
	}
	fmt.Fprintln(os.Stderr, viduS3License)
	d, err := engine.PickDevice(*f.dev)
	if err != nil {
		return err
	}
	lo := diffusion.ViduS3LoadOptions{Storage16: *f.bf16, Quantized: *f.quantized, WanVAE: *f.wanVAE,
		KeepLoaded: *f.keepLoaded, TextEncoder: *f.textEncoder}
	if *f.encDev != "" {
		if lo.EncoderDevice, err = engine.PickDevice(*f.encDev); err != nil {
			return err
		}
	}

	// The source at Vidu's editing resolution.
	var frames []image.Image
	if *f.src != "" {
		limit := 0
		if *f.duration > 0 {
			limit = int(math.Max(1, math.Round(*f.duration*diffusion.ViduS3FPS)))
		}
		if frames, err = video.ReadFrames(*f.src, diffusion.ViduS3FPS, limit); err != nil {
			return err
		}
	} else {
		im, err := engine.LoadImageUpright(*f.img)
		if err != nil {
			return err
		}
		for range max(*f.frames, 1) {
			frames = append(frames, im)
		}
	}
	b := frames[0].Bounds()
	h, w := diffusion.ViduS3Size(*f.resolution, b.Dx(), b.Dy())
	source, err := diffusion.ViduS3Pixels(frames, w, h)
	if err != nil {
		return err
	}
	var refs []*tensor.Tensor
	for _, r := range f.refs {
		im, err := engine.LoadImageUpright(r)
		if err != nil {
			return err
		}
		rh, rw := diffusion.ViduS3Size(*f.resolution, im.Bounds().Dx(), im.Bounds().Dy())
		t, err := diffusion.ViduS3Pixels([]image.Image{im}, rw, rh)
		if err != nil {
			return err
		}
		refs = append(refs, t)
	}

	start := time.Now()
	p, err := diffusion.LoadViduS3(repo, d, lo)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(start).Seconds())
	gen := time.Now()
	hidden, err := p.EncodePrompt(prompt)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "prompt: %d tokens; editing %d frames at %dx%d -> %dx%d\n",
		hidden.Dim(1), len(frames), w, h, 2*w, 2*h)
	v, err := p.Edit(diffusion.ViduS3Options{Source: source, References: refs, Prompt: hidden, Seed: *f.seed,
		Progress: func(stage string, i, n int) { fmt.Fprintf(os.Stderr, "%s %d/%d\n", stage, i+1, n) }})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "edited in %.1f s\n", time.Since(gen).Seconds())
	path := *f.out
	if e := strings.ToLower(filepath.Ext(path)); (e == ".mp4" || e == ".mkv" || e == ".mov") && !video.HaveFFmpeg() {
		path = strings.TrimSuffix(path, filepath.Ext(path)) + ".avi"
		fmt.Fprintf(os.Stderr, "ffmpeg not found: writing %s instead\n", path)
	}
	if err := diffusion.SaveViduS3Video(path, v); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s\n", path)
	return nil
}

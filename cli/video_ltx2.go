package cli

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"light/device"
	"light/diffusion"
	"light/engine"
	"light/hub"
	"light/models"
	"light/tensor"
	"light/video"
)

// ltx2FlagSet is `light video`'s flag set for LTX-2 pipelines.
type ltx2Flags struct {
	fs                                 *flag.FlagSet
	dev, out, neg, tr, stream, tok     *string
	encDev                             *string
	width, height, frames, steps       *int
	slots, maxSeq, crf                 *int
	img, upsampler                     *string
	upscale                            *bool
	adain, toneMap                     *float64
	fps, guidance, audioGuidance       *float64
	modality, rescale                  *float64
	seed                               *uint64
	distilled, keep, noAudio, separate *bool
}

func newLTX2Flags() *ltx2Flags {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	f := &ltx2Flags{fs: fs}
	f.dev = fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	f.out = fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov (ffmpeg on PATH: the soundtrack is muxed in; else an .avi), .avi or .gif; the soundtrack is also written as <name>.wav")
	f.neg = fs.String("negative", "", "negative prompt (classifier-free guidance)")
	f.img = fs.String("image", "", "first frame for image-to-video (resized to -width x -height)")
	f.crf = fs.Int("image-crf", -1, "re-compress -image as one H.264 frame at this CRF first, as LTX-2 trained (ffmpeg; -1: 33 when ffmpeg is on PATH, else none; 0: none)")
	f.width = fs.Int("width", 768, "width in pixels, a multiple of 32")
	f.height = fs.Int("height", 512, "height in pixels, a multiple of 32")
	f.frames = fs.Int("frames", 121, "frames, 1 + 8k (121: 5 s at 24 fps)")
	f.fps = fs.Float64("fps", 24, "frame rate (also what the video positions are conditioned on)")
	f.steps = fs.Int("steps", 0, "denoising steps (default 40; the distilled schedule has 8)")
	f.guidance = fs.Float64("guidance", 0, "classifier-free guidance scale (0: LTX-2's defaults: 3, audio 7, modality 3, rescale 0.7; <= 1: none)")
	f.audioGuidance = fs.Float64("audio-guidance", 0, "audio CFG scale (with -guidance; 0: the same)")
	f.modality = fs.Float64("modality", 0, "modality-isolation guidance (with -guidance; 0 or <= 1: off)")
	f.rescale = fs.Float64("rescale", 0, "guidance rescale toward the conditional prediction's std (with -guidance; 0: off)")
	f.distilled = fs.Bool("distilled", false, "the distilled transformer's 8-step schedule without guidance (default when the repo or -transformer names a distilled checkpoint)")
	f.tr = fs.String("transformer", "", "folder replacing the pipeline's transformer/ (rootonchair/LTX-2-19b-distilled's, or an FP8 folder from scripts/verify/make_ltx2_fp8_real.py)")
	f.stream = fs.String("stream", "auto", "DiT blocks streamed per step: auto (CUDA: only when the DiT and the activations do not fit), off, or N = blocks kept resident")
	f.slots = fs.Int("stream-slots", 2, "with streaming: blocks in flight")
	f.seed = fs.Uint64("seed", 0, "noise seed")
	f.keep = fs.Bool("keep-loaded", false, "hold the text encoder and DiT together (default: in turn)")
	f.noAudio = fs.Bool("no-audio", false, "skip the soundtrack (the audio latents are still denoised: the video depends on them)")
	f.tok = fs.String("tokenizer", "", "tokenizer.json to use instead of the pipeline's tokenizer/")
	f.encDev = fs.String("encoder-device", "auto", "Gemma 3 12B text encoder + connectors device (27 GB at BF16): auto (the GPU when 40 GiB is free, the encoder and its working memory; else cpu, so a 32 GB card uses the CPU), cpu or gpu")
	f.separate = fs.Bool("separate-cfg", false, "conditional and unconditional passes in turn (default: one batch of two)")
	f.upscale = fs.Bool("upscale", false, "two stages (LTX-2's recipe): generate at half -width x -height, 2x latent upsampler, then a 3-step refinement at full size (the distilled schedule's tail, no guidance)")
	f.upsampler = fs.String("upsampler", "", "with -upscale: latent upsampler folder (default: the pipeline's latent_upsampler/, ~1 GB)")
	f.adain = fs.Float64("adain", 0, "with -upscale: AdaIN of the upsampled latents toward the first stage's statistics (0: off)")
	f.toneMap = fs.Float64("tone-map", 0, "with -upscale: tone-map compression of the upsampled latents, 0-1 (0: off)")
	f.maxSeq = fs.Int("max-sequence-length", 1024, "text sequence length (a multiple of the connectors' 128 registers)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <LTX-2 repo or folder> <prompt>\n\nText-to-video with sound (image-to-video with -image), Lightricks/LTX-2\n(LTX2Pipeline): 768 x 512 x 121 at 24 fps by default; the 19B DiT at BF16\n(FP8 folders kept at 8 bits), blocks streamed when it does not fit;\nrootonchair/LTX-2-19b-distilled (or its transformer as -transformer) runs\nthe 8-step distilled schedule.\n\nflags:")
		fs.PrintDefaults()
	}
	return f
}

// isLTX2Video reports whether `light video` args name an LTX-2 pipeline
// (model_index.json's LTX2Pipeline): the hook in cmdVideo. Args the LTX-2
// flags cannot parse are left to the Wan path.
func isLTX2Video(args []string) bool {
	if describing != nil {
		return false
	}
	f := newLTX2Flags()
	f.fs.SetOutput(io.Discard)
	f.fs.Usage = func() {} // a probe: the usage text writes to os.Stderr itself
	if err := f.fs.Parse(args); err != nil || f.fs.NArg() < 1 {
		return false
	}
	repo := f.fs.Arg(0)
	idx := filepath.Join(repo, "model_index.json")
	if st, err := os.Stat(repo); err != nil || !st.IsDir() {
		if !strings.Contains(repo, "/") {
			return false
		}
		p, err := hub.Download(repo, "main", "model_index.json")
		if err != nil {
			return false
		}
		idx = p
	}
	raw, err := os.ReadFile(idx)
	if err != nil {
		return false
	}
	var m struct {
		Class string `json:"_class_name"`
	}
	return json.Unmarshal(raw, &m) == nil && strings.HasPrefix(m.Class, "LTX2")
}

// cmdVideoLTX2 is `light video` for LTX-2 pipelines.
func cmdVideoLTX2(args []string) error {
	f := newLTX2Flags()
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
	path := *f.out
	if e := strings.ToLower(filepath.Ext(path)); (e == ".mp4" || e == ".mkv" || e == ".mov") && !video.HaveFFmpeg() {
		path = strings.TrimSuffix(path, filepath.Ext(path)) + ".avi"
		fmt.Fprintf(os.Stderr, "ffmpeg not found: writing %s (and a .wav) instead\n", path)
	}
	distilled := *f.distilled || strings.Contains(strings.ToLower(repo+" "+*f.tr), "distill")
	t0 := time.Now()
	lo := diffusion.LTX2LoadOptions{TokenizerJSON: *f.tok, Storage16: true, Sequential: !*f.keep, Transformer: *f.tr,
		KeepFP8: true, StreamSlots: *f.slots, NoAudio: *f.noAudio, Upsampler: *f.upsampler, Notes: os.Stderr}
	switch *f.encDev {
	case "auto":
		if device.IsCUDA(d) {
			if free, _, err := device.CUDAMemInfo(d.Ordinal()); err != nil || free < ltx2EncoderGPUFree {
				lo.EncoderDevice = device.CPU()
				fmt.Fprintln(os.Stderr, "text encoder on the CPU (less than 40 GiB free on the GPU; -encoder-device gpu overrides)")
			}
		}
	default:
		if lo.EncoderDevice, err = engine.PickDevice(*f.encDev); err != nil {
			return err
		}
	}
	if err := planLTX2Stream(repo, d, &lo, *f.stream, *f.width, *f.height, *f.frames, *f.separate, distilled); err != nil {
		return err
	}
	p, err := diffusion.LoadLTX2(repo, d, lo)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(t0).Seconds())
	o := diffusion.LTX2Options{Prompt: prompt, NegativePrompt: *f.neg, Width: *f.width, Height: *f.height,
		Frames: *f.frames, FPS: *f.fps, Steps: *f.steps, Seed: *f.seed, SeparateCFG: *f.separate,
		MaxSequenceLength: *f.maxSeq, DecodeAudio: !*f.noAudio}
	if *f.guidance != 0 {
		o.Guidance, o.AudioGuidance = float32(*f.guidance), float32(*f.audioGuidance)
		o.Modality, o.Rescale = float32(*f.modality), float32(*f.rescale)
	}
	if distilled {
		if *f.steps == 0 {
			o.Sigmas = diffusion.LTX2DistilledSigmas
		}
		if *f.guidance == 0 {
			o.Guidance, o.Modality = 1, 1
		}
		// The distilled checkpoint's scheduler has no shifting: its sigmas
		// run as given whichever pipeline's scheduler is loaded.
		o.NoShift = o.Sigmas != nil
		fmt.Fprintln(os.Stderr, "distilled: 8-step schedule, no guidance")
	}
	if *f.upscale {
		if *f.width%64 != 0 || *f.height%64 != 0 {
			return fmt.Errorf("-upscale: -width and -height must be multiples of 64 (the first stage runs at half size)")
		}
		fmt.Fprintf(os.Stderr, "two stages: %d x %d, 2x latent upsampler, %d refinement steps at %d x %d\n",
			*f.width/2, *f.height/2, len(diffusion.LTX2Stage2Sigmas), *f.width, *f.height)
		if !distilled {
			fmt.Fprintln(os.Stderr, "note: Lightricks refines with the distilled LoRA on the base model (not supported here yet); the distilled transformer (-transformer) refines as intended")
		}
	}
	nsteps := o.Steps
	if o.Sigmas != nil {
		nsteps = len(o.Sigmas)
	} else if nsteps == 0 {
		nsteps = 40
	}
	var tStep time.Time
	t1 := time.Now()
	stage := 0
	o.OnStep = func(i int, _, _ *tensor.Tensor) {
		now := time.Now()
		if stage == 2 {
			fmt.Fprintf(os.Stderr, "refine %d/%d  %.1f s\n", i+1, len(diffusion.LTX2Stage2Sigmas), now.Sub(tStep).Seconds())
			tStep = now
			return
		}
		if i == 0 {
			fmt.Fprintf(os.Stderr, "step 1/%d  %.1f s (with the prompt encoding and the DiT load)\n", nsteps, now.Sub(t1).Seconds())
		} else {
			fmt.Fprintf(os.Stderr, "step %d/%d  %.1f s\n", i+1, nsteps, now.Sub(tStep).Seconds())
		}
		tStep = now
	}
	if *f.img != "" {
		if o.Image, err = engine.LoadImage(*f.img); err != nil {
			return err
		}
		o.ImageCRF = *f.crf
		if o.ImageCRF < 0 {
			o.ImageCRF = 0
			if video.HaveFFmpeg() {
				o.ImageCRF = 33
			} else {
				fmt.Fprintln(os.Stderr, "ffmpeg not found: the image is not H.264 re-compressed (-image-crf)")
			}
		}
	}
	var res *diffusion.LTX2Result
	if *f.upscale {
		res, err = p.GenerateTwoStage(o, diffusion.LTX2TwoStage{
			Upsample: diffusion.LTX2UpsampleOptions{AdaIN: float32(*f.adain), ToneMap: float32(*f.toneMap)},
			OnStage: func(s int) {
				stage = s
				if s == 2 {
					tStep = time.Now()
					fmt.Fprintln(os.Stderr, "upsampled; refining at full size")
				}
			}})
	} else {
		res, err = p.Generate(o)
	}
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "decoded in %.1f s; generated in %.1f s\n", time.Since(tStep).Seconds(), time.Since(t1).Seconds())
	files, err := diffusion.SaveLTX2(path, res, *f.fps)
	if err != nil {
		return err
	}
	for _, fl := range files {
		abs, _ := filepath.Abs(fl)
		fmt.Fprintln(os.Stderr, "wrote", abs)
	}
	return nil
}

// ltx2EncoderGPUFree is the free GPU memory -encoder-device auto needs to
// put Gemma 3 12B there: its 27 GiB of BF16 weights, its working memory and
// headroom. On a 32 GB card (31 GiB free) it ran out of memory, so those
// encode on the CPU.
const ltx2EncoderGPUFree = 40 << 30

// ltx2DecodersGPU is what the video VAE (2.3 GB at BF16 on disk, held at
// F32), the audio VAE and the vocoder take on the GPU while the DiT runs:
// they load before the first step, after the plan measured free memory.
// ltx2Headroom is left for the allocator and cuBLAS. With 1 GiB and the
// decoders not counted, a 32 GB card ran out of memory at the first block.
const (
	ltx2DecodersGPU = 5 << 30
	ltx2Headroom    = 2 << 30
)

// planLTX2Stream sets lo's block streaming from -stream: off, a resident
// block count, or auto (CUDA: the blocks that fit next to one forward's
// activations stay resident, the rest stream).
func planLTX2Stream(repo string, d device.Device, lo *diffusion.LTX2LoadOptions, mode string, w, h, frames int, separate, distilled bool) error {
	lo.StreamBlocks, lo.ResidentBlocks = false, 0
	if mode == "off" {
		return nil
	}
	dir := lo.Transformer
	if dir == "" {
		dir = filepath.Join(repo, "transformer")
		if st, err := os.Stat(repo); err != nil || !st.IsDir() {
			p, err := hub.Download(repo, "main", "transformer/config.json")
			if err != nil {
				return err
			}
			dir = filepath.Dir(p)
		}
	}
	cfg, err := models.ReadLTX2Config(dir)
	if err != nil {
		return err
	}
	size, err := diffusion.LTX2Footprint(dir, cfg)
	if err != nil {
		return err
	}
	gb := func(b int64) float64 { return float64(b) / (1 << 30) }
	batch := 2
	if separate || distilled {
		batch = 1
	}
	act := diffusion.LTX2ActivationBytes(cfg, w, h, frames, batch)
	resident := cfg.NumLayers
	switch mode {
	case "auto":
		if !device.IsCUDA(d) {
			return nil
		}
		free, total, err := device.CUDAMemInfo(d.Ordinal())
		if err != nil {
			return nil
		}
		avail := int64(free) - act - size.Rest - int64(lo.StreamSlots+1)*size.PerBlock - ltx2DecodersGPU - ltx2Headroom
		resident = int(max(0, min(int64(cfg.NumLayers), avail/max(size.PerBlock, 1))))
		fmt.Fprintf(os.Stderr, "memory: %.1f of %.1f GiB free; the DiT is %.1f GiB (%d blocks of %.2f GiB), one forward's activations ~%.1f GiB\n",
			gb(int64(free)), gb(int64(total)), gb(size.Rest+int64(cfg.NumLayers)*size.PerBlock), cfg.NumLayers, gb(size.PerBlock), gb(act))
	default:
		n, err := strconv.Atoi(mode)
		if err != nil || n < 0 {
			return fmt.Errorf("-stream %q: auto, off or a resident block count", mode)
		}
		resident = min(n, cfg.NumLayers)
	}
	if resident >= cfg.NumLayers {
		return nil
	}
	lo.StreamBlocks, lo.ResidentBlocks = true, resident
	streamed := cfg.NumLayers - resident
	fmt.Fprintf(os.Stderr, "memory: streaming %d of %d blocks per forward (%d resident): %.1f GiB uploaded per forward\n",
		streamed, cfg.NumLayers, resident, gb(int64(streamed)*size.PerBlock))
	return nil
}

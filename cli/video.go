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

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

// cmdVideo generates a clip with a Wan pipeline (diffusers' WanPipeline
// layout): Wan2.1 text-to-video, Wan2.2-TI2V text-to-video or, with
// -image, image-to-video, and the two-expert Wan2.2 A14B (T2V, and I2V
// with -image); and writes it as .mp4 (through ffmpeg), .avi (MJPEG, pure
// Go) or .gif. Size, frame count, steps, guidance and frame rate default
// to the model's (model_index.json's expand_timesteps marks Wan2.2-TI2V,
// boundary_ratio the A14B experts).
func cmdVideo(args []string) error {
	if isViduS3Video(args) { // Vidu S3 Editing Mini: cli/video_vidu.go
		return cmdVideoViduS3(args)
	}
	if isLTX2Video(args) { // an LTX2Pipeline: cli/video_ltx2.go
		return cmdVideoLTX2(args)
	}
	if isMiniMaxH3Video(args) { // a MiniMax-H3 pipeline: cli/video_minimax.go
		return cmdVideoMiniMaxH3(args)
	}
	if isKandinsky6Video(args) { // a Kandinsky 6 pipeline: cli/video_kandinsky6.go
		return cmdVideoKandinsky6(args)
	}
	if isHV15Video(args) { // a HunyuanVideo 1.5 pipeline: cli/video_hunyuanvideo15.go
		return cmdVideoHV15(args)
	}
	if isPAN2Video(args) { // a PAN 2 pipeline: cli/video_pan2.go
		return cmdVideoPAN2(args)
	}
	if isHeliosVideo(args) { // a Helios pipeline: cli/video_helios.go
		return cmdVideoHelios(args)
	}
	if isSkyReelsVideo(args) { // SkyReels-V2: cli/video_skyreels.go
		return cmdVideoSkyReels(args)
	}
	if isCogVideoXVideo(args) { // a CogVideoX pipeline: cli/video_cogvideox.go
		return cmdVideoCogVideoX(args)
	}
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov (ffmpeg on PATH; else an .avi is written), .avi or .gif")
	neg := fs.String("negative", "", "negative prompt (classifier-free guidance)")
	img := fs.String("image", "", "first frame for image-to-video (Wan2.2-TI2V, Wan2.2-I2V-A14B; resized to -width x -height)")
	lastImg := fs.String("last-image", "", "last frame as well as -image (Wan2.2-I2V-A14B first + last frame; resized to -width x -height)")
	width := fs.Int("width", 0, "width in pixels, a multiple of 16 (Wan2.2: 32); default 832 (Wan2.1) or 1280 (Wan2.2-TI2V)")
	height := fs.Int("height", 0, "height in pixels, a multiple of 16 (Wan2.2: 32); default 480 or 704")
	frames := fs.Int("frames", 0, "frames, 1 + 4k; default 81 (Wan2.1: 5 s at 16 fps) or 121 (Wan2.2-TI2V: 5 s at 24 fps)")
	steps := fs.Int("steps", 0, "denoising steps (default the model's: 40 for A14B, 3 for FastWan (WanDMDPipeline, its only count), else 50)")
	guidance := fs.Float64("guidance", 0, "classifier-free guidance scale (<= 1: none); A14B: the high-noise expert's (default 4 T2V, 3.5 I2V; FastWan none; else 5)")
	guidance2 := fs.Float64("guidance2", 0, "A14B: the low-noise expert's guidance (default 3 T2V, 3.5 I2V; with -guidance alone: the same)")
	shift := fs.Float64("shift", 0, "flow shift of the scheduler (default the pipeline's scheduler config; the Wan repo uses 12 for T2V-A14B, 5 for I2V-A14B)")
	tr1 := fs.String("transformer", "", "folder replacing the pipeline's transformer/ (A14B: the high-noise expert), e.g. an FP8 folder from scripts/verify/make_wan_fp8_real.py")
	tr2 := fs.String("transformer2", "", "folder replacing the pipeline's transformer_2/ (A14B: the low-noise expert)")
	stream := fs.String("stream", "auto", "DiT blocks streamed per step: auto (CUDA: only when an expert and the activations do not fit), off, or N = blocks kept resident")
	slots := fs.Int("stream-slots", 2, "with streaming: blocks in flight (one running, the next uploading)")
	seed := fs.Uint64("seed", 0, "noise seed")
	fps := fs.Float64("fps", 0, "frames per second of the file (default the model's: Wan2.1 16, Wan2.2-TI2V 24)")
	bf16 := fs.Bool("bf16", false, "BF16 weights; on CUDA the DiT computes at BF16 on tensor cores, ~5x faster (L4, 832x480x17: 1.5 s a step vs 7.4 s), half as far from F32 as diffusers' BF16 (default: F32 weights and compute; always on for A14B)")
	nfp := nativeFPFlag(fs)
	vae := fs.String("vae", "auto", "VAE convolution precision: f32, bf16 (F32 accumulation; 2.2x faster on CUDA, clip mean |diff| 8e-4), or auto (bf16 on CUDA, else f32)")
	encDev := fs.String("encoder-device", "cpu", "UMT5 text encoder device (it is 22 GB at F32, 11 GB with -bf16)")
	keep := fs.Bool("keep-loaded", false, "hold the text encoder, DiT and VAE together (default: load the encoder and DiT in turn)")
	tok := fs.String("tokenizer", "", "tokenizer.json to use instead of the pipeline's tokenizer/")
	lightning := fs.Bool("lightning", false, "A14B: 4 steps without guidance with lightx2v's Wan2.2-Lightning LoRAs (Apache-2.0; T2V Seko-V1.1, I2V Seko-V1; downloaded, about 1.2 GB), Euler at shift 5")
	lora := fs.String("lora", "", "a Wan LoRA (.safetensors) for the transformer (A14B: the high-noise expert); merged into F32 weights, a side path with -bf16")
	lora2 := fs.String("lora2", "", "A14B: a LoRA for the low-noise expert (transformer_2)")
	loraScale := fs.Float64("lora-scale", 1, "strength of -lora / -lora2")
	eulerShift := fs.Float64("euler-shift", 0, "sample with flow-match Euler on Wan2.2-Lightning's schedule at this shift instead of the pipeline's UniPC (-lightning: 5)")
	separate := fs.Bool("separate-cfg", false, "run the conditional and unconditional DiT passes one after the other (default: one batch of two)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <org/repo or folder> <prompt>\n\nText-to-video with a WanPipeline: Wan-AI/Wan2.1-T2V-1.3B-Diffusers,\nWan-AI/Wan2.2-TI2V-5B-Diffusers (also image-to-video with -image),\nWan-AI/Wan2.2-T2V-A14B-Diffusers; image-to-video with\nWan-AI/Wan2.2-I2V-A14B-Diffusers -image <file>. FastWan in 3 steps\n(a WanDMDPipeline): FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers.\n\nflags:")
		fs.PrintDefaults()
	}
	if describing != nil { // every pipeline's flags, by variant
		return describeVariants(flagVariant{"wan", fs}, flagVariant{"ltx2", newLTX2Flags().fs}, flagVariant{"minimax-h3", newMiniMaxH3Flags().fs}, flagVariant{"kandinsky6", newKandinsky6Flags().fs}, flagVariant{"pan2", newPAN2Flags().fs}, flagVariant{"vidu-s3", newViduS3Flags().fs}, flagVariant{"helios", newHeliosFlags().fs}, flagVariant{"hunyuanvideo-1.5", newHV15Flags().fs}, flagVariant{"skyreels-v2", newSkyReelsFlags().fs})
	}
	if err := h3OnlyFlags(args); err != nil {
		return err
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 2 {
		fs.Usage()
		return errors.New("need a pipeline repo and a prompt")
	}
	repo, prompt := fs.Arg(0), fs.Arg(1)
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	useNativeFP(*nfp, d)
	ed, err := engine.PickDevice(*encDev)
	if err != nil {
		return err
	}
	conv16, err := vaeConv16(*vae, d)
	if err != nil {
		return err
	}
	path := playablePath(*out)
	t0 := time.Now()
	lo := diffusion.WanLoadOptions{TokenizerJSON: *tok, Storage16: *bf16, EncoderDevice: ed, Sequential: true, VAEConv16: conv16,
		Transformer: *tr1, Transformer2: *tr2, KeepFP8: true, StreamSlots: *slots, Notes: os.Stderr}
	// Load the tokenizer, VAE and scheduler first: the pipeline's kind
	// (A14B or not) decides the precision and the memory plan.
	p, err := diffusion.LoadWan(repo, d, lo)
	if err != nil {
		return err
	}
	a14b := p.Boundary > 0
	if a14b && !*bf16 {
		fmt.Fprintln(os.Stderr, "A14B: BF16 weights (an F32 expert would be 57 GB)")
		*bf16, lo.Storage16 = true, true
	}
	if *keep && !a14b {
		lo.Sequential = false
	} else if *keep {
		fmt.Fprintln(os.Stderr, "A14B: the experts load in turn (-keep-loaded is ignored)")
	}
	if *lightning {
		if !a14b {
			return fmt.Errorf("-lightning needs a Wan2.2 A14B pipeline (Wan-AI/Wan2.2-T2V-A14B-Diffusers or -I2V-)")
		}
		folder := "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1"
		if p.ImageConcat {
			folder = "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
		}
		if *lora, err = hub.Download("lightx2v/Wan2.2-Lightning", "main", folder+"/high_noise_model.safetensors"); err != nil {
			return err
		}
		if *lora2, err = hub.Download("lightx2v/Wan2.2-Lightning", "main", folder+"/low_noise_model.safetensors"); err != nil {
			return err
		}
		if *steps == 0 {
			*steps = 4
		}
		if *guidance == 0 && *guidance2 == 0 {
			*guidance, *guidance2 = 1, 1
		}
		if *eulerShift == 0 {
			*eulerShift = 5
		}
		fmt.Fprintf(os.Stderr, "lightning: %s, %d steps, Euler at shift %g, no guidance\n", folder, *steps, *eulerShift)
	}
	if *lora != "" {
		lo.LoRAs = []models.WanLoRA{{Path: *lora, Scale: float32(*loraScale)}}
	}
	if *lora2 != "" {
		if !a14b {
			return fmt.Errorf("-lora2 needs a two-expert A14B pipeline")
		}
		lo.LoRAs2 = []models.WanLoRA{{Path: *lora2, Scale: float32(*loraScale)}}
	}
	var first image.Image
	if *img != "" {
		if !p.ExpandTimesteps && !p.ImageConcat {
			return fmt.Errorf("-image needs an image-to-video pipeline (Wan-AI/Wan2.2-TI2V-5B-Diffusers or Wan-AI/Wan2.2-I2V-A14B-Diffusers)")
		}
		if first, err = engine.LoadImage(*img); err != nil {
			return err
		}
	} else if p.ImageConcat {
		return fmt.Errorf("%s is an image-to-video pipeline: pass -image", repo)
	}
	var lastFrame image.Image
	if *lastImg != "" {
		if !p.ImageConcat || first == nil {
			return fmt.Errorf("-last-image needs -image and an image-to-video A14B pipeline (Wan-AI/Wan2.2-I2V-A14B-Diffusers)")
		}
		if lastFrame, err = engine.LoadImage(*lastImg); err != nil {
			return err
		}
	}
	dw, dh := p.DefaultSize()
	if *width == 0 {
		*width = dw
	}
	if *height == 0 {
		*height = dh
	}
	if *frames == 0 {
		*frames = p.DefaultFrames()
	}
	if *fps == 0 {
		*fps = p.FPS()
	}
	if *shift > 0 {
		p.Scheduler.FlowShift = *shift
	}
	g1, g2 := float32(*guidance), float32(*guidance2)
	if g1 == 0 && g2 == 0 {
		g1, g2 = p.DefaultGuidance()
	}
	if g2 == 0 {
		g2 = g1
	}
	if err := planWanStream(p, d, &lo, *stream, *width, *height, *frames, *separate, g1 > 1 || g2 > 1); err != nil {
		return err
	}
	if err := p.SetLoadOptions(lo); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(t0).Seconds())
	if *steps == 0 {
		*steps = p.DefaultSteps()
	}
	var w video.Writer
	var tStep, tDecode time.Time
	n := 0
	t1 := time.Now()
	_, err = p.Generate(diffusion.WanOptions{Prompt: prompt, NegativePrompt: *neg, Image: first, LastImage: lastFrame, Width: *width, Height: *height,
		Frames: *frames, Steps: *steps, Guidance: float32(*guidance), Guidance2: float32(*guidance2), Seed: *seed, SeparateCFG: *separate,
		EulerShift: *eulerShift,
		OnStep: func(i int, _ *tensor.Tensor) {
			now := time.Now()
			if i == 0 {
				fmt.Fprintf(os.Stderr, "step 1/%d  %.1f s (with the prompt encoding)\n", *steps, now.Sub(t1).Seconds())
			} else {
				fmt.Fprintf(os.Stderr, "step %d/%d  %.1f s\n", i+1, *steps, now.Sub(tStep).Seconds())
			}
			tStep, tDecode = now, now
		},
		OnFrames: func(clip *tensor.Tensor) error {
			imgs, err := diffusion.WanFrames(clip)
			if err != nil {
				return err
			}
			if w == nil {
				b := imgs[0].Bounds()
				if w, err = video.Create(path, b.Dx(), b.Dy(), *fps); err != nil {
					return err
				}
			}
			for _, im := range imgs {
				if err := w.AddFrame(im); err != nil {
					return err
				}
			}
			n += len(imgs)
			fmt.Fprintf(os.Stderr, "\rdecoded %d/%d frames", n, *frames)
			return nil
		}})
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
	fmt.Fprintf(os.Stderr, "decoded in %.1f s; generated in %.1f s\n", time.Since(tDecode).Seconds(), time.Since(t1).Seconds())
	abs, _ := filepath.Abs(path)
	fmt.Fprintln(os.Stderr, "wrote", abs)
	return nil
}

// vaeConv16 is -vae: whether the Wan VAE's convolutions run at BF16 on d.
func vaeConv16(mode string, d device.Device) (bool, error) {
	switch strings.ToLower(mode) {
	case "auto":
		return device.IsCUDA(d), nil
	case "bf16":
		return true, nil
	case "f32":
		return false, nil
	}
	return false, fmt.Errorf("-vae %q: f32, bf16 or auto", mode)
}

// playablePath is path, or an .avi beside it when its container needs ffmpeg
// and there is none.
func playablePath(path string) string {
	if e := strings.ToLower(filepath.Ext(path)); (e == ".mp4" || e == ".mkv" || e == ".mov") && !video.HaveFFmpeg() {
		path = strings.TrimSuffix(path, filepath.Ext(path)) + ".avi"
		fmt.Fprintf(os.Stderr, "ffmpeg not found: writing %s instead\n", path)
	}
	return path
}

// planWanStream sets the block streaming of lo from -stream: off, a
// resident block count, or auto (on CUDA: the largest expert's blocks that
// fit next to the activations of one forward, streaming the rest), and
// prints the plan. guided: classifier-free guidance on, so a step is two
// passes (one batch of two, or two in turn with separate); without it
// (FastWan) a step is one pass of batch one.
func planWanStream(p *diffusion.Wan, d device.Device, lo *diffusion.WanLoadOptions, mode string, w, h, frames int, separate, guided bool) error {
	lo.StreamBlocks, lo.ResidentBlocks = false, 0
	if mode == "off" {
		return nil
	}
	dir := p.ExpertDir(1)
	cfg, err := models.ReadWanConfig(dir)
	if err != nil {
		return err
	}
	size, err := diffusion.WanExpertFootprint(dir, lo.Storage16, lo.KeepFP8)
	if err != nil {
		return err
	}
	if p.Boundary > 0 {
		if s2, err := diffusion.WanExpertFootprint(p.ExpertDir(2), lo.Storage16, lo.KeepFP8); err == nil && s2.Total() > size.Total() {
			size = s2
		}
	}
	gb := func(b int64) float64 { return float64(b) / (1 << 30) }
	batch := 2
	if separate || !guided {
		batch = 1
	}
	act := diffusion.WanActivationBytes(cfg, w, h, frames, batch)
	resident := size.Blocks
	switch mode {
	case "auto":
		if !device.IsCUDA(d) {
			return nil
		}
		free, total, err := device.CUDAMemInfo(d.Ordinal())
		if err != nil {
			return nil
		}
		resident = diffusion.WanResidentBlocks(size, int64(free), act, lo.StreamSlots)
		fmt.Fprintf(os.Stderr, "memory: %.1f of %.1f GiB free; an expert is %.1f GiB (%d blocks of %.2f GiB), one forward's activations ~%.1f GiB\n",
			gb(int64(free)), gb(int64(total)), gb(size.Total()), size.Blocks, gb(size.PerBlock), gb(act))
		if resident == size.Blocks {
			return nil
		}
		if resident == 0 && guided && !separate {
			fmt.Fprintln(os.Stderr, "memory: tight even streamed; -separate-cfg halves the activations")
		}
	default:
		n, err := strconv.Atoi(mode)
		if err != nil || n < 0 {
			return fmt.Errorf("-stream %q: auto, off or a resident block count", mode)
		}
		resident = min(n, size.Blocks)
	}
	if resident >= size.Blocks {
		return nil
	}
	lo.StreamBlocks, lo.ResidentBlocks = true, resident
	streamed := size.Blocks - resident
	if size.Wide > 0 {
		// F32 checkpoint blocks (the Wan-AI A14B Diffusers repos): narrowed to
		// 16 bits at every load, read from the mapped files each step (from
		// disk when the page cache cannot hold them). Cast them once into
		// host memory when it has room.
		cast := size.Wide * int64(streamed) / int64(size.Blocks)
		ram := int64(totalRAM())
		if ram > 0 && cast <= ram/2 {
			lo.HostCast = true
			fmt.Fprintf(os.Stderr, "memory: the streamed blocks are F32 in the checkpoint: narrowing them to BF16 once into %.1f GiB of host memory (of %.1f GiB) instead of re-reading %.1f GiB of F32 every step\n",
				gb(cast), gb(ram), gb(2*cast))
		} else {
			fmt.Fprintf(os.Stderr, "memory: the streamed blocks are F32 in the checkpoint and host memory (%.1f GiB) cannot hold a 16-bit copy (%.1f GiB): each step re-reads %.1f GiB of F32, likely from disk; use BF16 or FP8 expert folders (-transformer / -transformer2, scripts/verify/make_wan_fp8_real.py) for speed\n",
				gb(ram), gb(cast), gb(2*cast))
		}
	}
	per := gb(int64(streamed) * size.PerBlock)
	passes := 1.0
	if separate && guided {
		passes = 2
	}
	fmt.Fprintf(os.Stderr, "memory: streaming %d of %d blocks per forward (%d resident): %.1f GiB uploaded per step, ~%.1f s at 5.8 GB/s (PCIe 4.0 x8), overlapped with compute\n",
		streamed, size.Blocks, resident, per*passes, per*passes*(1<<30)/5.8e9)
	return nil
}

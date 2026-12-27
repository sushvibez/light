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

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

// ltx2FlagSet is `light video`'s flag set for LTX-2 pipelines.
type ltx2Flags struct {
	fs                                 *flag.FlagSet
	dev, out, neg, tr, stream, tok     *string
	encDev                             *string
	width, height, frames, steps       *int
	slots, maxSeq, crf                 *int
	img, upsampler, tUpsampler, stgBlk *string
	upscale, tUpscale                  *bool
	dfr, dfrNoTemporal                 *bool
	stg, audioSTG                      *float64
	adain, toneMap                     *float64
	fps, guidance, audioGuidance       *float64
	modality, rescale                  *float64
	motion, minSec, maxSec             *float64
	decSteps                           *int
	decTiles                           *string
	vaeDecoder                         *bool
	keyframes                          ltx2KeyframeFlags
	seed                               *uint64
	distilled, keep, noAudio, separate *bool
	batch                              *string
}

// ltx2KeyframeFlags collects -keyframe index:image[:strength] values.
type ltx2KeyframeFlags []string

func (k *ltx2KeyframeFlags) String() string     { return strings.Join(*k, " ") }
func (k *ltx2KeyframeFlags) Set(v string) error { *k = append(*k, v); return nil }

// parseLTX2Keyframe reads index:path[:strength] (the path may hold colons;
// a trailing number after the last one is the strength): an image, or a
// video (.mp4, .mov, .mkv, .webm, .avi, .gif: its frames at fps, through
// ffmpeg).
func parseLTX2Keyframe(v string, crf int, fps float64) (diffusion.LTX2Keyframe, error) {
	var kf diffusion.LTX2Keyframe
	i := strings.Index(v, ":")
	if i < 0 {
		return kf, fmt.Errorf("-keyframe %q: want index:image[:strength]", v)
	}
	idx, err := strconv.Atoi(v[:i])
	if err != nil {
		return kf, fmt.Errorf("-keyframe %q: latent frame index: %w", v, err)
	}
	path := v[i+1:]
	if j := strings.LastIndex(path, ":"); j > 1 { // not a drive letter
		if s, err := strconv.ParseFloat(path[j+1:], 32); err == nil {
			if s <= 0 || s > 1 {
				return kf, fmt.Errorf("-keyframe %q: strength in (0, 1]", v)
			}
			kf.Strength, path = float32(s), path[:j]
		}
	}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".mp4", ".mov", ".mkv", ".webm", ".avi", ".gif":
		if kf.Video, err = video.ReadFrames(path, fps, 0); err != nil {
			return kf, err
		}
		if len(kf.Video) == 0 {
			return kf, fmt.Errorf("-keyframe %q: no frames", v)
		}
	default:
		if kf.Image, err = engine.LoadImage(path); err != nil {
			return kf, err
		}
	}
	kf.Index, kf.CRF = idx, crf
	return kf, nil
}

// parseLTX2DecoderTiles reads -decoder-tiles: "" (nil), on (diffusers'
// defaults) or HxWxF/SHxSWxSF.
func parseLTX2DecoderTiles(v string) (*models.LTX2DecodeTiling, error) {
	switch v {
	case "", "off":
		return nil, nil
	case "on":
		return &models.LTX2DecodeTiling{}, nil
	}
	sz, st, ok := strings.Cut(v, "/")
	var n [6]int
	parse := func(s string, out []int) bool {
		f := strings.Split(s, "x")
		if len(f) != 3 {
			return false
		}
		for i, x := range f {
			k, err := strconv.Atoi(x)
			if err != nil || k <= 0 {
				return false
			}
			out[i] = k
		}
		return true
	}
	if !ok || !parse(sz, n[:3]) || !parse(st, n[3:]) {
		return nil, fmt.Errorf("-decoder-tiles %q: want on or HxWxF/SHxSWxSF (pixels, frames)", v)
	}
	return &models.LTX2DecodeTiling{Height: n[0], Width: n[1], Frames: n[2], StrideHeight: n[3], StrideWidth: n[4],
		StrideFrames: n[5]}, nil
}

func newLTX2Flags() *ltx2Flags {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	f := &ltx2Flags{fs: fs}
	f.dev = fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	f.out = fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov (ffmpeg on PATH: the soundtrack is muxed in; else an .avi), .avi or .gif; the soundtrack is also written as <name>.wav")
	f.neg = fs.String("negative", "", "negative prompt (classifier-free guidance)")
	f.img = fs.String("image", "", "first frame for image-to-video (resized to -width x -height)")
	fs.Var(&f.keyframes, "keyframe", "index:image-or-video[:strength], repeatable: the clip passes through the image, or the video's frames (read at -fps, trimmed to 1+8k), from that latent frame (0: the first frames, not with -image; -1: the last; frame (index-1)*8+1), strength 0-1 (default 1); with -upscale both stages take them")
	f.crf = fs.Int("image-crf", -1, "re-compress -image and -keyframe images as one H.264 frame at this CRF first, as LTX-2 trained (ffmpeg; -1: 18 for LTX-2.5, else 33, when ffmpeg is on PATH, else none; 0: none)")
	f.width = fs.Int("width", 768, "width in pixels, a multiple of 32")
	f.height = fs.Int("height", 512, "height in pixels, a multiple of 32")
	f.frames = fs.Int("frames", 0, "frames, 1 + 8k (0: LTX-2.5's duration head picks from the prompt; before 2.5, 121: 5 s at 24 fps)")
	f.fps = fs.Float64("fps", 24, "frame rate (the video positions are conditioned on -fps / -motion-speed)")
	f.motion = fs.Float64("motion-speed", 1, "motion speed against real time: the positions use -fps / this, the audio and playback stay at -fps (0.2: 5x slow motion, as the Slow-Motion LoRA)")
	f.minSec = fs.Float64("min-seconds", 1, "with -frames 0: the duration head's shortest clip")
	f.maxSec = fs.Float64("max-seconds", 20, "with -frames 0: the duration head's longest clip")
	f.vaeDecoder = fs.Bool("vae-decoder", false, "LTX-2.5: decode with the VAE's convolutional decoder instead of the diffusion decoder (diffusion_decoder/, 0.8 GB)")
	f.decSteps = fs.Int("decoder-steps", 0, "LTX-2.5's diffusion decoder steps (0: its config's, 1)")
	f.decTiles = fs.String("decoder-tiles", "", "LTX-2.5's diffusion decoder in overlapping tiles for long or large clips (less memory; diffusers' enable_tiling): on (768x768 px x 80 frames, starts 704 px and 56 frames apart), or HxWxF/SHxSWxSF in pixels and frames; empty: one pass")
	f.steps = fs.Int("steps", 0, "denoising steps (default 40; the distilled schedule has 8)")
	f.guidance = fs.Float64("guidance", 0, "classifier-free guidance scale (0: LTX-2's defaults: 3, audio 7, STG 1 at block 28 (LTX-2.3), modality 3, rescale 0.7; <= 1: none)")
	f.audioGuidance = fs.Float64("audio-guidance", 0, "audio CFG scale (with -guidance; 0: the same)")
	f.stg = fs.Float64("stg", 0, "spatio-temporal guidance scale (with -guidance; LTX-2.3's DiT only, a no-op for LTX-2's; 0: off)")
	f.audioSTG = fs.Float64("audio-stg", 0, "audio STG scale (with -guidance; 0: the same as -stg)")
	f.stgBlk = fs.String("stg-blocks", "28", "with -stg: the DiT blocks whose self-attention is perturbed, comma-separated")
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
	f.encDev = fs.String("encoder-device", "auto", "text encoder (Gemma 3 12B; LTX-2.5: Gemma 4 Unified) + connectors device (27 GB at BF16): auto (the GPU when 40 GiB is free, the encoder and its working memory; else cpu, so a 32 GB card uses the CPU), cpu or gpu")
	f.separate = fs.Bool("separate-cfg", false, "conditional and unconditional passes in turn (default: one batch of two)")
	f.upscale = fs.Bool("upscale", false, "two stages (LTX-2's recipe): generate at half -width x -height, 2x latent upsampler, then a 3-step refinement at full size (the distilled schedule's tail, no guidance)")
	f.upsampler = fs.String("upsampler", "", "with -upscale: latent upsampler folder (default: the pipeline's latent_upsampler/, ~1 GB)")
	f.tUpscale = fs.Bool("temporal-upscale", false, "two stages in time: generate (-frames - 1)/2 + 1 frames at half -fps, the 2x temporal latent upsampler, then the 3-step refinement at full -frames and -fps (-frames 1 + 16k)")
	f.tUpsampler = fs.String("temporal-upsampler", "", "with -temporal-upscale: temporal upsampler folder (default: the pipeline's temporal_latent_upsampler/; Lightricks/LTX-2's ltx-2-temporal-upscaler-x2 converted to diffusers)")
	f.dfr = fs.Bool("dfr", false, "LTX-2.5's DFR recipe (Diffusion Fidelity Rendering): keyframe slots on a canvas padded to 24/32-frame segments, a pass at half -width x -height, the 2x latent upsampler on the video and the slots, a 3-step pass at full size, then a temporal refine round (the temporal upsampler, tiles cut at the keyframes, ancestral Euler): (-frames - 1)*2 + 1 frames played at 2x -fps. Without the Pixel Spatial Upscaler IC-LoRA of Lightricks' recipe")
	f.dfrNoTemporal = fs.Bool("dfr-no-temporal", false, "with -dfr: stop after the full-size pass (no temporal round: -frames at -fps)")
	f.adain = fs.Float64("adain", 0, "with -upscale / -temporal-upscale: AdaIN of the upsampled latents toward the first stage's statistics (0: off)")
	f.toneMap = fs.Float64("tone-map", 0, "with -upscale / -temporal-upscale: tone-map compression of the upsampled latents, 0-1 (0: off)")
	f.batch = fs.String("batch", "", "make several clips with one model load: a JSON-lines file, one clip a line: prompt, o and optionally image, seed, frames, width, height, negative (left out: the flags' values); with -keep-loaded nothing reloads between clips")
	f.maxSeq = fs.Int("max-sequence-length", 1024, "text sequence length (a multiple of the connectors' 128 registers)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <LTX-2 repo or folder> <prompt>\n       light video -batch clips.jsonl [flags] <LTX-2 repo or folder>\n\nText-to-video with sound (image-to-video with -image), Lightricks/LTX-2\n(LTX2Pipeline) and LTX-2.3 (diffusers/LTX-2.3-Distilled-Diffusers):\n768 x 512 x 121 at 24 fps by default; the DiT at BF16 (FP8 folders kept\nat 8 bits), blocks streamed when it does not fit; distilled checkpoints\n(rootonchair/LTX-2-19b-distilled, its transformer as -transformer, LTX-2.3\nDistilled) run the 8-step distilled schedule. LTX-2.5 (Gemma 4 Unified\ntext encoder) picks the clip length from the prompt (-frames 0), decodes\nwith its diffusion decoder and takes -keyframe images and -motion-speed.\n\nflags:")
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
	one := ltx2Job{Out: *f.out, Image: *f.img, Negative: *f.neg, Seed: *f.seed, Frames: *f.frames, Width: *f.width, Height: *f.height}
	var jobs []ltx2Job
	switch {
	case *f.batch != "":
		if f.fs.NArg() != 1 {
			f.fs.Usage()
			return errors.New("with -batch: the pipeline repo only (the prompts are in the file)")
		}
		var err error
		if jobs, err = readLTX2Jobs(*f.batch, one); err != nil {
			return err
		}
	case f.fs.NArg() != 2:
		f.fs.Usage()
		return errors.New("need a pipeline repo and a prompt")
	default:
		one.Prompt = f.fs.Arg(1)
		jobs = []ltx2Job{one}
	}
	repo := f.fs.Arg(0)
	// The memory plan covers the largest clip.
	pw, ph, pf := 0, 0, 0
	auto := -1 // frames 0: the duration head's longest (LTX-2.5), else 121
	for _, j := range jobs {
		fr := j.Frames
		if fr == 0 {
			if auto < 0 {
				auto = 121
				if ltx2HasDurationHead(repo) {
					auto = max(int(*f.maxSec**f.fps)/8*8+1, 121)
				}
			}
			fr = auto
		}
		pw, ph, pf = max(pw, j.Width), max(ph, j.Height), max(pf, fr)
	}
	d, err := engine.PickDevice(*f.dev)
	if err != nil {
		return err
	}
	distilled := *f.distilled || strings.Contains(strings.ToLower(repo+" "+*f.tr), "distill")
	t0 := time.Now()
	if *f.upscale && *f.tUpscale {
		return errors.New("-upscale and -temporal-upscale: one at a time")
	}
	var stgBlocks []int
	for _, b := range strings.Split(*f.stgBlk, ",") {
		if b = strings.TrimSpace(b); b == "" {
			continue
		}
		n, err := strconv.Atoi(b)
		if err != nil || n < 0 {
			return fmt.Errorf("-stg-blocks %q: block indices, comma-separated", *f.stgBlk)
		}
		stgBlocks = append(stgBlocks, n)
	}
	lo := diffusion.LTX2LoadOptions{TokenizerJSON: *f.tok, Storage16: true, Sequential: !*f.keep, Transformer: *f.tr,
		KeepFP8: true, StreamSlots: *f.slots, NoAudio: *f.noAudio, Upsampler: *f.upsampler,
		TemporalUpsampler: *f.tUpsampler, VAEDecoder: *f.vaeDecoder, Notes: os.Stderr}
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
	if err := planLTX2Stream(repo, d, &lo, *f.stream, pw, ph, pf, *f.separate, distilled); err != nil {
		return err
	}
	decTiling, err := parseLTX2DecoderTiles(*f.decTiles)
	if err != nil {
		return err
	}
	p, err := diffusion.LoadLTX2(repo, d, lo)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(t0).Seconds())
	clip := func(j ltx2Job) error {
		o := diffusion.LTX2Options{Prompt: j.Prompt, NegativePrompt: j.Negative, Width: j.Width, Height: j.Height,
			Frames: j.Frames, FPS: *f.fps, Steps: *f.steps, Seed: j.Seed, SeparateCFG: *f.separate,
			MaxSequenceLength: *f.maxSeq, DecodeAudio: !*f.noAudio, STGBlocks: stgBlocks,
			MotionSpeed: *f.motion, MinSeconds: *f.minSec, MaxSeconds: *f.maxSec, DecoderSteps: *f.decSteps,
			DecoderTiling: decTiling}
		if *f.guidance != 0 {
			o.Guidance, o.AudioGuidance = float32(*f.guidance), float32(*f.audioGuidance)
			o.Modality, o.Rescale = float32(*f.modality), float32(*f.rescale)
			o.STG, o.AudioSTG = float32(*f.stg), float32(*f.audioSTG)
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
		if j.Frames == 0 && (*f.upscale || *f.tUpscale) {
			j.Frames, o.Frames = 121, 121 // two stages take a fixed length
		}
		if *f.upscale {
			if j.Width%64 != 0 || j.Height%64 != 0 {
				return fmt.Errorf("-upscale: -width and -height must be multiples of 64 (the first stage runs at half size)")
			}
			fmt.Fprintf(os.Stderr, "two stages: %d x %d, 2x latent upsampler, %d refinement steps at %d x %d\n",
				j.Width/2, j.Height/2, len(diffusion.LTX2Stage2Sigmas), j.Width, j.Height)
			if !distilled {
				fmt.Fprintln(os.Stderr, "note: Lightricks refines with the distilled LoRA on the base model (not supported here yet); the distilled transformer (-transformer) refines as intended")
			}
		}
		if *f.tUpscale {
			if (j.Frames-1)%16 != 0 {
				return fmt.Errorf("-temporal-upscale: -frames must be 1 + 16k (the first stage runs at half the frames)")
			}
			fmt.Fprintf(os.Stderr, "two stages: %d frames at %g fps, 2x temporal latent upsampler, %d refinement steps at %d frames, %g fps\n",
				(j.Frames-1)/2+1, *f.fps/2, len(diffusion.LTX2Stage2Sigmas), j.Frames, *f.fps)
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
		crf := *f.crf
		if crf < 0 && (j.Image != "" || len(f.keyframes) > 0) {
			crf = 0
			if video.HaveFFmpeg() {
				crf = p.DefaultImageCRF()
			} else {
				fmt.Fprintln(os.Stderr, "ffmpeg not found: the images are not H.264 re-compressed (-image-crf)")
			}
		}
		if j.Image != "" {
			if o.Image, err = engine.LoadImage(j.Image); err != nil {
				return err
			}
			o.ImageCRF = crf
		}
		for _, v := range f.keyframes {
			kf, err := parseLTX2Keyframe(v, crf, *f.fps)
			if err != nil {
				return err
			}
			o.Keyframes = append(o.Keyframes, kf)
		}
		var res *diffusion.LTX2Result
		playFPS := *f.fps
		if *f.dfr {
			if *f.upscale || *f.tUpscale {
				return errors.New("-dfr has its own stages: not with -upscale / -temporal-upscale")
			}
			if o.Image != nil {
				o.Keyframes = append([]diffusion.LTX2Keyframe{{Image: o.Image, Index: 0, Strength: 1, CRF: o.ImageCRF}}, o.Keyframes...)
			}
			if !*f.dfrNoTemporal {
				playFPS = 2 * *f.fps
			}
			fmt.Fprintf(os.Stderr, "DFR: %d x %d with keyframe slots, 2x latent upsampler, 3 steps at %d x %d", j.Width/2, j.Height/2, j.Width, j.Height)
			if !*f.dfrNoTemporal {
				fmt.Fprint(os.Stderr, ", a temporal refine round (2x frames)")
			}
			fmt.Fprintln(os.Stderr, "; without Lightricks' Pixel Spatial Upscaler IC-LoRA")
			names := []string{"", "half size", "full size", "temporal round", "decode"}
			res, err = p.GenerateDFRRecipe(diffusion.LTX2DFRRecipe{Prompt: j.Prompt, MaxSequenceLength: *f.maxSeq,
				Width: j.Width, Height: j.Height, Frames: j.Frames, FPS: *f.fps, Conditions: o.Keyframes, Seed: j.Seed,
				NoTemporal: *f.dfrNoTemporal, DecodeAudio: !*f.noAudio, DecoderSteps: *f.decSteps, DecoderTiling: decTiling,
				OnStage: func(s int) {
					fmt.Fprintf(os.Stderr, "stage %d (%s) at %.1f s\n", s, names[s], time.Since(t1).Seconds())
					tStep = time.Now()
				},
				OnStep: func(i int, _, _ []float32) {
					fmt.Fprintf(os.Stderr, "step %d  %.1f s\n", i+1, time.Since(tStep).Seconds())
					tStep = time.Now()
				}})
		} else if *f.upscale || *f.tUpscale {
			res, err = p.GenerateTwoStage(o, diffusion.LTX2TwoStage{Temporal: *f.tUpscale,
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
		files, err := diffusion.SaveLTX2(ltx2OutPath(j.Out), res, playFPS)
		if err != nil {
			return err
		}
		for _, fl := range files {
			abs, _ := filepath.Abs(fl)
			fmt.Fprintln(os.Stderr, "wrote", abs)
		}
		return nil
	}
	if *f.batch == "" {
		return clip(jobs[0])
	}
	for i, j := range jobs {
		fmt.Fprintf(os.Stderr, "== clip %d/%d: %s\n", i+1, len(jobs), j.Out)
		if err := clip(j); err != nil {
			return fmt.Errorf("clip %d (%s): %w", i+1, j.Out, err)
		}
	}
	fmt.Fprintf(os.Stderr, "%d clips in %.1f s\n", len(jobs), time.Since(t0).Seconds())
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
// ltx2HasDurationHead reports whether a pipeline folder or Hub repo ships
// LTX-2.5's duration head (duration_head/, named in model_index.json), so
// -frames 0 picks the length from the prompt rather than taking 121.
func ltx2HasDurationHead(repo string) bool {
	idx := filepath.Join(repo, "model_index.json")
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		if _, err := os.Stat(filepath.Join(repo, "duration_head", "config.json")); err == nil {
			return true
		}
	} else {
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
	var m map[string]json.RawMessage
	var v []any
	if json.Unmarshal(raw, &m) != nil || json.Unmarshal(m["duration_head"], &v) != nil {
		return false
	}
	return len(v) == 2 && v[0] != nil
}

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

// ltx2Job is one clip of a -batch file (or the command line's one clip).
type ltx2Job struct {
	Prompt   string `json:"prompt"`
	Out      string `json:"o"`
	Image    string `json:"image"`
	Negative string `json:"negative"`
	Seed     uint64 `json:"seed"`
	Frames   int    `json:"frames"`
	Width    int    `json:"width"`
	Height   int    `json:"height"`
}

// readLTX2Jobs reads a JSON-lines clip list; a field a line leaves out
// takes def's (the flags'), and a missing output is numbered after def's.
// Blank lines and lines starting with # are skipped.
func readLTX2Jobs(path string, def ltx2Job) ([]ltx2Job, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var jobs []ltx2Job
	outs := map[string]int{}
	for n, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		j := def
		j.Out = ""
		dec := json.NewDecoder(strings.NewReader(line))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&j); err != nil {
			return nil, fmt.Errorf("%s line %d: %w", path, n+1, err)
		}
		if strings.TrimSpace(j.Prompt) == "" {
			return nil, fmt.Errorf("%s line %d: no prompt", path, n+1)
		}
		if j.Out == "" {
			ext := filepath.Ext(def.Out)
			j.Out = fmt.Sprintf("%s_%03d%s", strings.TrimSuffix(def.Out, ext), len(jobs)+1, ext)
		}
		if k, dup := outs[j.Out]; dup {
			return nil, fmt.Errorf("%s line %d: output %s is also line %d's", path, n+1, j.Out, k)
		}
		outs[j.Out] = n + 1
		jobs = append(jobs, j)
	}
	if len(jobs) == 0 {
		return nil, fmt.Errorf("%s: no clips", path)
	}
	return jobs, nil
}

// ltx2OutPath falls back to an .avi (and a .wav) when an .mp4 / .mkv /
// .mov needs ffmpeg and there is none.
func ltx2OutPath(path string) string {
	if e := strings.ToLower(filepath.Ext(path)); (e == ".mp4" || e == ".mkv" || e == ".mov") && !video.HaveFFmpeg() {
		avi := strings.TrimSuffix(path, filepath.Ext(path)) + ".avi"
		fmt.Fprintf(os.Stderr, "ffmpeg not found: writing %s (and a .wav) instead\n", avi)
		return avi
	}
	return path
}

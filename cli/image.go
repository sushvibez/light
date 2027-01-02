package cli

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"runtime/pprof"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// cmdImage generates an image with a diffusers pipeline (FLUX.2, FLUX 3,
// Z-Image, FLUX.1, SD 1.5 / SDXL, Qwen-Image 2.1, Krea 2, Ming-Image) and writes it as a PNG.
// -image is a reference image for FLUX.2 / FLUX 3 editing and the init image
// (image-to-image, inpainting with -mask) for the others.
func cmdImage(args []string) error {
	fs := flag.NewFlagSet("image", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "image.png", "output PNG")
	fs.StringVar(out, "out", "image.png", "output PNG (the same as -o)")
	width := fs.Int("width", 0, "image width in pixels (default 1024, MiniMax-H3-Image, Ming-Image and Ideogram 4 2048, or the first reference image's)")
	height := fs.Int("height", 0, "image height in pixels (default 1024, MiniMax-H3-Image, Ming-Image and Ideogram 4 2048, or the first reference image's)")
	minArea := fs.Int("min-area", 0, "MiniMax-H3-Image: the fewest pixels generated (default 4194304, 2048x2048, which the model is made for); a smaller -width x -height is generated at this area and resized down")
	steps := fs.Int("steps", 0, "denoising steps (default: the pipeline's)")
	guidance := fs.Float64("guidance", 0, "classifier-free / distilled guidance (default: the pipeline's; Krea 2 and GLM-Image: below 0 turns it off; Ming-Image: off, above 1 turns it on; Ideogram 4: a constant g in g*cond + (1-g)*uncond in place of its 7, then 3 for the last three steps)")
	seed := fs.Uint64("seed", 0, "noise seed, the same for every pipeline (0 too) and every image of a session; a session without -seed draws a new random seed for each image and prints it")
	f32 := fs.Bool("f32", false, "keep F32 weights (default: 16-bit weight storage, F32 compute)")
	encDev := fs.String("encoder-device", "", "text encoder device for FLUX.1 / FLUX.2 / Z-Image / Qwen-Image 2.1 / Krea 2 / Ming-Image / GLM-Image (its image-token decoder too) (default: cpu with webgpu, which shares system memory; else -device)")
	mixed := fs.Bool("mixed16", false, "FLUX.1 / FLUX.2 / FLUX 3: BF16 tensor-core compute for the transformer (CUDA; needs 16-bit storage, i.e. not -f32), as diffusers runs it; Z-Image, Qwen-Image 2.1, Krea 2 and Ming-Image do this whenever weights are 16-bit")
	stream := fs.Bool("stream", false, "FLUX.1 / FLUX.2 / Krea 2 / MiniMax-H3-Image / Qwen-Image-Edit / Ideogram 4 / GLM-Image: keep the transformer blocks on the host and upload each per step (a 12B BF16 transformer on a 16 GB card). MiniMax-H3-Image does this by itself on CUDA for the blocks that do not fit; -stream makes it all of them")
	transformer := fs.String("transformer", "", "FLUX.1 / FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2 / MiniMax-H3-Image / Ming-Image / Qwen-Image-Edit / GLM-Image: load the transformer from this folder (config.json + safetensors; org/repo/folder downloads it from the Hub; FLUX.1, Qwen-Image 2.1, Krea 2 and Qwen-Image-Edit also a single .safetensors file, as org/repo/file.safetensors downloaded from the Hub: for Qwen-Image-Edit-2511, lightx2v/Qwen-Image-Edit-2511-Lightning/qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors, or its _lightning_4steps_v1.0 file with the Lightning LoRA merged in, run with -steps 4 -true-cfg 1 -shift 3 -no-shift-terminal; the pipeline repo gives the config) instead of the repo's, whose transformer weights are then not downloaded. An FP8 folder (scripts/verify/make_flux3_fp8_real.py, make_zimage_fp8_real.py, make_flux2_fp8_real.py, make_flux_fp8_real.py) stays at 8 bits, widened inside each matmul (half the memory of BF16), unless -f32")
	textEncoder := fs.String("text-encoder", "", "FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2 / MiniMax-H3-Image / Ming-Image: load the text encoder from this folder (config.json + safetensors; org/repo/folder downloads it from the Hub) instead of the repo's, whose text encoder weights are then not downloaded. An FP8 folder (scripts/verify/make_flux2_encoder_fp8_real.py) stays at 8 bits, widened inside each matmul (half the memory of BF16), unless -f32. A .gguf file (light convert -component text-encoder -gguf q8_0|q4_0, or a llama.cpp GGUF of the same Qwen3 / Mistral weights, Q4_K etc. included) stays in its block format: Q8_0 about half of BF16, Q4_0 about a quarter; org/repo/file.gguf downloads it (FLUX.2 klein-4B's and Z-Image's encoder is Qwen/Qwen3-4B, so Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf fits; klein-9B's is Qwen/Qwen3-8B)")
	keep := fs.Bool("keep-loaded", false, "FLUX.1 / FLUX.2 / FLUX 3 / Z-Image / Qwen-Image / Krea 2 / Ming-Image / GLM-Image: hold the text encoder and transformer together (default: load them in turn, halving peak memory; the interactive mode keeps them loaded unless -keep-loaded=false)")
	nfp := nativeFPFlag(fs)
	useFP8 := fs.Bool("fp8", false, "FLUX.1 / FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2 / MiniMax-H3-Image / Ming-Image / GLM-Image: use this pipeline's converted FP8 transformer and (not FLUX.1, GLM-Image) text encoder when `light convert` or an earlier conversion left them in the converted folders (`light convert -list`): half the 16-bit size on the card and on disk; -transformer / -text-encoder still win")
	hostCache := fs.Bool("host-cache", false, "FLUX.1 / FLUX.2 / FLUX 3 / Z-Image / Qwen-Image / Krea 2: hold the text encoder's and transformer's weights in host memory (pinned on CUDA) and move each to the device for its phase: the peak of loading in turn, but each swap is one fast upload (needs host memory for both; an interactive session switches to it by itself when both models do not fit the device)")
	streamEnc := fs.Bool("stream-encoder", false, "FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2: keep the transformer loaded and run the text encoder layer by layer, each layer uploaded right before it runs (from pinned host memory when it fits, else the mapped files): the device holds the transformer plus about two encoder layers. An interactive session picks this by itself when both models do not fit the device. Ming-Image: read its experts from the mapped files as they are used, which it does by itself unless they fit")
	textLayers := fs.String("text-layers", "", "FLUX.2 / FLUX 3: the text encoder hidden-state layers to condition on, comma-separated (default 9,18,27 for FLUX.2 klein, 10,20,30 for dev, 4,8,...,32 for FLUX 3); only the layers up to the deepest are loaded (Z-Image always reads the second-to-last layer and loads the layers up to it)")
	cpuprof := fs.String("cpuprofile", "", "write a CPU profile (pprof) of the run to this file")
	outRes := fs.Int("output-resolution", 0, "Qwen-Image 2.1: the side of the square whose area the reference images, and the default size, have (default 1024; less is faster and takes less memory)")
	strength := fs.Float64("strength", 0.6, "image-to-image: the fraction of the schedule that runs (1 = ignore the image)")
	garment := fs.String("garment", "", "FLUX.1 Fill with -pair-lora (OmniTry): the garment on a white canvas of the output size; -image is the person")
	pairLoRA := fs.String("pair-lora", "", "an OmniTry LoRA <file or org/repo/file> (a person and a garment adapter) for -garment")
	mask := fs.String("mask", "", "inpainting (SD 1.5 / SDXL, FLUX.1 Fill): mask image, white = repaint; needs -image. Strength defaults to the pipeline's (1; SDXL 0.9999)")
	var controls, controlNets stringList
	fs.Var(&controls, "control", "SD 1.5 / SDXL / FLUX.1 ControlNet: conditioning image (an edge / depth / pose map, preprocessed); repeatable, one per -controlnet")
	fs.Var(&controlNets, "controlnet", "SD 1.5 / SDXL: ControlNetModel repo (e.g. lllyasviel/sd-controlnet-canny); FLUX.1: FluxControlNetModel (InstantX/FLUX.1-dev-Controlnet-Canny); repeatable")
	controlScale := fs.Float64("control-scale", 1, "ControlNet conditioning scale")
	negative := fs.String("negative", "", "SD3 / SD3.5 / Krea 2: negative prompt for classifier-free guidance; FLUX.1 / Qwen-Image 2.1: for -true-cfg")
	trueCFG := fs.Float64("true-cfg", 0, "FLUX.1 / Qwen-Image 2.1 / Qwen-Image-Edit (default 4 there): true classifier-free guidance scale (above 1: a second transformer pass per step on -negative, which may be empty; twice the cost). XLabs' IP-Adapter recipe: 4")
	noTerminal := fs.Bool("no-shift-terminal", false, "Qwen-Image 2.1 / Qwen-Image-Edit: drop the scheduler's stretch of the last step to its shift_terminal, as 4- and 8-step LoRAs need (with -steps 4 or 8 and no -true-cfg; Qwen-Image-Edit also -true-cfg 1 -shift 3)")
	shift := fs.Float64("shift", 0, "Qwen-Image-Edit: one exponential time shift at every image size in place of the scheduler's size-dependent one; few-step LoRAs (lightx2v/Qwen-Image-Edit-2511-Lightning) are distilled at 3")
	skipLayers := fs.String("skip-layers", "", "SD3.5: skip-layer guidance over these transformer blocks, comma-separated (SD3.5 Medium's recipe: 7,8,9; scale 2.8 over steps 1-20%); MOSS-Image: the blocks its negative branch skips (default 22; none: plain guidance)")
	ipImage := fs.String("ip-image", "", "SD 1.5 / SDXL / FLUX.1: IP-Adapter image prompt (the generated image takes after it)")
	ipScale := fs.Float64("ip-scale", 0.6, "IP-Adapter strength (diffusers' set_ip_adapter_scale; FLUX.1 default 1)")
	ipAdapter := fs.String("ip-adapter", "", "IP-Adapter weights: a .safetensors file or org/repo/path/file.safetensors (default h94/IP-Adapter's ip-adapter_sd15 / ip-adapter_sdxl, FLUX.1: XLabs-AI/flux-ip-adapter-v2/ip_adapter.safetensors; plain adapters only, not Plus / FaceID)")
	ipEncoder := fs.String("ip-encoder", "", "the IP-Adapter's CLIP vision encoder: a folder or org/repo/path (default: the image_encoder folder beside the adapter; h94's models/image_encoder for the *_vit-h SDXL files; openai/clip-vit-large-patch14 for XLabs' FLUX.1 files)")
	rewrite := fs.String("rewrite", "", "expand each prompt with this chat model first (a `light list` name, Hub repo or folder; e.g. Qwen/Qwen3-1.7B), with the pipeline's official rewriter instruction (FLUX.2 upsampling, Qwen-Image polishing, Z-Image's enhancer; a generic one elsewhere), greedily; the rewrite is printed. Sessions: /rewrite on|off|MODEL")
	rewriteDev := fs.String("rewrite-device", "", "the -rewrite chat model's device (default: as light run: CUDA when present, else cpu)")
	batch := fs.String("batch", "", "make an image for every row of this CSV file with one model load (give the repo only). With a header row, the columns o (the image's file), seed, width, height, steps, guidance, image, mask and strength set those (left out or empty: the flags' values) and every other column is a part of the prompt: the parts are joined in column order with -batch-sep, so `subject,style,lighting` columns make one prompt. Without a header row all columns are parts of the prompt. Images without an o are numbered from -o: image_001.png, ... The image column is the row's -image files, several separated by ; (a reference image, or the init image, as -image is for the pipeline), mask its -mask and strength its -strength (FLUX.2 and Qwen-Image 2.1: the image is then the init image); files are relative to the working directory, and every row is checked against the pipeline before it loads")
	batchSep := fs.String("batch-sep", ", ", "with -batch: what joins a row's prompt columns")
	rewriteKeep := fs.Bool("rewrite-keep", false, "keep the -rewrite chat model loaded between prompts (default: loaded for each rewrite and freed before the text encoder runs)")
	noT5 := fs.Bool("no-t5", false, "SD3 / SD3.5: run without the T5-XXL text encoder (zeros instead; saves ~9.5 GB of weights and their download, at some prompt adherence)")
	var refs, loraSpecs stringList
	fs.Var(&loraSpecs, "lora", "FLUX.1 / FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2: LoRA adapter for the transformer, <file.safetensors or Hub org/repo[/file]>[:strength] (default strength 1; repeatable, they add up). Reads diffusers / PEFT, ai-toolkit / ComfyUI and kohya files; applied as a side path next to each adapted layer, whatever the weight format (16-bit, FP8, streamed). A session adds and removes them with /lora and /nolora, without reloading")
	fs.Var(&refs, "image", "FLUX.2 / FLUX 3 / Qwen-Image 2.1 / MiniMax-H3-Image / Qwen-Image-Edit / GLM-Image: reference image for editing (repeatable; Qwen-Image-Edit: 1 to 3, \"picture 1\" ... in the prompt; FLUX.2 and Qwen-Image 2.1 with an explicit -strength: the init image instead); the other pipelines: init image for image-to-image. The output size defaults to the (first) image's (MiniMax-H3-Image: its shape, at about 2048x2048 pixels; Qwen-Image 2.1: the last one's shape, at about -output-resolution squared). A session changes it with /image last (the previous output), /image FILE and /noimage")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light image [flags] <org/repo> [prompt]\n       light image -batch prompts.csv [flags] <org/repo>\n\nWithout a prompt, loads the pipeline once and reads prompts from stdin (an interactive session; /help lists its commands), or from the rows of a CSV file with -batch.\n\nPipelines: Flux2KleinPipeline (FLUX.2 klein) and Flux2Pipeline (FLUX.2 [dev]), text-to-image and editing; ZImagePipeline (Z-Image / Turbo), FluxPipeline (FLUX.1) and FluxFillPipeline (FLUX.1 Fill: -image + -mask), StableDiffusionPipeline (SD 1.5) and StableDiffusionXLPipeline (SDXL), DDIM, with their inpainting checkpoints (-mask) and ControlNets (-controlnet / -control), QwenImage21Pipeline (Qwen-Image 2.1, RGBA; Qwen Research License, non-commercial), FLUX 3 Image Klein (modular; give a full scene caption), StableDiffusion3Pipeline (SD3 Medium, SD3.5 Large / Large Turbo / Medium; Stability AI Community License), Krea2Pipeline (Krea-2-Turbo, Krea-2-Raw; Krea 2 Community License), MiniMaxH3ImagePipeline (MiniMax-H3-Image, 6 steps; its license excludes the EU, UK, South Korea and the US), Ming-Image-0.2-Design (text to image, RGBA, 12 steps; the prompt may be the name of a text or JSON file), GlmImagePipeline (zai-org/GLM-Image, MIT: text to image, and editing with any number of -image files; put a text to draw in quotes; 50 steps; a 9B decoder, then a 7B transformer, loaded in turn), MOSSImagePipeline (OpenMOSS-Team/MOSS-Image-SFT and -Base, Apache 2.0: text to image, 50 steps at 1024x1024, guidance 3 against the empty prompt with block 22 skipped, -skip-layers to change that, none for plain guidance; a seed gives the release's noise), Ideogram4Pipeline (ideogram-ai/ideogram-4-fp8, gated; Ideogram non-commercial licence; text to image, 48 steps at 2048x2048 with two 9.3B transformers, so -stream on 16 GB cards), PixelGen (pixel space, no VAE, Apache 2.0: BiliSakura/PixelGen-diffusers/PixelGen-XL-16-256 takes an ImageNet class id or name as the prompt, 256 x 256; .../PixelGen-XXL-16-512-t2i takes text, 512 x 512), QwenImageEditPlusPipeline (Qwen-Image-Edit-2509 / 2511, Apache 2.0: 1 to 3 -image files and an instruction; QwenImageEditPipeline, the first Qwen-Image-Edit: one -image; true CFG 4 by default; a 20B transformer, so -stream on cards under about 48 GB; lightx2v/Qwen-Image-Edit-2511-Lightning's 4-step LoRA, about 10 times faster: -lora lightx2v/Qwen-Image-Edit-2511-Lightning/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors -steps 4 -true-cfg 1 -shift 3 -no-shift-terminal).\n\nEditing: -image + -strength is image-to-image (SDEdit) everywhere but FLUX.2 / FLUX 3 / Qwen-Image 2.1 / MiniMax-H3-Image / GLM-Image, where -image alone is a reference image; -image + -mask inpaints.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		fs.Usage()
		return errors.New("need a pipeline repo")
	}
	repo, prompt := fs.Arg(0), fs.Arg(1)
	if fs.NArg() > 2 {
		// An unquoted prompt arrives as several words: keep all of them
		// (flags after the repo are not parsed, so say so if one is there).
		for _, a := range fs.Args()[2:] {
			if strings.HasPrefix(a, "-") {
				return fmt.Errorf("%q after the prompt: put flags before %s", a, repo)
			}
		}
		prompt = strings.Join(fs.Args()[1:], " ")
	}
	interactive := fs.NArg() == 1
	var rows []batchRow
	if *batch != "" {
		if !interactive {
			return errors.New("with -batch: the pipeline repo only (the prompts are in the file)")
		}
		if diffusion.IsPixelGen(repo) || diffusion.IsTwinFlow(repo) || diffusion.IsHiDreamO1(repo) {
			return fmt.Errorf("%s: -batch is not available for this pipeline", repo)
		}
		var err error
		var parts []string
		if rows, parts, err = readBatchCSV(*batch, *batchSep); err != nil {
			return fmt.Errorf("-batch: %w", err)
		}
		if len(parts) > 1 {
			fmt.Fprintf(os.Stderr, "-batch: %d rows; the prompt is the columns %s joined with %q\n", len(rows), strings.Join(parts, " + "), *batchSep)
		}
	}
	strengthSet, keepSet, seedSet, ipScaleSet := false, false, false, false
	fs.Visit(func(f *flag.Flag) {
		strengthSet = strengthSet || f.Name == "strength"
		keepSet = keepSet || f.Name == "keep-loaded"
		seedSet = seedSet || f.Name == "seed"
		ipScaleSet = ipScaleSet || f.Name == "ip-scale"
	})
	// One-shot runs load the text encoder and transformer in turn (peak
	// memory: the larger); a session keeps both resident so only the first
	// image pays the loads, unless -keep-loaded=false.
	seq := !*keep
	if interactive && !keepSet {
		seq = false
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	useNativeFP(*nfp, d)
	if diffusion.IsPixelGen(repo) {
		return runPixelGen(repo, prompt, *negative, d, *out, *steps, *guidance, *seed, !*f32)
	}
	if diffusion.IsTwinFlow(repo) {
		return runTwinFlow(repo, prompt, d, *out, *width, *height, *steps, *seed, !*f32, *stream)
	}
	if diffusion.IsHiDreamO1(repo) {
		guide := -1.0
		if *guidance != 0 {
			guide = *guidance
		}
		return runHiDreamO1(repo, prompt, refs, d, *out, *width, *height, *steps, guide, *shift, *seed, *f32)
	}
	if diffusion.IsBitDance(repo) {
		return runBitDance(repo, prompt, d, *out, *width, *height, *steps, *guidance, *seed, *f32)
	}
	if diffusion.IsNextStep(repo) {
		return runNextStep(repo, prompt, *negative, refs, d, *out, *width, *height, *steps, *guidance, *shift, *seed, *f32)
	}
	if diffusion.IsEmu35(repo) {
		return runEmu35(repo, prompt, refs, d, *out, *width, *height, *guidance, *seed, *f32)
	}
	// How the two-model pipelines hold their text encoder and transformer.
	plan := memPlan{start: diffusion.Resident, msg: os.Stderr, swap: d.Kind() == device.KindCUDA,
		auto: interactive && !keepSet && !*hostCache && !*streamEnc}
	switch {
	case *streamEnc:
		plan.start = diffusion.StreamedEncoder
	case *hostCache:
		plan.start = diffusion.HostCached
	case seq:
		plan.start = diffusion.SequentialLoad
	}
	var pipe residencyPipe // the loaded two-model pipeline, if any

	s16 := !*f32 // 16-bit weight storage, widened inside matmul_w16 (CPU, WebGPU, CUDA)
	// -transformer: a component override; FP8 checkpoints (there or in the
	// repo) stay at 8 bits unless -f32 asked for F32 weights.
	var comp map[string]string
	if *transformer != "" {
		if _, err := os.Stat(*transformer); err != nil && strings.HasSuffix(*transformer, ".safetensors") && !filepath.IsAbs(*transformer) {
			// org/repo/file.safetensors on the Hub
			if parts := strings.SplitN(*transformer, "/", 3); len(parts) == 3 {
				path, derr := hub.Download(parts[0]+"/"+parts[1], "main", parts[2])
				if derr != nil {
					return fmt.Errorf("-transformer: no such file, and from the Hub: %w", derr)
				}
				*transformer = path
			}
		}
		var err error
		if *transformer, err = resolveFolder(*transformer); err != nil {
			return fmt.Errorf("-transformer: %w", err)
		}
		comp = map[string]string{"transformer": *transformer}
	}
	if *textEncoder != "" {
		if _, err := os.Stat(*textEncoder); err != nil && models.IsGGUF(*textEncoder) && strings.Count(*textEncoder, "/") == 2 {
			// org/repo/file.gguf on the Hub (e.g. Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf)
			parts := strings.SplitN(*textEncoder, "/", 3)
			if path, derr := hub.Download(parts[0]+"/"+parts[1], "main", parts[2]); derr == nil {
				*textEncoder = path
			}
		}
		var err error
		if *textEncoder, err = resolveFolder(*textEncoder); err != nil {
			return fmt.Errorf("-text-encoder: %w", err)
		}
		if comp == nil {
			comp = map[string]string{}
		}
		comp["text_encoder"] = *textEncoder
	}
	fp8 := !*f32
	var mi struct {
		Class string `json:"_class_name"`
	}
	idx, err := hub.Download(repo, "main", "model_index.json")
	if err != nil {
		// Modular pipelines (FLUX 3) have modular_model_index.json instead.
		if _, merr := hub.Download(repo, "main", "modular_model_index.json"); merr != nil {
			if diffusion.IsMingImage(repo) { // no index file at all
				mi.Class = diffusion.MingImageClass
			} else if hint := notAPipelineHint(repo); hint != "" {
				return errors.New(hint)
			} else {
				return err
			}
		} else {
			mi.Class = "Flux3ModularPipeline"
		}
	} else {
		raw, err := os.ReadFile(idx)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(raw, &mi); err != nil {
			return err
		}
		if mi.Class == "QwenImageEditPipeline" { // the first Qwen-Image-Edit: the same flags (one image); LoadQwenImageEdit tells them apart
			mi.Class = "QwenImageEditPlusPipeline"
		}
	}
	// -fp8: fill the component overrides from the converted folders.
	if *useFP8 {
		if *f32 {
			return errors.New("-fp8 with -f32: FP8 weights are an alternative to F32 storage, pick one")
		}
		found := convert.Find(nil)
		pick := func(component string, dst *string) {
			if *dst != "" {
				return
			}
			f, how, ok := convert.Match(repo, component, found)
			if !ok {
				fmt.Fprintf(os.Stderr, "-fp8: no converted %s for %s (light convert -component %s %s makes one)\n",
					strings.ReplaceAll(component, "_", " "), repo, strings.ReplaceAll(component, "_", "-"), repo)
				return
			}
			fmt.Fprintf(os.Stderr, "-fp8: %s from %s (matched by %s)\n", strings.ReplaceAll(component, "_", " "), f.Path, how)
			*dst = f.Path
			if comp == nil {
				comp = map[string]string{}
			}
			comp[component] = f.Path
		}
		switch mi.Class {
		case "Flux2KleinPipeline", "Flux2Pipeline", "ZImagePipeline", "Flux3ModularPipeline", "QwenImage21Pipeline", "Krea2Pipeline", diffusion.MiniMaxH3ImageClass, diffusion.MingImageClass:
			pick(convert.Transformer, transformer)
			pick(convert.TextEncoder, textEncoder)
		case "FluxPipeline", "FluxFillPipeline", diffusion.GLMImageClass:
			pick(convert.Transformer, transformer)
		default:
			return fmt.Errorf("-fp8: not supported for %s (FLUX.1 / FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2 / MiniMax-H3-Image / Ming-Image / GLM-Image only)", mi.Class)
		}
	}
	// The -image files: FLUX.2 / FLUX 3 reference images, the others' init
	// image (a session's /image replaces them).
	var imgs []image.Image
	for _, r := range refs {
		im, err := engine.LoadImageUpright(r)
		if err != nil {
			return err
		}
		imgs = append(imgs, im)
	}
	// The batch rows' images, masks and strengths, before anything loads.
	if rows != nil {
		if err := checkBatchImages(mi.Class, rows, len(imgs), strengthSet); err != nil {
			return fmt.Errorf("-batch %s: %w", *batch, err)
		}
	}
	// oneImage checks the single-image pipelines' -image count.
	oneImage := func() error {
		if len(imgs) > 1 {
			return fmt.Errorf("%s: one -image (the init image) at most", repo)
		}
		return nil
	}
	// The init image's strength (a mask's pipeline default unless -strength).
	initStrength := *strength
	var caps imageCaps
	if *cpuprof != "" {
		f, err := os.Create(*cpuprof)
		if err != nil {
			return err
		}
		defer f.Close()
		if err := pprof.StartCPUProfile(f); err != nil {
			return err
		}
		defer pprof.StopCPUProfile()
	}
	ed := d
	switch {
	case *encDev != "":
		if ed, err = engine.PickDevice(*encDev); err != nil {
			return err
		}
	case d.Kind() == device.KindWebGPU:
		ed = device.CPU()
	}
	loras, err := parseLoRAs(loraSpecs)
	if err != nil {
		return err
	}
	switch mi.Class {
	case "Flux2KleinPipeline", "Flux2Pipeline", "FluxPipeline", "FluxFillPipeline", "ZImagePipeline", "Flux3ModularPipeline", "QwenImage21Pipeline", "Krea2Pipeline", "QwenImageEditPlusPipeline":
	default:
		if len(loras) > 0 {
			return fmt.Errorf("-lora: not supported for %s (FLUX.1, FLUX.2, FLUX 3, Z-Image, Qwen-Image 2.1, Qwen-Image-Edit and Krea 2 only)", mi.Class)
		}
	}
	if *ipImage != "" && (!strings.HasPrefix(mi.Class, "StableDiffusion") || mi.Class == "StableDiffusion3Pipeline") && mi.Class != "FluxPipeline" {
		return fmt.Errorf("-ip-image: SD 1.5 / SDXL / FLUX.1 only for now (not %s)", mi.Class)
	}
	if *trueCFG > 1 && mi.Class != "FluxPipeline" && mi.Class != "QwenImage21Pipeline" && mi.Class != "QwenImageEditPlusPipeline" {
		return fmt.Errorf("-true-cfg: FLUX.1, Qwen-Image 2.1 and Qwen-Image-Edit only (not %s)", mi.Class)
	}
	if *outRes != 0 && mi.Class != "QwenImage21Pipeline" {
		return fmt.Errorf("-output-resolution: Qwen-Image 2.1 only (not %s)", mi.Class)
	}
	if *noTerminal && mi.Class != "QwenImage21Pipeline" && mi.Class != "QwenImageEditPlusPipeline" {
		return fmt.Errorf("-no-shift-terminal: Qwen-Image 2.1 and Qwen-Image-Edit only (not %s)", mi.Class)
	}
	if *shift != 0 && (mi.Class != "QwenImageEditPlusPipeline" || *shift < 0) {
		return fmt.Errorf("-shift: a positive shift, for Qwen-Image-Edit only (not %s)", mi.Class)
	}
	switch mi.Class {
	case "Flux2KleinPipeline", "Flux2Pipeline", "ZImagePipeline", "FluxPipeline", "FluxFillPipeline", "Flux3ModularPipeline", "QwenImage21Pipeline", "QwenImageEditPlusPipeline", "Krea2Pipeline", diffusion.MiniMaxH3ImageClass, diffusion.MingImageClass, diffusion.GLMImageClass:
	default:
		if *transformer != "" {
			return fmt.Errorf("-transformer: not supported for %s (FLUX.1 / FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2 / MiniMax-H3-Image / Ming-Image / Qwen-Image-Edit / GLM-Image only)", mi.Class)
		}
	}
	var layers []int
	switch mi.Class {
	case "Flux2KleinPipeline", "Flux2Pipeline", "Flux3ModularPipeline":
		if *textLayers != "" {
			for _, f := range strings.Split(*textLayers, ",") {
				n, err := strconv.Atoi(strings.TrimSpace(f))
				if err != nil || n < 0 {
					return fmt.Errorf("-text-layers %q: want comma-separated layer numbers", *textLayers)
				}
				layers = append(layers, n)
			}
		}
	case "ZImagePipeline":
		if *textLayers != "" {
			return fmt.Errorf("-text-layers: FLUX.2 / FLUX 3 only (Z-Image conditions on the second-to-last layer)")
		}
	case "Krea2Pipeline":
		if *textLayers != "" {
			return fmt.Errorf("-text-layers: FLUX.2 / FLUX 3 only (Krea 2 reads the layers its model_index.json names)")
		}
	case "QwenImage21Pipeline":
		if *textLayers != "" {
			return fmt.Errorf("-text-layers: FLUX.2 / FLUX 3 only (Qwen-Image 2.1 reads the last layer)")
		}
	case "QwenImageEditPlusPipeline":
		if *textLayers != "" {
			return fmt.Errorf("-text-layers: FLUX.2 / FLUX 3 only (Qwen-Image-Edit reads the last layer)")
		}
	case diffusion.MiniMaxH3ImageClass:
		if *textLayers != "" {
			return fmt.Errorf("-text-layers: FLUX.2 / FLUX 3 only (MiniMax-H3-Image reads layer 50)")
		}
	case diffusion.MingImageClass:
		if *textLayers != "" {
			return fmt.Errorf("-text-layers: FLUX.2 / FLUX 3 only (Ming-Image's projections are made for layers 5, 12 and 20)")
		}
	default:
		if *streamEnc || *textLayers != "" {
			return fmt.Errorf("-stream-encoder / -text-layers: FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2 only")
		}
	}
	switch mi.Class {
	case "Flux2KleinPipeline", "Flux2Pipeline", "ZImagePipeline", "Flux3ModularPipeline", "QwenImage21Pipeline", "QwenImageEditPlusPipeline", "Krea2Pipeline", diffusion.MiniMaxH3ImageClass, diffusion.MingImageClass:
	default:
		if *textEncoder != "" {
			return fmt.Errorf("-text-encoder: not supported for %s (FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2 only: their text encoders are Qwen3 / Mistral decoders)", mi.Class)
		}
	}
	// Each branch loads its pipeline once and sets gen, which makes one
	// image: the one-shot run calls it once, the interactive mode per prompt.
	// The editing inputs (-image, -mask, -control, LoRAs) are read here, so
	// they apply to every prompt of a session.
	t0 := time.Now()
	msg := imageMsg // the session's messages
	if msg == nil {
		msg = os.Stderr
	}
	var gen imageGen
	usesGuidance := true
	// What stays resident between images (the interactive mode's banner).
	tf := "BF16"
	switch {
	case *f32:
		tf = "F32"
	case *transformer != "" && folderHasFP8(*transformer):
		tf = "FP8"
	}
	te := devName(ed)
	if !*f32 && *textEncoder != "" && folderHasFP8(*textEncoder) {
		te += ", FP8"
	}
	if models.IsGGUF(*textEncoder) {
		te += ", GGUF"
	}
	if *stream {
		tf += ", blocks streamed from the host"
	}
	resident := fmt.Sprintf("keeping text encoder (%s) + transformer (%s, %s) loaded", te, devName(d), tf)
	if seq {
		resident = "loading the text encoder and transformer in turn for each prompt (-keep-loaded=false): every image pays the loads"
	}
	if (*garment != "" || *pairLoRA != "") && mi.Class != "FluxFillPipeline" {
		return fmt.Errorf("%s: -garment / -pair-lora are for FLUX.1 Fill (OmniTry)", repo)
	}
	switch mi.Class {
	case "Flux2KleinPipeline", "Flux2Pipeline":
		// -strength: -image is the init image (SDEdit), not a reference (a
		// session may set the image later with /image).
		if strengthSet && len(imgs) != 1 && !(interactive && len(imgs) == 0) {
			return fmt.Errorf("%s: -strength takes one -image (the init image)", repo)
		}
		o := diffusion.Flux2LoadOptions{Storage16: s16, EncoderDevice: ed, Mixed16: *mixed && s16, StreamBlocks: *stream,
			KeepFP8: fp8, Components: comp, Loras: loras, Layers: layers}
		if !*stream && ed.SameAs(d) {
			plan.pick(d, func() (diffusion.PipelineSizes, error) { return diffusion.Flux2Footprint(repo, o) })
		}
		p, err := loadTwoModel(plan, func(inTurn bool) (*diffusion.Flux2, error) {
			o := o
			o.Sequential, o.StreamEncoder = inTurn, !inTurn && plan.start == diffusion.StreamedEncoder
			return diffusion.LoadFlux2(repo, d, o)
		})
		if err != nil {
			return loadErr(err, interactive)
		}
		if interactive {
			p.Notes = msg // "reusing prompt embeddings"
		}
		pipe = p
		caps = imageCaps{refs: true, init: true, setLoras: p.SetLoras}
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			o := diffusion.Flux2Options{OnStep: onStep, Prompt: r.prompt, Width: r.width, Height: r.height,
				Steps: r.steps, Guidance: float32(r.guidance), Seed: r.seed, Images: r.images}
			if r.initMode {
				if len(r.images) > 1 {
					return diffusion.Image{}, errors.New("image-to-image (a strength) takes one image (the init image)")
				}
				o.Images, o.Img2Img = nil, r.img2img()
			}
			res, err := p.Generate(o)
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case "ZImagePipeline":
		if err := oneImage(); err != nil {
			return err
		}
		o := diffusion.ZImageLoadOptions{Storage16: s16, EncoderDevice: ed, KeepFP8: fp8, Components: comp, Loras: loras}
		if ed.SameAs(d) {
			plan.pick(d, func() (diffusion.PipelineSizes, error) { return diffusion.ZImageFootprint(repo, o) })
		}
		p, err := loadTwoModel(plan, func(inTurn bool) (*diffusion.ZImage, error) {
			o := o
			o.Sequential, o.StreamEncoder = inTurn, !inTurn && plan.start == diffusion.StreamedEncoder
			return diffusion.LoadZImage(repo, d, o)
		})
		if err != nil {
			return loadErr(err, interactive)
		}
		if interactive {
			p.Notes = msg // "reusing prompt embeddings"
		}
		pipe = p
		caps = imageCaps{init: true, setLoras: p.SetLoras}
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			res, err := p.Generate(diffusion.ZImageOptions{OnStep: onStep, Prompt: r.prompt, Width: r.width, Height: r.height,
				Steps: r.steps, Guidance: float32(r.guidance), Seed: r.seed, Img2Img: r.img2img()})
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case "FluxPipeline", "FluxFillPipeline":
		if err := oneImage(); err != nil {
			return err
		}
		var maskImg image.Image
		if *mask != "" {
			if len(imgs) == 0 {
				return errors.New("-mask needs -image (the picture to inpaint)")
			}
			if maskImg, err = engine.LoadImageUpright(*mask); err != nil {
				return err
			}
			if !strengthSet {
				initStrength = 1 // FluxFillPipeline's default
			}
		}
		if len(controls) != len(controlNets) {
			return fmt.Errorf("%s: %d -control images for %d -controlnet repos", repo, len(controls), len(controlNets))
		}
		var garmentImg image.Image
		pairPath := ""
		if (*garment != "") != (*pairLoRA != "") {
			return errors.New("-garment and -pair-lora go together (OmniTry)")
		}
		if *garment != "" {
			if len(imgs) == 0 || *mask != "" || len(loras) > 0 {
				return errors.New("-garment needs -image (the person), and no -mask or -lora")
			}
			if garmentImg, err = engine.LoadImageUpright(*garment); err != nil {
				return err
			}
			if pairPath, err = resolveLoRA(*pairLoRA); err != nil {
				return err
			}
			if !strengthSet {
				initStrength = 1
			}
		}
		// 16-bit weights (24 GB for the 12B DiT, 9.5 for T5-XXL), the
		// encoders and the transformer loaded in turn: FLUX.1 fits a 40 GB card.
		p, err := loadTwoModel(plan, func(inTurn bool) (*diffusion.Flux, error) {
			return diffusion.LoadFluxOpts(repo, d, diffusion.FluxLoadOptions{Storage16: s16, EncoderDevice: ed,
				Sequential: inTurn, Mixed16: *mixed && s16, StreamBlocks: *stream, KeepFP8: fp8, Components: comp, Loras: loras, PairLoRA: pairPath})
		})
		if err != nil {
			return loadErr(err, interactive)
		}
		pipe = p
		caps = imageCaps{init: true, maskStrength: 1, setLoras: p.SetLoras}
		var fctl []diffusion.FluxControl
		for k, cr := range controlNets {
			net, err := diffusion.LoadFluxControlNet(cr, d, s16)
			if err != nil {
				return loadErr(fmt.Errorf("controlnet %s: %w", cr, err), interactive)
			}
			im, err := engine.LoadImageUpright(controls[k])
			if err != nil {
				return err
			}
			fctl = append(fctl, diffusion.FluxControl{Net: net, Image: im, Scale: float32(*controlScale)})
		}
		var ipA *models.IPAdapter
		var ipImg image.Image
		ipSc := float32(1) // diffusers' scale after FluxPipeline.load_ip_adapter
		if ipScaleSet {
			ipSc = float32(*ipScale)
		}
		if *ipImage != "" {
			if ipImg, err = engine.LoadImageUpright(*ipImage); err != nil {
				return err
			}
			if ipA, err = loadIPAdapter(ipFlux, *ipAdapter, *ipEncoder, d); err != nil {
				return loadErr(err, interactive)
			}
		}
		tcfg, neg := float32(*trueCFG), *negative
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			i2i, m := r.img2img(), maskImg
			if r.mask != nil {
				m = r.mask
			}
			if m != nil && i2i.Image == nil {
				return diffusion.Image{}, errors.New("-mask needs an image to inpaint (/image)")
			}
			if i2i.Image != nil && r.width == 0 && r.height == 0 {
				// FluxImg2ImgPipeline defaults to 1024²; the image's size is the useful default.
				b := i2i.Image.Bounds()
				r.width, r.height = b.Dx()/16*16, b.Dy()/16*16
			}
			res, err := p.Generate(diffusion.FluxOptions{OnStep: onStep, Prompt: r.prompt, Width: r.width, Height: r.height,
				Steps: r.steps, Guidance: float32(r.guidance), Seed: r.seed, Img2Img: i2i, Mask: m, Controls: fctl,
				TrueCFG: tcfg, NegativePrompt: neg, IPAdapter: ipA, IPImage: ipImg, IPScale: ipSc, Garment: garmentImg})
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case "Flux3ModularPipeline":
		usesGuidance = false
		o := diffusion.Flux3LoadOptions{Storage16: s16, EncoderDevice: ed, Mixed16: *mixed && s16, KeepFP8: fp8, Components: comp, Layers: layers, Loras: loras}
		if ed.SameAs(d) {
			plan.pick(d, func() (diffusion.PipelineSizes, error) { return diffusion.Flux3Footprint(repo, o) })
		}
		p, err := loadTwoModel(plan, func(inTurn bool) (*diffusion.Flux3, error) {
			o := o
			o.Sequential, o.StreamEncoder = inTurn, !inTurn && plan.start == diffusion.StreamedEncoder
			return diffusion.LoadFlux3(repo, d, o)
		})
		if err != nil {
			return loadErr(err, interactive)
		}
		if interactive {
			p.Notes = msg // "reusing prompt embeddings"
		}
		pipe = p
		caps = imageCaps{refs: true, setLoras: p.SetLoras}
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			res, err := p.Generate(diffusion.Flux3Options{OnStep: onStep, Prompt: r.prompt, Width: r.width, Height: r.height, Steps: r.steps, Seed: r.seed, Images: r.images})
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case "Krea2Pipeline":
		if len(imgs) > 0 {
			return fmt.Errorf("%s: Krea 2 is text-to-image only (no -image)", repo)
		}
		o := diffusion.Krea2LoadOptions{Storage16: s16, EncoderDevice: ed, StreamBlocks: *stream, KeepFP8: fp8, Components: comp, Loras: loras}
		if !*stream && ed.SameAs(d) {
			plan.pick(d, func() (diffusion.PipelineSizes, error) { return diffusion.Krea2Footprint(repo, o) })
		}
		p, err := loadTwoModel(plan, func(inTurn bool) (*diffusion.Krea2, error) {
			o := o
			o.Sequential, o.StreamEncoder = inTurn, !inTurn && plan.start == diffusion.StreamedEncoder
			return diffusion.LoadKrea2(repo, d, o)
		})
		if err != nil {
			return loadErr(err, interactive)
		}
		if interactive {
			p.Notes = msg // "reusing prompt embeddings"
		}
		pipe = p
		caps = imageCaps{setLoras: p.SetLoras}
		neg := *negative
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			res, err := p.Generate(diffusion.Krea2Options{OnStep: onStep, Prompt: r.prompt, NegativePrompt: neg, Width: r.width, Height: r.height,
				Steps: r.steps, Guidance: float32(r.guidance), Seed: r.seed})
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case diffusion.MiniMaxH3ImageClass:
		usesGuidance = false
		fmt.Fprintln(os.Stderr, minimaxH3License)
		switch {
		case *guidance != 0 || *negative != "":
			return fmt.Errorf("%s: no -guidance or -negative: the model is guidance-distilled", repo)
		case *steps != 0 && *steps != 6:
			return fmt.Errorf("%s: -steps %d: the model always runs its 6 steps", repo, *steps)
		case strengthSet || *mask != "":
			return fmt.Errorf("%s: no -strength or -mask", repo)
		}
		caps = imageCaps{refs: true}
		resident = "loading the text encoder, transformer and VAE in turn for each image"
		if *keep {
			resident = "keeping every model loaded"
		}
		p, err := diffusion.LoadMiniMaxH3Image(repo, d, diffusion.MiniMaxH3ImageLoadOptions{Storage16: s16, EncoderDevice: ed, StreamEncoder: *streamEnc,
			Sequential: !*keep, KeepFP8: fp8, Stream: *stream, FitDevice: !*stream, Components: comp,
			AdaLNCache: diffusion.H3AdaLNCacheDir(), Notes: func(s string) { fmt.Fprintln(msg, s) }})
		if err != nil {
			return err
		}
		if interactive {
			p.Notes = msg // "reusing prompt embeddings"
		}
		area := *minArea
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			res, err := p.Generate(diffusion.MiniMaxH3ImageOptions{OnStep: onStep, Prompt: r.prompt, Width: r.width, Height: r.height, MinArea: area, Images: r.images,
				Steps: r.steps, Seed: r.seed})
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case diffusion.MingImageClass:
		switch {
		case len(imgs) > 0 || strengthSet || *mask != "":
			return fmt.Errorf("%s: Ming-Image is text-to-image only here (no -image, -strength or -mask)", repo)
		case len(controls)+len(controlNets) > 0:
			return fmt.Errorf("%s: no -control or -controlnet", repo)
		case *negative != "":
			return fmt.Errorf("%s: no -negative: its guidance is against zeroed conditions, not a prompt", repo)
		case *stream || *hostCache:
			return fmt.Errorf("%s: no -stream or -host-cache (an FP8 transformer, light convert and -fp8, takes 6.2 GB)", repo)
		}
		resident = "loading the text encoder, connector, transformer and VAE in turn for each image"
		if *keep {
			resident = "keeping every model loaded (the text encoder's experts only where they fit)"
		}
		p, err := diffusion.LoadMingImage(repo, d, diffusion.MingImageLoadOptions{Storage16: s16, EncoderDevice: ed, FitDevice: !*streamEnc,
			Sequential: !*keep, KeepFP8: fp8, Components: comp, Notes: func(s string) { fmt.Fprintln(msg, s) }})
		if err != nil {
			return err
		}
		if interactive {
			p.Notes = msg // "reusing prompt embeddings"
		} else if prompt, err = promptOrFile(prompt); err != nil {
			return err
		}
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			if interactive {
				var err error
				if r.prompt, err = promptOrFile(r.prompt); err != nil {
					return diffusion.Image{}, err
				}
			}
			res, err := p.Generate(diffusion.MingImageOptions{OnStep: onStep, Prompt: r.prompt, Width: r.width, Height: r.height,
				Steps: r.steps, Guidance: float32(r.guidance), Seed: r.seed})
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case diffusion.GLMImageClass:
		switch {
		case strengthSet || *mask != "":
			return fmt.Errorf("%s: no -strength or -mask (the -image files are what is edited)", repo)
		case len(controls)+len(controlNets) > 0:
			return fmt.Errorf("%s: no -control or -controlnet", repo)
		case *negative != "":
			return fmt.Errorf("%s: no -negative: its guidance is against an empty prompt", repo)
		case *hostCache:
			return fmt.Errorf("%s: no -host-cache (-stream uploads the transformer's blocks per step)", repo)
		}
		resident = "loading the image-token decoder, glyph encoder and transformer in turn for each image (-keep-loaded holds the decoder and transformer)"
		if *keep {
			resident = "keeping the image-token decoder and the transformer loaded"
		}
		p, err := diffusion.LoadGLMImage(repo, d, diffusion.GLMImageLoadOptions{Storage16: s16, EncoderDevice: ed, Sequential: !*keep,
			KeepFP8: fp8, StreamBlocks: *stream, Components: comp})
		if err != nil {
			return loadErr(err, interactive)
		}
		p.Notes = func(s string) { fmt.Fprintln(msg, s) }
		caps = imageCaps{refs: true}
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			res, err := p.Generate(diffusion.GLMImageOptions{OnStep: onStep, Prompt: r.prompt, Images: r.images, Width: r.width, Height: r.height,
				Steps: r.steps, Guidance: float32(r.guidance), Seed: r.seed})
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case diffusion.Ideogram4Class:
		switch {
		case len(imgs) > 0 || strengthSet || *mask != "":
			return fmt.Errorf("%s: Ideogram 4 is text-to-image only (no -image, -strength or -mask)", repo)
		case len(controls)+len(controlNets) > 0:
			return fmt.Errorf("%s: no -control or -controlnet", repo)
		case *negative != "":
			return fmt.Errorf("%s: no -negative: its guidance is against a second, unconditional transformer, not a prompt", repo)
		case *hostCache:
			return fmt.Errorf("%s: no -host-cache (-stream uploads the transformers' blocks per step)", repo)
		}
		fmt.Fprintln(os.Stderr, ideogram4License)
		resident = "loading the text encoder, then both transformers, in turn for each image"
		if !seq {
			resident = "keeping the text encoder and both transformers loaded"
		}
		p, err := diffusion.LoadIdeogram4(repo, d, diffusion.Ideogram4LoadOptions{Storage16: s16, EncoderDevice: ed, Sequential: seq,
			KeepFP8: fp8, StreamBlocks: *stream})
		if err != nil {
			return err
		}
		if interactive {
			p.Notes = msg // "reusing prompt embeddings"
		}
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			res, err := p.Generate(diffusion.Ideogram4Options{OnStep: onStep, Prompt: r.prompt, Width: r.width, Height: r.height,
				Steps: r.steps, Guidance: float32(r.guidance), Seed: r.seed})
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case diffusion.MOSSImageClass:
		switch {
		case len(imgs) > 0 || strengthSet || *mask != "":
			return fmt.Errorf("%s: MOSS-Image is text-to-image only (no -image, -strength or -mask)", repo)
		case len(controls)+len(controlNets) > 0:
			return fmt.Errorf("%s: no -control or -controlnet", repo)
		case *stream || *hostCache:
			return fmt.Errorf("%s: no -stream or -host-cache (the text encoder and the transformer load in turn: 17 GB at the peak)", repo)
		}
		// -skip-layers: the blocks the negative branch skips (default the release's 22; none: plain CFG).
		var skip []int
		noSkip := *skipLayers == "none"
		if *skipLayers != "" && !noSkip {
			for _, f := range strings.Split(*skipLayers, ",") {
				n, err := strconv.Atoi(strings.TrimSpace(f))
				if err != nil || n < 0 {
					return fmt.Errorf("-skip-layers %q: want comma-separated block numbers, or none", *skipLayers)
				}
				skip = append(skip, n)
			}
		}
		resident = "loading the text encoder, then the transformer, in turn for each image"
		if !seq {
			resident = "keeping the text encoder and the transformer loaded"
		}
		p, err := diffusion.LoadMOSSImage(repo, d, diffusion.MOSSImageLoadOptions{Storage16: s16, EncoderDevice: ed, Sequential: seq, Components: comp})
		if err != nil {
			return err
		}
		if interactive {
			p.Notes = msg // "reusing prompt embeddings"
		}
		neg := *negative
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			res, err := p.Generate(diffusion.MOSSImageOptions{Prompt: r.prompt, Negative: neg, Width: r.width, Height: r.height,
				Steps: r.steps, Guidance: float32(r.guidance), SkipLayers: skip, NoSkip: noSkip, Seed: r.seed, OnStep: onStep})
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case "StableDiffusion3Pipeline":
		if err := oneImage(); err != nil {
			return err
		}
		var skip []int
		if *skipLayers != "" {
			for _, f := range strings.Split(*skipLayers, ",") {
				n, err := strconv.Atoi(strings.TrimSpace(f))
				if err != nil || n < 0 {
					return fmt.Errorf("-skip-layers %q: want comma-separated block numbers", *skipLayers)
				}
				skip = append(skip, n)
			}
		}
		if len(skip) > 0 && len(imgs) > 0 {
			return errors.New("-skip-layers: not with -image (StableDiffusion3Img2ImgPipeline has no skip-layer guidance)")
		}
		p, err := loadTwoModel(plan, func(inTurn bool) (*diffusion.SD3, error) {
			return diffusion.LoadSD3(repo, d, diffusion.SD3LoadOptions{Storage16: s16, Sequential: inTurn, NoT5: *noT5})
		})
		if err != nil {
			return loadErr(err, interactive)
		}
		pipe = p
		neg := *negative
		caps.init = true
		gen = func(r imageReq, _ stepFunc) (diffusion.Image, error) {
			i2i := r.img2img()
			sl := skip
			if i2i.Image != nil {
				if r.width == 0 && r.height == 0 {
					// StableDiffusion3Img2ImgPipeline defaults to 1024²; the image's size is the useful default.
					u, b := p.SizeUnit(), i2i.Image.Bounds()
					r.width, r.height = b.Dx()/u*u, b.Dy()/u*u
				}
				sl = nil // the img2img pipeline has no skip-layer guidance
			}
			res, err := p.Generate(diffusion.SD3Options{Prompt: r.prompt, NegativePrompt: neg, Width: r.width, Height: r.height,
				Steps: r.steps, Guidance: float32(r.guidance), Seed: r.seed, SkipLayers: sl, Img2Img: i2i})
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case "QwenImage21Pipeline":
		usesGuidance = false
		// As FLUX.2: with -strength the -image is the init image.
		if strengthSet && len(imgs) != 1 && !(interactive && len(imgs) == 0) {
			return fmt.Errorf("%s: -strength takes one -image (the init image)", repo)
		}
		o := diffusion.QwenImage21LoadOptions{Storage16: s16, EncoderDevice: ed, Mixed16: s16, KeepFP8: fp8, Loras: loras, Components: comp}
		if ed.SameAs(d) {
			plan.pick(d, func() (diffusion.PipelineSizes, error) { return diffusion.QwenImage21Footprint(repo, o) })
		}
		p, err := loadTwoModel(plan, func(inTurn bool) (*diffusion.QwenImage21, error) {
			o := o
			o.Sequential, o.StreamEncoder = inTurn, !inTurn && plan.start == diffusion.StreamedEncoder
			return diffusion.LoadQwenImage21(repo, d, o)
		})
		if err != nil {
			return loadErr(err, interactive)
		}
		p.Notes = msg // "reusing prompt embeddings", a text encoder that does not fit
		pipe = p
		caps = imageCaps{refs: true, init: true, setLoras: p.SetLoras}
		qcfg, qneg := float32(*trueCFG), *negative
		hinted := *noTerminal || p.Scheduler.ShiftTerminal == nil || p.DefaultSteps() <= 8
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			// Nothing in a LoRA file says which schedule it was distilled on.
			if !hinted && p.HasLoras() && r.steps > 0 && r.steps <= 8 {
				fmt.Fprintf(msg, "%d steps with a LoRA: if it is a few-step one, add -no-shift-terminal\n", r.steps)
				hinted = true
			}
			o := diffusion.QwenImage21Options{OnStep: onStep, Prompt: r.prompt, Negative: qneg, TrueCFG: qcfg, Width: r.width, Height: r.height,
				Steps: r.steps, NoShiftTerminal: *noTerminal, Seed: r.seed, Images: r.images, OutputResolution: *outRes}
			if r.initMode {
				if len(r.images) > 1 {
					return diffusion.Image{}, errors.New("image-to-image (a strength) takes one image (the init image)")
				}
				o.Images, o.Img2Img = nil, r.img2img()
			}
			res, err := p.Generate(o)
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case "QwenImageEditPlusPipeline":
		usesGuidance = false
		if strengthSet {
			return fmt.Errorf("%s: no -strength (the -image files are what is edited)", repo)
		}
		if n := len(imgs); n > 3 || (n == 0 && !interactive) {
			return fmt.Errorf("%s: give 1 to 3 -image files to edit (got %d)", repo, n)
		}
		p, err := diffusion.LoadQwenImageEdit(repo, d, diffusion.QwenImageEditLoadOptions{Storage16: s16, Mixed16: s16, EncoderDevice: ed,
			KeepFP8: fp8, Stream: *stream, StreamEncoder: *streamEnc, Components: comp, Loras: loras})
		if err != nil {
			return loadErr(err, interactive) // the encoders and transformer load per edit, in turn
		}
		caps = imageCaps{refs: true}
		qcfg, qneg := float32(*trueCFG), *negative
		if len(loras) > 0 && *shift == 0 && !*noTerminal {
			fmt.Fprintln(os.Stderr, "note: a few-step LoRA (Lightning) needs its schedule: -steps 4 (or 8) -true-cfg 1 -shift 3 -no-shift-terminal")
		}
		gen = func(r imageReq, onStep stepFunc) (diffusion.Image, error) {
			if len(r.images) == 0 || len(r.images) > 3 {
				return diffusion.Image{}, fmt.Errorf("Qwen-Image-Edit edits 1 to 3 images (/image FILE), not %d", len(r.images))
			}
			o := diffusion.QwenImageEditOptions{Prompt: r.prompt, Negative: qneg, TrueCFG: qcfg, Images: r.images,
				Steps: r.steps, Width: r.width, Height: r.height, Seed: r.seed, OnStep: onStep,
				Shift: *shift, NoShiftTerminal: *noTerminal}
			res, err := p.Generate(o)
			if err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: res.Image}, nil
		}
	case "StableDiffusionPipeline", "StableDiffusionImg2ImgPipeline", "StableDiffusionInpaintPipeline",
		"StableDiffusionXLPipeline", "StableDiffusionXLImg2ImgPipeline", "StableDiffusionXLInpaintPipeline",
		"StableDiffusionControlNetPipeline", "StableDiffusionXLControlNetPipeline":
		if err := oneImage(); err != nil {
			return err
		}
		xl := strings.HasPrefix(mi.Class, "StableDiffusionXL")
		// F32 weights on the CPU: its convolution has no 16-bit kernel.
		wdt := dtype.F32
		if xl && !*f32 && d.Kind() != device.KindCPU {
			wdt = dtype.BF16
		}
		resident = fmt.Sprintf("keeping the pipeline (%s, %s) loaded", devName(d), wdt)
		var maskImg image.Image
		if *mask != "" {
			if len(imgs) == 0 {
				return errors.New("-mask needs -image (the picture to inpaint)")
			}
			if maskImg, err = engine.LoadImageUpright(*mask); err != nil {
				return err
			}
			if !strengthSet { // the inpainting pipelines' defaults
				initStrength = 1
				if xl {
					initStrength = 0.9999
				}
			}
		}
		if len(controls) != len(controlNets) {
			return fmt.Errorf("%s: %d -control images for %d -controlnet repos", repo, len(controls), len(controlNets))
		}
		var sdGen func(models.SDGenerateOpts) (*tensor.Tensor, error)
		var base models.SDGenerateOpts
		if xl {
			sd, err := models.LoadSDXLFromHF(repo, wdt, d)
			if err != nil {
				return loadErr(err, interactive)
			}
			base = models.DefaultSDXLGenerateOpts("")
			sdGen = func(o models.SDGenerateOpts) (*tensor.Tensor, error) { return sd.Generate(o, d) }
		} else {
			sd, err := models.LoadSD15FromHFWithDType(repo, wdt, d)
			if err != nil {
				return loadErr(err, interactive)
			}
			base = models.DefaultSDGenerateOpts("")
			sdGen = func(o models.SDGenerateOpts) (*tensor.Tensor, error) { return sd.Generate(o, d) }
		}
		for k, cr := range controlNets {
			net, err := models.LoadSDControlNet(cr, wdt, d)
			if err != nil {
				return loadErr(fmt.Errorf("controlnet %s: %w", cr, err), interactive)
			}
			im, err := engine.LoadImageUpright(controls[k])
			if err != nil {
				return err
			}
			base.Controls = append(base.Controls, models.SDControl{Net: net, Image: im, Scale: float32(*controlScale)})
		}
		base.Mask = maskImg
		if *ipImage != "" {
			if base.IPImage, err = engine.LoadImageUpright(*ipImage); err != nil {
				return err
			}
			fam := ipSD15
			if xl {
				fam = ipSDXL
			}
			if base.IPAdapter, err = loadIPAdapter(fam, *ipAdapter, *ipEncoder, d); err != nil {
				return loadErr(err, interactive)
			}
			base.IPScale = float32(*ipScale)
		}
		caps.init, caps.maskStrength = true, 1
		if xl {
			caps.maskStrength = 0.9999
		}
		gen = func(r imageReq, _ stepFunc) (diffusion.Image, error) {
			o := base
			i2i := r.img2img()
			if r.mask != nil {
				o.Mask = r.mask
			}
			if o.Mask != nil && i2i.Image == nil {
				return diffusion.Image{}, errors.New("-mask needs an image to inpaint (/image)")
			}
			o.InitImage, o.Strength = i2i.Image, i2i.Strength
			o.Prompt, o.Seed, o.SeedZero = r.prompt, r.seed, true // seed 0 is a seed like any other
			if r.width != 0 || r.height != 0 || i2i.Image != nil {
				o.Width, o.Height = r.width, r.height
			}
			if r.steps != 0 {
				o.NumInference = r.steps
			}
			if r.guidance != 0 {
				o.GuidanceScale = float32(r.guidance)
			}
			hwc, err := sdGen(o)
			if err != nil {
				return diffusion.Image{}, err
			}
			chw, err := hwc.Permute(2, 0, 1)
			if err != nil {
				return diffusion.Image{}, err
			}
			if chw, err = chw.Contiguous(); err != nil {
				return diffusion.Image{}, err
			}
			if chw, err = chw.Reshape(1, 3, hwc.Dim(0), hwc.Dim(1)); err != nil {
				return diffusion.Image{}, err
			}
			return diffusion.Image{Pixels: chw}, nil
		}
	default:
		return fmt.Errorf("%s: pipeline %q not supported (Flux2KleinPipeline, Flux2Pipeline, ZImagePipeline, FluxPipeline, FluxFillPipeline, StableDiffusion(XL)Pipeline and their inpaint / ControlNet variants, QwenImage21Pipeline, StableDiffusion3Pipeline, FLUX 3 modular, GlmImagePipeline)", repo, mi.Class)
	}
	imageLoads++
	rw := &promptRewriter{class: mi.Class, device: *rewriteDev, keep: *rewriteKeep, msg: msg}
	if *rewrite != "" {
		if err := rw.setModel(*rewrite); err != nil {
			return fmt.Errorf("-rewrite: %w", err)
		}
	}
	gen = withRewrite(gen, rw)
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(t0).Seconds())
	req := imageReq{prompt: prompt, width: *width, height: *height, steps: *steps, guidance: *guidance, seed: *seed,
		images: imgs, strength: initStrength, initMode: strengthSet && caps.refs}
	if interactive {
		s := &imageSession{gen: gen, req: req, base: *out, usesGuidance: usesGuidance, caps: caps, randomSeed: !seedSet, strengthSet: strengthSet, msg: msg, rewriter: rw}
		s.imageSrc = append([]string(nil), refs...)
		for i, l := range loras {
			s.loras = append(s.loras, sessionLoRA{src: loraSpecs[i], lora: l})
		}
		s.memory = func() string { return resident }
		if pipe != nil {
			first := resident
			resident = residentText(pipe, first)
			s.fallback = sessionFallback(pipe, plan)
			s.memory = func() string { return residentText(pipe, first) }
		}
		fmt.Fprintln(os.Stderr, resident)
		if rows != nil {
			return s.batch(rows)
		}
		return s.run(imageStdin, true)
	}
	t1 := time.Now()
	img, err := gen(req, stepLog(t1))
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s\n", time.Since(t1).Seconds())
	if err := img.SavePNG(*out); err != nil {
		return err
	}
	abs, _ := filepath.Abs(*out)
	fmt.Fprintln(os.Stderr, "wrote", abs)
	return nil
}

// promptOrFile is the text of the file a prompt names, or the prompt.
func promptOrFile(s string) (string, error) {
	if st, err := os.Stat(s); err != nil || !st.Mode().IsRegular() {
		return s, nil
	}
	b, err := os.ReadFile(s)
	if err != nil {
		return "", err
	}
	if !utf8.Valid(b) || len(bytes.TrimSpace(b)) == 0 {
		return "", fmt.Errorf("prompt file %s: not a UTF-8 text", s)
	}
	return strings.TrimPrefix(string(b), "\ufeff"), nil
}

// stepLog prints each denoising step's wall time and the time since t1 (so
// the gap before step 1 is the text encoding, plus the encoder / transformer
// loads when they load in turn). It waits for the step's latents first, so
// the times are the device's, not just the launch queue's.
func stepLog(t1 time.Time) func(int, *tensor.Tensor, *tensor.Tensor) {
	last := t1
	return func(i int, x, _ *tensor.Tensor) {
		if x != nil {
			x.To(device.CPU()) // a small read-back: waits for the step to finish
		}
		now := time.Now()
		if i == 0 {
			// Not a step time: everything before the first step counts here.
			fmt.Fprintf(os.Stderr, "step 1 + warm-up: done at %.1f s (text encoding, any model loads, first-run kernel setup, then step 1)\n", now.Sub(t1).Seconds())
		} else {
			fmt.Fprintf(os.Stderr, "step %d: %.2f s (at %.1f s)\n", i+1, now.Sub(last).Seconds(), now.Sub(t1).Seconds())
		}
		last = now
	}
}

// img2img is the request's init image at its strength (none: text-to-image).
func (r imageReq) img2img() diffusion.Img2Img {
	if len(r.images) == 0 {
		return diffusion.Img2Img{}
	}
	return diffusion.Img2Img{Image: r.images[0], Strength: float32(r.strength)}
}

// ideogram4License is printed before an Ideogram 4 run.
const ideogram4License = "Ideogram 4: Ideogram non-commercial model licence (the weights are for non-commercial use only)."

package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// ImageOptions describes one text-to-image (or image-to-image / editing)
// run of a cached diffusers pipeline repo; zero fields take the
// pipeline's defaults, as `light image` does.
type ImageOptions struct {
	Repo     string
	Prompt   string
	Negative string // SD 1.5 / SDXL; Qwen-Image 2.1 with Guidance above 1; Krea 2 with guidance
	Width    int    // pixels (default 1024, SD 1.5: 512; or the first reference image's)
	Height   int
	Steps    int
	Guidance float32
	// NoShiftTerminal runs Qwen-Image 2.1's schedule without its terminal
	// stretch, as `light image -no-shift-terminal` (few-step LoRAs).
	NoShiftTerminal bool
	Seed            uint64
	// Refs are reference images: FLUX.2 / FLUX 3 / Qwen-Image 2.1 editing
	// inputs, or the init image of the single-image pipelines (with
	// Strength; Qwen-Image 2.1 too when Strength is set).
	Refs     []image.Image
	Strength float32
	Device   string // "", "cpu", "gpu", "webgpu": PickDevice
	F32      bool   // keep F32 weights (default: 16-bit storage, F32 compute)
	// OnPhase reports coarse progress ("load", "generate", "decode"); OnStep
	// the denoising steps (SD 1.5, SDXL, FLUX.1, FLUX.2, FLUX 3, Z-Image,
	// Qwen-Image 2.1, Krea 2): step counts from 1 to total, starting
	// later for an img2img run that skips the first steps.
	OnPhase func(phase string)
	OnStep  func(step, total int)
	// OnDownload reports component files fetched from the Hub before
	// loading (done of total bytes), so a first run can show the download
	// instead of a silent "load".
	OnDownload func(file string, done, total int64)
	// Loras are adapters for the transformer (FLUX.1, FLUX.2, FLUX 3,
	// Z-Image, Qwen-Image 2.1, Krea 2), applied in
	// order after any the Pipeline spec names; files on disk, Scale 0 = 1.
	Loras []LoraSpec
	// FP8 loads the pipeline's converted FP8 transformer and text encoder
	// (FLUX.1: transformer only) when convert.Find has them, as `light
	// image -fp8`; components a Pipeline spec names stay as named.
	FP8 bool
	// Components loads a component from a folder (FLUX.1, Qwen-Image 2.1 and Krea 2
	// transformers: also a single file) instead of the repo's, as `light image -transformer /
	// -text-encoder`: keys "transformer" (FLUX.1, FLUX.2, FLUX 3, Z-Image, Qwen-Image 2.1, Krea 2)
	// and "text_encoder" (FLUX.2, FLUX 3, Z-Image, Qwen-Image 2.1, Krea 2). They win over FP8's
	// matches; an FP8 folder stays 8-bit where the pipeline keeps FP8.
	Components map[string]string
	// Pipeline, when set, composes the pipeline from separately chosen
	// parts (PipelineSpec); Repo then only fills its empty slots. FLUX.1
	// for now.
	Pipeline *PipelineSpec
}

// ImageResult is the generated image with its timings and how it ran.
type ImageResult struct {
	Image    *image.NRGBA
	Pipeline string
	LoadS    float64
	GenS     float64
	// Device is the device the denoiser ran on ("cuda", "cpu", "webgpu").
	Device string
	// Memory says how the weights sat on the device: "full" (every model
	// loaded together), "swapped" (the text encoder and the denoiser
	// loaded in turn, one at a time) or "streamed" (in turn, and the
	// denoiser's blocks uploaded from host memory at each step).
	Memory string
	// Weights lists the large components with the format they were held
	// in, the denoiser first.
	Weights []ComponentWeights
	// Loras are the adapters that were applied, with their strengths.
	Loras []LoraSpec
	// Steps is the schedule's step count as it ran: the request's, or the
	// pipeline's default when that was 0 (0 if the pipeline reports no steps).
	Steps int
}

// ComponentWeights is one component of a run: Format is "fp8", "16-bit"
// (BF16 or F16 as stored) or "f32"; Path is set when the weights came
// from outside the pipeline's repo (a converted folder, a checkpoint).
type ComponentWeights struct {
	Component string `json:"component"`
	Format    string `json:"format"`
	Path      string `json:"path,omitempty"`
}

// weightsOf describes one component: path "" means the repo's own.
func weightsOf(component, path, repoDir string, s16, keepFP8 bool) ComponentWeights {
	w := ComponentWeights{Component: component, Format: "f32", Path: path}
	if !s16 {
		return w
	}
	w.Format = "16-bit"
	at := path
	if at == "" {
		at = filepath.Join(repoDir, component)
	}
	if _, ok := convert.InspectPath(at); ok && keepFP8 {
		w.Format = "fp8"
	}
	return w
}

// krea2Bytes is the size of a Krea 2 transformer's folder or single file.
func krea2Bytes(tr string) int64 {
	if st, err := os.Stat(tr); err == nil && !st.IsDir() {
		return st.Size()
	}
	return dirBytes(tr, "*.safetensors")
}

// GenerateImage runs the pipeline of a cached repo (its model_index.json
// names the class) and returns the image. Weights load for the call and
// are released with the result; the Studio and the CLI both go through
// here.
func GenerateImage(o ImageOptions) (*ImageResult, error) {
	if o.Repo == "" || o.Prompt == "" {
		return nil, errors.New("engine: image generation needs a repo and a prompt")
	}
	d, err := PickDevice(o.Device)
	if err != nil {
		return nil, err
	}
	phase := func(p string) {
		if o.OnPhase != nil {
			o.OnPhase(p)
		}
	}
	var class string
	// the step count as the pipeline resolves it, from its step reports
	ranSteps, onStep := 0, o.OnStep
	o.OnStep = func(step, total int) {
		ranSteps = total
		if onStep != nil {
			onStep(step, total)
		}
	}

	if o.Pipeline != nil {
		if err := o.Pipeline.Validate(); err != nil {
			return nil, err
		}
		switch o.Pipeline.Family {
		case "flux", "":
			class = "FluxPipeline"
		case "flux2":
			class = "Flux2KleinPipeline"
		default:
			return nil, fmt.Errorf("pipeline: family %q is not composable yet (flux, flux2)", o.Pipeline.Family)
		}
		if t := o.Pipeline.stageTarget("denoise"); t == "local/cpu" {
			o.Device = "cpu"
		} else if t == "local/gpu" {
			o.Device = "gpu"
		}
	} else if class, err = pipelineClass(o.Repo); err != nil {
		return nil, err
	}
	if o.NoShiftTerminal && class != "QwenImage21Pipeline" {
		return nil, fmt.Errorf("%s: only Qwen-Image 2.1's schedule has a terminal stretch to drop, not %s", o.Repo, class)
	}
	s16 := !o.F32
	ed := d
	if d.Kind() == device.KindWebGPU {
		ed = device.CPU()
	}
	initImage := func() (diffusion.Img2Img, error) {
		switch len(o.Refs) {
		case 0:
			return diffusion.Img2Img{}, nil
		case 1:
			st := o.Strength
			if st == 0 {
				st = 0.6
			}
			return diffusion.Img2Img{Image: o.Refs[0], Strength: st}, nil
		}
		return diffusion.Img2Img{}, fmt.Errorf("%s: one reference image (the init image) at most", o.Repo)
	}
	// LoRAs from the spec and from the options, checked before any load.
	loraSpec := PipelineSpec{Loras: o.Loras}
	if o.Pipeline != nil {
		loraSpec.Loras = append(append([]LoraSpec{}, o.Pipeline.Loras...), o.Loras...)
	}
	loras, err := fluxLoras(&loraSpec)
	if err != nil {
		return nil, err
	}
	switch class {
	case "FluxPipeline", "Flux2KleinPipeline", "Flux2Pipeline", "ZImagePipeline", "Flux3ModularPipeline", "QwenImage21Pipeline", "Krea2Pipeline":
	default:
		if len(loras) > 0 {
			return nil, fmt.Errorf("%s: LoRAs apply to FLUX.1, FLUX.2, FLUX 3, Z-Image, Qwen-Image 2.1 and Krea 2 transformers, not %s", o.Repo, class)
		}
	}
	// withFP8 adds the converted components a pipeline has to comp.
	withFP8 := func(comp map[string]string, components ...string) map[string]string {
		for _, c := range components {
			if comp[c] == "" && o.Components[c] != "" {
				if comp == nil {
					comp = map[string]string{}
				}
				comp[c] = o.Components[c]
			}
		}
		if !o.FP8 || o.F32 {
			return comp
		}
		found := convert.Find(nil)
		for _, c := range components {
			if comp[c] != "" {
				continue
			}
			if f, _, ok := convert.Match(o.Repo, c, found); ok {
				if comp == nil {
					comp = map[string]string{}
				}
				comp[c] = f.Path
			}
		}
		return comp
	}
	// component overrides: only where the pipeline takes them, and present
	for c, path := range o.Components {
		if path == "" {
			continue
		}
		ok := false
		switch c {
		case convert.Transformer:
			ok = class == "FluxPipeline" || class == "Flux2KleinPipeline" || class == "Flux2Pipeline" || class == "ZImagePipeline" || class == "Flux3ModularPipeline" || class == "QwenImage21Pipeline" || class == "Krea2Pipeline" || class == diffusion.MiniMaxH3ImageClass || class == diffusion.MingImageClass
		case convert.TextEncoder:
			ok = class == "Flux2KleinPipeline" || class == "Flux2Pipeline" || class == "ZImagePipeline" || class == "Flux3ModularPipeline" || class == "QwenImage21Pipeline" || class == "Krea2Pipeline" || class == diffusion.MiniMaxH3ImageClass || class == diffusion.MingImageClass
		}
		if !ok {
			return nil, fmt.Errorf("%s: %s takes no separate %s", o.Repo, class, strings.ReplaceAll(c, "_", " "))
		}
		if _, err := os.Stat(path); err != nil {
			return nil, fmt.Errorf("%s: %w", strings.ReplaceAll(c, "_", " "), err)
		}
	}
	if o.OnDownload != nil {
		// Components that load from converted folders are not fetched: their
		// original weights may have been removed from the cache to save disk.
		var skip map[string]string
		switch class {
		case "Flux2KleinPipeline", "Flux2Pipeline", "ZImagePipeline", "Flux3ModularPipeline", "QwenImage21Pipeline", "Krea2Pipeline", diffusion.MiniMaxH3ImageClass, diffusion.MingImageClass:
			skip = withFP8(nil, convert.Transformer, convert.TextEncoder)
		case "FluxPipeline":
			skip = withFP8(nil, convert.Transformer)
		}
		if _, err := diffusion.SnapshotExcept(o.Repo, o.OnDownload, skip); err != nil {
			return nil, err
		}
	}
	phase("load")
	t0 := time.Now()
	var img diffusion.Image
	var loadS float64
	info := ImageResult{Pipeline: class, Device: deviceName(d), Memory: "swapped", Loras: loraSpec.Loras}
	swapped := func(streamed bool) string {
		if streamed {
			return "streamed"
		}
		return "swapped"
	}
	switch class {
	case "Flux2KleinPipeline", "Flux2Pipeline":
		lo := diffusion.Flux2LoadOptions{Storage16: s16, EncoderDevice: ed, Sequential: true, Loras: loras}
		repo := o.Repo
		if o.Pipeline != nil {
			if lo.Components, err = flux2Components(o); err != nil {
				return nil, err
			}
			if o.Pipeline.stageTarget("text_encode") == "local/cpu" {
				lo.EncoderDevice = device.CPU()
			}
			if repo == "" {
				repo = lo.Components["transformer"]
			}
		}
		lo.Components = withFP8(lo.Components, convert.Transformer, convert.TextEncoder)
		tdir := lo.Components["transformer"]
		if tdir == "" {
			tdir = filepath.Join(snapshotDir(repo), "transformer")
		}
		lo.KeepFP8 = s16 && device.IsCUDA(d)
		lo.Mixed16 = s16 && device.IsCUDA(d)
		lo.StreamBlocks = s16 && device.IsCUDA(d) && dirBytes(tdir, "*.safetensors") > 13<<30
		info.Memory = swapped(lo.StreamBlocks)
		info.Weights = []ComponentWeights{
			weightsOf("transformer", lo.Components["transformer"], snapshotDir(repo), s16, lo.KeepFP8),
			weightsOf("text_encoder", lo.Components["text_encoder"], snapshotDir(repo), s16, true)}
		p, err := diffusion.LoadFlux2(repo, d, lo)
		if err != nil {
			return nil, err
		}
		loadS = time.Since(t0).Seconds()
		phase("generate")
		res, err := p.Generate(diffusion.Flux2Options{Prompt: o.Prompt, Width: o.Width, Height: o.Height, Steps: o.Steps, Guidance: o.Guidance, Seed: o.Seed, Images: o.Refs,
			OnStep: stepProgress(o, p.DefaultSteps())})
		if err != nil {
			return nil, err
		}
		img = diffusion.Image{Pixels: res.Image}
	case "ZImagePipeline":
		i2i, err := initImage()
		if err != nil {
			return nil, err
		}
		comp := withFP8(nil, convert.Transformer, convert.TextEncoder)
		info.Weights = []ComponentWeights{
			weightsOf("transformer", comp["transformer"], snapshotDir(o.Repo), s16, true),
			weightsOf("text_encoder", comp["text_encoder"], snapshotDir(o.Repo), s16, true)}
		p, err := diffusion.LoadZImage(o.Repo, d, diffusion.ZImageLoadOptions{Storage16: s16, EncoderDevice: ed, Sequential: true,
			KeepFP8: s16, Components: comp, Loras: loras})
		if err != nil {
			return nil, err
		}
		loadS = time.Since(t0).Seconds()
		phase("generate")
		res, err := p.Generate(diffusion.ZImageOptions{Prompt: o.Prompt, Width: o.Width, Height: o.Height, Steps: o.Steps, Guidance: o.Guidance, Seed: o.Seed, Img2Img: i2i,
			OnStep: stepProgress(o, p.DefaultSteps())})
		if err != nil {
			return nil, err
		}
		img = diffusion.Image{Pixels: res.Image}
	case "FluxPipeline":
		i2i, err := initImage()
		if err != nil {
			return nil, err
		}
		w, h := o.Width, o.Height
		if i2i.Image != nil && w == 0 && h == 0 {
			b := i2i.Image.Bounds()
			w, h = b.Dx()/16*16, b.Dy()/16*16
		}
		// FLUX.1's 12B transformer streams its blocks on CUDA (it does not
		// fit a 16 GB card resident); the tiny / small ones load whole.
		lo := diffusion.FluxLoadOptions{Storage16: s16, Sequential: true, Loras: loras}
		repo := o.Repo
		if o.Pipeline != nil {
			if lo.Components, err = fluxComponents(o); err != nil {
				return nil, err
			}
			if o.Pipeline.stageTarget("text_encode") == "local/cpu" {
				lo.EncoderDevice = device.CPU()
			}
			if repo == "" {
				repo = lo.Components["transformer"] // a folder: Snapshot returns it as is
			}
		}
		lo.Components = withFP8(lo.Components, convert.Transformer)
		tdir := lo.Components["transformer"]
		if tdir == "" {
			tdir = filepath.Join(snapshotDir(repo), "transformer")
		}
		// FP8 checkpoints stay FP8 on CUDA (12 GB resident); BF16 ones over
		// 13 GB stream their blocks.
		tbytes := dirBytes(tdir, "*.safetensors")
		if st, err := os.Stat(tdir); err == nil && !st.IsDir() {
			tbytes = st.Size()
		}
		lo.KeepFP8 = s16 && device.IsCUDA(d)
		lo.Mixed16 = s16 && device.IsCUDA(d) // BF16 tensor-core compute, as diffusers
		lo.StreamBlocks = s16 && device.IsCUDA(d) && tbytes > 13<<30
		info.Memory = swapped(lo.StreamBlocks)
		info.Weights = []ComponentWeights{
			weightsOf("transformer", lo.Components["transformer"], snapshotDir(repo), s16, lo.KeepFP8),
			weightsOf("text_encoder_2", lo.Components["text_encoder_2"], snapshotDir(repo), s16, false)}
		p, err := diffusion.LoadFluxOpts(repo, d, lo)
		if err != nil {
			return nil, err
		}
		loadS = time.Since(t0).Seconds()
		phase("generate")
		res, err := p.Generate(diffusion.FluxOptions{Prompt: o.Prompt, Width: w, Height: h, Steps: o.Steps, Guidance: o.Guidance, Seed: o.Seed, Img2Img: i2i,
			OnStep: stepProgress(o, p.DefaultSteps())})
		if err != nil {
			return nil, err
		}
		img = diffusion.Image{Pixels: res.Image}
	case "Flux3ModularPipeline":
		comp := withFP8(nil, convert.Transformer, convert.TextEncoder)
		info.Weights = []ComponentWeights{
			weightsOf("transformer", comp["transformer"], snapshotDir(o.Repo), s16, true),
			weightsOf("text_encoder", comp["text_encoder"], snapshotDir(o.Repo), s16, true)}
		p, err := diffusion.LoadFlux3(o.Repo, d, diffusion.Flux3LoadOptions{Storage16: s16, EncoderDevice: ed, Sequential: true,
			KeepFP8: s16, Components: comp, Loras: loras})
		if err != nil {
			return nil, err
		}
		loadS = time.Since(t0).Seconds()
		phase("generate")
		res, err := p.Generate(diffusion.Flux3Options{Prompt: o.Prompt, Width: o.Width, Height: o.Height, Steps: o.Steps, Seed: o.Seed, Images: o.Refs,
			OnStep: stepProgress(o, p.DefaultSteps())})
		if err != nil {
			return nil, err
		}
		img = diffusion.Image{Pixels: res.Image}
	case "Krea2Pipeline":
		if len(o.Refs) > 0 {
			return nil, fmt.Errorf("%s: Krea 2 takes no reference images", o.Repo)
		}
		comp := withFP8(nil, convert.Transformer, convert.TextEncoder)
		tdir := comp["transformer"]
		if tdir == "" {
			tdir = filepath.Join(snapshotDir(o.Repo), "transformer")
		}
		// 12.8B parameters: FP8 (13.8 GB of files) loads whole, BF16 streams.
		stream := s16 && device.IsCUDA(d) && krea2Bytes(tdir) > 13<<30
		info.Memory = swapped(stream)
		info.Weights = []ComponentWeights{
			weightsOf("transformer", comp["transformer"], snapshotDir(o.Repo), s16, true),
			weightsOf("text_encoder", comp["text_encoder"], snapshotDir(o.Repo), s16, true)}
		p, err := diffusion.LoadKrea2(o.Repo, d, diffusion.Krea2LoadOptions{Storage16: s16, EncoderDevice: ed, Sequential: true,
			KeepFP8: s16, StreamBlocks: stream, Components: comp, Loras: loras})
		if err != nil {
			return nil, err
		}
		loadS = time.Since(t0).Seconds()
		phase("generate")
		res, err := p.Generate(diffusion.Krea2Options{Prompt: o.Prompt, NegativePrompt: o.Negative, Width: o.Width, Height: o.Height, Steps: o.Steps,
			Guidance: o.Guidance, Seed: o.Seed, OnStep: stepProgress(o, p.DefaultSteps())})
		if err != nil {
			return nil, err
		}
		img = diffusion.Image{Pixels: res.Image}
	case diffusion.MiniMaxH3ImageClass:
		if o.Guidance != 0 {
			return nil, fmt.Errorf("%s: MiniMax-H3-Image takes no guidance", o.Repo)
		}
		comp := withFP8(nil, convert.Transformer, convert.TextEncoder)
		p, err := diffusion.LoadMiniMaxH3Image(o.Repo, d, diffusion.MiniMaxH3ImageLoadOptions{Storage16: s16, EncoderDevice: ed, Sequential: true, AdaLNCache: diffusion.H3AdaLNCacheDir(),
			KeepFP8: s16, FitDevice: true, Components: comp})
		if err != nil {
			return nil, err
		}
		info.Weights = []ComponentWeights{
			weightsOf("transformer", comp["transformer"], "", s16, true),
			weightsOf("text_encoder", comp["text_encoder"], "", s16, true)}
		loadS = time.Since(t0).Seconds()
		phase("generate")
		res, err := p.Generate(diffusion.MiniMaxH3ImageOptions{Prompt: o.Prompt, Images: o.Refs, Width: o.Width, Height: o.Height, Steps: o.Steps, Seed: o.Seed,
			OnStep: stepProgress(o, p.DefaultSteps())})
		if err != nil {
			return nil, err
		}
		info.Memory = swapped(p.Streamed())
		img = diffusion.Image{Pixels: res.Image}
	case diffusion.MingImageClass:
		if len(o.Refs) > 0 || o.Strength != 0 || o.Negative != "" {
			return nil, fmt.Errorf("%s: Ming-Image is text-to-image only here, without a negative prompt", o.Repo)
		}
		comp := withFP8(nil, convert.Transformer, convert.TextEncoder)
		p, err := diffusion.LoadMingImage(o.Repo, d, diffusion.MingImageLoadOptions{Storage16: s16, EncoderDevice: ed, Sequential: true,
			KeepFP8: s16, FitDevice: true, Components: comp})
		if err != nil {
			return nil, err
		}
		info.Weights = []ComponentWeights{
			weightsOf("transformer", comp["transformer"], "", s16, true),
			weightsOf("text_encoder", comp["text_encoder"], "", s16, true)}
		loadS = time.Since(t0).Seconds()
		phase("generate")
		res, err := p.Generate(diffusion.MingImageOptions{Prompt: o.Prompt, Width: o.Width, Height: o.Height, Steps: o.Steps, Guidance: o.Guidance, Seed: o.Seed,
			OnStep: stepProgress(o, p.DefaultSteps())})
		if err != nil {
			return nil, err
		}
		info.Memory = swapped(p.EncoderStreamed())
		img = diffusion.Image{Pixels: res.Image}
	case "QwenImage21Pipeline":
		refs, i2i := o.Refs, diffusion.Img2Img{}
		if o.Strength > 0 {
			if i2i, err = initImage(); err != nil {
				return nil, err
			}
			refs = nil
		}
		comp := withFP8(nil, convert.Transformer, convert.TextEncoder)
		info.Weights = []ComponentWeights{
			weightsOf("transformer", comp["transformer"], snapshotDir(o.Repo), s16, true),
			weightsOf("text_encoder", comp["text_encoder"], snapshotDir(o.Repo), s16, true)}
		// Guidance above 1 is true classifier-free guidance on the negative
		// prompt (the model's own setting is none).
		p, err := diffusion.LoadQwenImage21(o.Repo, d, diffusion.QwenImage21LoadOptions{Storage16: s16, EncoderDevice: ed, Sequential: true,
			Mixed16: s16, KeepFP8: s16, Loras: loras, Components: comp})
		if err != nil {
			return nil, err
		}
		loadS = time.Since(t0).Seconds()
		phase("generate")
		res, err := p.Generate(diffusion.QwenImage21Options{Prompt: o.Prompt, Negative: o.Negative, TrueCFG: o.Guidance, Width: o.Width, Height: o.Height, Steps: o.Steps, NoShiftTerminal: o.NoShiftTerminal, Seed: o.Seed, Images: refs, Img2Img: i2i,
			OnStep: stepProgress(o, p.DefaultSteps())})
		if err != nil {
			return nil, err
		}
		img = diffusion.Image{Pixels: res.Image}
	case "StableDiffusionPipeline", "StableDiffusionXLPipeline":
		i2i, err := initImage()
		if err != nil {
			return nil, err
		}
		var opts models.SDGenerateOpts
		var run func(models.SDGenerateOpts) (*tensor.Tensor, error)
		// every model loaded together; SD 1.5 is F32, SDXL 16-bit unless -f32
		info.Memory = "full"
		info.Weights = []ComponentWeights{{Component: "unet", Format: "f32"}}
		if class == "StableDiffusionXLPipeline" && !o.F32 {
			info.Weights[0].Format = "16-bit"
		}
		if class == "StableDiffusionXLPipeline" {
			wdt := dtype.BF16
			if o.F32 {
				wdt = dtype.F32
			}
			sd, err := models.LoadSDXLFromHF(o.Repo, wdt, d)
			if err != nil {
				return nil, err
			}
			opts = models.DefaultSDXLGenerateOpts(o.Prompt)
			run = func(op models.SDGenerateOpts) (*tensor.Tensor, error) { return sd.Generate(op, d) }
		} else {
			sd, err := models.LoadSD15FromHF(o.Repo, d) // F32: the CPU convolution has no 16-bit kernel
			if err != nil {
				return nil, err
			}
			opts = models.DefaultSDGenerateOpts(o.Prompt)
			run = func(op models.SDGenerateOpts) (*tensor.Tensor, error) { return sd.Generate(op, d) }
		}
		loadS = time.Since(t0).Seconds()
		opts.Negative = o.Negative
		if o.Width != 0 || o.Height != 0 || i2i.Image != nil {
			opts.Width, opts.Height = o.Width, o.Height
		}
		if o.Steps != 0 {
			opts.NumInference = o.Steps
		}
		if o.Guidance != 0 {
			opts.GuidanceScale = o.Guidance
		}
		opts.Seed, opts.InitImage, opts.Strength = o.Seed, i2i.Image, i2i.Strength
		opts.OnPhase = func(p string) {
			switch p {
			case "diffuse":
				phase("generate")
			case "vae decode":
				phase("decode")
			}
		}
		if o.OnStep != nil {
			opts.OnStep = func(step, total, _ int, _ time.Duration) { o.OnStep(step+1, total) }
		}
		hwc, err := run(opts) // reports "generate" and "decode" itself

		if err != nil {
			return nil, err
		}
		chw, err := sdToCHW(hwc)
		if err != nil {
			return nil, err
		}
		img = diffusion.Image{Pixels: chw}
	default:
		return nil, fmt.Errorf("%s: pipeline %q not supported", o.Repo, class)
	}
	t1 := time.Now()
	if class != "StableDiffusionPipeline" && class != "StableDiffusionXLPipeline" {
		phase("decode")
	}
	rgba, err := img.RGBA()
	if err != nil {
		return nil, err
	}
	info.Steps = ranSteps
	info.Image, info.LoadS, info.GenS = rgba, loadS, t1.Sub(t0).Seconds()-loadS
	return &info, nil
}

// sdToCHW turns the SD pipelines' (H, W, 3) image into diffusion.Image's
// (1, 3, H, W).
func sdToCHW(hwc *tensor.Tensor) (*tensor.Tensor, error) {
	chw, err := hwc.Permute(2, 0, 1)
	if err != nil {
		return nil, err
	}
	if chw, err = chw.Contiguous(); err != nil {
		return nil, err
	}
	return chw.Reshape(1, 3, hwc.Dim(0), hwc.Dim(1))
}

// pipelineClass reads a cached repo's pipeline class (model_index.json,
// or modular_model_index.json for FLUX 3; Ming-Image has neither).
func pipelineClass(repo string) (string, error) {
	idx, err := hub.Download(repo, "main", "model_index.json")
	if err != nil {
		if _, merr := hub.Download(repo, "main", "modular_model_index.json"); merr != nil {
			if diffusion.IsMingImage(repo) {
				return diffusion.MingImageClass, nil
			}
			return "", err
		}
		return "Flux3ModularPipeline", nil
	}
	raw, err := os.ReadFile(idx)
	if err != nil {
		return "", err
	}
	var mi struct {
		Class string `json:"_class_name"`
	}
	if err := json.Unmarshal(raw, &mi); err != nil {
		return "", err
	}
	return mi.Class, nil
}

// snapshotDir is the local folder of repo ("" when it is not available).
// It downloads no weights: the pipeline is loaded by the time it is asked,
// and components taken from converted folders may be absent on purpose.
func snapshotDir(repo string) string {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo
	}
	for _, name := range []string{"model_index.json", "modular_model_index.json"} {
		if p, err := hub.Download(repo, "main", name); err == nil {
			return filepath.Dir(p)
		}
	}
	return ""
}

// dirBytes is the size on disk of dir's files matching glob (0 when none),
// to decide whether a transformer's blocks must be streamed.
func dirBytes(dir, glob string) int64 {
	files, _ := filepath.Glob(filepath.Join(dir, glob))
	var n int64
	for _, f := range files {
		if st, err := os.Stat(f); err == nil {
			n += st.Size()
		}
	}
	return n
}

// stepProgress adapts ImageOptions.OnStep to the flow-matching pipelines'
// step callback (0-based step, latents, prediction): nil when the caller
// did not ask, otherwise (step + 1, total) with the pipeline's default
// when Steps is 0.
func stepProgress(o ImageOptions, defaultSteps int) func(int, *tensor.Tensor, *tensor.Tensor) {
	if o.OnStep == nil {
		return nil
	}
	total := o.Steps
	if total == 0 {
		total = defaultSteps
	}
	return func(step int, _, _ *tensor.Tensor) { o.OnStep(step+1, total) }
}

// deviceName is the short name of a device for reports.
func deviceName(d device.Device) string {
	switch {
	case device.IsCUDA(d):
		return "cuda"
	case d.Kind() == device.KindWebGPU:
		return "webgpu"
	}
	return "cpu"
}

package cli

import (
	"errors"
	"flag"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"runtime/debug"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// loraFlags is a repeatable -lora file=weight.
type loraFlags []string

func (l *loraFlags) String() string     { return strings.Join(*l, ",") }
func (l *loraFlags) Set(v string) error { *l = append(*l, v); return nil }

// cmdRestyle is `light restyle`: video-game frames through one- to
// four-step image-to-image (SD-Turbo, SDXL-Turbo, SD 1.5 / SDXL with
// LCM-LoRA) with style LoRAs as live side branches and an optional depth
// ControlNet (ROADMAP 1.4 item 5).
func cmdRestyle(args []string) error {
	if isStreamDiffusionV2(args) {
		return cmdRestyleVideo(args)
	}
	fs := flag.NewFlagSet("restyle", flag.ContinueOnError)
	model := fs.String("model", "stabilityai/sdxl-turbo", "pipeline repo or folder (stabilityai/sdxl-turbo, stabilityai/sd-turbo: non-commercial licences; any SD 1.x / 2.x / SDXL pipeline with an LCM-LoRA)")
	var loras loraFlags
	fs.Var(&loras, "lora", "a style LoRA as file=weight (repeatable; a .safetensors file or org/repo[:file]); a name with lcm switches the sampler to LCM")
	depth := fs.String("depth", "", "depth map PNG for the ControlNet (keeps the frame's geometry)")
	controlnet := fs.String("controlnet", "", "depth ControlNet repo (default with -depth: diffusers/controlnet-depth-sdxl-1.0-small for SDXL, lllyasviel/control_v11f1p_sd15_depth otherwise)")
	controlScale := fs.Float64("control-scale", 0.8, "ControlNet conditioning scale")
	strength := fs.Float64("strength", 0.5, "denoising strength: 0.3 keeps the frame, 0.6 restyles more")
	steps := fs.Int("steps", 2, "sampler steps before strength (2 at strength 0.5: one UNet call; LCM-LoRA: 4-8)")
	guidance := fs.Float64("guidance", 0, "classifier-free guidance (0: none, as turbo and LCM want)")
	prompt := fs.String("prompt", "", "style prompt (default: from the LoRA names, e.g. \"neon, night\")")
	negative := fs.String("negative", "", "negative prompt (with -guidance above 1)")
	sampler := fs.String("sampler", "", "euler, euler_a, lcm or ddim (default: lcm with an LCM-LoRA, else the repo's scheduler)")
	seed := fs.Uint64("seed", 0, "noise seed (the same noise every frame)")
	bench := fs.Int("bench", 0, "time this many 512 x 512 frames (after one warm-up) and report ms per frame")
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	f32 := fs.Bool("f32", false, "the same as -dtype f32")
	dt := fs.String("dtype", "", "f32, bf16 or f16 (CUDA): the type of the convolutions and matrix products (default: f16 on CUDA, f32 on the CPU)")
	tinyVAE := fs.Bool("tiny-vae", false, "encode and decode the frames with the tiny autoencoder (TAESD / TAESDXL, 10 MB): much faster, a little less detail")
	tinyRepo := fs.String("tiny-vae-repo", "", "another AutoencoderTiny repo or folder for -tiny-vae")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light restyle [flags] <in.png> [out.png]\n\nRestyles a frame (or, with -bench, times N frames) through few-step image-to-image\nwith live style LoRAs, e.g.\n  light restyle -model stabilityai/sdxl-turbo -lora neon.safetensors=0.8 -lora night.safetensors=0.2 -depth depth.png -strength 0.5 in.png out.png\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() < 1 || fs.NArg() > 2 {
		fs.Usage()
		return errors.New("want an input frame and optionally an output PNG")
	}
	in := fs.Arg(0)
	out := fs.Arg(1)
	if out == "" {
		out = strings.TrimSuffix(in, filepath.Ext(in)) + "_restyled.png"
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	frame, err := engine.LoadImageUpright(in)
	if err != nil {
		return err
	}
	var depthImg image.Image
	if *depth != "" {
		if depthImg, err = engine.LoadImageUpright(*depth); err != nil {
			return err
		}
	}

	// LoRAs and the sampler.
	type spec struct {
		path string
		w    float64
	}
	var specs []spec
	lcm := false
	for _, s := range loras {
		path, w := s, 1.0
		if i := strings.LastIndex(s, "="); i > 0 {
			v, err := strconv.ParseFloat(s[i+1:], 64)
			if err != nil {
				return fmt.Errorf("-lora %s: weight: %w", s, err)
			}
			path, w = s[:i], v
		}
		specs = append(specs, spec{path, w})
		if strings.Contains(strings.ToLower(path), "lcm") {
			lcm = true
		}
	}
	class := pipelineClassOf(*model)
	xl := strings.HasPrefix(class, "StableDiffusionXL")
	wdt := dtype.F32
	if !*f32 && (device.IsCUDA(d) || xl && d.Kind() != device.KindCPU) {
		wdt = dtype.F16 // as fast as BF16, and closer to F32
	}
	switch strings.ToLower(*dt) {
	case "":
	case "f32":
		wdt = dtype.F32
	case "bf16":
		wdt = dtype.BF16
	case "f16":
		wdt = dtype.F16
	default:
		return fmt.Errorf("-dtype %s: want f32, bf16 or f16", *dt)
	}
	if *f32 && wdt != dtype.F32 {
		return fmt.Errorf("-f32 and -dtype %s contradict each other", *dt)
	}
	t0 := time.Now()
	o := models.RestyleOptions{Prompt: *prompt, Negative: *negative, Steps: *steps, Strength: float32(*strength),
		Guidance: float32(*guidance), Seed: *seed, ControlScale: float32(*controlScale)}
	var rs *models.Restyler
	var base models.SDSamplerConfig
	if xl {
		sd, err := models.LoadSDXLFromHF(*model, wdt, d)
		if err != nil {
			return err
		}
		base = sd.Sampler
		rs = models.NewRestylerXL(sd, o, d)
	} else {
		sd, err := models.LoadSD15FromHFWithDType(*model, wdt, d)
		if err != nil {
			return err
		}
		base = sd.Sampler
		rs = models.NewRestyler(sd, o, d)
	}
	vae := "its VAE"
	if *tinyVAE || *tinyRepo != "" {
		if vae = *tinyRepo; vae == "" {
			vae = models.TinyVAERepoSD
			if xl {
				vae = models.TinyVAERepoSDXL
			}
		}
		// In F32 whatever -dtype says: cuDNN has a faster algorithm for these
		// convolutions there, so 16 bits gain nothing.
		tv, err := models.LoadTinyVAE(vae, dtype.F32, d)
		if err != nil {
			return fmt.Errorf("-tiny-vae: %w", err)
		}
		if err := rs.SetTinyVAE(tv); err != nil {
			return fmt.Errorf("-tiny-vae %s: %w", vae, err)
		}
	}
	name := *sampler
	if name == "" && lcm {
		name = "lcm"
	}
	if name != "" {
		class, err := models.SDSamplerByName(name)
		if err != nil {
			return fmt.Errorf("-sampler: %w", err)
		}
		c := base.With(class)
		if class != models.SamplerLCM && class != models.SamplerDDIM {
			c.Spacing = "trailing"
		}
		sp := rs.Options()
		sp.Sampler = &c
		rs.SetOptions(sp)
	}
	if depthImg != nil {
		cr := *controlnet
		if cr == "" {
			cr = "lllyasviel/control_v11f1p_sd15_depth"
			if xl {
				cr = "diffusers/controlnet-depth-sdxl-1.0-small"
			}
		}
		net, err := models.LoadSDControlNet(cr, wdt, d)
		if err != nil {
			return fmt.Errorf("controlnet %s: %w", cr, err)
		}
		rs.SetControl(net, float32(*controlScale))
	}
	var names []string
	for _, s := range specs {
		l, err := models.LoadSDLoRA(s.path)
		if err != nil {
			return fmt.Errorf("-lora %s: %w", s.path, err)
		}
		if err := rs.AddLoRA(l, s.w); err != nil {
			return fmt.Errorf("-lora %s: %w", s.path, err)
		}
		if len(l.Skipped) > 0 {
			fmt.Fprintf(os.Stderr, "%s: %d tensors not used\n", l.Name, len(l.Skipped))
		}
		if !strings.Contains(strings.ToLower(l.Name), "lcm") {
			names = append(names, strings.TrimSuffix(filepath.Base(l.Name), ".safetensors"))
		}
	}
	if *prompt == "" {
		p := "a video game frame"
		if len(names) > 0 {
			p += ", " + strings.Join(names, ", ") + " style"
		}
		rs.SetPrompt(p, *negative)
	}
	fmt.Fprintf(os.Stderr, "loaded %s (%s, %s) with %s and %d LoRAs in %.1f s\n", *model, devName(d), wdt, vae, len(specs), time.Since(t0).Seconds())

	// The CLI collects at 25 % growth, for the loads' sake; a frame's buffers
	// would then mean a collection every frame or two.
	if os.Getenv("GOGC") == "" {
		defer debug.SetGCPercent(debug.SetGCPercent(400))
	}
	if *bench > 0 {
		f512 := resizeNearest(frame, 512, 512)
		var d512 image.Image
		if depthImg != nil {
			d512 = resizeNearest(depthImg, 512, 512)
		}
		for range 4 {
			if _, err := rs.Frame(models.RestyleFrame{Image: f512, Control: d512}); err != nil { // warm-up: kernels, prompt, then the frame's graphs
				return err
			}
		}
		t1 := time.Now()
		for range *bench {
			if _, err := rs.Frame(models.RestyleFrame{Image: f512, Control: d512}); err != nil {
				return err
			}
		}
		ms := float64(time.Since(t1).Microseconds()) / 1000 / float64(*bench)
		fmt.Printf("%d frames 512x512 on %s: %.1f ms per frame (%.1f fps)\n", *bench, devName(d), ms, 1000/ms)
		return nil
	}
	t1 := time.Now()
	hwc, err := rs.Frame(models.RestyleFrame{Image: frame, Control: depthImg})
	if err != nil {
		return err
	}
	if err := saveHWC(out, hwc); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s in %.0f ms\n", out, float64(time.Since(t1).Microseconds())/1000)
	return nil
}

// saveHWC writes an (H, W, 3) image in [0, 1] as a PNG.
func saveHWC(path string, hwc *tensor.Tensor) error {
	chw, err := hwc.Permute(2, 0, 1)
	if err != nil {
		return err
	}
	if chw, err = chw.Contiguous(); err != nil {
		return err
	}
	if chw, err = chw.Reshape(1, 3, hwc.Dim(0), hwc.Dim(1)); err != nil {
		return err
	}
	im, err := diffusion.Image{Pixels: chw}.RGBA()
	if err != nil {
		return err
	}
	return savePNG(path, im)
}

// resizeNearest is a nearest-neighbour resize (the benchmark's 512 x 512 frame).
func resizeNearest(src image.Image, w, h int) image.Image {
	b := src.Bounds()
	dst := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			dst.Set(x, y, src.At(b.Min.X+x*b.Dx()/w, b.Min.Y+y*b.Dy()/h))
		}
	}
	return dst
}

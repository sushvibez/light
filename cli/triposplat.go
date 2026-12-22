package cli

import (
	"flag"
	"fmt"
	"image/color"
	"os"
	"strings"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/splat"
)

// cmdTripoSplat turns one image of an object into 3D Gaussians
// (VAST-AI/TripoSplat).
func cmdTripoSplat(args []string) error {
	fs := flag.NewFlagSet("triposplat", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "", "output PLY (default: <image name>.ply); the cropped input is written next to it as <name>_input.png")
	repo := fs.String("repo", "VAST-AI/TripoSplat", "TripoSplat weights: a Hub repo or a folder with its layout (diffusion_models/, vae/, clip_vision/, background_removal/)")
	seed := fs.Uint64("seed", 42, "noise seed (Light's generator: not upstream's torch streams)")
	steps := fs.Int("steps", 20, "sampling steps (upstream recommends 10 to 20)")
	guidance := fs.Float64("guidance", 3, "classifier-free guidance scale (diffusers' convention: 1 or less disables)")
	shift := fs.Float64("shift", 3, "time shift: higher spends more steps at high noise")
	n := fs.Int("num-gaussians", 262144, "32768 to 262144, rounded to a multiple of 32")
	splatOut := fs.Bool("splat", false, "also write <name>.splat (the 32-byte-per-splat format web viewers load)")
	f32 := fs.Bool("f32", false, "keep F32 weights (default: the released 16-bit weights, F32 compute except CUDA's FP16 GEMMs)")
	views := fs.Int("views", 4, "also render this many turntable views from the predicted camera into <name>_views.png (0: none)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light triposplat [flags] <image>\n\nOne image of an object to a 3D Gaussian splat (.ply as TripoSplat's save_ply, y up). An image with a transparent background is used as is; any other (a photo, a render on a plain background) has its background removed by BiRefNet (the repo's background_removal/birefnet.safetensors) first.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("want one image")
	}
	count, err := diffusion.TripoSplatGaussianCount(*n)
	if err != nil {
		return err
	}
	in := fs.Arg(0)
	if *out == "" {
		*out = strings.TrimSuffix(in, ext(in)) + ".ply"
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	img, err := engine.LoadImage(in)
	if err != nil {
		return err
	}
	t0 := time.Now()
	p, err := diffusion.LoadTripoSplatPipeline(*repo, d, diffusion.TripoSplatLoadOptions{Storage16: !*f32, BiRefNet: !diffusion.HasAlpha(img)})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded TripoSplat in %.1f s\n", time.Since(t0).Seconds())
	g := *guidance
	if g == 0 {
		g = 1 // TripoSplatOptions: 0 means the default
	}
	t1 := time.Now()
	res, err := p.Generate(diffusion.TripoSplatOptions{Image: img, Seed: *seed, Steps: *steps, Guidance: g, Shift: *shift,
		NumGaussians: count, Step: stepPrinter("")})
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	ig := res.Gaussians
	fmt.Fprintf(os.Stderr, "generated %d Gaussians in %.1f s\n", ig.N(), time.Since(t1).Seconds())
	sg := &splat.Gaussians{XYZ: ig.XYZ, FeaturesDC: ig.FeaturesDC, Scaling: ig.Scaling, Rotation: ig.Rotation, Opacity: ig.Opacity}
	if err := splat.WriteTripoSplatPLY(*out, sg); err != nil {
		return err
	}
	base := strings.TrimSuffix(*out, ".ply")
	if *splatOut {
		if err := splat.WriteSplat(base+".splat", sg); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote %s.splat\n", base)
	}
	if err := savePNG(base+"_input.png", res.Input); err != nil {
		return err
	}
	c := res.Camera
	if *views > 0 {
		im := splat.Turntable(sg, splat.Camera{Yaw: c.Yaw, Pitch: c.Pitch, Radius: c.Radius, FOV: c.FOV}, *views, 384, 384,
			color.NRGBA{255, 255, 255, 255})
		if err := savePNG(base+"_views.png", im); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote %s_views.png\n", base)
	}
	fmt.Fprintf(os.Stderr, "wrote %s and %s_input.png\ncamera: yaw %.3f rad, pitch %.3f rad, radius %.3f, fov %.1f deg\n", *out, base, c.Yaw, c.Pitch, c.Radius, c.FOV)
	return nil
}

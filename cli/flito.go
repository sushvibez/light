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
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/splat"
)

// cmdFLiTo turns one image of an object into 3D Gaussians with Apple's
// FLiTo (apple/FLiTo, one generator step).
func cmdFLiTo(args []string) error {
	fs := flag.NewFlagSet("flito", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "", "output PLY (default: <image name>.ply); the conditioning image is written next to it as <name>_input.png")
	repo := fs.String("repo", "apple/FLiTo", "FLiTo weights: a Hub repo or a folder")
	ckpt := fs.String("ckpt", "flito_1step.ckpt", "checkpoint in the repo, or a local .ckpt")
	dino := fs.String("dinov2", "", "DINOv2 encoder (default facebook/dinov2-with-registers-large)")
	trellis := fs.String("trellis", "", "repo with TRELLIS's sparse-structure decoder (default microsoft/TRELLIS-image-large)")
	matte := fs.String("matte", "", "background remover for images without transparency (default briaai/RMBG-2.0, as the release); \"none\" refuses such images")
	seed := fs.Uint64("seed", 42, "noise seed (Light's generator: the same seed does not give the release's torch noise)")
	steps := fs.Int("steps", 1, "generator steps (flito_1step is distilled for 1)")
	views := fs.Int("views", 4, "also render this many turntable views into <name>_views.png (0: none)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light flito [flags] <image>\n\nOne image of an object to 3D Gaussians with Apple's FLiTo (research licence, non-commercial): a .ply in the release's 3DGS layout (degree-3 colours, quaternions in x, y, z, w order, the model's own frame). An image without transparency has its background removed by RMBG-2.0 first, as the release does.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("want one image")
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
	o := diffusion.FLiToLoadOptions{Checkpoint: *ckpt, DINOv2: *dino, Trellis: *trellis, Matte: *matte}
	if *matte == "none" || diffusion.HasAlpha(img) {
		o.Matte, o.NoMatte = "", true
	}
	t0 := time.Now()
	p, err := diffusion.LoadFLiToPipeline(*repo, d, o)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded FLiTo in %.1f s\n", time.Since(t0).Seconds())
	t1 := time.Now()
	res, err := p.Generate(diffusion.FLiToOptions{Image: img, Seed: *seed, Steps: *steps})
	if err != nil {
		return err
	}
	g := res.Gaussians
	fmt.Fprintf(os.Stderr, "%d occupied voxels, %d Gaussians in %.1f s\n", len(res.Cells), len(g.Opacity), time.Since(t1).Seconds())
	if err := g.WritePLY(*out); err != nil {
		return err
	}
	base := strings.TrimSuffix(*out, ".ply")
	if err := savePNG(base+"_input.png", res.Input); err != nil {
		return err
	}
	if *views > 0 {
		// TRELLIS's render_video camera at twice the distance: FLiTo's grid spans
		// [-1, 1], TRELLIS's [-0.5, 0.5].
		im := splat.Turntable(flitoSplat(g), splat.Camera{Yaw: 0, Pitch: 0.25, Radius: 4, FOV: 40}, *views, 384, 384,
			color.NRGBA{255, 255, 255, 255})
		if err := savePNG(base+"_views.png", im); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote %s_views.png\n", base)
	}
	fmt.Fprintf(os.Stderr, "wrote %s and %s_input.png\n", *out, base)
	return nil
}

// flitoSplat is g as Light's degree-0 renderer takes it (z up, as TRELLIS's
// grid that FLiTo decodes into; quaternions w, x, y, z).
func flitoSplat(g *models.FLiToGaussians) *splat.Gaussians {
	n := len(g.Opacity)
	nsh := (g.SHDegree + 1) * (g.SHDegree + 1)
	s := &splat.Gaussians{XYZ: g.XYZ, Scaling: g.Scaling, Opacity: g.Opacity,
		FeaturesDC: make([]float32, 3*n), Rotation: make([]float32, 4*n)}
	for i := range n {
		copy(s.FeaturesDC[3*i:3*i+3], g.SH[i*nsh*3:i*nsh*3+3])
		q := g.Rotation[4*i : 4*i+4]
		s.Rotation[4*i], s.Rotation[4*i+1], s.Rotation[4*i+2], s.Rotation[4*i+3] = q[3], q[0], q[1], q[2]
	}
	return s
}

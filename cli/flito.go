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
	"github.com/sushvibez/light/mesh"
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
	ckpt := fs.String("ckpt", "flito_1step.ckpt", "checkpoint in the repo, or a local .ckpt: flito_1step, flito_4step_mfinit, flito_4step_dmdinit or flito_teacher_fm (.ckpt), each sampled with the release's recipe")
	dino := fs.String("dinov2", "", "DINOv2 encoder (default facebook/dinov2-with-registers-large)")
	trellis := fs.String("trellis", "", "repo with TRELLIS's sparse-structure decoder (default microsoft/TRELLIS-image-large)")
	matte := fs.String("matte", "", "background remover for images without transparency (default briaai/RMBG-2.0, as the release); \"none\" refuses such images")
	seed := fs.Uint64("seed", 42, "noise seed (Light's generator: the same seed does not give the release's torch noise)")
	steps := fs.Int("steps", 0, "generator steps (default the checkpoint's: 1, 4, 4 and 25)")
	solver := fs.String("solver", "", "flow-matching checkpoints: euler or heun (default the checkpoint's: dmdinit euler, the teacher heun)")
	cfgScale := fs.Float64("cfg", 0, "flow-matching checkpoints: guidance scale (default the checkpoint's: dmdinit 1, none; the teacher 3)")
	views := fs.Int("views", 4, "also render this many turntable views into <name>_views.png (0: none)")
	decon := fs.Bool("decontaminate", false, "for an image whose background is removed: replace the colours by the estimated foreground (pymatting's multi-level estimate, the demo's option, off by default as there)")
	meshOut := fs.String("mesh", "", "also write the tokenizer's FlexiCubes mesh (the release demo's SDF mesh), coloured from the Gaussians: .glb, .obj or .ply")
	meshCells := fs.String("mesh-cells", "finetuned", "the mesh's cells: finetuned (lito_new_ft_voxel.ckpt's voxel decoder, fine-tuned on mesh occupancy, as the demo; 1.1 GB) or original (the Gaussians' cells)")
	meshVoxel := fs.String("mesh-voxel", "", "checkpoint with the fine-tuned voxel decoder (default lito_new_ft_voxel.ckpt in the repo)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light flito [flags] <image>\n\nOne image of an object to 3D Gaussians with Apple's FLiTo (research licence, non-commercial): a .ply in the release's 3DGS layout (degree-3 colours, quaternions in x, y, z, w order, the model's own frame) and, with -mesh, a vertex-coloured triangle mesh in the same frame (z up; a GLB stores linear colours, as the release's). An image without transparency has its background removed by RMBG-2.0 first, as the release does.\n\nflags:")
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
	if *meshOut != "" {
		switch strings.ToLower(ext(*meshOut)) {
		case ".glb", ".obj", ".ply":
		default:
			return fmt.Errorf("-mesh %s: want a .glb, .obj or .ply file", *meshOut)
		}
	}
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
	o := diffusion.FLiToLoadOptions{Checkpoint: *ckpt, DINOv2: *dino, Trellis: *trellis, Matte: *matte,
		Mesh: *meshOut != "", MeshCells: *meshCells, MeshVoxel: *meshVoxel}
	if *matte == "none" || diffusion.HasAlpha(img) {
		o.Matte, o.NoMatte = "", true
	}
	t0 := time.Now()
	p, err := diffusion.LoadFLiToPipeline(*repo, d, o)
	if err != nil {
		return err
	}
	p.Decontaminate = *decon
	smp, err := p.Sampler(models.FLiToSampler{Steps: *steps, Method: *solver, CFGScale: float32(*cfgScale)})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded FLiTo in %.1f s; sampling %d %s steps", time.Since(t0).Seconds(), smp.Steps, smp.Method)
	if smp.CFGScale > 1 {
		fmt.Fprintf(os.Stderr, " at CFG %g", smp.CFGScale)
	}
	fmt.Fprintln(os.Stderr)
	t1 := time.Now()
	res, err := p.Generate(diffusion.FLiToOptions{Image: img, Seed: *seed, Mesh: *meshOut != "",
		Sampler: models.FLiToSampler{Steps: *steps, Method: *solver, CFGScale: float32(*cfgScale)}})
	if err != nil {
		return err
	}
	g := res.Gaussians
	fmt.Fprintf(os.Stderr, "%d occupied voxels, %d Gaussians in %.1f s\n", len(res.Cells), len(g.Opacity), time.Since(t1).Seconds())
	if err := g.WritePLY(*out); err != nil {
		return err
	}
	if res.Mesh != nil {
		m := res.Mesh
		if strings.EqualFold(ext(*meshOut), ".glb") {
			c := *m
			c.Colors = models.SRGBToLinear(m.Colors)
			m = &c
		}
		if err := mesh.Write(*meshOut, m); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote %s: %d cells, %d vertices, %d faces\n", *meshOut, res.MeshCells, m.NumVertices(), m.NumFaces())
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

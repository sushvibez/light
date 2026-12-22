package cli

import (
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/models"
)

// cmdTrellis2 turns one image of an object into a mesh with per-vertex PBR
// attributes (microsoft/TRELLIS.2-4B: sparse structure, shape and texture
// structured latents, the flexible-dual-grid shape decoder and the PBR
// voxel decoder).
func cmdTrellis2(args []string) error {
	fs := flag.NewFlagSet("trellis2", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "", "output mesh: .glb, .obj or .ply with vertex colours (the PBR base colour), y up as TRELLIS.2's GLB (default: <image name>.glb); the encoder's input is written next to it as <name>_input.png")
	repo := fs.String("repo", "microsoft/TRELLIS.2-4B", "TRELLIS.2 weights: a Hub repo or a folder (pipeline.json, ckpts/)")
	typ := fs.String("type", "", "pipeline type: 512, 1024, 1024_cascade or 1536_cascade (default: pipeline.json's, 1024_cascade)")
	dino := fs.String("dinov3", "", "DINOv3 encoder repo or folder (default: pipeline.json's, facebook/dinov3-vitl16-pretrain-lvd1689m; gated on the Hub)")
	seed := fs.Uint64("seed", 42, "noise seed (Light's generator: the same seed does not give TRELLIS.2's torch noise)")
	ssSteps := fs.Int("ss-steps", 0, "sparse-structure sampling steps (default: pipeline.json's, 12)")
	shapeSteps := fs.Int("shape-steps", 0, "shape latent sampling steps (default: pipeline.json's, 12)")
	texSteps := fs.Int("tex-steps", 0, "texture latent sampling steps (default: pipeline.json's, 12)")
	ssCFG := fs.Float64("ss-cfg", 0, "sparse-structure guidance strength (default: pipeline.json's, 7.5)")
	shapeCFG := fs.Float64("shape-cfg", 0, "shape guidance strength (default: pipeline.json's, 7.5)")
	texCFG := fs.Float64("tex-cfg", 0, "texture guidance strength (default: pipeline.json's, 1: none)")
	holes := fs.Float64("fill-holes", 0, "close holes with a perimeter below this (default 0.03 as Mesh.fill_holes; negative: keep them)")
	faces := fs.Int("faces", 0, "decimate to at most this many faces (quadric collapses; 0: keep the full mesh), colours re-sampled from the PBR voxels")
	pre := fs.Bool("preprocessed", false, "the image is already the square composited crop (skip the alpha crop)")
	f32 := fs.Bool("f32", false, "keep F32 weights (default: 16-bit weight storage, F32 compute)")
	matte := fs.String("matte", "speridlabs/idol", "BiRefNet weights for images without a transparent background: a repo or folder with birefnet.safetensors or model.safetensors, or a .safetensors file (empty refuses such images; TRELLIS.2 uses briaai/RMBG-2.0)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light trellis2 [flags] <image>\n\nOne image of an object to a triangle mesh with PBR attributes per vertex (base colour, metallic, roughness, alpha, sampled from TRELLIS.2's PBR voxels); the file keeps the base colour as vertex colours. TRELLIS.2's own GLB export (remeshing, UV unwrap, baked textures) is not ported.\n\nflags:")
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
		*out = strings.TrimSuffix(in, ext(in)) + ".glb"
	}
	if e := strings.ToLower(ext(*out)); e != ".obj" && e != ".ply" && e != ".glb" {
		return fmt.Errorf("-o %s: want a .glb, .obj or .ply file", *out)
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
	p, err := diffusion.LoadTrellis2Pipeline(*repo, d, diffusion.Trellis2LoadOptions{Type: *typ, DINOv3: *dino, Storage16: !*f32,
		Matte: matteFor(img, *matte, *pre)})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded TRELLIS.2 (%s) in %.1f s\n", p.Type, time.Since(t0).Seconds())
	t1 := time.Now()
	res, err := p.Generate(diffusion.Trellis2Options{Image: img, Preprocessed: *pre, Seed: *seed,
		SSSteps: *ssSteps, ShapeSteps: *shapeSteps, TexSteps: *texSteps,
		SSGuidance: *ssCFG, ShapeGuidance: *shapeCFG, TexGuidance: *texCFG, FillHoles: *holes,
		Step: func(stage string, i, n int) { fmt.Fprintf(os.Stderr, "\r%s step %d/%d   ", stage, i+1, n) }})
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	m := res.Mesh
	fmt.Fprintf(os.Stderr, "%d sparse-structure voxels, %d PBR voxels at %d³, mesh %d vertices / %d faces in %.1f s\n",
		len(res.Coords), len(res.Voxels), res.Res, m.NumVertices(), m.NumFaces(), time.Since(t1).Seconds())
	if *faces > 0 && m.NumFaces() > *faces {
		m, _ = mesh.Decimate(m, *faces)
		m.Colors = models.Trellis2SampleVoxels(res.Voxels, res.Attrs, 6, res.Res, m.Vertices)
		m.ColorChannels = 6
		fmt.Fprintf(os.Stderr, "decimated to %d vertices / %d faces\n", m.NumVertices(), m.NumFaces())
	}
	if err := mesh.Write(*out, m.YUp()); err != nil {
		return err
	}
	base := strings.TrimSuffix(*out, ext(*out))
	if err := savePNG(base+"_input.png", res.Input); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s and %s_input.png\n", *out, base)
	return nil
}

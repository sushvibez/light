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

// cmdPixal3D turns one image of an object into a mesh with per-vertex PBR
// attributes (TencentARC/Pixal3D: TRELLIS.2's networks with pixel-aligned
// image features).
func cmdPixal3D(args []string) error {
	fs := flag.NewFlagSet("pixal3d", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "", "output mesh: .glb, .obj or .ply with vertex colours (the PBR base colour), oriented as Pixal3D's GLB (default: <image name>.glb); the encoder's input is written next to it as <name>_input.png")
	repo := fs.String("repo", "TencentARC/Pixal3D", "Pixal3D weights: a Hub repo or a folder (pipeline.json, ckpts/)")
	typ := fs.String("type", "", "pipeline type: 1024_cascade or 1536_cascade (default: pipeline.json's, 1536_cascade)")
	dino := fs.String("dinov3", "camenduru/dinov3-vitl16-pretrain-lvd1689m", "DINOv3 ViT-L/16 repo or folder (Pixal3D's inference.py uses this ungated copy of facebook/dinov3-vitl16-pretrain-lvd1689m)")
	naf := fs.String("naf", "", "NAF upsampler weights: naf_release.pth from https://github.com/valeoai/NAF/releases/download/model/naf_release.pth (2.7 MB), or a .safetensors state dict (default: naf_release.pth or naf.safetensors in the -repo folder)")
	fov := fs.Float64("fov", 0.8575560450553894, "the camera's horizontal field of view in radians (Pixal3D estimates it with MoGe-2, not ported; its README suggests 0.2 when the result looks distorted)")
	dist := fs.Float64("distance", 0, "camera distance (default: the one inference.py derives from -fov, framing the object across the image)")
	scale := fs.Float64("mesh-scale", 1, "mesh scale of the camera model")
	seed := fs.Uint64("seed", 42, "noise seed (Light's generator: the same seed does not give Pixal3D's torch noise)")
	ssSteps := fs.Int("ss-steps", 0, "sparse-structure sampling steps (default: pipeline.json's, 12)")
	shapeSteps := fs.Int("shape-steps", 0, "shape latent sampling steps (default: pipeline.json's, 12)")
	texSteps := fs.Int("tex-steps", 0, "texture latent sampling steps (default: pipeline.json's, 12)")
	ssCFG := fs.Float64("ss-cfg", 0, "sparse-structure guidance strength (default: pipeline.json's, 7.5)")
	shapeCFG := fs.Float64("shape-cfg", 0, "shape guidance strength (default: pipeline.json's, 7.5)")
	texCFG := fs.Float64("tex-cfg", 0, "texture guidance strength (default: pipeline.json's, 1: none)")
	maxTok := fs.Int("max-tokens", 0, "HR token budget of the cascade (default 49152; the resolution drops by 128 until under it)")
	holes := fs.Float64("fill-holes", 0, "close holes with a perimeter below this (default 0.03 as Mesh.fill_holes; negative: keep them)")
	faces := fs.Int("faces", 0, "decimate to at most this many faces (quadric collapses; 0: keep the full mesh), colours re-sampled from the PBR voxels")
	pre := fs.Bool("preprocessed", false, "the image is already the square composited crop (skip the alpha crop)")
	f32 := fs.Bool("f32", false, "keep F32 weights (default: 16-bit weight storage, F32 compute)")
	matte := fs.String("matte", "speridlabs/idol", "BiRefNet weights for images without a transparent background: a repo or folder with birefnet.safetensors or model.safetensors, or a .safetensors file (empty refuses such images; Pixal3D uses briaai/RMBG-2.0)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light pixal3d [flags] <image>\n\nOne image of an object to a triangle mesh with PBR attributes per vertex (Pixal3D: TRELLIS.2's networks conditioned on image features projected to each voxel through the camera); the file keeps the base colour as vertex colours. The remeshing, UV unwrap and texture baking of Pixal3D's GLB export are not ported.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("want one image")
	}
	if *fov <= 0 || *fov >= 3.1 {
		return fmt.Errorf("-fov %g: want a field of view in radians", *fov)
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
	cam := models.Pixal3DCamera{FOV: *fov, Distance: *dist, MeshScale: *scale}
	if cam.Distance <= 0 {
		cam.Distance = models.Pixal3DDistance(*fov, *scale, 512, 0)
	}
	t0 := time.Now()
	p, err := diffusion.LoadPixal3DPipeline(*repo, d, diffusion.Pixal3DLoadOptions{NAF: *naf,
		Trellis2LoadOptions: diffusion.Trellis2LoadOptions{Type: *typ, DINOv3: *dino, Storage16: !*f32, Matte: matteFor(img, *matte, *pre)}})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded Pixal3D (%s) in %.1f s; camera fov %.4f rad, distance %.4f\n", p.Type, time.Since(t0).Seconds(), cam.FOV, cam.Distance)
	t1 := time.Now()
	res, err := p.Generate(diffusion.Pixal3DOptions{Image: img, Preprocessed: *pre, Camera: cam, Seed: *seed,
		SSSteps: *ssSteps, ShapeSteps: *shapeSteps, TexSteps: *texSteps,
		SSGuidance: *ssCFG, ShapeGuidance: *shapeCFG, TexGuidance: *texCFG, FillHoles: *holes, MaxTokens: *maxTok,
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
	if err := mesh.Write(*out, pixal3dGLBFrame(m)); err != nil {
		return err
	}
	base := strings.TrimSuffix(*out, ext(*out))
	if err := savePNG(base+"_input.png", res.Input); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s and %s_input.png\n", *out, base)
	return nil
}

// pixal3dGLBFrame is inference.py's GLB orientation: to_glb's (x, y, z) →
// (x, z, −y), then its [[−1, 0, 0], [0, 0, −1], [0, −1, 0]] transform:
// together (x, y, z) → (−x, y, −z) (Pixal3D's voxel grid has y up).
func pixal3dGLBFrame(m *mesh.Mesh) *mesh.Mesh {
	out := *m
	out.Vertices = make([]float32, len(m.Vertices))
	for i := 0; i+2 < len(m.Vertices); i += 3 {
		out.Vertices[i], out.Vertices[i+1], out.Vertices[i+2] = -m.Vertices[i], m.Vertices[i+1], -m.Vertices[i+2]
	}
	return &out
}

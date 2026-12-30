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
)

// cmdDirect3D refines an aligned coarse mesh into a detailed one from a
// reference image (wushuang98/Direct3D-V3-1.1 or Direct3D-V3).
func cmdDirect3D(args []string) error {
	fs := flag.NewFlagSet("direct3d", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "", "output mesh: .glb, .obj or .ply (default: <image name>.glb); the encoder's input is written next to it as <name>_input.png")
	repo := fs.String("repo", "wushuang98/Direct3D-V3-1.1", "weights: a Hub repo or a folder (model_index.json, shape_transformers_<res>/); wushuang98/Direct3D-V3 is the first release")
	coarse := fs.String("coarse", "", "the coarse mesh aligned with the image (.obj or .ply; required: VecShape, the release's coarse-mesh generator, is not ported)")
	dino := fs.String("dinov3", "", "DINOv3 ViT-H+/16 repo or folder (default: model_index.json's, facebook/dinov3-vith16plus-pretrain-lvd1689m, gated)")
	matte := fs.String("matte", "ZhengPeng7/BiRefNet", "BiRefNet weights (repo, folder or .safetensors) that cut the object out, as the release does for every image; empty: use the image's own alpha")
	res := fs.Int("res", 1024, "output resolution: 512, 1024 or 1536 (the cascade runs every stage up to it)")
	steps := fs.Int("steps", 0, "sampling steps of every stage (default: each stage's config, 15)")
	cfg := fs.Float64("cfg", -1, "guidance strength of every stage (default: each stage's config, 4)")
	maxTok := fs.Int("max-tokens", 180000, "patch budget per stage: the mesh shrinks by 1 % until under it (lower it when memory runs out)")
	faces := fs.Int("faces", 2000000, "decimate to at most this many faces (quadric collapses; the release uses pyfqmr); 0 keeps every face")
	seed := fs.Uint64("seed", 2026, "noise seed (Light's generator: not the release's torch noise)")
	views := fs.Int("views", 4, "also render this many turntable views into <name>_views.png (0: none)")
	f32 := fs.Bool("f32", false, "keep F32 weights (default: 16-bit weight storage, F32 compute)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light direct3d -coarse <mesh.obj> [flags] <image>\n\nRefine a coarse mesh into a detailed one (Direct3D-V3: latent-free SDF diffusion on the voxels near the surface, 512³ then 1024³ (then 1536³), each conditioned on DINOv3 features of the image). The release recommends a surface normal map or a white clay render of the object as the image, aligned with the coarse mesh.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("want one image")
	}
	if *coarse == "" {
		return fmt.Errorf("-coarse: give the coarse mesh aligned with the image")
	}
	if *res != 512 && *res != 1024 && *res != 1536 {
		return fmt.Errorf("-res %d: want 512, 1024 or 1536", *res)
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
	cm, err := mesh.Read(*coarse)
	if err != nil {
		return err
	}
	t0 := time.Now()
	p, err := diffusion.LoadDirect3DPipeline(*repo, d, diffusion.Direct3DLoadOptions{DINOv3: *dino, Matte: *matte, Storage16: !*f32, MaxStage: *res})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded Direct3D-V3 encoders in %.1f s; coarse mesh %d vertices / %d faces\n", time.Since(t0).Seconds(), cm.NumVertices(), cm.NumFaces())
	o := diffusion.Direct3DOptions{Image: img, Foreground: *matte == "", Coarse: cm, Resolution: *res, MaxTokens: *maxTok, Seed: *seed,
		Steps: map[int]int{}, Guidance: map[int]float64{},
		Step: func(stage, i, n int) { fmt.Fprintf(os.Stderr, "\r%d³ step %d/%d   ", stage, i+1, n) },
		Stage: func(stage int, coords [][3]int32, _ []float32, m *mesh.Mesh) {
			fmt.Fprintf(os.Stderr, "\r%d³: %d patches -> %d vertices / %d faces (%.0f s)\n", stage, len(coords), m.NumVertices(), m.NumFaces(), time.Since(t0).Seconds())
		}}
	for _, s := range diffusion.Direct3DResolutions {
		if *steps > 0 {
			o.Steps[s] = *steps
		}
		if *cfg >= 0 {
			o.Guidance[s] = *cfg
		}
	}
	t1 := time.Now()
	r, err := p.Generate(o)
	if err != nil {
		return err
	}
	m := r.Mesh
	fmt.Fprintf(os.Stderr, "mesh %d vertices / %d faces in %.1f s\n", m.NumVertices(), m.NumFaces(), time.Since(t1).Seconds())
	if *faces > 0 && m.NumFaces() > *faces {
		m, _ = mesh.Decimate(mesh.Compact(m), *faces)
		fmt.Fprintf(os.Stderr, "decimated to %d vertices / %d faces\n", m.NumVertices(), m.NumFaces())
	}
	if err := mesh.Write(*out, m); err != nil {
		return err
	}
	base := strings.TrimSuffix(*out, ext(*out))
	if r.Input != nil {
		if err := savePNG(base+"_input.png", r.Input); err != nil {
			return err
		}
	}
	if *views > 0 {
		if err := savePNG(base+"_views.png", mesh.RenderViews(m, *views, 384, 384)); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "wrote %s\n", *out)
	return nil
}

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

// cmdAniGen turns one image of a character or object into a rigged mesh:
// a GLB with a skeleton and per-vertex skin weights (VAST-AI/AniGen). A
// command of its own rather than a `light trellis` flag: AniGen is a
// different pipeline end to end (DSINE normal conditioning, a dual
// shape + skeleton sparse structure, a three-branch SLat flow, its own
// decoders and rig post-processing) with its own repo layout (.pt state
// dicts under ckpts/anigen/), so none of trellis's flags or weights carry
// over.
func cmdAniGen(args []string) error {
	fs := flag.NewFlagSet("anigen", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "", "output GLB with the skeleton and skin weights (default: <image name>.glb); the encoder's inputs are written next to it as <name>_input.png and <name>_normal.png")
	repo := fs.String("repo", "VAST-AI/AniGen", "AniGen weights: a Hub repo or a folder with its ckpts/ tree (ckpts/anigen/*, ckpts/dsine/dsine.pt)")
	ssFlow := fs.String("ss-flow", "ss_flow_solo", "sparse-structure flow variant under ckpts/anigen: ss_flow_solo, ss_flow_duet or ss_flow_epic (epic's LoRA is not supported)")
	slatFlow := fs.String("slat-flow", "slat_flow_control", "SLat flow variant under ckpts/anigen: slat_flow_control (joint count) or slat_flow_auto")
	dino := fs.String("dinov2", "", "DINOv2 encoder repo or folder (default: facebook/dinov2-with-registers-large, the transformers port of dinov2_vitl14_reg)")
	seed := fs.Uint64("seed", 42, "noise seed (Light's generator: the same seed does not give AniGen's torch noise)")
	steps := fs.Int("steps", 25, "sampling steps of both stages (-ss-steps / -slat-steps override)")
	ssSteps := fs.Int("ss-steps", 0, "sparse-structure sampling steps (default: -steps)")
	slatSteps := fs.Int("slat-steps", 0, "structured-latent sampling steps (default: -steps)")
	ssCFG := fs.Float64("ss-cfg", 7.5, "sparse-structure guidance (negative disables)")
	slatCFG := fs.Float64("slat-cfg", 3, "structured-latent guidance (negative disables)")
	density := fs.Int("joints-density", 1, "joint density 0-4 (0: model's choice, then 10, 15, 25, 35 joints; slat_flow_control only)")
	joints := fs.Int("joints", 0, "joint count to ask for directly (overrides -joints-density; slat_flow_control only)")
	noFilter := fs.Bool("no-filter-skin", false, "keep every joint's weight (skip the skeleton-hop filter)")
	noSmooth := fs.Bool("no-smooth-skin", false, "skip the skin-weight smoothing over the mesh")
	smoothIters := fs.Int("smooth-iters", 100, "skin-weight smoothing iterations")
	simplify := fs.Float64("simplify", 0.95, "fraction of faces quadric decimation removes (AniGen's simplify_ratio; 0: keep the full mesh)")
	noFill := fs.Bool("no-fill-holes", false, "leave small boundary loops open (default: close loops of up to 32 edges)")
	f32 := fs.Bool("f32", false, "keep F32 weights (default: 16-bit weight storage, F32 compute)")
	matte := fs.String("matte", "ZhengPeng7/BiRefNet", "BiRefNet weights for images without a transparent background (AniGen uses rembg's birefnet-general): a repo or folder with model.safetensors or birefnet.safetensors, or a .safetensors file (empty refuses such images)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light anigen [flags] <image>\n\nOne image of a character or object to a rigged mesh: a GLB (y up) with vertex colours, a skeleton (joint nodes, inverse bind matrices) and per-vertex skin weights (JOINTS_0 / WEIGHTS_0), as AniGen's convert_to_glb_from_data writes it. An image with a transparent background is cropped by its alpha; any other has its background removed by BiRefNet first (-matte). Not ported: AniGen's mesh decimation / hole filling and texture baking (the mesh keeps its full FlexiCubes resolution and vertex colours).\n\nflags:")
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
	if strings.ToLower(ext(*out)) != ".glb" {
		return fmt.Errorf("-o %s: want a .glb file", *out)
	}
	if *density < 0 || *density > 4 {
		return fmt.Errorf("-joints-density %d: want 0-4", *density)
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	img, err := engine.LoadImage(in)
	if err != nil {
		return err
	}
	m := *matte
	if diffusion.HasAlpha(img) {
		m = ""
	}
	t0 := time.Now()
	p, err := diffusion.LoadAniGenPipeline(*repo, d, diffusion.AniGenLoadOptions{SSFlow: *ssFlow, SLatFlow: *slatFlow,
		DINOv2: *dino, Storage16: !*f32, Matte: m})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded AniGen in %.1f s\n", time.Since(t0).Seconds())
	pick := func(v int) int {
		if v > 0 {
			return v
		}
		return *steps
	}
	progress := func(stage string) func(i, n int) {
		return stepPrinter(stage + " ")
	}
	simp := *simplify
	if simp <= 0 {
		simp = -1
	}
	t1 := time.Now()
	r, err := p.Generate(diffusion.AniGenOptions{Image: img, Seed: *seed, SSSteps: pick(*ssSteps), SLatSteps: pick(*slatSteps),
		SSCFG: *ssCFG, SLatCFG: *slatCFG, JointsDensity: density, Joints: *joints, NoFilter: *noFilter, NoSmooth: *noSmooth,
		SmoothIters: *smoothIters, Simplify: simp, NoFillHoles: *noFill, SSStep: progress("sparse structure"), SLatStep: progress("structured latent")})
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%d shape / %d skeleton voxels, %d vertices, %d faces, %d joints in %.1f s\n", len(r.Coords), len(r.CoordsSkl),
		r.Mesh.NumVertices(), r.Mesh.NumFaces(), r.Skin.NumJoints(), time.Since(t1).Seconds())
	if err := mesh.WriteSkinnedGLB(*out, r.Mesh, r.Skin); err != nil {
		return err
	}
	base := strings.TrimSuffix(*out, ext(*out))
	if err := savePNG(base+"_input.png", r.Input); err != nil {
		return err
	}
	if err := savePNG(base+"_normal.png", r.Normal); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s, %s_input.png and %s_normal.png\n", *out, base, base)
	return nil
}

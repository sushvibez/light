package diffusion

import (
	"fmt"
	"image"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// Pixal3DPipeline is TencentARC/Pixal3D's Pixal3DImageTo3DPipeline (the
// TRELLIS.2-based main branch, MIT): TRELLIS.2's networks and samplers
// with pixel-aligned conditioning. Each stage encodes the image with
// DINOv3 (512 px for the sparse structure and the LR shape, 1024 px for
// the HR shape and the texture); the flows cross-attend to its CLS and
// register tokens only and add, per block, a projection of the image
// features sampled where each voxel projects into the image under the
// given camera (models.Pixal3DImage.Project). The shape and texture
// stages also sample NAF's upsampling of the DINOv3 patch map (to 512 px,
// and 1024 px for the texture). The cascade quantises the upsampled LR
// voxels with round((c + 0.5) / 512 · (res / 16 − 1)), unlike TRELLIS.2.
// The decoders (TRELLIS.2's own, byte-identical in the release) and the
// mesh extraction are TRELLIS.2's.
//
// Not ported: MoGe-2's camera estimation (inference.py's default; give
// the field of view, Pixal3DCamera), the multi-view pipeline, and as for
// TRELLIS.2, CuMesh's remeshing and o_voxel's texture baking.
type Pixal3DPipeline struct {
	*Trellis2Pipeline
	NAF    *models.NAF
	Stages Pixal3DStages
}

// Pixal3DStage is one stage's DinoV3ProjFeatureExtractor: the encoder's
// image size and NAF's output size (0: no NAF).
type Pixal3DStage struct{ ImageSize, NAFTarget int }

// Pixal3DStages are the four stages' image encoders (inference.py's
// IMAGE_COND_CONFIGS). The projection grids follow the tokens: the sparse
// structure's resolution, the sparse structure grid for the LR shape, and
// res / 16 for the HR shape and the texture.
type Pixal3DStages struct{ SS, ShapeLR, ShapeHR, Tex Pixal3DStage }

// Pixal3DReleasedStages are the released ones.
var Pixal3DReleasedStages = Pixal3DStages{
	SS:      Pixal3DStage{512, 0},
	ShapeLR: Pixal3DStage{512, 512},
	ShapeHR: Pixal3DStage{1024, 512},
	Tex:     Pixal3DStage{1024, 1024},
}

// Pixal3DLoadOptions adjust LoadPixal3DPipeline.
type Pixal3DLoadOptions struct {
	Trellis2LoadOptions // Type: 1024_cascade or 1536_cascade (default pipeline.json's, 1536_cascade)
	// NAF is the NAF weights: naf_release.pth from
	// https://github.com/valeoai/NAF/releases/download/model/naf_release.pth
	// or a .safetensors state dict (default: naf.safetensors or
	// naf_release.pth next to pipeline.json).
	NAF string
}

// LoadPixal3DPipeline loads Pixal3D (a TencentARC/Pixal3D repo or folder:
// pipeline.json and ckpts/), its DINOv3 encoder, NAF and, with Matte,
// BiRefNet, onto dev.
func LoadPixal3DPipeline(repo string, dev device.Device, o Pixal3DLoadOptions) (*Pixal3DPipeline, error) {
	if o.Type != "" && o.Type != "1024_cascade" && o.Type != "1536_cascade" {
		return nil, fmt.Errorf("pixal3d: pipeline type %q (want 1024_cascade or 1536_cascade)", o.Type)
	}
	// The NAF weights first: fail before loading the flows.
	nafPath := o.NAF
	if nafPath == "" {
		dir, err := fetchFiles(repo, "pipeline.json")
		if err != nil {
			return nil, err
		}
		for _, f := range []string{"naf.safetensors", "naf_release.pth"} {
			if _, err := os.Stat(filepath.Join(dir, f)); err == nil {
				nafPath = filepath.Join(dir, f)
				break
			}
		}
		if nafPath == "" {
			return nil, fmt.Errorf("pixal3d: no NAF weights: download https://github.com/valeoai/NAF/releases/download/model/naf_release.pth and pass it (-naf)")
		}
	}
	t, err := LoadTrellis2Pipeline(repo, dev, o.Trellis2LoadOptions)
	if err != nil {
		return nil, fmt.Errorf("pixal3d: %w", err)
	}
	if Trellis2Plans[t.Type].LRRes == 0 {
		return nil, fmt.Errorf("pixal3d: pipeline type %s (want 1024_cascade or 1536_cascade)", t.Type)
	}
	flows := []*models.Trellis2Flow{t.SSFlow}
	for _, f := range t.ShapeFlows {
		flows = append(flows, f)
	}
	for _, f := range t.TexFlows {
		flows = append(flows, f)
	}
	for _, f := range flows {
		if !f.Proj() {
			return nil, fmt.Errorf("pixal3d: a flow model has image_attn_mode %q, want proj (is this a TRELLIS.2 checkpoint?)", f.Args.ImageAttnMode)
		}
	}
	p := &Pixal3DPipeline{Trellis2Pipeline: t, Stages: Pixal3DReleasedStages}
	if p.NAF, err = models.LoadNAF(nafPath, dev); err != nil { // small: F32 weights
		return nil, err
	}
	return p, nil
}

// Image is one stage's DinoV3ProjFeatureExtractor before the projection:
// pixels (3, S, S) in [0, 1] through DINOv3 (ImageNet-normalised, the last
// hidden states through a LayerNorm without affine), split into the CLS +
// register tokens and the patch map, and with nafTarget > 0 NAF's
// upsampling of the patch map to nafTarget² guided by the pixels.
func (p *Pixal3DPipeline) Image(pixels []float32, S, nafTarget int) (*models.Pixal3DImage, error) {
	tok, err := p.Condition(pixels, S)
	if err != nil {
		return nil, err
	}
	cfg := p.DINO.Cfg
	im, err := models.Pixal3DEncode(tok, cfg.NumRegisterTokens, S, cfg.PatchSize)
	if err != nil {
		return nil, err
	}
	if nafTarget > 0 {
		return p.WithNAF(im, pixels, nafTarget)
	}
	return im, nil
}

// WithNAF is im with NAF's upsampling of its patch map to target² guided
// by its pixels (3, S, S) in [0, 1].
func (p *Pixal3DPipeline) WithNAF(im *models.Pixal3DImage, pixels []float32, target int) (*models.Pixal3DImage, error) {
	S := im.ImageRes
	x, err := tensor.New(pixels, []int{1, 3, S, S}, p.Dev)
	if err != nil {
		return nil, err
	}
	out := *im
	if out.NAF, err = p.NAF.Upsample(x, im.Patch, im.H, im.W, im.D, target, target); err != nil {
		return nil, err
	}
	return &out, nil
}

// Pixal3DCond is a flow's conditioning: the global tokens (1, L, D) and the
// projected features, (1, R³, P) for the sparse structure, (N, P) per
// voxel otherwise.
type Pixal3DCond struct{ Global, Proj *tensor.Tensor }

// zeros is the negative conditioning (zeros_like of both).
func (c Pixal3DCond) zeros() (Pixal3DCond, error) {
	g, err := tensor.Zeros(dtype.F32, c.Global.Shape().Dims(), c.Global.Device())
	if err != nil {
		return c, err
	}
	pr, err := tensor.Zeros(dtype.F32, c.Proj.Shape().Dims(), c.Proj.Device())
	return Pixal3DCond{g, pr}, err
}

// CondDense is get_proj_cond_ss: the features projected to every voxel of
// the R³ grid (meshgrid "ij" order).
func (p *Pixal3DPipeline) CondDense(im *models.Pixal3DImage, cam models.Pixal3DCamera, R int) (Pixal3DCond, error) {
	coords := make([][3]int32, 0, R*R*R)
	for x := range R {
		for y := range R {
			for z := range R {
				coords = append(coords, [3]int32{int32(x), int32(y), int32(z)})
			}
		}
	}
	v := im.Project(cam, R, coords)
	pr, err := tensor.New(v, []int{1, len(coords), len(v) / len(coords)}, p.Dev)
	return Pixal3DCond{im.Global, pr}, err
}

// CondSparse is get_proj_cond_shape: the features projected to the voxels
// coords (b, x, y, z) of the R³ grid, (N, P).
func (p *Pixal3DPipeline) CondSparse(im *models.Pixal3DImage, cam models.Pixal3DCamera, R int, coords [][4]int32) (Pixal3DCond, error) {
	c3 := make([][3]int32, len(coords))
	for i, c := range coords {
		if c[0] != 0 {
			return Pixal3DCond{}, fmt.Errorf("pixal3d: one object at a time (voxel batch %d)", c[0])
		}
		for k := range 3 {
			if c[k+1] < 0 || int(c[k+1]) >= R {
				return Pixal3DCond{}, fmt.Errorf("pixal3d: voxel %v outside the %d³ grid", c, R)
			}
		}
		c3[i] = [3]int32{c[1], c[2], c[3]}
	}
	if len(c3) == 0 {
		return Pixal3DCond{}, fmt.Errorf("pixal3d: no voxels")
	}
	v := im.Project(cam, R, c3)
	pr, err := tensor.New(v, []int{len(c3), len(v) / len(c3)}, p.Dev)
	return Pixal3DCond{im.Global, pr}, err
}

// SampleSparseStructure is sample_sparse_structure with proj conditioning:
// the sampled latent (1, in, R, R, R), the decoder's occupancy logits and
// the occupied voxels of the res³ grid.
func (p *Pixal3DPipeline) SampleSparseStructure(cond Pixal3DCond, noise []float32, res int, o models.Trellis2SampleOptions) (latent, logits *tensor.Tensor, coords [][4]int32, err error) {
	a := p.SSFlow.Args
	R := a.Resolution
	n, err := tensor.New(noise, []int{1, a.InChannels, R, R, R}, p.Dev)
	if err != nil {
		return nil, nil, nil, err
	}
	neg, err := cond.zeros()
	if err != nil {
		return nil, nil, nil, err
	}
	if latent, err = models.Trellis2SampleCond(func(x *tensor.Tensor, t []float32, c Pixal3DCond) (*tensor.Tensor, error) {
		return p.SSFlow.ForwardProj(x, t, c.Global, c.Proj)
	}, 1, n, cond, neg, o); err != nil {
		return nil, nil, nil, err
	}
	logits, coords, err = p.decodeStructure(latent, res)
	return latent, logits, coords, err
}

// SampleSLat is sample_shape_slat with proj conditioning (cond.Proj (N,
// P) on g's voxels): un-normalised by shape_slat_normalization.
func (p *Pixal3DPipeline) SampleSLat(flow *models.Trellis2Flow, g *models.TrellisGrid, cond Pixal3DCond, noise []float32, o models.Trellis2SampleOptions) (*tensor.Tensor, error) {
	raw, err := p.sampleSparse(flow, g, cond, nil, noise, flow.Args.InChannels, o)
	if err != nil {
		return nil, err
	}
	return models.Trellis2Unnormalize(raw, p.ShapeMean, p.ShapeStd)
}

func (p *Pixal3DPipeline) sampleSparse(flow *models.Trellis2Flow, g *models.TrellisGrid, cond Pixal3DCond, concat *tensor.Tensor, noise []float32, C int, o models.Trellis2SampleOptions) (*tensor.Tensor, error) {
	if len(noise) != g.N()*C {
		return nil, fmt.Errorf("pixal3d: %d noise values for %d voxels x %d", len(noise), g.N(), C)
	}
	n, err := tensor.New(noise, []int{g.N(), C}, p.Dev)
	if err != nil {
		return nil, err
	}
	neg, err := cond.zeros()
	if err != nil {
		return nil, err
	}
	return models.Trellis2SampleCond(func(x *tensor.Tensor, t []float32, c Pixal3DCond) (*tensor.Tensor, error) {
		return flow.ForwardSparseProj(g, x, t, c.Global, c.Proj, concat)
	}, 1, n, cond, neg, o)
}

// SampleTexSLat is sample_tex_slat with proj conditioning: the shape
// latent (un-normalised; normalised here) as concat_cond, un-normalised by
// tex_slat_normalization.
func (p *Pixal3DPipeline) SampleTexSLat(flow *models.Trellis2Flow, g *models.TrellisGrid, cond Pixal3DCond, shape *tensor.Tensor, noise []float32, o models.Trellis2SampleOptions) (*tensor.Tensor, error) {
	sn, err := models.Trellis2Normalize(shape, p.ShapeMean, p.ShapeStd)
	if err != nil {
		return nil, err
	}
	C := flow.Args.InChannels - shape.Dim(1)
	if C <= 0 {
		return nil, fmt.Errorf("pixal3d: texture flow takes %d channels, the shape latent has %d", flow.Args.InChannels, shape.Dim(1))
	}
	raw, err := p.sampleSparse(flow, g, cond, sn, noise, C, o)
	if err != nil {
		return nil, err
	}
	return models.Trellis2Unnormalize(raw, p.TexMean, p.TexStd)
}

// UpsampleQuantize is run()'s step between the cascade's passes: the shape
// decoder's upsample(·, 4) of the LR latent on g, the voxels quantised to
// the res / 16 grid by round((c + 0.5) / lrRes · (res / 16 − 1)) (res
// lowered by 128 until fewer than maxTokens remain, or 1024), unique and
// sorted. It returns the upsampled voxels, the HR voxels and res.
func (p *Pixal3DPipeline) UpsampleQuantize(g *models.TrellisGrid, lrSlat *tensor.Tensor, lrRes, res, maxTokens int) (*models.TrellisGrid, [][4]int32, int, error) {
	up, err := p.ShapeDec.Upsample(g, lrSlat, 4)
	if err != nil {
		return nil, nil, 0, err
	}
	var hc [][4]int32
	for {
		q := float32(res/16 - 1)
		seen := map[[4]int32]bool{}
		hc = hc[:0]
		for _, c := range up.Coords {
			var k [4]int32
			for i := range 3 {
				// ((c + 0.5) / lr_resolution * (grid_res - 1)).round().int() in F32
				v := (float32(c[i]) + 0.5) / float32(lrRes) * q
				k[i+1] = int32(roundHalfEven32(v))
			}
			if !seen[k] {
				seen[k] = true
				hc = append(hc, k)
			}
		}
		if len(hc) < maxTokens || res == 1024 {
			break
		}
		res -= 128
	}
	trellis2SortCoords(hc)
	return up, hc, res, nil
}

func roundHalfEven32(v float32) float32 {
	f := float32(int64(v))
	if v < 0 && f != v {
		f--
	}
	d := v - f
	switch {
	case d > 0.5:
		return f + 1
	case d < 0.5:
		return f
	case int64(f)%2 == 0:
		return f
	default:
		return f + 1
	}
}

// Pixal3DOptions control one run.
type Pixal3DOptions struct {
	Image        image.Image // an object; without alpha its background is removed (Trellis2LoadOptions.Matte)
	Preprocessed bool        // Image is already the square composited crop
	Camera       models.Pixal3DCamera
	Seed         uint64
	// Draw, when set, gives the noise of each sampler in turn (sparse
	// structure, LR shape, HR shape, texture); otherwise Light's generator
	// seeded by Seed.
	Draw func(n int) []float32
	// Steps and guidance strengths override pipeline.json's samplers (0:
	// keep).
	SSSteps, ShapeSteps, TexSteps          int
	SSGuidance, ShapeGuidance, TexGuidance float64
	FillHoles                              float64       // as Trellis2Options.FillHoles
	MaxTokens                              int           // the HR token budget (default 49152)
	Plan                                   *Trellis2Plan // overrides the loaded type's resolutions (tests)
	Step                                   func(stage string, i, n int)
}

// Generate runs Pixal3DImageTo3DPipeline.run and decode_latent on one
// image.
func (p *Pixal3DPipeline) Generate(o Pixal3DOptions) (*Trellis2Result, error) {
	plan := Trellis2Plans[p.Type]
	if o.Plan != nil {
		plan = *o.Plan
	}
	var crop *image.NRGBA
	var err error
	if o.Preprocessed {
		crop = trellis2Opaque(o.Image)
	} else {
		var matte idolMatte
		if p.BiRefNet != nil {
			matte = p.BiRefNet.RemoveBackground
		}
		if crop, err = trellis2PreprocessMargin(o.Image, matte, 1.1, "pixal3d"); err != nil {
			return nil, err
		}
	}
	cam := o.Camera
	if cam.FOV <= 0 || cam.Distance <= 0 {
		return nil, fmt.Errorf("pixal3d: camera %+v: give a field of view and a distance", cam)
	}
	type dino struct {
		px []float32
		im *models.Pixal3DImage
	}
	dinos := map[int]dino{} // DINOv3 runs once per image size
	image := func(st Pixal3DStage) (*models.Pixal3DImage, error) {
		d, ok := dinos[st.ImageSize]
		if !ok {
			px, _, err := trellisPixels(crop, st.ImageSize)
			if err != nil {
				return nil, err
			}
			im, err := p.Image(px, st.ImageSize, 0)
			if err != nil {
				return nil, err
			}
			d = dino{px, im}
			dinos[st.ImageSize] = d
		}
		if st.NAFTarget == 0 {
			return d.im, nil
		}
		return p.WithNAF(d.im, d.px, st.NAFTarget)
	}
	draw := o.Draw
	if draw == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		draw = func(n int) []float32 {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(rng.NormFloat64())
			}
			return v
		}
	}
	opts := func(base models.Trellis2SampleOptions, steps int, w float64, stage string) models.Trellis2SampleOptions {
		if steps > 0 {
			base.Steps = steps
		}
		if w != 0 {
			base.Guidance = w
		}
		if o.Step != nil {
			base.Step = func(i, n int) { o.Step(stage, i, n) }
		}
		return base
	}
	// Stage 1: the sparse structure.
	im, err := image(p.Stages.SS)
	if err != nil {
		return nil, err
	}
	a := p.SSFlow.Args
	cond, err := p.CondDense(im, cam, a.Resolution)
	if err != nil {
		return nil, err
	}
	_, _, coords, err := p.SampleSparseStructure(cond, draw(a.InChannels*a.Resolution*a.Resolution*a.Resolution), plan.SSRes,
		opts(p.SSSampler, o.SSSteps, o.SSGuidance, "sparse structure"))
	if err != nil {
		return nil, err
	}
	if len(coords) == 0 {
		return nil, fmt.Errorf("pixal3d: the sparse structure is empty (no occupied voxel)")
	}
	// Stage 2: the LR shape.
	so := opts(p.ShapeSample, o.ShapeSteps, o.ShapeGuidance, "shape")
	lr, hr, tex := p.ShapeFlows[plan.ShapeLR], p.ShapeFlows[plan.Shape], p.TexFlows[plan.Tex]
	if lr == nil || hr == nil || tex == nil {
		return nil, fmt.Errorf("pixal3d: the plan's flow models are not loaded (loaded for type %s)", p.Type)
	}
	g, err := models.NewTrellisGrid(coords, p.Dev)
	if err != nil {
		return nil, err
	}
	if im, err = image(p.Stages.ShapeLR); err != nil {
		return nil, err
	}
	if cond, err = p.CondSparse(im, cam, plan.SSRes, coords); err != nil {
		return nil, err
	}
	lrSlat, err := p.SampleSLat(lr, g, cond, draw(g.N()*lr.Args.InChannels), so)
	if err != nil {
		return nil, err
	}
	// Stage 3: upsample, quantise, the HR shape.
	maxTok := o.MaxTokens
	if maxTok == 0 {
		maxTok = plan.MaxTokens
	}
	_, hc, res, err := p.UpsampleQuantize(g, lrSlat, plan.LRRes, plan.Res, maxTok)
	if err != nil {
		return nil, err
	}
	if g, err = models.NewTrellisGrid(hc, p.Dev); err != nil {
		return nil, err
	}
	if im, err = image(p.Stages.ShapeHR); err != nil {
		return nil, err
	}
	if cond, err = p.CondSparse(im, cam, res/16, hc); err != nil {
		return nil, err
	}
	shape, err := p.SampleSLat(hr, g, cond, draw(g.N()*hr.Args.InChannels), so)
	if err != nil {
		return nil, err
	}
	// Stage 4: the texture.
	if im, err = image(p.Stages.Tex); err != nil {
		return nil, err
	}
	if cond, err = p.CondSparse(im, cam, res/16, hc); err != nil {
		return nil, err
	}
	texSlat, err := p.SampleTexSLat(tex, g, cond, shape, draw(g.N()*(tex.Args.InChannels-shape.Dim(1))),
		opts(p.TexSample, o.TexSteps, o.TexGuidance, "texture"))
	if err != nil {
		return nil, err
	}
	// Stage 5: decode.
	r, err := p.decodeLatent(g, shape, texSlat, res, o.FillHoles)
	if err != nil {
		return nil, err
	}
	r.Input, r.Coords = crop, coords
	return r, nil
}

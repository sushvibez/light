package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// Trellis2Pipeline is microsoft/TRELLIS.2's Trellis2ImageTo3DPipeline: one
// image of an object to a textured mesh. DINOv3 ViT-L/16 encodes the image
// (its last hidden states through a LayerNorm without affine) at 512 and,
// for the 1024 pipelines, 1024 pixels. The sparse-structure flow model (a
// DiT with 3-D RoPE over the 16³ × 8 occupancy latent) samples with CFG
// 7.5 and rescale; TRELLIS v1's sparse-structure decoder turns it into 64³
// occupancy, max-pooled to 32³ for the 512 and cascade pipelines. The
// shape SLat flow model (a DiT over the occupied voxels, RoPE of their
// coordinates) samples 32 channels per voxel; the cascade samples at 512
// first, lets the shape decoder upsample the voxels 16× and quantises them
// to the 1024 (or 1536) grid's 64³ for a second pass. The texture flow
// model samples 32 more channels conditioned on the normalised shape
// latent. The shape decoder (sparse ConvNeXt U-Net, subdivision by 2 four
// times) ends in a flexible dual grid at 16× the token grid, which becomes
// the triangle mesh; the texture decoder follows its subdivisions to PBR
// voxels (base colour, metallic, roughness, alpha), sampled trilinearly at
// the vertices.
//
// Not ported: CuMesh's remeshing / simplification and o_voxel's UV
// unwrapping and texture baking (to_glb); the mesh carries the PBR
// attributes per vertex instead. Holes are closed CuMesh-style
// (mesh.FillHolesFan).
type Trellis2Pipeline struct {
	SSFlow      *models.Trellis2Flow
	SSDecoder   *models.TrellisSSDecoder
	ShapeFlows  map[string]*models.Trellis2Flow // by pipeline.json name: shape_slat_flow_model_512 / _1024
	TexFlows    map[string]*models.Trellis2Flow // tex_slat_flow_model_512 / _1024
	ShapeDec    *models.Trellis2Decoder
	TexDec      *models.Trellis2Decoder
	DINO        *models.DINOv3
	BiRefNet    *models.BiRefNet
	SSSampler   models.Trellis2SampleOptions
	ShapeSample models.Trellis2SampleOptions
	TexSample   models.Trellis2SampleOptions
	ShapeMean   []float64
	ShapeStd    []float64
	TexMean     []float64
	TexStd      []float64
	Type        string // the pipeline type loaded for (Trellis2Plans)
	Dev         device.Device
}

// Trellis2Plan is one pipeline type's resolutions (Trellis2ImageTo3DPipeline.run).
type Trellis2Plan struct {
	SSRes     int    // sparse-structure grid the coords live on (32 or 64)
	CondLR    int    // image size of the encoder pass for the sparse structure (and LR shape)
	CondHR    int    // image size for the HR shape and texture passes
	LRRes     int    // cascade: the LR pass's output resolution (512); 0 without cascade
	Res       int    // output resolution (512, 1024, 1536)
	ShapeLR   string // cascade: the LR shape flow model
	Shape     string // the (HR) shape flow model
	Tex       string // the texture flow model
	MaxTokens int    // cascade: the HR token budget (49152)
}

// Trellis2Plans are run()'s pipeline types.
var Trellis2Plans = map[string]Trellis2Plan{
	"512": {SSRes: 32, CondLR: 512, CondHR: 512, Res: 512, Shape: "shape_slat_flow_model_512", Tex: "tex_slat_flow_model_512"},
	"1024": {SSRes: 64, CondLR: 512, CondHR: 1024, Res: 1024, Shape: "shape_slat_flow_model_1024",
		Tex: "tex_slat_flow_model_1024"},
	"1024_cascade": {SSRes: 32, CondLR: 512, CondHR: 1024, LRRes: 512, Res: 1024, ShapeLR: "shape_slat_flow_model_512",
		Shape: "shape_slat_flow_model_1024", Tex: "tex_slat_flow_model_1024", MaxTokens: 49152},
	"1536_cascade": {SSRes: 32, CondLR: 512, CondHR: 1024, LRRes: 512, Res: 1536, ShapeLR: "shape_slat_flow_model_512",
		Shape: "shape_slat_flow_model_1024", Tex: "tex_slat_flow_model_1024", MaxTokens: 49152},
}

// Trellis2LoadOptions adjust LoadTrellis2Pipeline.
type Trellis2LoadOptions struct {
	// Type is the pipeline type to load the models of: 512, 1024,
	// 1024_cascade or 1536_cascade (default: pipeline.json's
	// default_pipeline_type, 1024_cascade).
	Type string
	// DINOv3 overrides pipeline.json's image_cond_model repo or folder
	// (facebook/dinov3-vitl16-pretrain-lvd1689m, gated on the Hub).
	DINOv3    string
	Storage16 bool // 16-bit weights: BF16 flows, F16 decoders and DINOv3, F32 compute
	// Matte names BiRefNet weights for images without alpha (TRELLIS.2
	// uses briaai/RMBG-2.0, a BiRefNet): a .safetensors file or a repo /
	// folder with birefnet.safetensors or model.safetensors. Empty: such
	// images are refused.
	Matte string
}

type trellis2SamplerConfig struct {
	Name string `json:"name"`
	Args struct {
		SigmaMin float64 `json:"sigma_min"`
	} `json:"args"`
	Params struct {
		Steps    int        `json:"steps"`
		Guidance float64    `json:"guidance_strength"`
		Rescale  float64    `json:"guidance_rescale"`
		Interval [2]float64 `json:"guidance_interval"`
		RescaleT float64    `json:"rescale_t"`
	} `json:"params"`
}

func (c *trellis2SamplerConfig) options(which string) (models.Trellis2SampleOptions, error) {
	if c.Name != "FlowEulerGuidanceIntervalSampler" {
		return models.Trellis2SampleOptions{}, fmt.Errorf("trellis2: %s %q (want FlowEulerGuidanceIntervalSampler)", which, c.Name)
	}
	p := c.Params
	return models.Trellis2SampleOptions{Steps: p.Steps, Guidance: p.Guidance, Rescale: p.Rescale, Interval: p.Interval,
		RescaleT: p.RescaleT, SigmaMin: c.Args.SigmaMin}, nil
}

type trellis2Norm struct{ Mean, Std []float64 }

type trellis2PipelineConfig struct {
	Args struct {
		Models         map[string]string     `json:"models"`
		SSSampler      trellis2SamplerConfig `json:"sparse_structure_sampler"`
		ShapeSampler   trellis2SamplerConfig `json:"shape_slat_sampler"`
		TexSampler     trellis2SamplerConfig `json:"tex_slat_sampler"`
		ShapeNorm      trellis2Norm          `json:"shape_slat_normalization"`
		TexNorm        trellis2Norm          `json:"tex_slat_normalization"`
		ImageCondModel struct {
			Name string `json:"name"`
			Args struct {
				ModelName string `json:"model_name"`
			} `json:"args"`
		} `json:"image_cond_model"`
		DefaultType string `json:"default_pipeline_type"`
	} `json:"args"`
}

// trellis2ModelFiles resolves a pipeline.json model entry to the folder
// holding <name>.json / .safetensors and the base name inside it, as
// Pipeline.from_pretrained does: first under the pipeline's own repo, else
// as "<owner>/<repo>/<path>" of another Hub repo (the released pipeline
// borrows TRELLIS v1's sparse-structure decoder that way).
func trellis2ModelFiles(repo, dir, name string) (string, string, error) {
	if _, err := os.Stat(filepath.Join(dir, filepath.FromSlash(name)+".json")); err == nil {
		return dir, name, nil
	}
	if st, err := os.Stat(repo); !(err == nil && st.IsDir()) {
		if d, err := fetchFiles(repo, name+".json", name+".safetensors"); err == nil {
			return d, name, nil
		}
	}
	parts := strings.SplitN(name, "/", 3)
	if len(parts) == 3 {
		d, err := fetchFiles(parts[0]+"/"+parts[1], parts[2]+".json", parts[2]+".safetensors")
		if err != nil {
			return "", "", err
		}
		return d, parts[2], nil
	}
	return "", "", fmt.Errorf("trellis2: model %s not found in %s", name, repo)
}

// LoadTrellis2Pipeline loads TRELLIS.2 (a microsoft/TRELLIS.2-4B repo or
// folder: pipeline.json and ckpts/) for one pipeline type, its DINOv3
// encoder and, with Matte, BiRefNet, onto dev.
func LoadTrellis2Pipeline(repo string, dev device.Device, o Trellis2LoadOptions) (*Trellis2Pipeline, error) {
	dir, err := fetchFiles(repo, "pipeline.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "pipeline.json"))
	if err != nil {
		return nil, err
	}
	var pc trellis2PipelineConfig
	if err := json.Unmarshal(raw, &pc); err != nil {
		return nil, fmt.Errorf("trellis2: pipeline.json: %w", err)
	}
	a := pc.Args
	typ := o.Type
	if typ == "" {
		if typ = a.DefaultType; typ == "" {
			typ = "1024_cascade"
		}
	}
	plan, ok := Trellis2Plans[typ]
	if !ok {
		return nil, fmt.Errorf("trellis2: pipeline type %q (want 512, 1024, 1024_cascade or 1536_cascade)", typ)
	}
	p := &Trellis2Pipeline{Type: typ, Dev: dev, ShapeFlows: map[string]*models.Trellis2Flow{}, TexFlows: map[string]*models.Trellis2Flow{},
		ShapeMean: a.ShapeNorm.Mean, ShapeStd: a.ShapeNorm.Std, TexMean: a.TexNorm.Mean, TexStd: a.TexNorm.Std}
	if p.SSSampler, err = a.SSSampler.options("sparse_structure_sampler"); err != nil {
		return nil, err
	}
	if p.ShapeSample, err = a.ShapeSampler.options("shape_slat_sampler"); err != nil {
		return nil, err
	}
	if p.TexSample, err = a.TexSampler.options("tex_slat_sampler"); err != nil {
		return nil, err
	}
	with := func(dt dtype.DType, f func() error) error {
		if o.Storage16 {
			return nn.WithWeightStorage16(dt, f)
		}
		return f()
	}
	base := func(key string) (string, error) {
		name := a.Models[key]
		if name == "" {
			return "", fmt.Errorf("trellis2: pipeline.json names no %s (needed by pipeline type %s)", key, typ)
		}
		d, n, err := trellis2ModelFiles(repo, dir, name)
		if err != nil {
			return "", err
		}
		return filepath.Join(d, filepath.FromSlash(n)), nil
	}
	flow := func(key string) (*models.Trellis2Flow, error) {
		b, err := base(key)
		if err != nil {
			return nil, err
		}
		var m *models.Trellis2Flow
		err = with(dtype.BF16, func() (err error) { m, err = models.LoadTrellis2Flow(b, dev); return })
		return m, err
	}
	if p.SSFlow, err = flow("sparse_structure_flow_model"); err != nil {
		return nil, err
	}
	b, err := base("sparse_structure_decoder")
	if err != nil {
		return nil, err
	}
	if err := with(dtype.F16, func() (err error) { p.SSDecoder, err = models.LoadTrellisSSDecoder(b, dev); return }); err != nil {
		return nil, err
	}
	for _, k := range []string{plan.ShapeLR, plan.Shape} {
		if k == "" {
			continue
		}
		if p.ShapeFlows[k], err = flow(k); err != nil {
			return nil, err
		}
	}
	if p.TexFlows[plan.Tex], err = flow(plan.Tex); err != nil {
		return nil, err
	}
	dec := func(key string) (*models.Trellis2Decoder, error) {
		b, err := base(key)
		if err != nil {
			return nil, err
		}
		var m *models.Trellis2Decoder
		err = with(dtype.F16, func() (err error) { m, err = models.LoadTrellis2Decoder(b, dev); return })
		return m, err
	}
	if p.ShapeDec, err = dec("shape_slat_decoder"); err != nil {
		return nil, err
	}
	if p.TexDec, err = dec("tex_slat_decoder"); err != nil {
		return nil, err
	}
	if !p.ShapeDec.PredSubdiv() || p.TexDec.PredSubdiv() || len(p.ShapeDec.Ups) != len(p.TexDec.Ups) {
		return nil, fmt.Errorf("trellis2: the shape decoder must predict the subdivisions the texture decoder follows")
	}
	if c := p.ShapeDec.Args.LatentChannels; len(p.ShapeMean) != c || len(p.ShapeStd) != c {
		return nil, fmt.Errorf("trellis2: shape_slat_normalization has %d / %d values for %d channels", len(p.ShapeMean), len(p.ShapeStd), c)
	}
	if c := p.TexDec.Args.LatentChannels; len(p.TexMean) != c || len(p.TexStd) != c {
		return nil, fmt.Errorf("trellis2: tex_slat_normalization has %d / %d values for %d channels", len(p.TexMean), len(p.TexStd), c)
	}
	if a.ImageCondModel.Name != "DinoV3FeatureExtractor" {
		return nil, fmt.Errorf("trellis2: image_cond_model %q (want DinoV3FeatureExtractor)", a.ImageCondModel.Name)
	}
	dino := o.DINOv3
	if dino == "" {
		dino = a.ImageCondModel.Args.ModelName
		if st, err := os.Stat(filepath.Join(dir, dino)); err == nil && st.IsDir() {
			dino = filepath.Join(dir, dino)
		}
	}
	ddir, err := fetchFiles(dino, "config.json", "model.safetensors")
	if err != nil {
		return nil, fmt.Errorf("trellis2: DINOv3 (gated: accept its licence on the Hub and log in): %w", err)
	}
	if err := with(dtype.F16, func() (err error) { p.DINO, err = models.LoadDINOv3(ddir, dev); return }); err != nil {
		return nil, err
	}
	if p.DINO.Cfg.HiddenSize != p.SSFlow.Args.CondChannels {
		return nil, fmt.Errorf("trellis2: DINOv3 width %d, the flow model expects %d", p.DINO.Cfg.HiddenSize, p.SSFlow.Args.CondChannels)
	}
	if o.Matte != "" {
		path, err := trellisMattePath(o.Matte)
		if err != nil {
			return nil, err
		}
		if err := with(dtype.F16, func() (err error) { p.BiRefNet, err = models.LoadBiRefNet(path, dev); return }); err != nil {
			return nil, err
		}
	}
	return p, nil
}

// Condition is get_cond for pixels (3, S, S) in [0, 1] (S a multiple of
// DINOv3's patch): ImageNet-normalised, DINOv3's last hidden states (CLS,
// registers, patches; no final norm) through a LayerNorm without affine;
// (1, L, D).
func (p *Trellis2Pipeline) Condition(pixels []float32, S int) (*tensor.Tensor, error) {
	if len(pixels) != 3*S*S {
		return nil, fmt.Errorf("trellis2: %d pixel values, want 3 x %d x %d", len(pixels), S, S)
	}
	norm := make([]float32, len(pixels))
	for c := range 3 {
		for i := range S * S {
			norm[c*S*S+i] = (pixels[c*S*S+i] - imagenetMean[c]) / imagenetStd[c]
		}
	}
	x, err := tensor.New(norm, []int{1, 3, S, S}, p.Dev)
	if err != nil {
		return nil, err
	}
	h, err := p.DINO.Hidden(x)
	if err != nil {
		return nil, err
	}
	return models.IdolImageTokens(h)
}

// SampleSparseStructure is sample_sparse_structure for one image's tokens
// cond from noise (in × R³ values): the sampled latent (1, in, R, R, R),
// the decoder's occupancy logits and the occupied voxels (b, x, y, z) of
// the res³ grid (logits > 0, max-pooled down to res when the decoder's
// grid is finer).
func (p *Trellis2Pipeline) SampleSparseStructure(cond *tensor.Tensor, noise []float32, res int, o models.Trellis2SampleOptions) (latent, logits *tensor.Tensor, coords [][4]int32, err error) {
	a := p.SSFlow.Args
	R := a.Resolution
	n, err := tensor.New(noise, []int{1, a.InChannels, R, R, R}, p.Dev)
	if err != nil {
		return nil, nil, nil, err
	}
	if latent, err = models.Trellis2Sample(p.SSFlow.Forward, n.Dim(0), n, cond, nil, o); err != nil {
		return nil, nil, nil, err
	}
	logits, coords, err = p.decodeStructure(latent, res)
	return latent, logits, coords, err
}

// decodeStructure is sample_sparse_structure's decoding of the latent: the
// decoder's occupancy logits and the occupied voxels (b, x, y, z) of the
// res³ grid.
func (p *Trellis2Pipeline) decodeStructure(latent *tensor.Tensor, res int) (logits *tensor.Tensor, coords [][4]int32, err error) {
	if logits, err = p.SSDecoder.Forward(latent); err != nil {
		return nil, nil, err
	}
	full, err := models.TrellisCoords(logits)
	if err != nil {
		return nil, nil, err
	}
	D := logits.Dim(2)
	if res == D {
		return logits, full, nil
	}
	if res <= 0 || D%res != 0 {
		return nil, nil, fmt.Errorf("trellis2: sparse-structure resolution %d does not divide the decoder's %d", res, D)
	}
	r := int32(D / res)
	seen := map[[4]int32]bool{}
	for _, c := range full {
		seen[[4]int32{c[0], c[1] / r, c[2] / r, c[3] / r}] = true
	}
	for c := range seen {
		coords = append(coords, c)
	}
	trellis2SortCoords(coords)
	return logits, coords, nil
}

func trellis2SortCoords(c [][4]int32) {
	sort.Slice(c, func(i, j int) bool {
		for k := range 4 {
			if c[i][k] != c[j][k] {
				return c[i][k] < c[j][k]
			}
		}
		return false
	})
}

// SampleSLat is sample_shape_slat / one pass of the cascade: the flow
// model's sample on the voxels of g from noise (N × in values), un-
// normalised by shape_slat_normalization.
func (p *Trellis2Pipeline) SampleSLat(flow *models.Trellis2Flow, g *models.TrellisGrid, cond *tensor.Tensor, noise []float32, o models.Trellis2SampleOptions) (*tensor.Tensor, error) {
	C := flow.Args.InChannels
	if len(noise) != g.N()*C {
		return nil, fmt.Errorf("trellis2: %d SLat noise values for %d voxels x %d", len(noise), g.N(), C)
	}
	n, err := tensor.New(noise, []int{g.N(), C}, p.Dev)
	if err != nil {
		return nil, err
	}
	raw, err := models.Trellis2Sample(func(x *tensor.Tensor, t []float32, c *tensor.Tensor) (*tensor.Tensor, error) {
		return flow.ForwardSparse(g, x, t, c, nil)
	}, 1, n, cond, nil, o)
	if err != nil {
		return nil, err
	}
	return models.Trellis2Unnormalize(raw, p.ShapeMean, p.ShapeStd)
}

// Trellis2Cascade is sample_shape_slat_cascade's output.
type Trellis2Cascade struct {
	LRSlat *tensor.Tensor      // the LR pass's latent (un-normalised)
	Up     *models.TrellisGrid // the shape decoder's voxels after 4 upsamplings
	Grid   *models.TrellisGrid // the HR tokens
	Slat   *tensor.Tensor      // the HR latent (un-normalised)
	Res    int                 // the output resolution (lowered under the token budget)
}

// SampleShapeCascade is sample_shape_slat_cascade: the LR flow on coords
// with condLR, the shape decoder's upsample(·, 4), the voxels quantised to
// the res / 16 grid (res lowered by 128 until fewer than maxTokens remain,
// or 1024), and the HR flow there with condHR. draw(n) gives each pass's
// noise (n values).
func (p *Trellis2Pipeline) SampleShapeCascade(lr, hr *models.Trellis2Flow, condLR, condHR *tensor.Tensor, coords [][4]int32,
	draw func(n int) []float32, lrRes, res, maxTokens int, o models.Trellis2SampleOptions) (*Trellis2Cascade, error) {
	g, err := models.NewTrellisGrid(coords, p.Dev)
	if err != nil {
		return nil, err
	}
	out := &Trellis2Cascade{}
	if out.LRSlat, err = p.SampleSLat(lr, g, condLR, draw(g.N()*lr.Args.InChannels), o); err != nil {
		return nil, err
	}
	if out.Up, err = p.ShapeDec.Upsample(g, out.LRSlat, 4); err != nil {
		return nil, err
	}
	hrRes := res
	var hc [][4]int32
	for {
		q := int32(hrRes / 16)
		seen := map[[4]int32]bool{}
		hc = hc[:0]
		for _, c := range out.Up.Coords {
			var k [4]int32
			for i := range 3 {
				// ((c + 0.5) / lr_resolution * (hr_resolution // 16)).int() in F32
				k[i+1] = int32((float32(c[i]) + 0.5) / float32(lrRes) * float32(q))
			}
			if !seen[k] {
				seen[k] = true
				hc = append(hc, k)
			}
		}
		if len(hc) < maxTokens || hrRes == 1024 {
			break
		}
		hrRes -= 128
	}
	trellis2SortCoords(hc)
	out.Res = hrRes
	if out.Grid, err = models.NewTrellisGrid(hc, p.Dev); err != nil {
		return nil, err
	}
	if out.Slat, err = p.SampleSLat(hr, out.Grid, condHR, draw(out.Grid.N()*hr.Args.InChannels), o); err != nil {
		return nil, err
	}
	return out, nil
}

// SampleTexSLat is sample_tex_slat: the texture flow model on the voxels of
// g with the shape latent (un-normalised; normalised here) as concat_cond,
// from noise (N × (in − shape channels) values), un-normalised by
// tex_slat_normalization.
func (p *Trellis2Pipeline) SampleTexSLat(flow *models.Trellis2Flow, g *models.TrellisGrid, cond, shape *tensor.Tensor, noise []float32, o models.Trellis2SampleOptions) (*tensor.Tensor, error) {
	sn, err := models.Trellis2Normalize(shape, p.ShapeMean, p.ShapeStd)
	if err != nil {
		return nil, err
	}
	C := flow.Args.InChannels - shape.Dim(1)
	if C <= 0 || len(noise) != g.N()*C {
		return nil, fmt.Errorf("trellis2: %d texture noise values for %d voxels x %d", len(noise), g.N(), C)
	}
	n, err := tensor.New(noise, []int{g.N(), C}, p.Dev)
	if err != nil {
		return nil, err
	}
	raw, err := models.Trellis2Sample(func(x *tensor.Tensor, t []float32, c *tensor.Tensor) (*tensor.Tensor, error) {
		return flow.ForwardSparse(g, x, t, c, sn)
	}, 1, n, cond, nil, o)
	if err != nil {
		return nil, err
	}
	return models.Trellis2Unnormalize(raw, p.TexMean, p.TexStd)
}

// DecodeShape is decode_shape_slat: the shape decoder's output (M, 7) on
// its final grid, the subdivisions it chose and the mesh
// flexible_dual_grid_to_mesh extracts at resolution res (before hole
// filling; z up, inside [−0.5, 0.5]³).
func (p *Trellis2Pipeline) DecodeShape(g *models.TrellisGrid, slat *tensor.Tensor, res int) (*tensor.Tensor, *models.TrellisGrid, []models.Trellis2Subdivision, *mesh.Mesh, error) {
	feats, out, subs, err := p.ShapeDec.Forward(g, slat, nil)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	m, err := models.Trellis2DualGridMesh(out, feats, res, p.ShapeDec.Args.VoxelMargin)
	return feats, out, subs, m, err
}

// DecodeTex is decode_tex_slat: the texture decoder following subs, its
// output · 0.5 + 0.5 as (M, 6) host values (base colour, metallic,
// roughness, alpha) on its final grid.
func (p *Trellis2Pipeline) DecodeTex(g *models.TrellisGrid, slat *tensor.Tensor, subs []models.Trellis2Subdivision) ([]float32, *models.TrellisGrid, error) {
	feats, out, _, err := p.TexDec.Forward(g, slat, subs)
	if err != nil {
		return nil, nil, err
	}
	h, err := feats.To(device.CPU())
	if err != nil {
		return nil, nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, nil, err
	}
	v := tensor.MustSlice[float32](h)
	attrs := make([]float32, len(v))
	for i, f := range v {
		attrs[i] = f*0.5 + 0.5
	}
	return attrs, out, nil
}

// Trellis2Options control one run.
type Trellis2Options struct {
	Image image.Image // an object; without alpha its background is removed (Trellis2LoadOptions.Matte)
	// Preprocessed skips preprocess_image: Image is already the square
	// composited crop.
	Preprocessed bool
	Seed         uint64
	// Draw, when set, gives the noise of each sampler in turn (n values:
	// the sparse structure, the cascade's LR and HR passes or the shape
	// pass, the texture), e.g. torch's randn recorded from TRELLIS.2;
	// otherwise Light's generator seeded by Seed.
	Draw func(n int) []float32
	// Plan overrides the loaded type's resolutions (Trellis2Plans).
	Plan *Trellis2Plan
	// Steps and the guidance strengths override pipeline.json's samplers
	// (0: keep).
	SSSteps, ShapeSteps, TexSteps          int
	SSGuidance, ShapeGuidance, TexGuidance float64
	// FillHoles is Mesh.fill_holes' max_hole_perimeter (default 0.03;
	// negative: keep the holes).
	FillHoles float64
	// Step, when set, is called after each sampler step.
	Step func(stage string, i, n int)
}

// Trellis2Result is a run's output.
type Trellis2Result struct {
	Input  *image.NRGBA // the composited crop the encoder saw
	Coords [][4]int32   // the sparse structure
	Res    int          // the output resolution
	// Mesh has 6 channels per vertex sampled from the PBR voxels: base
	// colour (RGB), metallic, roughness, alpha; z up.
	Mesh *mesh.Mesh
	// Voxels and Attrs are the PBR voxels (coords on the Res³ grid, 6
	// values each), MeshWithVoxel's attrs.
	Voxels [][3]int32
	Attrs  []float32
}

// Generate runs the pipeline on one image (Trellis2ImageTo3DPipeline.run
// and decode_latent).
func (p *Trellis2Pipeline) Generate(o Trellis2Options) (*Trellis2Result, error) {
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
		if crop, err = trellis2Preprocess(o.Image, matte); err != nil {
			return nil, err
		}
	}
	cond := func(S int) (*tensor.Tensor, error) {
		px, _, err := trellisPixels(crop, S)
		if err != nil {
			return nil, err
		}
		return p.Condition(px, S)
	}
	condLR, err := cond(plan.CondLR)
	if err != nil {
		return nil, err
	}
	condHR := condLR
	if plan.CondHR != plan.CondLR {
		if condHR, err = cond(plan.CondHR); err != nil {
			return nil, err
		}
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
	a := p.SSFlow.Args
	_, _, coords, err := p.SampleSparseStructure(condLR, draw(a.InChannels*a.Resolution*a.Resolution*a.Resolution), plan.SSRes,
		opts(p.SSSampler, o.SSSteps, o.SSGuidance, "sparse structure"))
	if err != nil {
		return nil, err
	}
	if len(coords) == 0 {
		return nil, fmt.Errorf("trellis2: the sparse structure is empty (no occupied voxel)")
	}
	so := opts(p.ShapeSample, o.ShapeSteps, o.ShapeGuidance, "shape")
	shapeFlow, texFlow := p.ShapeFlows[plan.Shape], p.TexFlows[plan.Tex]
	if shapeFlow == nil || texFlow == nil {
		return nil, fmt.Errorf("trellis2: the plan's flow models are not loaded (loaded for type %s)", p.Type)
	}
	var g *models.TrellisGrid
	var shape *tensor.Tensor
	res := plan.Res
	if plan.LRRes > 0 {
		lr := p.ShapeFlows[plan.ShapeLR]
		if lr == nil {
			return nil, fmt.Errorf("trellis2: %s is not loaded", plan.ShapeLR)
		}
		c, err := p.SampleShapeCascade(lr, shapeFlow, condLR, condHR, coords, draw, plan.LRRes, plan.Res, plan.MaxTokens, so)
		if err != nil {
			return nil, err
		}
		g, shape, res = c.Grid, c.Slat, c.Res
	} else {
		if g, err = models.NewTrellisGrid(coords, p.Dev); err != nil {
			return nil, err
		}
		if shape, err = p.SampleSLat(shapeFlow, g, condHR, draw(g.N()*shapeFlow.Args.InChannels), so); err != nil {
			return nil, err
		}
	}
	tex, err := p.SampleTexSLat(texFlow, g, condHR, shape, draw(g.N()*(texFlow.Args.InChannels-shape.Dim(1))),
		opts(p.TexSample, o.TexSteps, o.TexGuidance, "texture"))
	if err != nil {
		return nil, err
	}
	r, err := p.decodeLatent(g, shape, tex, res, o.FillHoles)
	if err != nil {
		return nil, err
	}
	r.Input, r.Coords = crop, coords
	return r, nil
}

// decodeLatent is decode_latent: both decoders, the mesh with its holes
// filled (fillHoles: Trellis2Options.FillHoles) and the PBR attributes
// sampled at its vertices.
func (p *Trellis2Pipeline) decodeLatent(g *models.TrellisGrid, shape, tex *tensor.Tensor, res int, fillHoles float64) (*Trellis2Result, error) {
	_, _, subs, m, err := p.DecodeShape(g, shape, res)
	if err != nil {
		return nil, err
	}
	attrs, vg, err := p.DecodeTex(g, tex, subs)
	if err != nil {
		return nil, err
	}
	if fillHoles >= 0 {
		per := fillHoles
		if per == 0 {
			per = 0.03
		}
		m, _ = mesh.FillHolesFan(m, per)
	}
	m = mesh.Compact(m)
	m.Colors = models.Trellis2SampleVoxels(vg.Coords, attrs, 6, res, m.Vertices)
	m.ColorChannels = 6
	return &Trellis2Result{Res: res, Mesh: m, Voxels: vg.Coords, Attrs: attrs}, nil
}

// trellis2Opaque is an already composited image as opaque NRGBA.
func trellis2Opaque(img image.Image) *image.NRGBA {
	p := idolPlanesOf(img)
	out := image.NewNRGBA(image.Rect(0, 0, p.w, p.h))
	for i := range p.w * p.h {
		for c, pl := range [3][]float64{p.r, p.g, p.b} {
			out.Pix[4*i+c] = uint8(math.Round(math.Min(math.Max(pl[i], 0), 1) * 255))
		}
		out.Pix[4*i+3] = 255
	}
	return out
}

// trellis2Preprocess is Trellis2ImageTo3DPipeline.preprocess_image: shrink
// to at most 1024 on the long side (Lanczos), cut out images without
// alpha with matte (BiRefNet, as RMBG-2.0), crop the square of the
// bounding box of alpha > 0.8 around its centre (no margin, unlike TRELLIS
// v1; outside the image is transparent), premultiply by alpha and
// truncate to 8 bits. The encoder resizes the crop itself (trellisPixels).
func trellis2Preprocess(img image.Image, matte idolMatte) (*image.NRGBA, error) {
	return trellis2PreprocessMargin(img, matte, 1, "trellis2")
}

// trellis2PreprocessMargin is trellis2Preprocess with the crop's side
// int(side · margin) (Pixal3D: 1.1); name prefixes the errors.
func trellis2PreprocessMargin(img image.Image, matte idolMatte, margin float64, name string) (*image.NRGBA, error) {
	p := idolPlanesOf(img)
	hasAlpha := idolHasAlpha(img)
	if sc := 1024 / float64(max(p.w, p.h)); sc < 1 {
		p = p.resize(int(float64(p.w)*sc), int(float64(p.h)*sc))
	}
	if !hasAlpha {
		if matte == nil {
			return nil, fmt.Errorf("%s: the image has no transparent background and no background remover is loaded (-matte); give an RGBA image with the object cut out", name)
		}
		n := p.w * p.h
		rgb := make([]float32, 3*n)
		for i := range n {
			for c, pl := range [3][]float64{p.r, p.g, p.b} {
				pl[i] = math.Round(math.Min(math.Max(pl[i], 0), 1)*255) / 255
				rgb[c*n+i] = float32(pl[i])
			}
		}
		a, err := matte(rgb, p.w, p.h)
		if err != nil {
			return nil, fmt.Errorf("%s: background removal: %w", name, err)
		}
		for i := range n {
			p.a[i] = float64(a[i]) / 255
		}
	}
	left, top, right, bottom := p.w, p.h, -1, -1
	for y := range p.h {
		for x := range p.w {
			if math.Round(p.a[y*p.w+x]*255) > 0.8*255 {
				left, right = min(left, x), max(right, x)
				top, bottom = min(top, y), max(bottom, y)
			}
		}
	}
	if right < 0 {
		return nil, fmt.Errorf("%s: no object found in the image (no alpha above 0.8)", name)
	}
	cx, cy := float64(left+right)/2, float64(top+bottom)/2
	side := int(float64(max(right-left, bottom-top)) * margin)
	half := float64(side / 2)
	x0, y0 := int(math.RoundToEven(cx-half)), int(math.RoundToEven(cy-half))
	x1, y1 := int(math.RoundToEven(cx+half)), int(math.RoundToEven(cy+half))
	cw, ch := max(x1-x0, 1), max(y1-y0, 1)
	out := image.NewNRGBA(image.Rect(0, 0, cw, ch))
	q8 := func(v float64) float32 { return float32(math.Round(math.Min(math.Max(v, 0), 1)*255)) / 255 }
	for y := range ch {
		for x := range cw {
			sx, sy := x0+x, y0+y
			i := y*cw + x
			out.Pix[4*i+3] = 255
			if sx < 0 || sy < 0 || sx >= p.w || sy >= p.h {
				continue
			}
			j := sy*p.w + sx
			a := q8(p.a[j])
			for c, pl := range [3][]float64{p.r, p.g, p.b} {
				out.Pix[4*i+c] = uint8(q8(pl[j]) * a * 255) // numpy astype(uint8) truncates
			}
		}
	}
	return out, nil
}

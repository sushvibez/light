package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Direct3D-V3 (DreamTechAI/Direct3D-V3, direct3d/pipeline.py): refine an
// aligned coarse mesh into a detailed one from a reference image (best a
// normal map or a white clay render of the object). Each stage up to the
// output resolution voxelises the current mesh into patches near its
// surface, samples their SDF with its SparseDiT under DINOv3 image tokens,
// and extracts the next mesh with sparse marching cubes and hole filling.
// The coarse mesh comes from VecShape (not ported) or any aligned mesh.

// Direct3DResolutions are the stage resolutions, in cascade order.
var Direct3DResolutions = []int{512, 1024, 1536}

// Direct3DDINOLayers are the DINOv3 blocks whose normalised outputs make the
// image tokens (DINO_FEATURE_LAYERS).
var Direct3DDINOLayers = []int{4, 8, 16, 32}

// Direct3DPipeline holds the stage folders, the DINOv3 encoder and
// BiRefNet. Stage networks load one at a time.
type Direct3DPipeline struct {
	Dev       device.Device
	Repo      string                         // the model folder
	Configs   map[int]*models.Direct3DConfig // per stage
	stageDirs map[int]string
	DINO      *models.DINOv3
	BiRefNet  *models.BiRefNet
	Storage16 bool
}

// Direct3DLoadOptions selects the encoders.
type Direct3DLoadOptions struct {
	DINOv3    string // repo or folder (default: model_index.json's image_encoder)
	Matte     string // BiRefNet weights; empty: images must have alpha
	Storage16 bool   // 16-bit weight storage (F32 compute)
	MaxStage  int    // load configs up to this resolution (default all)
}

// LoadDirect3DPipeline reads a Direct3D-V3 repo or folder (model_index.json,
// shape_transformers_<res>/) and loads DINOv3 and, with Matte, BiRefNet.
func LoadDirect3DPipeline(repo string, dev device.Device, o Direct3DLoadOptions) (*Direct3DPipeline, error) {
	dir, err := fetchFiles(repo, "model_index.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx map[string]any
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, fmt.Errorf("direct3d: model_index.json: %w", err)
	}
	p := &Direct3DPipeline{Dev: dev, Repo: dir, Configs: map[int]*models.Direct3DConfig{}, stageDirs: map[int]string{}, Storage16: o.Storage16}
	for _, r := range Direct3DResolutions {
		if o.MaxStage > 0 && r > o.MaxStage {
			break
		}
		name, _ := idx[fmt.Sprintf("shape_transformers_%d", r)].(string)
		if name == "" {
			continue
		}
		name = strings.TrimPrefix(name, "./")
		sd := filepath.Join(dir, filepath.FromSlash(name))
		if _, err := os.Stat(filepath.Join(sd, "config.json")); err != nil {
			if st, err := os.Stat(repo); err == nil && st.IsDir() {
				continue // a local folder without this stage
			}
			d, err := fetchFiles(repo, name+"/config.json", name+"/model.safetensors")
			if err != nil {
				return nil, err
			}
			sd = filepath.Join(d, filepath.FromSlash(name))
		}
		cfg, err := models.LoadDirect3DConfig(sd)
		if err != nil {
			return nil, err
		}
		if cfg.Resolution != r {
			return nil, fmt.Errorf("direct3d: %s is the %d stage, want %d", name, cfg.Resolution, r)
		}
		p.Configs[r], p.stageDirs[r] = cfg, sd
	}
	if len(p.Configs) == 0 {
		return nil, fmt.Errorf("direct3d: model_index.json names no shape_transformers_<res>")
	}
	with := func(f func() error) error {
		if o.Storage16 {
			return nn.WithWeightStorage16(dtype.BF16, f)
		}
		return f()
	}
	dino := o.DINOv3
	if dino == "" {
		dino, _ = idx["image_encoder"].(string)
		if strings.HasPrefix(dino, "./") {
			dino = filepath.Join(dir, dino[2:])
		}
	}
	ddir, err := fetchFiles(dino, "config.json", "model.safetensors")
	if err != nil {
		return nil, fmt.Errorf("direct3d: DINOv3 (gated: accept its licence on the Hub and log in): %w", err)
	}
	if err := with(func() (err error) { p.DINO, err = models.LoadDINOv3(ddir, dev); return }); err != nil {
		return nil, err
	}
	if len(p.DINO.Layers) < Direct3DDINOLayers[len(Direct3DDINOLayers)-1] {
		return nil, fmt.Errorf("direct3d: DINOv3 has %d blocks, the features need 32", len(p.DINO.Layers))
	}
	if o.Matte != "" {
		path, err := trellisMattePath(o.Matte)
		if err != nil {
			return nil, err
		}
		if err := with(func() (err error) { p.BiRefNet, err = models.LoadBiRefNet(path, dev); return }); err != nil {
			return nil, err
		}
		p.BiRefNet.PILMatte = true
	}
	return p, nil
}

// LoadStage loads the SparseDiT of stage res.
func (p *Direct3DPipeline) LoadStage(res int) (*models.Direct3DDiT, error) {
	sd, ok := p.stageDirs[res]
	if !ok {
		return nil, fmt.Errorf("direct3d: no %d stage", res)
	}
	path := filepath.Join(sd, "model.safetensors")
	if _, err := os.Stat(path); err != nil {
		rel, _ := filepath.Rel(p.Repo, sd)
		return nil, fmt.Errorf("direct3d: %s missing (%s/model.safetensors of the model repo)", path, filepath.ToSlash(rel))
	}
	var m *models.Direct3DDiT
	load := func() (err error) { m, err = models.LoadDirect3DDiTFile(path, p.Configs[res].Denoiser, p.Dev); return }
	var err error
	if p.Storage16 {
		err = nn.WithWeightStorage16(dtype.BF16, load)
	} else {
		err = load()
	}
	return m, err
}

// Direct3DForeground cuts the object out with BiRefNet (the release's
// BackgroundRemover runs on every image), or keeps the image's own alpha
// when the pipeline has no BiRefNet.
func (p *Direct3DPipeline) Foreground(img image.Image) (*image.NRGBA, error) {
	b := img.Bounds()
	out := image.NewNRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(out, out.Bounds(), img, b.Min, draw.Src)
	if p.BiRefNet == nil {
		if !HasAlpha(img) {
			return nil, fmt.Errorf("direct3d: the image has no transparent background and no BiRefNet is loaded")
		}
		return out, nil
	}
	w, h := b.Dx(), b.Dy()
	rgb := make([]float32, 3*w*h)
	for y := range h {
		for x := range w {
			i := y*out.Stride + 4*x
			for c := range 3 {
				rgb[c*w*h+y*w+x] = float32(out.Pix[i+c]) / 255
			}
		}
	}
	a, err := p.BiRefNet.RemoveBackground(rgb, w, h)
	if err != nil {
		return nil, err
	}
	for i := range w * h {
		out.Pix[(i/w)*out.Stride+4*(i%w)+3] = a[i]
	}
	return out, nil
}

// Direct3DPixels is prepare_image on an RGBA cut-out: crop to the alpha > 0
// box (when at least 0.1 % of the image), composite over grey 127
// (truncated to 8 bits), reverse the channel order (the release feeds BGR),
// pad to a square with white, resize to 1536² with Pillow's bilinear filter.
// Returns the planes (3, 1536, 1536) in [0, 1].
func Direct3DPixels(img *image.NRGBA) []float32 {
	b := img.Bounds()
	W, H := b.Dx(), b.Dy()
	x0, y0, x1, y1 := W, H, -1, -1
	fg := 0
	for y := range H {
		for x := range W {
			if img.Pix[y*img.Stride+4*x+3] > 0 {
				fg++
				x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
			}
		}
	}
	if float64(fg)/float64(W*H) < 0.001 {
		x0, y0, x1, y1 = 0, 0, W-1, H-1
	}
	w, h := x1-x0+1, y1-y0+1
	side := max(w, h)
	left, top := (side-w)/2, (side-h)/2
	sq := make([]uint8, 3*side*side)
	for i := range sq {
		sq[i] = 255
	}
	for y := range h {
		for x := range w {
			px := img.Pix[(y0+y)*img.Stride+4*(x0+x):]
			a := float64(px[3]) / 255.0
			for c := range 3 {
				v := uint8(127*(1-a) + float64(px[c])*a)
				sq[3*((top+y)*side+left+x)+(2-c)] = v
			}
		}
	}
	const S = 1536
	r := models.ResizeRGBBilinearPIL(sq, side, side, S, S)
	out := make([]float32, 3*S*S)
	for i := range S * S {
		for c := range 3 {
			out[c*S*S+i] = float32(r[3*i+c]) / 255
		}
	}
	return out
}

// direct3dResizeBicubicAA is F.interpolate(mode="bicubic",
// align_corners=False, antialias=True) of planes (C, n, n) to (C, m, m).
func direct3dResizeBicubicAA(src []float32, C, n, m int) []float32 {
	if n == m {
		return src
	}
	scale := float64(n) / float64(m)
	support := 2.0
	inv := 1.0
	if scale >= 1 {
		support *= scale
		inv = 1 / scale
	}
	cubic := func(x float64) float64 { // a = −0.5
		const a = -0.5
		x = math.Abs(x)
		if x < 1 {
			return ((a+2)*x-(a+3))*x*x + 1
		}
		if x < 2 {
			return (((x-5)*x+8)*x - 4) * a
		}
		return 0
	}
	type tap struct {
		lo int
		w  []float32
	}
	taps := make([]tap, m)
	for i := range m {
		center := scale * (float64(i) + 0.5)
		lo := max(int(center-support+0.5), 0)
		size := min(int(center+support+0.5), n) - lo
		w := make([]float32, size)
		var total float32
		for j := range size {
			w[j] = float32(cubic((float64(j+lo) - center + 0.5) * inv))
			total += w[j]
		}
		for j := range w {
			if total != 0 {
				w[j] /= total
			}
		}
		taps[i] = tap{lo, w}
	}
	out := make([]float32, C*m*m)
	for c := range C {
		pl := src[c*n*n:]
		for y := range m {
			ty := taps[y]
			for x := range m {
				tx := taps[x]
				var acc float32
				for j, wy := range ty.w {
					row := pl[(ty.lo+j)*n:]
					var s float32
					for k, wx := range tx.w {
						s += wx * row[tx.lo+k]
					}
					acc += wy * s
				}
				out[c*m*m+y*m+x] = acc
			}
		}
	}
	return out
}

// Condition is DINOv3FeatureExtractor: the 1536² planes resized to size
// (bicubic, antialiased), ImageNet-normalised, and the final LayerNorm of
// blocks 4, 8, 16 and 32 concatenated: (1, 5 + (size/16)², 4 · width).
func (p *Direct3DPipeline) Condition(pixels []float32, size int) (*tensor.Tensor, error) {
	const S = 1536
	if len(pixels) != 3*S*S {
		return nil, fmt.Errorf("direct3d: %d pixel values, want 3 x %d²", len(pixels), S)
	}
	px := direct3dResizeBicubicAA(pixels, 3, S, size)
	mean, std := [3]float32{0.485, 0.456, 0.406}, [3]float32{0.229, 0.224, 0.225}
	x := make([]float32, len(px))
	for c := range 3 {
		for i := range size * size {
			x[c*size*size+i] = (px[c*size*size+i] - mean[c]) / std[c]
		}
	}
	t, err := tensor.New(x, []int{1, 3, size, size}, p.Dev)
	if err != nil {
		return nil, err
	}
	hs, err := p.DINO.HiddenAt(t, Direct3DDINOLayers)
	if err != nil {
		return nil, err
	}
	for i, h := range hs {
		if hs[i], err = ops.LayerNorm(h, p.DINO.NormW, p.DINO.NormB, p.DINO.Cfg.LayerNormEps); err != nil {
			return nil, err
		}
	}
	return ops.Concat(hs, 2)
}

// Direct3DMeshPatches is mesh_patches: centre the mesh on its box, scale its
// longest side to 1.9, voxelise at res (vertices · 0.5 into [−0.5, 0.5]³)
// and shrink by 1 % until at most maxTokens patches remain.
func Direct3DMeshPatches(m *mesh.Mesh, res, patch, maxTokens int) ([][3]int32, error) {
	V := m.NumVertices()
	if V == 0 || m.NumFaces() == 0 {
		return nil, fmt.Errorf("direct3d: the coarse mesh has no triangles")
	}
	var lo, hi [3]float32
	for a := range 3 {
		lo[a], hi[a] = float32(math.Inf(1)), float32(math.Inf(-1))
	}
	for i := range V {
		for a := range 3 {
			v := m.Vertices[3*i+a]
			lo[a], hi[a] = min(lo[a], v), max(hi[a], v)
		}
	}
	ext := max(hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2])
	if !(ext > 0) {
		return nil, fmt.Errorf("direct3d: the coarse mesh has zero extent")
	}
	k := float32(1.9) / ext
	centered := make([]float32, 3*V)
	for i := range V {
		for a := range 3 {
			centered[3*i+a] = (m.Vertices[3*i+a] - (lo[a]+hi[a])/2) * k
		}
	}
	scale := 1.0
	v := make([]float32, 3*V)
	for {
		s := float32(scale)
		for i, c := range centered {
			v[i] = c * s * 0.5
		}
		coords := mesh.SurfacePatches(v, m.Faces, res, patch)
		if len(coords) == 0 {
			return nil, fmt.Errorf("direct3d: no occupied patches at resolution %d", res)
		}
		if len(coords) <= maxTokens {
			return coords, nil
		}
		if scale < 1/float64(res-1) {
			return nil, fmt.Errorf("direct3d: at resolution %d the mesh needs at least %d tokens", res, len(coords))
		}
		scale *= 0.99
	}
}

// Direct3DOptions are one generation's settings.
type Direct3DOptions struct {
	Image      image.Image // reference image (RGB or RGBA)
	Foreground bool        // Image is already the RGBA cut-out (background_removed)
	Coarse     *mesh.Mesh  // the aligned coarse mesh
	Resolution int         // output stage: 512, 1024 or 1536 (default 1024)
	Steps      map[int]int // per stage (default config's 15)
	Guidance   map[int]float64
	MaxTokens  int     // default 180000
	Seed       uint64  // Light's generator (not torch's)
	MCThresh   float64 // NaN or 0 with UseThresh false: the config's
	UseThresh  bool
	// Noise, when set, supplies every draw: the initial patches (draw 0)
	// and each step's re-noising (draw i), N · patch³ values for coords.
	Noise func(stage int, coords [][3]int32, draw int) ([]float32, error)
	// Stage, when set, sees each stage's patches, SDF and mesh.
	Stage func(stage int, coords [][3]int32, sdf []float32, m *mesh.Mesh)
	Step  func(stage, i, n int)
	// Conds, when set, supplies the image condition per DINOv3 image size
	// instead of encoding Image.
	Conds map[int]*tensor.Tensor
}

// Direct3DResult is the refined mesh and the encoder input.
type Direct3DResult struct {
	Mesh   *mesh.Mesh
	Input  *image.NRGBA // the 1536² image the encoder sees (in the release's BGR order)
	Pixels []float32
}

// Generate runs the cascade (Direct3DV3Pipeline.__call__ without the final
// simplification: see mesh.Decimate).
func (p *Direct3DPipeline) Generate(o Direct3DOptions) (*Direct3DResult, error) {
	res := o.Resolution
	if res == 0 {
		res = 1024
	}
	if _, ok := p.Configs[res]; !ok {
		return nil, fmt.Errorf("direct3d: no %d stage (have %v)", res, p.stages())
	}
	if o.MaxTokens == 0 {
		o.MaxTokens = 180000
	}
	if o.Coarse == nil {
		return nil, fmt.Errorf("direct3d: give a coarse mesh aligned with the reference image")
	}
	r := &Direct3DResult{}
	conds := map[int]*tensor.Tensor{}
	for k, v := range o.Conds {
		conds[k] = v
	}
	stages := []int{}
	for _, s := range Direct3DResolutions {
		if s > res {
			break
		}
		if _, ok := p.Configs[s]; !ok {
			return nil, fmt.Errorf("direct3d: the cascade to %d needs the %d stage", res, s)
		}
		stages = append(stages, s)
	}
	need := false
	for _, s := range stages {
		if conds[p.Configs[s].ImageSize] == nil {
			need = true
		}
	}
	if need {
		fg := o.Image
		var cut *image.NRGBA
		var err error
		if o.Foreground {
			b := fg.Bounds()
			cut = image.NewNRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
			draw.Draw(cut, cut.Bounds(), fg, b.Min, draw.Src)
		} else if cut, err = p.Foreground(fg); err != nil {
			return nil, err
		}
		r.Pixels = Direct3DPixels(cut)
		r.Input = direct3dImage(r.Pixels, 1536)
		for _, s := range stages {
			sz := p.Configs[s].ImageSize
			if conds[sz] == nil {
				if conds[sz], err = p.Condition(r.Pixels, sz); err != nil {
					return nil, err
				}
			}
		}
	}
	cur := o.Coarse
	for _, s := range stages {
		cfg := p.Configs[s]
		P := cfg.Denoiser.PatchSize
		coords, err := Direct3DMeshPatches(cur, s, P, o.MaxTokens)
		if err != nil {
			return nil, err
		}
		dit, err := p.LoadStage(s)
		if err != nil {
			return nil, err
		}
		sdf, err := p.SampleStage(dit, cfg, coords, conds[cfg.ImageSize], o)
		dit = nil
		releaseMemory()
		if err != nil {
			return nil, err
		}
		thr := cfg.MCThreshold
		if o.UseThresh {
			thr = o.MCThresh
		}
		m, err := mesh.SparseMarchingCubes(sdf, coords, s, P, float32(thr))
		if err != nil {
			return nil, err
		}
		m, _ = mesh.FillHoleLoops(m, 0.30)
		if o.Stage != nil {
			o.Stage(s, coords, sdf, m)
		}
		cur = m
	}
	r.Mesh = cur
	return r, nil
}

func (p *Direct3DPipeline) stages() []int {
	var s []int
	for _, r := range Direct3DResolutions {
		if _, ok := p.Configs[r]; ok {
			s = append(s, r)
		}
	}
	return s
}

// SampleStage samples one stage's SDF (N · patch³ values on the host).
func (p *Direct3DPipeline) SampleStage(dit *models.Direct3DDiT, cfg *models.Direct3DConfig, coords [][3]int32, cond *tensor.Tensor, o Direct3DOptions) ([]float32, error) {
	s := cfg.Resolution
	g, err := dit.NewGrid(coords)
	if err != nil {
		return nil, err
	}
	cc, err := dit.Context(cond)
	if err != nil {
		return nil, err
	}
	zero, err := tensor.Zeros(dtype.F32, cond.Shape().Dims(), p.Dev)
	if err != nil {
		return nil, err
	}
	uc, err := dit.Context(zero)
	if err != nil {
		return nil, err
	}
	so := cfg.SamplingOptions()
	if n, ok := o.Steps[s]; ok && n > 0 {
		so.Steps = n
	}
	if w, ok := o.Guidance[s]; ok {
		so.GuidanceScale = w
	}
	P3 := cfg.Denoiser.PatchSize * cfg.Denoiser.PatchSize * cfg.Denoiser.PatchSize
	noise := o.Noise
	if noise == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^uint64(s)*0x9e3779b97f4a7c15))
		noise = func(_ int, c [][3]int32, _ int) ([]float32, error) {
			v := make([]float32, len(c)*P3)
			for i := range v {
				v[i] = float32(rng.NormFloat64())
			}
			return v, nil
		}
	}
	var step func(i, n int)
	if o.Step != nil {
		step = func(i, n int) { o.Step(s, i, n) }
	}
	x, err := models.Direct3DSample(dit, g, cc, uc, func(i int) ([]float32, error) { return noise(s, coords, i) }, so, step)
	if err != nil {
		return nil, err
	}
	h, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](h)...), nil
}

// direct3dImage turns planes (3, S, S) in [0, 1] into an image.
func direct3dImage(px []float32, S int) *image.NRGBA {
	im := image.NewNRGBA(image.Rect(0, 0, S, S))
	for i := range S * S {
		c := color.NRGBA{A: 255}
		v := [3]uint8{}
		for k := range 3 {
			v[k] = uint8(math.Round(float64(px[k*S*S+i]) * 255))
		}
		c.R, c.G, c.B = v[0], v[1], v[2]
		im.SetNRGBA(i%S, i/S, c)
	}
	return im
}

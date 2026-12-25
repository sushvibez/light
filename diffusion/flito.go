package diffusion

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// FLiToPipeline is Apple's FLiTo image-to-3D (apple/FLiTo): a photo of an
// object, cut out and centred, is encoded by DINOv2-L with registers plus
// FLiTo's alpha-aware patch projection; the mean-flow generator turns noise
// into 8192 LiTo latents in one step (flito_1step); LiTo's voxel decoder and
// TRELLIS's sparse-structure decoder give the occupied cells of a 64³ grid,
// and LiTo's Gaussian decoder gives 64 degree-3 Gaussians in each.
type FLiToPipeline struct {
	Model *models.FLiTo
	SSDec *models.TrellisSSDecoder
	Matte *models.BiRefNet // nil: images must come with alpha
	// Checkpoint is the generator's checkpoint file (its name picks the
	// release's sampler).
	Checkpoint string
	// Decontaminate replaces the colours of an image whose background
	// Light removes by the estimated foreground (the demo's optional
	// decontaminate_rgb, off by default as there), so soft edges carry no
	// background colour.
	Decontaminate bool
	Mesh          *models.FLiToMeshDecoder  // nil: no meshes
	MeshVox       *models.FLiToVoxelDecoder // the mesh's cells' voxel decoder; nil: the Gaussians' cells
	Size          int                       // the conditioning resolution, 518
	FillPct       float64                   // the crop's object-to-canvas ratio, 0.8
	dev           device.Device
}

// FLiToLoadOptions overrides the pipeline's weights.
type FLiToLoadOptions struct {
	Checkpoint string // file name in the repo (default flito_1step.ckpt) or a local .ckpt
	DINOv2     string // default facebook/dinov2-with-registers-large
	Trellis    string // TRELLIS-image-large (its ss_dec_conv3d_16l8_fp16), default microsoft/TRELLIS-image-large
	Matte      string // background remover for images without alpha; default briaai/RMBG-2.0, as the release; empty refuses them
	NoMatte    bool
	// Mesh loads the tokenizer's mesh decoder (from Checkpoint). MeshCells
	// is where its cells come from: "finetuned" (the default, as the demo:
	// the voxel decoder of lito_new_ft_voxel.ckpt, fine-tuned on mesh
	// occupancy, from the repo or a local file given as MeshVoxel) or
	// "original" (the Gaussians' cells).
	Mesh      bool
	MeshCells string
	MeshVoxel string
}

// LoadFLiToPipeline loads FLiTo from repo (apple/FLiTo or a folder).
func LoadFLiToPipeline(repo string, dev device.Device, o FLiToLoadOptions) (*FLiToPipeline, error) {
	if o.Checkpoint == "" {
		o.Checkpoint = "flito_1step.ckpt"
	}
	if o.DINOv2 == "" {
		o.DINOv2 = "facebook/dinov2-with-registers-large"
	}
	if o.Trellis == "" {
		o.Trellis = "microsoft/TRELLIS-image-large"
	}
	if o.Matte == "" && !o.NoMatte {
		o.Matte = "briaai/RMBG-2.0"
	}
	ckpt := o.Checkpoint
	if st, err := os.Stat(ckpt); err != nil || st.IsDir() {
		dir, err := fetchFiles(repo, o.Checkpoint)
		if err != nil {
			return nil, fmt.Errorf("flito: %w", err)
		}
		ckpt = filepath.Join(dir, o.Checkpoint)
	}
	dino, err := fetchFiles(o.DINOv2, "config.json", "model.safetensors")
	if err != nil {
		return nil, fmt.Errorf("flito: DINOv2: %w", err)
	}
	const ss = "ckpts/ss_dec_conv3d_16l8_fp16"
	tdir, err := fetchFiles(o.Trellis, ss+".json", ss+".safetensors")
	if err != nil {
		return nil, fmt.Errorf("flito: TRELLIS structure decoder: %w", err)
	}
	p := &FLiToPipeline{Size: 518, FillPct: 0.8, dev: dev, Checkpoint: ckpt}
	if p.Model, err = models.LoadFLiTo(ckpt, dino, models.FLiTo1StepConfig, models.FLiToGSDefault, dev); err != nil {
		return nil, err
	}
	if p.SSDec, err = models.LoadTrellisSSDecoder(filepath.Join(tdir, ss), dev); err != nil {
		return nil, err
	}
	if o.Mesh {
		if p.Mesh, err = models.LoadFLiToMesh(ckpt, models.FLiToMeshDefault, dev); err != nil {
			return nil, err
		}
		switch o.MeshCells {
		case "", "finetuned":
			v := o.MeshVoxel
			if v == "" {
				v = "lito_new_ft_voxel.ckpt"
			}
			if st, err := os.Stat(v); err != nil || st.IsDir() {
				dir, err := fetchFiles(repo, v)
				if err != nil {
					return nil, fmt.Errorf("flito: the mesh's voxel decoder: %w", err)
				}
				v = filepath.Join(dir, v)
			}
			if p.MeshVox, err = models.LoadFLiToVoxelDecoder(v, dev); err != nil {
				return nil, err
			}
		case "original":
		default:
			return nil, fmt.Errorf("flito: mesh cells %q (want finetuned or original)", o.MeshCells)
		}
	}
	if o.Matte != "" {
		path, err := trellisMattePath(o.Matte)
		if err != nil {
			return nil, err
		}
		if p.Matte, err = models.LoadBiRefNet(path, dev); err != nil {
			return nil, err
		}
	}
	return p, nil
}

// FLiToOptions are one generation's settings.
type FLiToOptions struct {
	Image image.Image
	Seed  uint64
	// Sampler overrides the checkpoint's recipe (DefaultSampler) where set:
	// Steps > 0, Method "euler" or "heun" (flow matching only), CFGScale > 0
	// (flow matching only; 1 or less is no guidance).
	Sampler models.FLiToSampler
	Mesh    bool // also decode a mesh (needs a pipeline loaded with Mesh)
}

// DefaultSampler is the release's sampler for the loaded checkpoint
// (release.sampler / the exported valid_samplers "q"): the mean-flow
// generators take Euler steps of the mean velocity (flito_1step 1,
// flito_4step_mfinit 4), flito_4step_dmdinit 4 Euler steps of the flow
// without guidance, flito_teacher_fm 25 Heun steps at CFG 3.
func (p *FLiToPipeline) DefaultSampler() models.FLiToSampler {
	name := strings.ToLower(filepath.Base(p.Checkpoint))
	switch {
	case p.Model.FM == nil && strings.Contains(name, "4step"):
		return models.FLiToSampler{Method: "euler", Steps: 4, CFGScale: 1}
	case p.Model.FM == nil:
		return models.FLiToSampler{Method: "euler", Steps: 1, CFGScale: 1}
	case strings.Contains(name, "teacher"):
		return models.FLiToSampler{Method: "heun", Steps: 25, CFGScale: 3}
	default:
		return models.FLiToSampler{Method: "euler", Steps: 4, CFGScale: 1}
	}
}

// Sampler is DefaultSampler with o's overrides.
func (p *FLiToPipeline) Sampler(o models.FLiToSampler) (models.FLiToSampler, error) {
	s := p.DefaultSampler()
	if o.Steps > 0 {
		s.Steps = o.Steps
	}
	if p.Model.FM == nil && (o.Method != "" && o.Method != "euler" || o.CFGScale > 1) {
		return s, fmt.Errorf("flito: the mean-flow generator takes Euler steps without guidance")
	}
	if o.Method != "" {
		s.Method = o.Method
	}
	if o.CFGScale > 0 {
		s.CFGScale = o.CFGScale
	}
	return s, nil
}

// FLiToResult is a generation.
type FLiToResult struct {
	Input     *image.NRGBA // the 518 x 518 conditioning image (straight alpha)
	Cells     [][3]float32 // occupied voxel centres in [-1, 1]
	Gaussians *models.FLiToGaussians
	// Mesh is the SDF mesh (with Options.Mesh) in the LiTo frame [-1, 1]³,
	// z up, its vertices coloured (sRGB, 3 channels) from the Gaussians.
	Mesh      *mesh.Mesh
	MeshCells int // the mesh decoder's occupied cells
}

// Generate runs FLiTo on o.Image.
func (p *FLiToPipeline) Generate(o FLiToOptions) (*FLiToResult, error) {
	rgb, alpha, input, err := p.Preprocess(o.Image)
	if err != nil {
		return nil, err
	}
	dev := p.dev
	S := p.Size
	rt, err := tensor.New(rgb, []int{1, 3, S, S}, dev)
	if err != nil {
		return nil, err
	}
	at, err := tensor.New(alpha, []int{1, 1, S, S}, dev)
	if err != nil {
		return nil, err
	}
	cond, err := p.Model.Encoder.Encode(rt, at)
	if err != nil {
		return nil, err
	}
	smp, err := p.Sampler(o.Sampler)
	if err != nil {
		return nil, err
	}
	var nl, dl int
	if p.Model.FM != nil {
		nl, dl = p.Model.FM.Cfg.NumLatent, p.Model.FM.Cfg.DimLatent
	} else {
		nl, dl = p.Model.Generator.Cfg.NumLatent, p.Model.Generator.Cfg.DimLatent
	}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	noise := make([]float32, nl*dl)
	for i := range noise {
		noise[i] = float32(rng.NormFloat64())
	}
	x, err := tensor.New(noise, []int{1, nl, dl}, dev)
	if err != nil {
		return nil, err
	}
	var lat *tensor.Tensor
	if p.Model.FM != nil {
		lat, err = p.Model.FM.Sample(x, cond, smp)
	} else {
		lat, err = p.Model.Generator.Sample(x, cond, smp.Steps)
	}
	if err != nil {
		return nil, err
	}
	ssl, err := p.Model.Voxel.Forward(lat)
	if err != nil {
		return nil, err
	}
	logits, err := p.SSDec.Forward(ssl)
	if err != nil {
		return nil, err
	}
	cells, err := models.FLiToOccupied(logits)
	if err != nil {
		return nil, err
	}
	if len(cells) == 0 {
		return nil, fmt.Errorf("flito: the structure decoder found no occupied cells")
	}
	g, err := p.Model.GS.Decode(lat, cells)
	if err != nil {
		return nil, err
	}
	res := &FLiToResult{Input: input, Cells: cells, Gaussians: g}
	if o.Mesh {
		if err := p.decodeMesh(lat, res); err != nil {
			return nil, err
		}
	}
	return res, nil
}

// decodeMesh is sdf_mesh.SdfMeshDecoder.decode: the cells (the fine-tuned
// voxel decoder's, or the Gaussians'), the mesh decoder and FlexiCubes,
// and vertex colours from the Gaussians.
func (p *FLiToPipeline) decodeMesh(lat *tensor.Tensor, res *FLiToResult) error {
	if p.Mesh == nil {
		return fmt.Errorf("flito: the pipeline was loaded without the mesh decoder")
	}
	pts := res.Cells
	if p.MeshVox != nil {
		ssl, err := p.MeshVox.Forward(lat)
		if err != nil {
			return err
		}
		logits, err := p.SSDec.Forward(ssl)
		if err != nil {
			return err
		}
		if pts, err = models.FLiToOccupied(logits); err != nil {
			return err
		}
		if len(pts) == 0 {
			return fmt.Errorf("flito: the mesh's voxel decoder found no occupied cells")
		}
	}
	cells := models.FLiToCells(pts, p.Mesh.Cfg.Grid)
	m, err := p.Mesh.Mesh(lat, cells)
	if err != nil {
		return err
	}
	if m.NumFaces() == 0 {
		return fmt.Errorf("flito: FlexiCubes found no surface")
	}
	m.Colors, m.ColorChannels = models.FLiToVertexColors(m.Vertices, res.Gaussians), 3
	res.Mesh, res.MeshCells = m, len(cells)
	return nil
}

// Preprocess is the release demo's preprocess_image (crop, remove_bg,
// keep_optical_axis on, fill_ratio 0.8, decontamination as Decontaminate,
// off by default): an image without transparency gets RMBG-2.0's alpha, the
// minimum of the image's and its 180° rotation's mattes, rounded to 8 bits
// (and with Decontaminate its colours replaced by the estimated foreground,
// rounded to 8 bits); the crop is
// st_paper_utils.determine_crop_and_pad (a square around the image centre
// holding the alpha > 0.8 box at 0.8 of its side, outside the image
// transparent); premultiplied RGB and alpha are resized to Size x Size by
// cv2's INTER_AREA and the RGB unpremultiplied where alpha ≥ 1/255.
// Returns straight RGB (3, S, S), alpha (S, S) and the image.
func (p *FLiToPipeline) Preprocess(img image.Image) (rgb, alpha []float32, out *image.NRGBA, err error) {
	pl := idolPlanesOf(img)
	w, h := pl.w, pl.h
	if !idolHasAlpha(img) {
		if p.Matte == nil {
			return nil, nil, nil, fmt.Errorf("flito: the image has no transparent background and no background remover is loaded (-matte); give an RGBA image with the object cut out")
		}
		n := w * h
		planes := make([]float32, 3*n)
		rot := make([]float32, 3*n)
		for i := range n {
			for c, v := range [3][]float64{pl.r, pl.g, pl.b} {
				planes[c*n+i] = float32(v[i])
				rot[c*n+(n-1-i)] = float32(v[i])
			}
		}
		a, err := p.Matte.RemoveBackground(planes, w, h)
		if err != nil {
			return nil, nil, nil, err
		}
		ar, err := p.Matte.RemoveBackground(rot, w, h)
		if err != nil {
			return nil, nil, nil, err
		}
		for i := range n {
			pl.a[i] = float64(min(a[i], ar[n-1-i])) / 255
		}
		if p.Decontaminate {
			decontaminate(pl.r, pl.g, pl.b, pl.a, w, h)
		}
	}
	// determine_crop_and_pad(th_alpha=0.8, keep_optical_axis=True, pad ratios 0.5)
	xmin, ymin, xmax, ymax := w, h, -1, -1
	for y := range h {
		for x := range w {
			if pl.a[y*w+x] > 0.8 {
				xmin, xmax = min(xmin, x), max(xmax, x)
				ymin, ymax = min(ymin, y), max(ymax, y)
			}
		}
	}
	if xmax < 0 {
		return nil, nil, nil, fmt.Errorf("flito: no object found in the image (no alpha above 0.8)")
	}
	cx, cy := float64(w)/2, float64(h)/2
	bbox := 2 * math.Max(math.Max(math.Abs(float64(xmax)-cx), math.Abs(float64(xmin)-cx)),
		math.Max(math.Abs(float64(ymax)-cy), math.Abs(float64(ymin)-cy)))
	crop := int(bbox / p.FillPct)
	pad := float64(crop) - bbox
	x1 := int(cx - bbox/2 - pad*0.5) // Python int() truncates toward zero
	y1 := int(cy - bbox/2 - pad*0.5)
	// premultiplied 8-bit RGB and alpha of the crop, zero outside the image
	cn := crop * crop
	pre := [4][]float64{make([]float64, cn), make([]float64, cn), make([]float64, cn), make([]float64, cn)}
	for y := range crop {
		for x := range crop {
			sx, sy := x1+x, y1+y
			if sx < 0 || sy < 0 || sx >= w || sy >= h {
				continue
			}
			j := sy*w + sx
			a := math.Round(pl.a[j]*255) / 255
			i := y*crop + x
			pre[3][i] = a
			for c, v := range [3][]float64{pl.r, pl.g, pl.b} {
				pre[c][i] = math.Round(v[j]*255) / 255 * a
			}
		}
	}
	S := p.Size
	var rs [4][]float64
	for c := range 4 {
		rs[c] = cvAreaResize(pre[c], crop, crop, S, S)
	}
	rgb, alpha = make([]float32, 3*S*S), make([]float32, S*S)
	out = image.NewNRGBA(image.Rect(0, 0, S, S))
	for i := range S * S {
		a := math.Min(math.Max(rs[3][i], 0), 1)
		alpha[i] = float32(a)
		out.Pix[4*i+3] = uint8(math.Round(a * 255))
		for c := range 3 {
			v := 0.0
			if a >= 1.0/255 {
				v = math.Min(math.Max(rs[c][i]/a, 0), 1)
			}
			rgb[c*S*S+i] = float32(v)
			out.Pix[4*i+c] = uint8(math.Round(v * 255))
		}
	}
	return rgb, alpha, out, nil
}

// cvAreaResize is cv2.resize(..., interpolation=INTER_AREA) of one plane:
// area averaging when shrinking, OpenCV's area-mode linear weights when
// enlarging.
func cvAreaResize(src []float64, sw, sh, dw, dh int) []float64 {
	wx, wy := cvAreaTab(sw, dw), cvAreaTab(sh, dh)
	tmp := make([]float64, sh*dw)
	for y := range sh {
		row := src[y*sw:][:sw]
		for x, t := range wx {
			s := 0.0
			for _, e := range t {
				s += row[e.i] * e.w
			}
			tmp[y*dw+x] = s
		}
	}
	out := make([]float64, dh*dw)
	for y, t := range wy {
		for x := range dw {
			s := 0.0
			for _, e := range t {
				s += tmp[e.i*dw+x] * e.w
			}
			out[y*dw+x] = s
		}
	}
	return out
}

type cvTap struct {
	i int
	w float64
}

// cvAreaTab is OpenCV's per-axis INTER_AREA weights (computeResizeAreaTab
// when shrinking; the area-mode fx of resize's linear path when enlarging).
func cvAreaTab(src, dst int) [][]cvTap {
	scale := float64(src) / float64(dst)
	tab := make([][]cvTap, dst)
	if scale >= 1 {
		for d := range dst {
			f1 := float64(d) * scale
			f2 := f1 + scale
			cell := math.Min(scale, float64(src)-f1)
			s1, s2 := int(math.Ceil(f1)), int(math.Floor(f2))
			s2 = min(s2, src-1)
			s1 = min(s1, s2)
			var t []cvTap
			if float64(s1)-f1 > 1e-3 {
				t = append(t, cvTap{s1 - 1, (float64(s1) - f1) / cell})
			}
			for s := s1; s < s2; s++ {
				t = append(t, cvTap{s, 1 / cell})
			}
			if f2-float64(s2) > 1e-3 {
				t = append(t, cvTap{s2, math.Min(math.Min(f2-float64(s2), 1), cell) / cell})
			}
			tab[d] = t
		}
		return tab
	}
	inv := float64(dst) / float64(src)
	for d := range dst {
		s := int(math.Floor(float64(d) * scale))
		fx := float64(d+1) - float64(s+1)*inv
		if fx <= 0 {
			fx = 0
		} else {
			fx -= math.Floor(fx)
		}
		if s >= src-1 {
			s, fx = src-1, 0
		}
		if fx == 0 {
			tab[d] = []cvTap{{s, 1}}
		} else {
			tab[d] = []cvTap{{s, 1 - fx}, {s + 1, fx}}
		}
	}
	return tab
}

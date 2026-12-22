package diffusion

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// AniGenPipeline is VAST-AI/AniGen's AnigenImageTo3DPipeline: one image of
// a character or object to a rigged mesh (skeleton + per-vertex skin
// weights).
//
//  1. preprocess_image: DSINE normals of the full image (x flipped, [0, 1]);
//     the object cut out (its alpha, else BiRefNet standing in for rembg's
//     birefnet-general) and cropped to 1.2 x its alpha > 0.8 bounding box,
//     518 x 518, RGB and normal map alike.
//  2. DINOv2 ViT-L/14-reg tokens of the normal map condition the dual
//     sparse-structure flow (shape 16³ x 8 + skeleton 16³ x 4; 25 steps,
//     CFG 7.5), decoded to 64³ occupancies; the skeleton keeps its largest
//     6-connected component.
//  3. DINOv2 tokens of the RGB image condition the elastic SLat flow on
//     those voxels (25 steps, CFG 3, the joint count from the density),
//     de-normalised.
//  4. The SLat decoder: FlexiCubes mesh (colours, skin features), joints
//     by mean shift, skin weights.
//  5. Post-processing as run(): parents repaired, skin weights filtered to
//     the 2·max(1, M/10)-hop neighbourhood of each vertex's main joint and
//     smoothed over the mesh (100 rounds); exported y up.
//
// Not ported: the decimation and hole filling (pyvista / nvdiffrast) and
// the texture baking (xatlas + nvdiffrast); the mesh keeps its vertex
// colours. Noise comes from Light's generator, not torch's.
type AniGenPipeline struct {
	DSINE    *models.DSINE
	DINO     *models.DINOv2
	SSFlow   *models.AniGenSSFlow
	SSDec    *models.AniGenSSDecoder
	SLatFlow *models.AniGenSLatFlow
	SLatDec  *models.AniGenSLatDecoder
	BiRefNet *models.BiRefNet // nil: images without alpha are refused
	Dev      device.Device
}

// AniGenLoadOptions adjust LoadAniGenPipeline.
type AniGenLoadOptions struct {
	// SSFlow and SLatFlow pick the flow variants under ckpts/anigen
	// (defaults ss_flow_solo, slat_flow_control: from_pretrained's).
	SSFlow, SLatFlow string
	// DINOv2 overrides the image encoder (default the transformers port of
	// dinov2_vitl14_reg, facebook/dinov2-with-registers-large).
	DINOv2    string
	Storage16 bool // 16-bit linear weights, F32 compute
	// Matte names BiRefNet weights for images without alpha (see
	// TrellisLoadOptions.Matte); empty refuses such images.
	Matte string
}

// AniGenFiles lists the files LoadAniGenPipeline reads from the repo.
func AniGenFiles(ss, slat string) []string {
	var f []string
	for _, m := range []struct{ dir, ckpt string }{{ss, "denoiser"}, {"ss_dae", "decoder_final"}, {slat, "denoiser"}, {"slat_dae", "decoder_final"}} {
		f = append(f, "ckpts/anigen/"+m.dir+"/config.json", "ckpts/anigen/"+m.dir+"/ckpts/"+m.ckpt+".pt")
	}
	return append(f, "ckpts/dsine/dsine.pt")
}

// LoadAniGenPipeline loads AniGen (a VAST-AI/AniGen repo or a folder with
// its ckpts/ tree), DINOv2 and, with Matte, BiRefNet onto dev.
func LoadAniGenPipeline(repo string, dev device.Device, o AniGenLoadOptions) (*AniGenPipeline, error) {
	if o.SSFlow == "" {
		o.SSFlow = "ss_flow_solo"
	}
	if o.SLatFlow == "" {
		o.SLatFlow = "slat_flow_control"
	}
	dir, err := fetchFiles(repo, AniGenFiles(o.SSFlow, o.SLatFlow)...)
	if err != nil {
		return nil, err
	}
	load := func(f func() error) error {
		if o.Storage16 {
			return nn.WithWeightStorage16(dtype.F16, f)
		}
		return f()
	}
	ck := func(name string) string { return filepath.Join(dir, "ckpts", "anigen", name) }
	p := &AniGenPipeline{Dev: dev}
	steps := []func() error{
		func() (err error) { p.SSFlow, err = models.LoadAniGenSSFlow(ck(o.SSFlow), dev); return },
		func() (err error) { p.SSDec, err = models.LoadAniGenSSDecoder(ck("ss_dae"), dev); return },
		func() (err error) { p.SLatFlow, err = models.LoadAniGenSLatFlow(ck(o.SLatFlow), dev); return },
		func() (err error) { p.SLatDec, err = models.LoadAniGenSLatDecoder(ck("slat_dae"), dev); return },
		func() (err error) {
			p.DSINE, err = models.LoadDSINE(filepath.Join(dir, "ckpts", "dsine", "dsine.pt"), dev)
			return
		},
	}
	for _, f := range steps {
		if err := load(f); err != nil {
			return nil, err
		}
	}
	dino := o.DINOv2
	if dino == "" {
		dino = trellisDINOv2Repos["dinov2_vitl14_reg"]
	}
	ddir, err := fetchFiles(dino, "config.json", "model.safetensors")
	if err != nil {
		return nil, fmt.Errorf("anigen: DINOv2: %w", err)
	}
	if err := load(func() (err error) { p.DINO, err = models.LoadDINOv2(ddir, dev); return }); err != nil {
		return nil, err
	}
	if o.Matte != "" {
		path, err := trellisMattePath(o.Matte)
		if err != nil {
			return nil, err
		}
		if err := load(func() (err error) { p.BiRefNet, err = models.LoadBiRefNet(path, dev); return }); err != nil {
			return nil, err
		}
	}
	switch D := p.DINO.Cfg.HiddenSize; {
	case D != p.SSFlow.Args.CondChannels || D != p.SLatFlow.Args.CondChannels:
		return nil, fmt.Errorf("anigen: DINOv2 width %d, the flows expect %d / %d", D, p.SSFlow.Args.CondChannels, p.SLatFlow.Args.CondChannels)
	case p.SLatDec.Args.LatentChannels+p.SLatDec.Args.LatentChannelsVertSkin != p.SLatFlow.Args.OutChannels+p.SLatFlow.Args.OutChannelsVertSkin:
		return nil, fmt.Errorf("anigen: the SLat decoder and flow disagree on the latent width")
	}
	return p, nil
}

// AniGenOptions control one run (defaults: run()'s).
type AniGenOptions struct {
	Image image.Image
	Seed  uint64
	// SSSteps / SSCFG (25, 7.5) and SLatSteps / SLatCFG (25, 3) set the
	// two samplers (a negative CFG disables guidance).
	SSSteps, SLatSteps int
	SSCFG, SLatCFG     float64
	// JointsDensity is run()'s joints_density (0-4 → 0 (unconditional),
	// 10, 15, 25, 35 joints; default 1); Joints, when > 0, sets the count
	// directly. Only slat_flow_control uses it.
	JointsDensity *int
	Joints        int
	// NoFilter / NoSmooth skip the skin-weight filter / smoothing;
	// SmoothIters (100) and SmoothAlpha (1) set the smoothing.
	NoFilter, NoSmooth bool
	SmoothIters        int
	SmoothAlpha        float32
	// Simplify is run()'s simplify_ratio, the fraction of faces quadric
	// decimation removes (0: AniGen's 0.95; negative: none). NoFillHoles
	// skips closing boundary loops of up to HoleEdges (32) edges. The
	// skin weights and colours move onto the new vertices by barycentric
	// transfer from the closest point of the full mesh, as AniGen does.
	// AniGen's removal of invisible inner faces (1000 rasterized views and
	// a min cut) before the filling is not ported, nor its UV unwrap and
	// texture bake: the GLB keeps vertex colours.
	Simplify    float64
	NoFillHoles bool
	HoleEdges   int
	// SSStep and SLatStep, when set, are called after each sampler step.
	SSStep, SLatStep func(i, n int)
}

// AniGenResult is a run's output.
type AniGenResult struct {
	Input, Normal *image.NRGBA // the 518 x 518 images DINOv2 saw
	Coords        [][4]int32   // the shape voxels (64³)
	CoordsSkl     [][4]int32   // the skeleton voxels
	// Mesh is y up (AniGen's export rotation, v @ [[-1, 0, 0], [0, 0, 1],
	// [0, 1, 0]]) with RGB vertex colours; Skin its rig in the same frame.
	Mesh *mesh.Mesh
	Skin *mesh.Skin
}

// AniGenYUp is convert_to_glb_from_data's z-up to y-up rotation (x, y, z)
// → (−x, z, y), applied to a copy.
func AniGenYUp(v []float32) []float32 {
	o := make([]float32, len(v))
	for i := 0; i+2 < len(v); i += 3 {
		o[i], o[i+1], o[i+2] = -v[i], v[i+2], v[i+1]
	}
	return o
}

// Generate runs the whole pipeline on one image.
func (p *AniGenPipeline) Generate(o AniGenOptions) (*AniGenResult, error) {
	S := p.DINO.Cfg.ImageSize
	rgb, nrm, input, normal, err := p.preprocess(o.Image, S)
	if err != nil {
		return nil, err
	}
	condRGB, err := p.condition(rgb, S)
	if err != nil {
		return nil, err
	}
	condN, err := p.condition(nrm, S)
	if err != nil {
		return nil, err
	}
	r, err := p.FromConditions(condN, condRGB, o)
	if err != nil {
		return nil, err
	}
	r.Input, r.Normal = input, normal
	return r, nil
}

// FromConditions runs the pipeline after preprocessing: from DINOv2's
// tokens of the normal map (stage 1) and of the image (stage 2), each (1,
// L, D).
func (p *AniGenPipeline) FromConditions(condN, condRGB *tensor.Tensor, o AniGenOptions) (*AniGenResult, error) {
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	draw := func(dims ...int) (*tensor.Tensor, error) {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return tensor.New(v, dims, p.Dev)
	}
	// Stage 1.
	a := p.SSFlow.Args
	R := a.Resolution
	noise, err := draw(1, a.InChannels, R, R, R)
	if err != nil {
		return nil, err
	}
	noiseSkl, err := draw(1, a.InChannelsSkl, R, R, R)
	if err != nil {
		return nil, err
	}
	z, zs, err := models.AniGenSSSample(p.SSFlow, noise, noiseSkl, condN, nil,
		models.AniGenSSSampleOptions{Steps: o.SSSteps, CFG: o.SSCFG, Step: o.SSStep})
	if err != nil {
		return nil, err
	}
	lo, loSkl, err := p.SSDec.Forward(z, zs)
	if err != nil {
		return nil, err
	}
	coords, err := models.TrellisCoords(lo)
	if err != nil {
		return nil, err
	}
	coordsSkl, err := models.TrellisCoords(loSkl)
	if err != nil {
		return nil, err
	}
	coordsSkl = AniGenLargestComponent(coordsSkl)
	if len(coords) == 0 || len(coordsSkl) == 0 {
		return nil, fmt.Errorf("anigen: empty sparse structure (%d shape, %d skeleton voxels)", len(coords), len(coordsSkl))
	}
	// Stage 2.
	g, err := models.NewTrellisGrid(coords, p.Dev)
	if err != nil {
		return nil, err
	}
	gs, err := models.NewTrellisGrid(coordsSkl, p.Dev)
	if err != nil {
		return nil, err
	}
	la := p.SLatFlow.Args
	sn, err := draw(len(coords), la.InChannels+la.InChannelsVertSkin)
	if err != nil {
		return nil, err
	}
	snSkl, err := draw(len(coordsSkl), la.InChannelsSkl)
	if err != nil {
		return nil, err
	}
	joints := o.Joints
	if joints <= 0 && la.UseJointNumCond {
		d := 1
		if o.JointsDensity != nil {
			d = *o.JointsDensity
		}
		joints = models.AniGenJointsForDensity(d)
	}
	x, xs, err := models.AniGenSLatSample(p.SLatFlow, g, gs, sn, snSkl, condRGB, nil,
		models.AniGenSLatSampleOptions{Steps: o.SLatSteps, CFG: o.SLatCFG, Joints: joints, Step: o.SLatStep})
	if err != nil {
		return nil, err
	}
	if x, xs, err = p.SLatFlow.Unnormalize(x, xs); err != nil {
		return nil, err
	}
	// Decode.
	d, err := p.SLatDec.Forward(g, gs, x, xs)
	if err != nil {
		return nil, err
	}
	msh, err := p.SLatDec.Mesh(d)
	if err != nil {
		return nil, err
	}
	if msh.NumVertices() == 0 {
		return nil, fmt.Errorf("anigen: the decoded mesh is empty")
	}
	skl, err := p.SLatDec.Skeleton(gs, d)
	if err != nil {
		return nil, err
	}
	w, err := p.SLatDec.SkinWeights(msh, skl)
	if err != nil {
		return nil, err
	}
	// Post-processing (run() without decimation / texture baking). FlexiCubes
	// leaves dual vertices no face uses (open edges); AniGen's
	// postprocess_mesh drops them, and the smoothing would zero their
	// weights, so they go first.
	parents := mesh.RepairSkeletonParents(skl.JointsGrouped, skl.ParentsGrouped)
	M := len(parents)
	verts, faces, colors6, keep := anigenCompact(msh.Vertices, msh.Faces, msh.Colors, 6)
	w2 := make([]float32, 0, len(keep)*M)
	for _, v := range keep {
		w2 = append(w2, w[v*M:(v+1)*M]...)
	}
	w = w2
	msh = &models.AniGenMesh{Vertices: verts, Faces: faces, Colors: colors6}
	simplify := o.Simplify
	if simplify == 0 {
		simplify = 0.95
	}
	if simplify > 0 || !o.NoFillHoles {
		full := &mesh.Mesh{Vertices: verts, Faces: faces}
		cur := full
		if simplify > 0 {
			cur, _ = mesh.Decimate(full, int((1-simplify)*float64(full.NumFaces())))
		}
		if !o.NoFillHoles {
			he := o.HoleEdges
			if he == 0 {
				he = 32
			}
			cur, _ = mesh.FillHoles(cur, he)
		}
		if simplify > 0 { // new vertices: re-sample onto them
			w = mesh.TransferAttributes(full, w, M, cur.Vertices)
			colors6 = mesh.TransferAttributes(full, colors6, 6, cur.Vertices)
		}
		msh = &models.AniGenMesh{Vertices: cur.Vertices, Faces: cur.Faces, Colors: colors6}
	}
	if !o.NoFilter {
		w = mesh.FilterSkinWeights(w, skl.JointsGrouped, parents)
	}
	if !o.NoSmooth {
		it, al := o.SmoothIters, o.SmoothAlpha
		if it == 0 {
			it = 100
		}
		if al == 0 {
			al = 1
		}
		w = mesh.SmoothSkinWeights(msh.Faces, w, M, it, al)
	}
	V := msh.NumVertices()
	colors := make([]float32, 3*V)
	for i := range V {
		for k := range 3 {
			colors[3*i+k] = min(max(msh.Colors[6*i+k], 0), 1)
		}
	}
	return &AniGenResult{Coords: coords, CoordsSkl: coordsSkl,
		Mesh: &mesh.Mesh{Vertices: AniGenYUp(msh.Vertices), Faces: msh.Faces, Colors: colors, ColorChannels: 3},
		Skin: &mesh.Skin{Joints: AniGenYUp(skl.JointsGrouped), Parents: parents, Weights: w}}, nil
}

// condition is encode_image: (1, L, D) DINOv2 tokens of pixels (3, S, S).
func (p *AniGenPipeline) condition(pixels []float32, S int) (*tensor.Tensor, error) {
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
	return models.TrellisImageTokens(h)
}

// AniGenLargestComponent is skl_mainland_only: the voxels of the largest
// 6-connected component (the first label in scan order on ties, as
// scipy.ndimage.label + argmax).
func AniGenLargestComponent(c [][4]int32) [][4]int32 {
	if len(c) == 0 {
		return c
	}
	idx := map[[3]int32]int{}
	for i, v := range c {
		idx[[3]int32{v[1], v[2], v[3]}] = i
	}
	label := make([]int, len(c))
	for i := range label {
		label[i] = -1
	}
	var sizes []int
	// c is in scan (x, y, z) order, so labels follow scipy's numbering.
	for i := range c {
		if label[i] >= 0 {
			continue
		}
		l := len(sizes)
		sizes = append(sizes, 0)
		q := []int{i}
		label[i] = l
		for h := 0; h < len(q); h++ {
			v := c[q[h]]
			sizes[l]++
			for _, d := range [6][3]int32{{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}} {
				if j, ok := idx[[3]int32{v[1] + d[0], v[2] + d[1], v[3] + d[2]}]; ok && label[j] < 0 {
					label[j] = l
					q = append(q, j)
				}
			}
		}
	}
	best := 0
	for l, s := range sizes {
		if s > sizes[best] {
			best = l
		}
	}
	var out [][4]int32
	for i, v := range c {
		if label[i] == best {
			out = append(out, v)
		}
	}
	return out
}

// preprocess is AniGen's preprocess_image + the tensors get_cond builds:
// the RGB and normal-map planes (3, S, S) in [0, 1] and their images.
func (p *AniGenPipeline) preprocess(img image.Image, S int) (rgb, nrm []float32, input, normal *image.NRGBA, err error) {
	src := idolPlanesOf(img)
	// DSINE on input_image.convert('RGB') (alpha dropped), 8-bit.
	W, H := src.w, src.h
	px := make([]float32, 3*W*H)
	for c, pl := range [3][]float64{src.r, src.g, src.b} {
		for i, v := range pl {
			px[c*W*H+i] = float32(math.Round(v*255)) / 255
		}
	}
	it, err := tensor.New(px, []int{1, 3, H, W}, device.CPU())
	if err != nil {
		return nil, nil, nil, nil, err
	}
	nt, err := p.DSINE.Normals(it)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	if nt, err = models.AniGenNormalMap(nt); err != nil {
		return nil, nil, nil, nil, err
	}
	nv, err := nt.To(device.CPU())
	if err != nil {
		return nil, nil, nil, nil, err
	}
	nf := tensor.MustSlice[float32](nv)
	np := &idolPlanes{w: W, h: H, r: make([]float64, W*H), g: make([]float64, W*H), b: make([]float64, W*H), a: make([]float64, W*H)}
	for i := range W * H {
		for c, pl := range [3][]float64{np.r, np.g, np.b} {
			pl[i] = float64(uint8(nf[c*W*H+i]*255)) / 255 // (normal * 255).astype(uint8)
		}
		np.a[i] = 1
	}
	if !idolHasAlpha(img) {
		if p.BiRefNet == nil {
			return nil, nil, nil, nil, fmt.Errorf("anigen: the image has no transparent background and no background remover is loaded (-matte); give an RGBA image with the object cut out")
		}
		if sc := 1024 / float64(max(W, H)); sc < 1 {
			w2, h2 := int(float64(W)*sc), int(float64(H)*sc)
			src, np = src.resize(w2, h2), np.resize(w2, h2)
		}
		n := src.w * src.h
		in := make([]float32, 3*n)
		for i := range n {
			for c, pl := range [3][]float64{src.r, src.g, src.b} {
				pl[i] = math.Round(math.Min(math.Max(pl[i], 0), 1)*255) / 255
				in[c*n+i] = float32(pl[i])
			}
			for _, pl := range [3][]float64{np.r, np.g, np.b} {
				pl[i] = math.Round(math.Min(math.Max(pl[i], 0), 1)*255) / 255
			}
		}
		a, err := p.BiRefNet.RemoveBackground(in, src.w, src.h)
		if err != nil {
			return nil, nil, nil, nil, fmt.Errorf("anigen: background removal: %w", err)
		}
		for i := range n {
			src.a[i] = float64(a[i]) / 255
		}
	}
	copy(np.a, src.a) // normal_rgba.putalpha(alpha)
	box, err := anigenBox(src)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	rgb, input = anigenCrop(src, box, S)
	nrm, normal = anigenCrop(np, box, S)
	return rgb, nrm, input, normal, nil
}

// anigenBox is preprocess_image's crop box: the bounding box of alpha >
// 0.8·255, its centre, side int(1.2·max extent), and int() of centre ∓
// side // 2 (the whole image when nothing passes).
func anigenBox(p *idolPlanes) ([4]int, error) {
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
		return [4]int{0, 0, p.w, p.h}, nil
	}
	cx, cy := float64(left+right)/2, float64(top+bottom)/2
	side := int(float64(max(right-left, bottom-top)) * 1.2)
	h := float64(side / 2)
	tr := func(v float64) int { return int(v) } // Python int(): toward zero
	return [4]int{tr(cx - h), tr(cy - h), tr(cx + h), tr(cy + h)}, nil
}

// anigenCrop crops p to box (outside transparent), resizes to S x S
// (Lanczos on premultiplied RGBA, as Pillow), premultiplies by alpha and
// truncates to 8 bits: planes (3, S, S) in [0, 1] and the image.
func anigenCrop(p *idolPlanes, box [4]int, S int) ([]float32, *image.NRGBA) {
	x0, y0 := box[0], box[1]
	cw, ch := box[2]-box[0], box[3]-box[1]
	crop := &idolPlanes{w: cw, h: ch, r: make([]float64, cw*ch), g: make([]float64, cw*ch), b: make([]float64, cw*ch), a: make([]float64, cw*ch)}
	for y := range ch {
		for x := range cw {
			sx, sy := x0+x, y0+y
			if sx < 0 || sy < 0 || sx >= p.w || sy >= p.h {
				continue
			}
			i, j := y*cw+x, sy*p.w+sx
			crop.r[i], crop.g[i], crop.b[i], crop.a[i] = p.r[j], p.g[j], p.b[j], p.a[j]
		}
	}
	crop = crop.resize(S, S)
	px := make([]float32, 3*S*S)
	out := image.NewNRGBA(image.Rect(0, 0, S, S))
	q8 := func(v float64) float32 { return float32(math.Round(math.Min(math.Max(v, 0), 1)*255)) / 255 }
	for i := range S * S {
		a := q8(crop.a[i])
		for c, pl := range [3][]float64{crop.r, crop.g, crop.b} {
			v := uint8(q8(pl[i]) * a * 255)
			px[c*S*S+i] = float32(v) / 255
			out.Pix[4*i+c] = v
		}
		out.Pix[4*i+3] = 255
	}
	return px, out
}

// anigenCompact drops the vertices no face uses (keeping the others'
// order): the vertices, faces, per-vertex attributes (C each) and the kept
// old indices.
func anigenCompact(v []float32, f []int32, attr []float32, C int) ([]float32, []int32, []float32, []int) {
	V := len(v) / 3
	idx := make([]int32, V)
	for i := range idx {
		idx[i] = -1
	}
	for _, x := range f {
		idx[x] = 0
	}
	var keep []int
	for i := range V {
		if idx[i] == 0 {
			idx[i] = int32(len(keep))
			keep = append(keep, i)
		}
	}
	nv := make([]float32, 0, 3*len(keep))
	na := make([]float32, 0, C*len(keep))
	for _, i := range keep {
		nv = append(nv, v[3*i:3*i+3]...)
		na = append(na, attr[C*i:C*(i+1)]...)
	}
	nf := make([]int32, len(f))
	for i, x := range f {
		nf[i] = idx[x]
	}
	return nv, nf, na, keep
}

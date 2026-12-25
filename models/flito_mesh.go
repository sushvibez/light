package models

import (
	"container/heap"
	"fmt"
	"math"
	"sort"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// The LiTo tokenizer's mesh decoder (point_decoder.MeshDecoder_v2, the
// release demo's "SDF mesh"): each occupied 64³ cell centre, Fourier
// encoded, becomes a query of a point perceiver like the Gaussian decoder's
// (global cross attention to the latent tokens, self attention within
// 8-cell voxel windows); two of TRELLIS's subdivide blocks (sparse 3³
// convolutions with 32-group norms) take the cells to 256³ cubes, and a
// linear gives each cube FlexiCubes' 101 values (corner SDFs, deformations,
// weights, and colour and normal channels the demo does not use).
// SparseFeatures2Mesh with full_width 2 turns them into a triangle mesh in
// the LiTo frame [-1, 1]³; the demo colours its vertices from the
// Gaussians of the same tokens.

// FLiToMeshConfig is MeshDecoder_v2's shape.
type FLiToMeshConfig struct {
	Grid   int // the cells' grid (64)
	Heads  int // 16
	Groups int // the subdivide blocks' GroupNorm groups (32)
}

// FLiToMeshDefault is lito.yaml's mesh_decoder_config.
var FLiToMeshDefault = FLiToMeshConfig{Grid: 64, Heads: 16, Groups: 32}

// FLiToMeshDecoder is MeshDecoder_v2 (sparse_impl "lito" and "trellis"
// compute the same function).
type FLiToMeshDecoder struct {
	Cfg      FLiToMeshConfig
	Freqs    []float32
	PointLin *nn.Linear
	PointMLP flitoOutMLP
	KVLin    []*nn.Linear
	Blocks   []flitoPerceiverBlock
	Upsample [2]*trellisSubdivide
	Out      *nn.Linear
}

// host reads a tensor to the CPU as F32 values.
func (l *flitoLoader) host(name string) (*tensor.Tensor, []float32) {
	if l.err != nil {
		return nil, nil
	}
	t, err := l.get(name)
	if err == nil && t.DType() != dtype.F32 {
		t, err = ops.Cast(t, dtype.F32)
	}
	if err == nil {
		t, err = t.To(device.CPU())
	}
	if err == nil {
		t, err = t.Contiguous()
	}
	if err != nil {
		l.err = fmt.Errorf("flito: %s: %w", name, err)
		return nil, nil
	}
	return t, tensor.MustSlice[float32](t)
}

// linFrom makes a linear from host weights (out, in) and an optional bias.
func (l *flitoLoader) linFrom(name string, w []float32, out, in int, b *tensor.Tensor) *nn.Linear {
	if l.err != nil {
		return nil
	}
	t, err := tensor.New(w, []int{out, in}, l.dev) // on the device: NewLinearTied keeps the tensor as it is
	var lin *nn.Linear
	if err == nil {
		lin, err = nn.NewLinearTied(t, false, l.dev)
	}
	if err == nil && b != nil {
		lin.B, err = b.To(l.dev)
	}
	if err != nil {
		l.err = fmt.Errorf("flito: %s: %w", name, err)
	}
	return lin
}

// sparseConv3 loads spconv's SubMConv3d (<name>.conv.weight (out, 3, 3, 3,
// in), KRSC, and .conv.bias) as one linear per kernel offset.
func (l *flitoLoader) sparseConv3(name string) *trellisSparseConv {
	w, v := l.host(name + ".conv.weight")
	if l.err != nil {
		return nil
	}
	if w.Rank() != 5 || w.Dim(1) != 3 || w.Dim(2) != 3 || w.Dim(3) != 3 {
		l.err = fmt.Errorf("flito: %s.conv.weight is %v, want (out, 3, 3, 3, in)", name, w.Shape())
		return nil
	}
	b := l.raw(name + ".conv.bias")
	co, ci := w.Dim(0), w.Dim(4)
	cv := &trellisSparseConv{}
	for k := range 27 {
		wk := make([]float32, co*ci)
		for oc := range co {
			copy(wk[oc*ci:(oc+1)*ci], v[(oc*27+k)*ci:(oc*27+k+1)*ci])
		}
		var bk *tensor.Tensor
		if k == 13 {
			bk = b
		}
		cv.W[k] = l.linFrom(fmt.Sprintf("%s offset %d", name, k), wk, co, ci, bk)
	}
	return cv
}

// sparseConv1 loads a 1³ SubMConv3d as spconv computes it: features @
// weight.view(in, out), the (out, 1, 1, 1, in) memory read as (in, out).
func (l *flitoLoader) sparseConv1(name string) *nn.Linear {
	w, v := l.host(name + ".conv.weight")
	if l.err != nil {
		return nil
	}
	co, ci := w.Dim(0), w.Dim(4)
	wt := make([]float32, co*ci) // (out, in): wt[o, i] = view(in, out)[i, o]
	for i := range ci {
		for o := range co {
			wt[o*ci+i] = v[i*co+o]
		}
	}
	return l.linFrom(name, wt, co, ci, l.raw(name+".conv.bias"))
}

func (l *flitoLoader) norm(name string) idolNorm {
	return idolNorm{W: l.raw(name + ".weight"), B: l.raw(name + ".bias"), Eps: 1e-5}
}

func loadFLiToMeshDecoder(cfg FLiToMeshConfig, get func(string) (*tensor.Tensor, error), prefix string, nBlocks, nSelf int, dev device.Device) (*FLiToMeshDecoder, error) {
	l := &flitoLoader{get: func(n string) (*tensor.Tensor, error) { return get(prefix + n) }, dev: dev}
	m := &FLiToMeshDecoder{Cfg: cfg, PointLin: l.lin("point_linear", true),
		PointMLP: flitoOutMLP{LN: l.ln("point_mlp.0"), MLP: l.mlp("point_mlp.1", true, true),
			FinalNorm: l.ln("point_mlp.2.norm_final"), FinalLin: l.lin("point_mlp.2.linear", true)},
		Out: l.lin("out_layer", true)}
	_, fb := l.host("xyz_encoding.freq_bands")
	for i := range nBlocks {
		p := fmt.Sprintf("perceiver.blocks.%d", i)
		m.KVLin = append(m.KVLin, l.lin(p+".kv_linear", false))
		m.Blocks = append(m.Blocks, l.perceiverBlock(p, nSelf, cfg.Heads, cfg.Heads, true, true, true))
	}
	for i := range m.Upsample {
		p := fmt.Sprintf("upsample.%d", i)
		m.Upsample[i] = &trellisSubdivide{Norm1: l.norm(p + ".act_layers.0"), Norm2: l.norm(p + ".out_layers.1"),
			Conv1: l.sparseConv3(p + ".out_layers.0"), Conv2: l.sparseConv3(p + ".out_layers.3"),
			Skip: l.sparseConv1(p + ".skip_connection"), Groups: cfg.Groups}
	}
	if l.err != nil {
		return nil, l.err
	}
	if w := m.Out.W.Dim(0); w != trellisMeshChannels(true) {
		return nil, fmt.Errorf("flito mesh decoder: out_layer has %d outputs, want %d", w, trellisMeshChannels(true))
	}
	m.Freqs = append([]float32(nil), fb...)
	return m, nil
}

// LoadFLiToMesh reads the mesh decoder from a FLiTo checkpoint
// (pretrained_tokenizer.mesh_decoder.) or a LiTo tokenizer one
// (mesh_decoder.).
func LoadFLiToMesh(ckpt string, cfg FLiToMeshConfig, dev device.Device) (*FLiToMeshDecoder, error) {
	f, err := pth.Open(ckpt, "state_dict")
	if err != nil {
		return nil, err
	}
	defer f.Close()
	names := f.Names()
	for _, prefix := range []string{"pretrained_tokenizer.mesh_decoder.", "mesh_decoder."} {
		nb := countBlocks(names, prefix+"perceiver.blocks.", ".ca_ln.weight")
		if nb == 0 {
			continue
		}
		ns := countBlocks(names, prefix+"perceiver.blocks.0.ln1_layers.", ".weight")
		return loadFLiToMeshDecoder(cfg, func(n string) (*tensor.Tensor, error) { return f.Get(n, device.CPU()) }, prefix, nb, ns, dev)
	}
	return nil, fmt.Errorf("flito: %s holds no mesh decoder", ckpt)
}

// LoadFLiToVoxelDecoder reads a LiTo voxel decoder from a checkpoint: a
// FLiTo one's (pretrained_tokenizer.voxel_decoder.) or a tokenizer's
// (voxel_decoder.), such as lito_new_ft_voxel.ckpt's, fine-tuned on mesh
// occupancy, which the demo's SDF meshes take their cells from.
func LoadFLiToVoxelDecoder(ckpt string, dev device.Device) (*FLiToVoxelDecoder, error) {
	f, err := pth.Open(ckpt, "state_dict")
	if err != nil {
		return nil, err
	}
	defer f.Close()
	names := f.Names()
	for _, prefix := range []string{"pretrained_tokenizer.voxel_decoder.", "voxel_decoder."} {
		nb := countBlocks(names, prefix+"net.encoder.blocks.", ".ca_ln.weight")
		if nb == 0 {
			continue
		}
		ns := countBlocks(names, prefix+"net.encoder.blocks.0.ln1_layers.", ".weight")
		return loadFLiToVoxelDecoder(func(n string) (*tensor.Tensor, error) { return f.Get(n, device.CPU()) }, prefix, nb, ns, 8, dev)
	}
	return nil, fmt.Errorf("flito: %s holds no voxel decoder", ckpt)
}

// flitoMeshStages are the decoder's intermediate outputs.
type flitoMeshStages struct {
	Query, Perceived, Up1, Up2, Feats *tensor.Tensor
	Fine                              *TrellisGrid
}

func (m *FLiToMeshDecoder) stages(tokens *tensor.Tensor, cells [][3]int32) (*flitoMeshStages, error) {
	N, nf := len(cells), len(m.Freqs)
	if N == 0 {
		return nil, fmt.Errorf("flito mesh: no occupied cells")
	}
	cw := 2 / float32(m.Cfg.Grid)
	pts := make([][3]float32, N)
	dim := 3 + 6*nf
	enc := make([]float32, N*dim)
	for n, c := range cells {
		row := enc[n*dim:][:dim]
		for d := range 3 {
			p := (float32(c[d])+0.5)*cw - 1
			pts[n][d] = p
			row[d] = p
			for f, fr := range m.Freqs {
				a := float64(p * fr)
				row[3+d*nf+f] = float32(math.Sin(a))
				row[3+3*nf+d*nf+f] = float32(math.Cos(a))
			}
		}
	}
	s := &flitoMeshStages{}
	x, err := tensor.New(enc, []int{1, N, dim}, tokens.Device())
	if err == nil {
		x, err = m.PointLin.Forward(x)
	}
	if err == nil {
		x, err = m.PointMLP.forward(x)
	}
	if err != nil {
		return nil, err
	}
	s.Query = x
	cell := 8 * cw // self_cell_widths: 8 cells
	var groups [2]struct {
		order []int
		g     [][2]int
	}
	for k := range groups {
		groups[k].order, groups[k].g = voxelGroups(pts, cell, 0.5*float32(k)*cell)
	}
	for i := range m.Blocks {
		kv, err := m.KVLin[i].Forward(tokens)
		if err != nil {
			return nil, err
		}
		if x, err = m.Blocks[i].forward(x, kv, func(j int, a flitoSA, h *tensor.Tensor) (*tensor.Tensor, error) {
			gr := groups[j%2]
			return voxelAttention(a, h, gr.order, gr.g)
		}); err != nil {
			return nil, fmt.Errorf("flito mesh block %d: %w", i, err)
		}
	}
	if x, err = x.Reshape(N, x.Dim(2)); err != nil {
		return nil, err
	}
	s.Perceived = x
	g, err := newTrellisGrid(cells, tokens.Device())
	if err != nil {
		return nil, err
	}
	o := &iop{}
	s.Up1, g = m.Upsample[0].forward(o, g, x)
	s.Up2, g = m.Upsample[1].forward(o, g, s.Up1)
	s.Feats = o.lin(m.Out, s.Up2)
	s.Fine = g
	return s, o.err
}

// FLiToMeshFeatures are the mesh decoder's outputs at one object's cells.
type FLiToMeshFeatures struct {
	Perceived []float32  // the perceiver's output at the cells (N × width)
	Coords    [][3]int32 // the cubes of the 4·Grid³ grid, in the decoder's order
	Feats     []float32  // FlexiCubes' inputs at the cubes (len(Coords) × 101)
}

// Features runs the decoder on the unnormalised latent tokens (1, L, 32) at
// the occupied cells (sdf_mesh.network_features) and returns its outputs.
func (m *FLiToMeshDecoder) Features(tokens *tensor.Tensor, cells [][3]int32) (*FLiToMeshFeatures, error) {
	s, err := m.stages(tokens, cells)
	if err != nil {
		return nil, err
	}
	p, err := flitoHost(s.Perceived)
	if err != nil {
		return nil, err
	}
	f, err := flitoHost(s.Feats)
	if err != nil {
		return nil, err
	}
	return &FLiToMeshFeatures{Perceived: p, Coords: s.Fine.Coords, Feats: f}, nil
}

// Mesh decodes FLiTo's unnormalised latent tokens (1, L, 32) at the
// occupied cells (i, j, k along x, y, z of the Grid³ grid) into a triangle
// mesh in the LiTo frame [-1, 1]³ (z up), uncoloured.
func (m *FLiToMeshDecoder) Mesh(tokens *tensor.Tensor, cells [][3]int32) (*mesh.Mesh, error) {
	s, err := m.stages(tokens, cells)
	if err != nil {
		return nil, err
	}
	f, err := flitoHost(s.Feats)
	if err != nil {
		return nil, err
	}
	return FLiToFeaturesToMesh(s.Fine.Coords, f, 4*m.Cfg.Grid)
}

// FLiToFeaturesToMesh is SparseFeatures2Mesh(res, use_color, full_width 2)
// on the decoder's per-cube outputs (N × 101): FlexiCubes' mesh, its
// vertices scaled from [-0.5, 0.5] to [-1, 1]. The colour channels are left
// out, as the demo does.
func FLiToFeaturesToMesh(coords [][3]int32, feats []float32, res int) (*mesh.Mesh, error) {
	v, f, _, err := flexiMesh(coords, feats, trellisMeshChannels(true), res, nil)
	if err != nil {
		return nil, err
	}
	for i := range v {
		v[i] *= 2
	}
	return &mesh.Mesh{Vertices: v, Faces: f}, nil
}

// FLiToCells lists the occupied cells of FLiToOccupied's centres as grid
// indices.
func FLiToCells(pts [][3]float32, grid int) [][3]int32 {
	c := make([][3]int32, len(pts))
	for n, p := range pts {
		for d := range 3 {
			c[n][d] = int32(math.Round(float64((p[d]+1)*float32(grid)/2 - 0.5)))
		}
	}
	return c
}

// FLiToVertexColors is sdf_mesh.bake_vertex_rgb: each vertex (V × 3) takes
// the mean colour of its 8 nearest Gaussians, weighted by opacity /
// (distance + 1e-3); a Gaussian's colour is its degree-0 SH through SH2RGB,
// clamped to [0, 1]. Returns V × 3 display (sRGB) colours.
func FLiToVertexColors(vertices []float32, g *FLiToGaussians) []float32 {
	n := len(g.Opacity)
	nsh := (g.SHDegree + 1) * (g.SHDegree + 1)
	const c0 = 0.28209479177387814
	rgb := make([]float32, 3*n)
	pts := make([][3]float64, n)
	for i := range n {
		for c := range 3 {
			rgb[3*i+c] = min(max(g.SH[i*nsh*3+c]*c0+0.5, 0), 1)
			pts[i][c] = float64(g.XYZ[3*i+c])
		}
	}
	k := min(8, n)
	tree := newKDTree(pts)
	V := len(vertices) / 3
	out := make([]float32, 3*V)
	overRows(1<<10, V, func(lo, hi int) { // bands of vertices
		var h knnHeap
		for v := lo; v < hi; v++ {
			q := [3]float64{float64(vertices[3*v]), float64(vertices[3*v+1]), float64(vertices[3*v+2])}
			h = tree.knn(q, k, h[:0])
			var sw float64
			var acc [3]float64
			for _, e := range h {
				w := float64(g.Opacity[e.i]) / (math.Sqrt(e.d2) + 1e-3)
				sw += w
				for c := range 3 {
					acc[c] += w * float64(rgb[3*e.i+c])
				}
			}
			for c := range 3 {
				out[3*v+c] = float32(acc[c] / math.Max(sw, 1e-8))
			}
		}
	})
	return out
}

// SRGBToLinear is the sRGB transfer function's inverse on values in [0, 1]
// (the release's GLB stores linear vertex colours).
func SRGBToLinear(x []float32) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		c := math.Min(math.Max(float64(v), 0), 1)
		if c <= 0.04045 {
			c /= 12.92
		} else {
			c = math.Pow((c+0.055)/1.055, 2.4)
		}
		out[i] = float32(c)
	}
	return out
}

// --- k nearest neighbours -------------------------------------------------------

type kdTree struct {
	pts  [][3]float64
	idx  []int // the points, reordered so each node's subtree is a range
	axis []int8
}

func newKDTree(pts [][3]float64) *kdTree {
	t := &kdTree{pts: pts, idx: make([]int, len(pts)), axis: make([]int8, len(pts))}
	for i := range t.idx {
		t.idx[i] = i
	}
	t.build(0, len(pts))
	return t
}

// build splits idx[lo:hi] at its median along the widest axis.
func (t *kdTree) build(lo, hi int) {
	if hi-lo <= 1 {
		return
	}
	var mn, mx [3]float64
	for d := range 3 {
		mn[d], mx[d] = math.Inf(1), math.Inf(-1)
	}
	for _, i := range t.idx[lo:hi] {
		for d := range 3 {
			mn[d], mx[d] = math.Min(mn[d], t.pts[i][d]), math.Max(mx[d], t.pts[i][d])
		}
	}
	ax := 0
	for d := 1; d < 3; d++ {
		if mx[d]-mn[d] > mx[ax]-mn[ax] {
			ax = d
		}
	}
	mid := (lo + hi) / 2
	s := t.idx[lo:hi]
	sort.Slice(s, func(a, b int) bool { return t.pts[s[a]][ax] < t.pts[s[b]][ax] })
	t.axis[mid] = int8(ax)
	t.build(lo, mid)
	t.build(mid+1, hi)
}

type knnEntry struct {
	d2 float64
	i  int
}

// knnHeap is a max-heap on distance.
type knnHeap []knnEntry

func (h knnHeap) Len() int           { return len(h) }
func (h knnHeap) Less(a, b int) bool { return h[a].d2 > h[b].d2 }
func (h knnHeap) Swap(a, b int)      { h[a], h[b] = h[b], h[a] }
func (h *knnHeap) Push(x any)        { *h = append(*h, x.(knnEntry)) }
func (h *knnHeap) Pop() any {
	o := *h
	e := o[len(o)-1]
	*h = o[:len(o)-1]
	return e
}

func (t *kdTree) knn(q [3]float64, k int, h knnHeap) knnHeap {
	t.search(0, len(t.idx), q, k, &h)
	return h
}

func (t *kdTree) search(lo, hi int, q [3]float64, k int, h *knnHeap) {
	if hi <= lo {
		return
	}
	mid := (lo + hi) / 2
	p := t.pts[t.idx[mid]]
	dx, dy, dz := p[0]-q[0], p[1]-q[1], p[2]-q[2]
	d2 := dx*dx + dy*dy + dz*dz
	if h.Len() < k {
		heap.Push(h, knnEntry{d2, t.idx[mid]})
	} else if d2 < (*h)[0].d2 {
		(*h)[0] = knnEntry{d2, t.idx[mid]}
		heap.Fix(h, 0)
	}
	if hi-lo == 1 {
		return
	}
	ax := t.axis[mid]
	diff := q[ax] - p[ax]
	first, second := [2]int{lo, mid}, [2]int{mid + 1, hi}
	if diff > 0 {
		first, second = second, first
	}
	t.search(first[0], first[1], q, k, h)
	if h.Len() < k || diff*diff < (*h)[0].d2 {
		t.search(second[0], second[1], q, k, h)
	}
}

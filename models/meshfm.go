package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// MeshFM (threedle/MeshFM, "2D Features Are All You Need for 3D Shape
// Understanding"): a feed-forward feature field over a 3D shape. A point
// cloud sampled from the surface (normalised to the unit sphere) goes
// through a point-voxel CNN (PVCNN), is scattered onto three axis-aligned
// planes, refined by a 3D-aware triplane UNet, and lifted by a triplane
// transformer to a (3, 1536, 128, 128) triplane. Features at any point
// are the sum of the three planes' bilinear samples.
//
// Layer names follow SimpleTriplaneModel's state dict. Of the PVCNN's four
// blocks only the first feeds the output (use_point_scatter scatters
// out_features_list[0]); the other three are not loaded or run.
type MeshFM struct {
	Cfg MeshFMConfig
	dev device.Device

	// PVConv block 0: a voxel branch (two Conv3d + InstanceNorm3d +
	// LeakyReLU(0.1)) and a point branch (Conv1d 1x1 + InstanceNorm1d +
	// ReLU).
	vox1, vox2   meshfmConv3d
	ptW, ptB     *tensor.Tensor // (C, 8), (C, 1)
	unetDown     []meshfmDown
	unetUp       []meshfmUp
	unetNW       *tensor.Tensor
	unetNB       *tensor.Tensor
	unetOut      conv2dLayer
	down1, down2 conv2dLayer
	pos          *tensor.Tensor // (1, 3·low², D)
	layers       []meshfmLayer
	normW, normB *tensor.Tensor
	up           *patchConvT
	mlp          [3]*nn.Linear

	norms map[int][2]*tensor.Tensor // ones / zeros per width
}

// MeshFMConfig is the network's shape, read off the weights (Heads from
// the file's meshfm.config metadata, else the released model's 8).
type MeshFMConfig struct {
	ZChannels   int `json:"z_channels"`   // PVCNN / UNet channels (256)
	Resolution  int `json:"resolution"`   // triplane resolution (128)
	TriplaneDim int `json:"triplane_dim"` // output feature width (1536)
	Heads       int `json:"heads"`        // transformer heads (8)
	Dim         int `json:"-"`            // transformer width (1024)
	LowRes      int `json:"-"`            // token grid per plane (32)
	VoxelRes    int `json:"-"`            // PVConv voxel grid (32)
}

// meshfmVoxelRes is PVCNNEncoder's first block's voxel resolution.
const meshfmVoxelRes = 32

type meshfmConv3d struct{ W, B *tensor.Tensor }

type meshfmAware struct {
	wi     conv2dLayer    // 1x1 on the plane itself, with the bias
	wj, wk *tensor.Tensor // (Cout, Cin) on the pooled neighbours
}

type meshfmRes struct {
	n1w, n1b, nmw, nmb, n2w, n2b *tensor.Tensor
	c1, c2                       conv2dLayer
	aware                        [3]meshfmAware
	nin                          *conv2dLayer
}

type meshfmDown struct {
	res  meshfmRes
	pool bool
}

type meshfmUp struct {
	nw, nb *tensor.Tensor
	res    meshfmRes
}

type meshfmLayer struct {
	n1w, n1b, n2w, n2b *tensor.Tensor
	qkv, out           *nn.Linear
	fc1, fc2           *nn.Linear
}

// LoadMeshFM loads MeshFM weights: the released .pth checkpoint (a state
// dict, optionally under "state_dict" and with DataParallel's "module."
// prefixes) or a .safetensors file with the same names.
func LoadMeshFM(path string, dev device.Device) (*MeshFM, error) {
	var hf map[string]*tensor.Tensor
	meta := map[string]string{}
	var err error
	if strings.EqualFold(filepath.Ext(path), ".safetensors") {
		hf, meta, err = safetensors.LoadFiles([]string{path}, device.CPU())
	} else {
		hf, err = pth.Load(path, "state_dict", device.CPU())
		if err != nil {
			hf, err = pth.Load(path, "", device.CPU())
		}
	}
	if err != nil {
		return nil, fmt.Errorf("meshfm: %w", err)
	}
	for k, v := range hf {
		if s, ok := strings.CutPrefix(k, "module."); ok {
			hf[s] = v
		}
	}
	cfg := MeshFMConfig{Heads: 8, VoxelRes: meshfmVoxelRes}
	if s := meta["meshfm.config"]; s != "" {
		if err := json.Unmarshal([]byte(s), &cfg); err != nil {
			return nil, fmt.Errorf("meshfm.config: %w", err)
		}
	}
	need := func(name string, rank int) (*tensor.Tensor, error) {
		t, ok := hf[name]
		if !ok || t.Rank() != rank {
			return nil, fmt.Errorf("meshfm: missing or misshapen %s", name)
		}
		return t, nil
	}
	v0, err := need("pvcnn.pc_encoder.encoder.0.voxel_layers.0.weight", 5)
	if err != nil {
		return nil, err
	}
	pos, err := need("triplane_transformer.pos_embed", 3)
	if err != nil {
		return nil, err
	}
	upw, err := need("triplane_transformer.upsampler.weight", 4)
	if err != nil {
		return nil, err
	}
	cfg.ZChannels, cfg.Dim, cfg.TriplaneDim = v0.Dim(0), pos.Dim(2), upw.Dim(1)
	cfg.LowRes = int(math.Round(math.Sqrt(float64(pos.Dim(1) / 3))))
	cfg.Resolution = cfg.LowRes * upw.Dim(2)
	if 3*cfg.LowRes*cfg.LowRes != pos.Dim(1) || cfg.Resolution != 4*cfg.LowRes || cfg.Heads <= 0 || cfg.Dim%cfg.Heads != 0 {
		return nil, fmt.Errorf("meshfm: unexpected shapes (pos_embed %v, upsampler %v, %d heads)", pos.Shape(), upw.Shape(), cfg.Heads)
	}
	m := &MeshFM{Cfg: cfg, dev: dev, norms: map[int][2]*tensor.Tensor{}}
	l := &idolLoader{hf: hf, dev: dev}
	conv3 := func(name string) meshfmConv3d {
		return meshfmConv3d{W: l.param(name + ".weight"), B: l.param(name + ".bias")}
	}
	pe := "pvcnn.pc_encoder.encoder.0."
	m.vox1, m.vox2 = conv3(pe+"voxel_layers.0"), conv3(pe+"voxel_layers.3")
	if w, ok := hf[pe+"point_features.layers.0.weight"]; ok && w.Rank() == 3 {
		if hf[pe+"point_features.layers.0.weight"], err = w.Reshape(w.Dim(0), w.Dim(1)); err != nil {
			return nil, err
		}
	}
	if b, ok := hf[pe+"point_features.layers.0.bias"]; ok {
		if hf[pe+"point_features.layers.0.bias"], err = b.Reshape(b.Dim(0), 1); err != nil {
			return nil, err
		}
	}
	m.ptW, m.ptB = l.param(pe+"point_features.layers.0.weight"), l.param(pe+"point_features.layers.0.bias")

	un := "pvcnn.unet_encoder."
	depth := 0
	for {
		if _, ok := hf[fmt.Sprintf("%sdown_convs.%d.block.conv1.weight", un, depth)]; !ok {
			break
		}
		depth++
	}
	if depth == 0 {
		return nil, fmt.Errorf("meshfm: no UNet down blocks")
	}
	for i := range depth {
		m.unetDown = append(m.unetDown, meshfmDown{res: l.meshfmRes(fmt.Sprintf("%sdown_convs.%d.block.", un, i)), pool: i < depth-1})
	}
	for i := range depth - 1 {
		p := fmt.Sprintf("%sup_convs.%d.", un, i)
		m.unetUp = append(m.unetUp, meshfmUp{nw: l.param(p + "norm1.weight"), nb: l.param(p + "norm1.bias"), res: l.meshfmRes(p + "block.")})
	}
	m.unetNW, m.unetNB = l.param(un+"norm_out.weight"), l.param(un+"norm_out.bias")
	m.unetOut = l.conv2d(un+"conv_final", 1, 0)

	tt := "triplane_transformer."
	m.down1, m.down2 = l.conv2d(tt+"downsampler.0", 1, 1), l.conv2d(tt+"downsampler.3", 1, 1)
	m.pos = l.param(tt + "pos_embed")
	for i := 0; ; i++ {
		p := fmt.Sprintf("%stransformer.layers.%d.", tt, i)
		if _, ok := hf[p+"norm1.weight"]; !ok {
			break
		}
		// nn.MultiheadAttention names its packed projection in_proj_weight
		// (no bias: attn_bias=False).
		if w, ok := hf[p+"self_attn.in_proj_weight"]; ok {
			hf[p+"self_attn.in_proj.weight"] = w
		}
		m.layers = append(m.layers, meshfmLayer{
			n1w: l.param(p + "norm1.weight"), n1b: l.param(p + "norm1.bias"),
			n2w: l.param(p + "norm2.weight"), n2b: l.param(p + "norm2.bias"),
			qkv: l.linear(p + "self_attn.in_proj"), out: l.linear(p + "self_attn.out_proj"),
			fc1: l.linear(p + "mlp.0"), fc2: l.linear(p + "mlp.3")})
	}
	m.normW, m.normB = l.param(tt+"transformer.norm.weight"), l.param(tt+"transformer.norm.bias")
	m.up = l.patchConvT(tt + "upsampler")
	for i, k := range []int{0, 2, 4} {
		m.mlp[i] = l.linear(fmt.Sprintf("%smlp.%d", tt, k))
	}
	if l.err != nil {
		return nil, fmt.Errorf("meshfm: %w", l.err)
	}
	if len(m.layers) == 0 {
		return nil, fmt.Errorf("meshfm: no transformer layers")
	}
	return m, nil
}

// meshfmRes loads a ResnetBlock3dAware.
func (l *idolLoader) meshfmRes(p string) meshfmRes {
	r := meshfmRes{
		n1w: l.param(p + "norm1.weight"), n1b: l.param(p + "norm1.bias"),
		nmw: l.param(p + "norm_mid.weight"), nmb: l.param(p + "norm_mid.bias"),
		n2w: l.param(p + "norm2.weight"), n2b: l.param(p + "norm2.bias"),
		c1: l.conv2d(p+"conv1", 1, 1), c2: l.conv2d(p+"conv2", 1, 1)}
	if _, ok := l.hf[p+"nin_shortcut.weight"]; ok {
		c := l.conv2d(p+"nin_shortcut", 1, 0)
		r.nin = &c
	}
	for i := range 3 {
		name := fmt.Sprintf("%sconv_3daware.plane_convs.%d", p, i)
		w := l.host(name + ".weight") // (Cout, 3·Cin, 1, 1)
		if l.err != nil {
			return r
		}
		t := l.hf[name+".weight"]
		co, ci := t.Dim(0), t.Dim(1)/3
		part := func(k int) []float32 {
			out := make([]float32, co*ci)
			for o := range co {
				copy(out[o*ci:(o+1)*ci], w[o*3*ci+k*ci:o*3*ci+(k+1)*ci])
			}
			return out
		}
		up := func(v []float32, dims ...int) *tensor.Tensor {
			if l.err != nil {
				return nil
			}
			t, err := tensor.New(v, dims, l.dev)
			l.err = err
			return t
		}
		r.aware[i] = meshfmAware{
			wi: conv2dLayer{W: up(part(0), co, ci, 1, 1), B: l.param(name + ".bias"), Stride: 1},
			wj: up(part(1), co, ci), wk: up(part(2), co, ci)}
	}
	return r
}

// --- host geometry -----------------------------------------------------------

// MeshFMNormalize centres vertices (V × 3) on their bounding box and scales
// them into the unit sphere, in float64 (mesh_io.normalize_vertices). It
// returns the normalised vertices, the centre and the scale.
func MeshFMNormalize(v []float64) ([]float64, [3]float64, float64, error) {
	n := len(v) / 3
	if n == 0 || len(v)%3 != 0 {
		return nil, [3]float64{}, 0, fmt.Errorf("meshfm: %d vertex values", len(v))
	}
	var lo, hi, c [3]float64
	for k := range 3 {
		lo[k], hi[k] = math.Inf(1), math.Inf(-1)
	}
	for i := range n {
		for k := range 3 {
			lo[k] = math.Min(lo[k], v[3*i+k])
			hi[k] = math.Max(hi[k], v[3*i+k])
		}
	}
	for k := range 3 {
		c[k] = 0.5 * (lo[k] + hi[k])
	}
	scale := 0.0
	for i := range n {
		dx, dy, dz := v[3*i]-c[0], v[3*i+1]-c[1], v[3*i+2]-c[2]
		scale = math.Max(scale, math.Sqrt(dx*dx+dy*dy+dz*dz))
	}
	if !(scale > 0) || math.IsInf(scale, 0) {
		return nil, c, 0, fmt.Errorf("meshfm: degenerate mesh (all vertices coincide)")
	}
	out := make([]float64, len(v))
	for i := range v {
		out[i] = (v[i] - c[i%3]) / scale
	}
	return out, c, scale, nil
}

// MeshFMSurfacePoints places one point per (face index, (u, v)) draw the
// way sampling.sample_surface_points does, in float32: with s = √u, the
// point is a + s(1−v)(b−a) + s·v(c−a) on triangle (a, b, c).
func MeshFMSurfacePoints(vn []float64, faces []int32, faceIdx []int64, uv []float32) []float32 {
	out := make([]float32, 3*len(faceIdx))
	for i, fi := range faceIdx {
		var p [3][3]float32
		for k := range 3 {
			vi := faces[3*int(fi)+k]
			for d := range 3 {
				p[k][d] = float32(vn[3*int(vi)+d])
			}
		}
		su := float32(math.Sqrt(float64(uv[2*i])))
		w1 := su * (1 - uv[2*i+1])
		w2 := su * uv[2*i+1]
		for d := range 3 {
			a := p[0][d] + float32(w1*(p[1][d]-p[0][d]))
			out[3*i+d] = a + float32(w2*(p[2][d]-p[0][d]))
		}
	}
	return out
}

// MeshFMSampleSurface draws n points uniformly over the surface of a
// normalised mesh (faces by area, then uniform barycentrics) with Light's
// generator; upstream's torch draws differ, the distribution is the same.
// Without faces the vertices are a point cloud: n of them at random when
// there are more, else all.
func MeshFMSampleSurface(vn []float64, faces []int32, n int, seed uint64) ([]float32, error) {
	rng := rand.New(rand.NewPCG(seed, 0x6d657368666d))
	nv := len(vn) / 3
	if len(faces) == 0 {
		idx := make([]int, nv)
		for i := range idx {
			idx[i] = i
		}
		if nv > n {
			rng.Shuffle(nv, func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })
			idx = idx[:n]
		}
		out := make([]float32, 3*len(idx))
		for i, j := range idx {
			for d := range 3 {
				out[3*i+d] = float32(vn[3*j+d])
			}
		}
		return out, nil
	}
	nf := len(faces) / 3
	cdf := make([]float64, nf)
	total := 0.0
	for f := range nf {
		var p [3][3]float64
		for k := range 3 {
			for d := range 3 {
				p[k][d] = vn[3*int(faces[3*f+k])+d]
			}
		}
		ab := [3]float64{p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]}
		ac := [3]float64{p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]}
		cx, cy, cz := ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0]
		total += 0.5 * math.Sqrt(cx*cx+cy*cy+cz*cz)
		cdf[f] = total
	}
	if !(total > 0) {
		return nil, fmt.Errorf("meshfm: mesh has zero surface area")
	}
	faceIdx := make([]int64, n)
	uv := make([]float32, 2*n)
	for i := range n {
		faceIdx[i] = int64(min(sort.SearchFloat64s(cdf, rng.Float64()*total), nf-1))
		uv[2*i], uv[2*i+1] = rng.Float32(), rng.Float32()
	}
	return MeshFMSurfacePoints(vn, faces, faceIdx, uv), nil
}

// meshfmCorners are interpolation corners: per corner, the row of each
// point in the table and its weight.
type meshfmCorners struct {
	idx [][]int64
	w   [][]float32
}

// meshfmVoxelize returns, for points p (N × 3, normalised frame), the voxel
// each one averages into (Voxelization: round((x + 1)/2 · r) clamped, flat
// x·r² + y·r + z) and the corners and weights of trilinear_devoxelize
// (F.grid_sample, border, align_corners=False, which reads the voxel grid's
// last axis with the x coordinate).
func meshfmVoxelize(coords []float32, r int) ([]int64, meshfmCorners) {
	n := len(coords) / 3
	vox := make([]int64, n)
	c := meshfmCorners{idx: make([][]int64, 8), w: make([][]float32, 8)}
	for k := range 8 {
		c.idx[k], c.w[k] = make([]int64, n), make([]float32, n)
	}
	rf := float32(r)
	for i := range n {
		var nc, g [3]float32
		var vi [3]int64
		for d := range 3 {
			x := float32(coords[3*i+d]+1) / 2
			x = min(max(float32(x*rf), 0), rf-1)
			nc[d] = x
			vi[d] = int64(math.RoundToEven(float64(x)))
			// trilinear_devoxelize: (c·2 + 1)/r − 1, then grid_sample's
			// ((g + 1)·r − 1)/2 clipped to [0, r − 1].
			gd := float32(float32(x*2)+1)/rf - 1
			u := float32(float32(float32(gd+1)*rf)-1) / 2
			g[d] = min(max(u, 0), rf-1)
		}
		vox[i] = vi[0]*int64(r*r) + vi[1]*int64(r) + vi[2]
		x, y, z := g[0], g[1], g[2]
		x0, y0, z0 := float32(math.Floor(float64(x))), float32(math.Floor(float64(y))), float32(math.Floor(float64(z)))
		x1, y1, z1 := x0+1, y0+1, z0+1
		// tnw, tne, tsw, tse, bnw, bne, bsw, bse as GridSampler.cpp sums
		// them: x is the grid's last axis (w), y its h, z its d.
		corners := [8][3]float32{{x0, y0, z0}, {x1, y0, z0}, {x0, y1, z0}, {x1, y1, z0}, {x0, y0, z1}, {x1, y0, z1}, {x0, y1, z1}, {x1, y1, z1}}
		ws := [8]float32{
			float32((x1-x)*(y1-y)) * (z1 - z), float32((x-x0)*(y1-y)) * (z1 - z),
			float32((x1-x)*(y-y0)) * (z1 - z), float32((x-x0)*(y-y0)) * (z1 - z),
			float32((x1-x)*(y1-y)) * (z - z0), float32((x-x0)*(y1-y)) * (z - z0),
			float32((x1-x)*(y-y0)) * (z - z0), float32((x-x0)*(y-y0)) * (z - z0)}
		for k, cc := range corners {
			ok := cc[0] < rf && cc[1] < rf && cc[2] < rf
			ix, iy, iz := int64(min(cc[0], rf-1)), int64(min(cc[1], rf-1)), int64(min(cc[2], rf-1))
			c.idx[k][i] = iz*int64(r*r) + iy*int64(r) + ix
			if ok {
				c.w[k][i] = ws[k]
			}
		}
	}
	return vox, c
}

// meshfmPlaneIndex is generate_plane_features' cell of each point on the
// xy, yz and xz planes (p: TriPlanePC2Encoder's [−0.5, 0.5] coordinates):
// u/(1 + 1e−5) + 0.5 clipped to [0, 1), times the resolution, truncated;
// flat u + R·v, offset by the plane's R².
func meshfmPlaneIndex(p []float32, R int) []int64 {
	n := len(p) / 3
	out := make([]int64, 3*n)
	axes := [3][2]int{{0, 1}, {1, 2}, {0, 2}}
	const div = float32(1 + 0 + 10e-6)
	for pl, ax := range axes {
		for i := range n {
			var c [2]int64
			for k, a := range ax {
				u := float32(p[3*i+a]/div) + 0.5
				if u >= 1 {
					u = 1 - 10e-6
				}
				if u < 0 {
					u = 0
				}
				c[k] = int64(float32(u * float32(R)))
			}
			out[pl*n+i] = int64(pl*R*R) + c[0] + int64(R)*c[1]
		}
	}
	return out
}

// meshfmQueryCorners are the bilinear corners (border, align_corners=True)
// of queries q (N × 3, clamped to [−1, 1]) on the three planes, rows of the
// (3·R·R, C) plane table: per plane nw, ne, sw, se as grid_sample's
// vectorised CPU kernel weighs them.
func meshfmQueryCorners(q []float32, R int) [3]meshfmCorners {
	n := len(q) / 3
	axes := [3][2]int{{0, 1}, {1, 2}, {0, 2}}
	var out [3]meshfmCorners
	maxv := float32(R - 1)
	sf := float32(R-1) / 2
	for pl, ax := range axes {
		c := meshfmCorners{idx: make([][]int64, 4), w: make([][]float32, 4)}
		for k := range 4 {
			c.idx[k], c.w[k] = make([]int64, n), make([]float32, n)
		}
		for i := range n {
			var g [2]float32
			for k, a := range ax {
				v := min(max(q[3*i+a], -1), 1)
				g[k] = min(max(float32(v+1)*sf, 0), maxv)
			}
			x, y := g[0], g[1]
			x0, y0 := float32(math.Floor(float64(x))), float32(math.Floor(float64(y)))
			w, nn := x-x0, y-y0
			e, s := 1-w, 1-nn
			ws := [4]float32{s * e, s * w, nn * e, nn * w}
			cs := [4][2]float32{{x0, y0}, {x0 + 1, y0}, {x0, y0 + 1}, {x0 + 1, y0 + 1}}
			for k, cc := range cs {
				ix, iy := int64(min(cc[0], maxv)), int64(min(cc[1], maxv))
				c.idx[k][i] = int64(pl*R*R) + iy*int64(R) + ix
				if cc[0] <= maxv && cc[1] <= maxv {
					c.w[k][i] = ws[k]
				}
			}
		}
		out[pl] = c
	}
	return out
}

// --- network -----------------------------------------------------------------

// gather sums table[idx[k]] · w[k] over the corners in order: table (M, C)
// → (N, C).
func (m *MeshFM) gather(o *iop, table *tensor.Tensor, c meshfmCorners) *tensor.Tensor {
	var acc *tensor.Tensor
	n := len(c.idx[0])
	for k := range c.idx {
		it := o.do(func() (*tensor.Tensor, error) { return tensor.New(c.idx[k], []int{n}, m.dev) })
		wt := o.do(func() (*tensor.Tensor, error) { return tensor.New(c.w[k], []int{n, 1}, m.dev) })
		v := o.mul(o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(table, it) }), wt)
		if acc == nil {
			acc = v
		} else {
			acc = o.add(acc, v)
		}
	}
	return acc
}

// gn is a GroupNorm with min(C, 32) groups (unet_3daware.Normalize), or an
// instance norm without affine when w is nil (groups = C).
func (m *MeshFM) gn(o *iop, x, w, b *tensor.Tensor, groups int, eps float64) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C := x.Dim(1)
	if w == nil {
		nb, ok := m.norms[C]
		if !ok {
			ones, err := tensor.Ones(dtype.F32, []int{C}, m.dev)
			if err != nil {
				o.err = err
				return nil
			}
			zeros, err := tensor.Zeros(dtype.F32, []int{C}, m.dev)
			if err != nil {
				o.err = err
				return nil
			}
			nb = [2]*tensor.Tensor{ones, zeros}
			m.norms[C] = nb
		}
		w, b = nb[0], nb[1]
	}
	return o.do(func() (*tensor.Tensor, error) { return ops.GroupNorm(x, w, b, groups, eps) })
}

func meshfmGroups(C int) int { return min(C, 32) }

// meshfmCont makes a view contiguous.
func meshfmCont(o *iop, t *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return t.Contiguous() })
}

// instanceNorm normalises each row of x (C, L) over L (no affine).
func (m *MeshFM) instanceNorm(o *iop, x *tensor.Tensor, eps float64) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C, L := x.Dim(0), x.Dim(1)
	return o.reshape(m.gn(o, o.reshape(x, 1, C, L, 1), nil, nil, C, eps), C, L)
}

func (m *MeshFM) upload(o *iop, v []float32, dims ...int) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return tensor.New(v, dims, m.dev) })
}

// meanCells divides sums (C, M) by the number of points in each of
// the M cells (at least 1: empty cells stay 0 either way).
func (m *MeshFM) meanCells(o *iop, sums *tensor.Tensor, idx []int64) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	M := sums.Dim(1)
	cnt := make([]float32, M)
	for _, i := range idx {
		cnt[i]++
	}
	for i := range cnt {
		cnt[i] = max(cnt[i], 1)
	}
	return o.do(func() (*tensor.Tensor, error) { return ops.Div(sums, m.upload(o, cnt, 1, M)) })
}

// meshfmPCX maps points from [−1, 1] to TriPlanePC2Encoder's [−0.5, 0.5]:
// (p − shape_min)/shape_length − 0.5.
func meshfmPCX(p []float32) []float32 {
	out := make([]float32, len(p))
	for i, x := range p {
		out[i] = float32(x+1)/2 - 0.5
	}
	return out
}

// pointFeatures runs PVConv block 0 on points p (N × 3, normalised frame):
// (C, N) point features. pcx are the encoder's [−0.5, 0.5] coordinates.
func (m *MeshFM) pointFeatures(o *iop, p []float32) (feat *tensor.Tensor, pcx []float32) {
	n := len(p) / 3
	pcx = meshfmPCX(p)
	coords := make([]float32, len(p))
	in := make([]float32, 8*n) // (8, N): 2·pcx, 2·p, 0, 0
	for i := range n {
		for d := range 3 {
			coords[3*i+d] = 2 * pcx[3*i+d]
			in[d*n+i] = coords[3*i+d]
			in[(3+d)*n+i] = 2 * p[3*i+d]
		}
	}
	r := m.Cfg.VoxelRes
	vox, corners := meshfmVoxelize(coords, r)
	x := m.upload(o, in, 8, n)
	// Voxelization: mean of the point features per voxel.
	base := o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, []int{8, r * r * r}, m.dev) })
	vt := o.do(func() (*tensor.Tensor, error) { return tensor.New(vox, []int{n}, m.dev) })
	v := o.do(func() (*tensor.Tensor, error) { return ops.IndexAdd(base, vt, x, 1) })
	v = m.meanCells(o, v, vox)
	v = o.reshape(v, 1, 8, r, r, r)
	for _, c := range []meshfmConv3d{m.vox1, m.vox2} {
		v = o.do(func() (*tensor.Tensor, error) { return ops.Conv3d(v, c.W, c.B, [3]int{1, 1, 1}, [3]int{1, 1, 1}) })
		if o.err != nil {
			return nil, pcx
		}
		C := v.Dim(1)
		v = m.instanceNorm(o, o.reshape(v, C, r*r*r), 1e-4)
		v = o.reshape(o.do(func() (*tensor.Tensor, error) { return ops.LeakyReLU(v, 0.1) }), 1, C, r, r, r)
	}
	C := m.Cfg.ZChannels
	table := o.do(func() (*tensor.Tensor, error) {
		t, err := o.reshape(v, C, r*r*r).Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		return t.Contiguous()
	})
	devox := m.gather(o, table, corners) // (N, C)
	devox = meshfmCont(o, o.perm(devox, 1, 0))
	pt := o.add(o.do(func() (*tensor.Tensor, error) { return ops.MatMul(m.ptW, x) }), m.ptB)
	pt = o.un(ops.Relu, m.instanceNorm(o, pt, 1e-5))
	return o.add(devox, pt), pcx
}

// scatterPlanes averages point features (C, N) onto the xy, yz and xz
// planes: the rolled triplane (1, C, 3R, R).
func (m *MeshFM) scatterPlanes(o *iop, feat *tensor.Tensor, pcx []float32) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	R, C := m.Cfg.Resolution, feat.Dim(0)
	idx := meshfmPlaneIndex(pcx, R)
	base := o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, []int{C, 3 * R * R}, m.dev) })
	it := o.do(func() (*tensor.Tensor, error) { return tensor.New(idx, []int{len(idx)}, m.dev) })
	src := o.cat(1, feat, feat, feat)
	s := o.do(func() (*tensor.Tensor, error) { return ops.IndexAdd(base, it, src, 1) })
	s = m.meanCells(o, s, idx)
	return o.reshape(s, 1, C, 3*R, R)
}

// aware is ConvTriplane3dAware ('xz' order) on planes (1, C, H, W) each.
func (m *MeshFM) aware(o *iop, a *[3]meshfmAware, planes [3]*tensor.Tensor) [3]*tensor.Tensor {
	in := planes
	in[2] = meshfmCont(o, o.perm(in[2], 0, 1, 3, 2))
	var out [3]*tensor.Tensor
	for i := range 3 {
		if o.err != nil {
			return out
		}
		j, k := (i+1)%3, (i+2)%3
		C := in[i].Dim(1)
		rowJ := o.do(func() (*tensor.Tensor, error) { return ops.Mean(in[j], ops.ReduceOptions{Axes: []int{3}}) })
		colK := o.do(func() (*tensor.Tensor, error) { return ops.Mean(in[k], ops.ReduceOptions{Axes: []int{2}}) })
		hj, wk := in[j].Dim(2), in[k].Dim(3)
		tj := o.do(func() (*tensor.Tensor, error) { return ops.MatMul(a[i].wj, o.reshape(rowJ, C, hj)) })
		tk := o.do(func() (*tensor.Tensor, error) { return ops.MatMul(a[i].wk, o.reshape(colK, C, wk)) })
		co := a[i].wj.Dim(0)
		y := a[i].wi.forward(o, in[i])
		y = o.add(y, o.reshape(tj, 1, co, 1, hj))
		out[i] = o.add(y, o.reshape(tk, 1, co, wk, 1))
	}
	out[2] = meshfmCont(o, o.perm(out[2], 0, 1, 3, 2))
	return out
}

// res is ResnetBlock3dAware on a rolled triplane (1, C, 3H, W).
func (m *MeshFM) res(o *iop, r *meshfmRes, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	h := r.c1.forward(o, o.un(ops.SiLU, m.gn(o, x, r.n1w, r.n1b, meshfmGroups(x.Dim(1)), 1e-6)))
	if o.err != nil {
		return nil
	}
	h = o.un(ops.SiLU, m.gn(o, h, r.nmw, r.nmb, meshfmGroups(h.Dim(1)), 1e-6))
	if o.err != nil {
		return nil
	}
	H := h.Dim(2) / 3
	var planes [3]*tensor.Tensor
	for i := range 3 {
		planes[i] = meshfmCont(o, o.narrow(h, 2, i*H, H))
	}
	outs := m.aware(o, &r.aware, planes)
	h = o.cat(2, outs[0], outs[1], outs[2])
	if o.err != nil {
		return nil
	}
	h = r.c2.forward(o, o.un(ops.SiLU, m.gn(o, h, r.n2w, r.n2b, meshfmGroups(h.Dim(1)), 1e-6)))
	if r.nin != nil {
		x = r.nin.forward(o, x)
	}
	return o.add(x, h)
}

// unet is UNetTriplane3dAware on the rolled triplane (1, C, 3R, R).
func (m *MeshFM) unet(o *iop, x *tensor.Tensor) *tensor.Tensor {
	var skips []*tensor.Tensor
	for i := range m.unetDown {
		d := &m.unetDown[i]
		x = m.res(o, &d.res, x)
		skips = append(skips, x)
		if d.pool {
			x = o.do(func() (*tensor.Tensor, error) { return ops.AvgPool2d(x, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}) })
		}
	}
	for i := range m.unetUp {
		u := &m.unetUp[i]
		x = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleNearest(x, [2]int{2, 2}) })
		x = o.cat(1, x, skips[len(skips)-2-i])
		if o.err != nil {
			return nil
		}
		x = m.gn(o, x, u.nw, u.nb, meshfmGroups(x.Dim(1)), 1e-6)
		x = m.res(o, &u.res, x)
	}
	if o.err != nil {
		return nil
	}
	x = o.un(ops.SiLU, m.gn(o, x, m.unetNW, m.unetNB, meshfmGroups(x.Dim(1)), 1e-6))
	return m.unetOut.forward(o, x)
}

// transformer is TriplaneTransformer (plus the final tanh) on the planes
// (3, C, R, R): (3, T, R, R).
func (m *MeshFM) transformer(o *iop, planes *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	R, C, D, lo := m.Cfg.Resolution, planes.Dim(1), m.Cfg.Dim, m.Cfg.LowRes
	pool := func(x *tensor.Tensor) *tensor.Tensor {
		return o.do(func() (*tensor.Tensor, error) { return ops.MaxPool2d(x, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}) })
	}
	x := pool(o.un(ops.Relu, m.down1.forward(o, planes)))
	x = pool(o.un(ops.Relu, m.down2.forward(o, x)))
	L := 3 * lo * lo
	x = o.add(o.reshape(o.perm(x, 0, 2, 3, 1), 1, L, D), m.pos)
	H := m.Cfg.Heads
	hd := D / H
	for i := range m.layers {
		ly := &m.layers[i]
		h := o.ln(x, ly.n1w, ly.n1b, 1e-6)
		qkv := o.lin(ly.qkv, h)
		q := o.reshape(o.narrow(qkv, 2, 0, D), 1, L, H, hd)
		k := o.reshape(o.narrow(qkv, 2, D, D), 1, L, H, hd)
		v := o.reshape(o.narrow(qkv, 2, 2*D, D), 1, L, H, hd)
		x = o.add(x, o.lin(ly.out, idolAttend(o, q, k, v)))
		h = o.ln(x, ly.n2w, ly.n2b, 1e-6)
		x = o.add(x, o.lin(ly.fc2, o.un(ops.GeluErf, o.lin(ly.fc1, h))))
	}
	x = o.ln(x, m.normW, m.normB, 1e-6)
	res := m.up.forward(o, o.perm(o.reshape(x, 3, lo, lo, D), 0, 3, 1, 2)) // (3, T, R, R)
	t := o.reshape(o.perm(planes, 0, 2, 3, 1), 3*R*R, C)
	t = o.un(ops.Relu, o.lin(m.mlp[0], t))
	t = o.un(ops.Relu, o.lin(m.mlp[1], t))
	t = o.lin(m.mlp[2], t)
	t = meshfmCont(o, o.perm(o.reshape(t, 3, R, R, m.Cfg.TriplaneDim), 0, 3, 1, 2))
	return o.un(ops.Tanh, o.add(t, res))
}

// Encode turns a point cloud (N × 3, in the normalised frame: the surface
// samples of a mesh after MeshFMNormalize) into the triplane (3, T, R, R)
// on the model's device.
func (m *MeshFM) Encode(points []float32) (*tensor.Tensor, error) {
	if len(points) == 0 || len(points)%3 != 0 {
		return nil, fmt.Errorf("meshfm: %d point values", len(points))
	}
	o := &iop{}
	feat, pcx := m.pointFeatures(o, points)
	tri := m.encodeFrom(o, feat, pcx)
	return tri, o.err
}

func (m *MeshFM) encodeFrom(o *iop, feat *tensor.Tensor, pcx []float32) *tensor.Tensor {
	x := m.unet(o, m.scatterPlanes(o, feat, pcx))
	if o.err != nil {
		return nil
	}
	R := m.Cfg.Resolution
	planes := o.reshape(o.perm(o.reshape(x, x.Dim(1), 3, R, R), 1, 0, 2, 3), 3, x.Dim(1), R, R)
	return m.transformer(o, planes)
}

// meshfmQueryChunk bounds the rows gathered at once.
const meshfmQueryChunk = 32768

// Query reads the feature field at points q (N × 3, normalised frame;
// clamped to [−1, 1]) off a triplane from Encode: (N, T) on the model's
// device.
func (m *MeshFM) Query(triplane *tensor.Tensor, q []float32) (*tensor.Tensor, error) {
	n := len(q) / 3
	if n == 0 || len(q)%3 != 0 {
		return nil, fmt.Errorf("meshfm: %d query values", len(q))
	}
	R, T := m.Cfg.Resolution, m.Cfg.TriplaneDim
	if triplane.Rank() != 4 || triplane.Dim(0) != 3 || triplane.Dim(1) != T || triplane.Dim(2) != R || triplane.Dim(3) != R {
		return nil, fmt.Errorf("meshfm: triplane %v, want (3, %d, %d, %d)", triplane.Shape(), T, R, R)
	}
	o := &iop{}
	table := o.reshape(o.perm(triplane, 0, 2, 3, 1), 3*R*R, T)
	var parts []*tensor.Tensor
	for s := 0; s < n; s += meshfmQueryChunk {
		e := min(n, s+meshfmQueryChunk)
		cs := meshfmQueryCorners(q[3*s:3*e], R)
		f := m.gather(o, table, cs[0])
		f = o.add(f, m.gather(o, table, cs[1]))
		parts = append(parts, o.add(f, m.gather(o, table, cs[2])))
	}
	if len(parts) == 1 {
		return parts[0], o.err
	}
	return o.cat(0, parts...), o.err
}

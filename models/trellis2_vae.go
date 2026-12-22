package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TRELLIS.2's structured-latent decoders (trellis2/models/sc_vaes):
// SparseUnetVaeDecoder, a sparse U-Net decoder that only goes up. Per
// stage, SparseConvNeXtBlock3d blocks (3³ submanifold conv, affine
// LayerNorm, Linear-SiLU-Linear MLP, residual), then a SparseResBlockC2S3d
// to the next stage: it predicts which of each voxel's 8 children exist
// (to_subdiv logits > 0, or the shape decoder's choice when guided), its
// conv produces 8 × out channels that SparseChannel2Spatial hands to the
// children (child s gets channels [s·out, (s+1)·out)), and the skip is
// the input's channel group s repeated to out channels. The shape decoder
// (FlexiDualGridVaeDecoder) ends in 7 channels per voxel at the output
// resolution: a dual vertex (3, sigmoid into the voxel plus margin), three
// edge-intersection flags and a quad split weight, which
// flexible_dual_grid_to_mesh turns into triangles; the texture decoder
// (pred_subdiv false) follows the shape decoder's subdivisions and ends in
// 6 PBR channels (base colour, metallic, roughness, alpha).
//
// The grids, the subdivisions and the mesh extraction run on the host; the
// convolutions (gather + GEMM per kernel offset), norms and linears on dev.

// Trellis2DecoderArgs are SparseUnetVaeDecoder's / FlexiDualGridVaeDecoder's
// constructor arguments.
type Trellis2DecoderArgs struct {
	OutChannels    int      `json:"out_channels"`
	ModelChannels  []int    `json:"model_channels"`
	LatentChannels int      `json:"latent_channels"`
	NumBlocks      []int    `json:"num_blocks"`
	BlockType      []string `json:"block_type"`
	UpBlockType    []string `json:"up_block_type"`
	PredSubdiv     *bool    `json:"pred_subdiv"`
	Resolution     int      `json:"resolution"`
	VoxelMargin    float64  `json:"voxel_margin"`
	UseFP16        bool     `json:"use_fp16"`
}

type trellis2ConvNeXt struct {
	Conv   *trellisSparseConv
	Norm   idolNorm
	L1, L2 *nn.Linear
}

func (b *trellis2ConvNeXt) forward(o *iop, g *TrellisGrid, x *tensor.Tensor) *tensor.Tensor {
	h := b.Conv.forward(o, g, x)
	h = o.ln(h, b.Norm.W, b.Norm.B, 1e-6)
	h = o.lin(b.L2, o.un(ops.SiLU, o.lin(b.L1, h)))
	return o.add(h, x)
}

type trellis2C2S struct {
	Norm1        idolNorm
	Conv1, Conv2 *trellisSparseConv
	ToSubdiv     *nn.Linear // nil without pred_subdiv
	in, out      int
}

// Trellis2Subdivision is, per voxel of a decoder level, which of its 8
// children the next level keeps (bit s: the child at 2·p + (s & 1, s >> 1
// & 1, s >> 2 & 1)).
type Trellis2Subdivision []uint8

// trellis2Children is SparseChannel2Spatial's coords for subdivision sub of
// g: per parent in order, its kept children by ascending slot; idx (M,) the
// row parent·8 + slot of each.
func trellis2Children(g *TrellisGrid, sub Trellis2Subdivision) (*TrellisGrid, *tensor.Tensor, error) {
	if len(sub) != g.N() {
		return nil, nil, fmt.Errorf("trellis2: subdivision of %d voxels for a grid of %d", len(sub), g.N())
	}
	var c [][3]int32
	var idx []int64
	for p, v := range g.Coords {
		for s := range 8 {
			if sub[p]>>s&1 == 1 {
				c = append(c, [3]int32{2*v[0] + int32(s&1), 2*v[1] + int32(s>>1&1), 2*v[2] + int32(s>>2&1)})
				idx = append(idx, int64(p*8+s))
			}
		}
	}
	if len(c) == 0 {
		return nil, nil, fmt.Errorf("trellis2: the subdivision keeps no voxel")
	}
	ng, err := newTrellisGrid(c, g.dev)
	if err != nil {
		return nil, nil, err
	}
	t, err := tensor.New(idx, []int{len(idx)}, g.dev)
	return ng, t, err
}

// trellis2Subdiv thresholds to_subdiv logits (N, 8) at 0.
func trellis2Subdiv(logits *tensor.Tensor) (Trellis2Subdivision, error) {
	v, err := trellis2Host(logits)
	if err != nil {
		return nil, err
	}
	sub := make(Trellis2Subdivision, len(v)/8)
	for i := range sub {
		for s := range 8 {
			if v[i*8+s] > 0 {
				sub[i] |= 1 << s
			}
		}
	}
	return sub, nil
}

func (r *trellis2C2S) forward(o *iop, c *idolCommon, g *TrellisGrid, x *tensor.Tensor, guide Trellis2Subdivision) (*tensor.Tensor, *TrellisGrid, Trellis2Subdivision) {
	if o.err != nil {
		return nil, nil, nil
	}
	sub := guide
	if r.ToSubdiv != nil {
		logits := o.lin(r.ToSubdiv, x)
		if o.err != nil {
			return nil, nil, nil
		}
		if sub, o.err = trellis2Subdiv(logits); o.err != nil {
			return nil, nil, nil
		}
	} else if sub == nil {
		o.err = fmt.Errorf("trellis2 decoder: no subdivision to follow (pred_subdiv false needs the shape decoder's)")
		return nil, nil, nil
	}
	N := g.N()
	h := r.Conv1.forward(o, g, o.un(ops.SiLU, o.ln(x, r.Norm1.W, r.Norm1.B, 1e-6))) // (N, 8·out)
	ng, idx, err := trellis2Children(g, sub)
	if err != nil {
		o.err = err
		return nil, nil, nil
	}
	h = o.gather(o.reshape(h, N*8, r.out), idx)
	cg := r.in / 8
	xs := o.gather(o.reshape(x, N*8, cg), idx) // (M, in/8)
	h = r.Conv2.forward(o, ng, o.un(ops.SiLU, c.normN(o, h, 1e-6)))
	// skip: repeat_interleave(out / (in / 8)) over the channels.
	rep := r.out / cg
	M := ng.N()
	x3 := o.reshape(xs, M, cg, 1)
	parts := make([]*tensor.Tensor, rep)
	for i := range parts {
		parts[i] = x3
	}
	skip := o.reshape(o.cat(2, parts...), M, r.out)
	return o.add(h, skip), ng, sub
}

// Trellis2Decoder is SparseUnetVaeDecoder / FlexiDualGridVaeDecoder.
type Trellis2Decoder struct {
	Args       Trellis2DecoderArgs
	Name       string // the config's class name
	FromLatent *nn.Linear
	Stages     [][]*trellis2ConvNeXt
	Ups        []*trellis2C2S
	Out        *nn.Linear
	c          *idolCommon
}

// PredSubdiv reports whether the decoder predicts its own subdivisions.
func (m *Trellis2Decoder) PredSubdiv() bool { return m.Args.PredSubdiv == nil || *m.Args.PredSubdiv }

// LoadTrellis2Decoder loads ckpts/<name> (base path without extension)
// onto dev: a SparseUnetVaeDecoder or FlexiDualGridVaeDecoder with
// ConvNeXt blocks and C2S upsampling (the released ones).
func LoadTrellis2Decoder(base string, dev device.Device) (*Trellis2Decoder, error) {
	a := Trellis2DecoderArgs{VoxelMargin: 0.5}
	name, err := trellis2ReadConfig(base+".json", &a)
	if err != nil {
		return nil, err
	}
	switch name {
	case "SparseUnetVaeDecoder":
	case "FlexiDualGridVaeDecoder":
		a.OutChannels = 7
	default:
		return nil, fmt.Errorf("trellis2 decoder %s: model %q", base, name)
	}
	S := len(a.ModelChannels)
	if S == 0 || len(a.NumBlocks) != S || len(a.BlockType) != S || len(a.UpBlockType) != S-1 {
		return nil, fmt.Errorf("trellis2 decoder %s: %d stages with %d / %d / %d block counts / types", base, S, len(a.NumBlocks), len(a.BlockType), len(a.UpBlockType))
	}
	for i := range S {
		if a.NumBlocks[i] > 0 && a.BlockType[i] != "SparseConvNeXtBlock3d" {
			return nil, fmt.Errorf("trellis2 decoder: block type %q (only SparseConvNeXtBlock3d)", a.BlockType[i])
		}
		if i < S-1 {
			if a.UpBlockType[i] != "SparseResBlockC2S3d" {
				return nil, fmt.Errorf("trellis2 decoder: up block type %q (only SparseResBlockC2S3d)", a.UpBlockType[i])
			}
			ci, co := a.ModelChannels[i], a.ModelChannels[i+1]
			if ci%8 != 0 || co%(ci/8) != 0 {
				return nil, fmt.Errorf("trellis2 decoder: C2S %d -> %d channels", ci, co)
			}
		}
	}
	l, err := newIdolLoader(base + ".safetensors")
	if err != nil {
		return nil, err
	}
	l.dev = dev
	m := &Trellis2Decoder{Args: a, Name: name}
	if m.c, err = newIdolCommon(8, 1, dev); err != nil {
		return nil, err
	}
	m.FromLatent, m.Out = l.linear("from_latent"), l.linear("output_layer")
	pred := m.PredSubdiv()
	for i := range S {
		var st []*trellis2ConvNeXt
		for j := range a.NumBlocks[i] {
			p := fmt.Sprintf("blocks.%d.%d", i, j)
			st = append(st, &trellis2ConvNeXt{Conv: l.sparseConvFlex(p + ".conv"), Norm: l.norm(p + ".norm"),
				L1: l.linear(p + ".mlp.0"), L2: l.linear(p + ".mlp.2")})
		}
		m.Stages = append(m.Stages, st)
		if i < S-1 {
			p := fmt.Sprintf("blocks.%d.%d", i, a.NumBlocks[i])
			u := &trellis2C2S{Norm1: l.norm(p + ".norm1"), Conv1: l.sparseConvFlex(p + ".conv1"), Conv2: l.sparseConvFlex(p + ".conv2"),
				in: a.ModelChannels[i], out: a.ModelChannels[i+1]}
			if pred {
				u.ToSubdiv = l.linear(p + ".to_subdiv")
			}
			m.Ups = append(m.Ups, u)
		}
	}
	if l.err != nil {
		return nil, fmt.Errorf("trellis2 decoder %s: %w", base, l.err)
	}
	return m, nil
}

// Forward is SparseUnetVaeDecoder.forward for one object: the output
// features (M, out) on the final grid from the latent x (N, latent) on g,
// and the subdivisions it chose (return_subs). guide (pred_subdiv false)
// gives the subdivisions to follow, one per upsampling (guide_subs).
func (m *Trellis2Decoder) Forward(g *TrellisGrid, x *tensor.Tensor, guide []Trellis2Subdivision) (*tensor.Tensor, *TrellisGrid, []Trellis2Subdivision, error) {
	return m.run(g, x, guide, -1)
}

// Upsample is SparseUnetVaeDecoder.upsample: the grid after the first
// times stages (their blocks and upsamplings), for the cascade.
func (m *Trellis2Decoder) Upsample(g *TrellisGrid, x *tensor.Tensor, times int) (*TrellisGrid, error) {
	if !m.PredSubdiv() {
		return nil, fmt.Errorf("trellis2 decoder: Upsample needs pred_subdiv")
	}
	if times > len(m.Ups) {
		return nil, fmt.Errorf("trellis2 decoder: %d upsamplings, the decoder has %d", times, len(m.Ups))
	}
	_, g, _, err := m.run(g, x, nil, times)
	return g, err
}

func (m *Trellis2Decoder) run(g *TrellisGrid, x *tensor.Tensor, guide []Trellis2Subdivision, stop int) (*tensor.Tensor, *TrellisGrid, []Trellis2Subdivision, error) {
	if x.Rank() != 2 || x.Dim(0) != g.N() || x.Dim(1) != m.Args.LatentChannels {
		return nil, nil, nil, fmt.Errorf("trellis2 decoder: latent %v, want (%d, %d)", x.Shape(), g.N(), m.Args.LatentChannels)
	}
	if !m.PredSubdiv() && len(guide) != len(m.Ups) {
		return nil, nil, nil, fmt.Errorf("trellis2 decoder: %d guide subdivisions for %d upsamplings", len(guide), len(m.Ups))
	}
	o := &iop{}
	h := o.lin(m.FromLatent, x)
	var subs []Trellis2Subdivision
	for i, st := range m.Stages {
		if i == stop {
			return nil, g, subs, o.err
		}
		for _, b := range st {
			h = b.forward(o, g, h)
		}
		if i < len(m.Ups) {
			var gd Trellis2Subdivision
			if guide != nil {
				gd = guide[i]
			}
			var sub Trellis2Subdivision
			h, g, sub = m.Ups[i].forward(o, m.c, g, h, gd)
			subs = append(subs, sub)
		}
		if o.err != nil {
			return nil, nil, nil, o.err
		}
	}
	h = o.lin(m.Out, m.c.normN(o, h, 1e-5))
	return h, g, subs, o.err
}

// --- mesh extraction ----------------------------------------------------------------

// trellis2EdgeVoxels is flexible_dual_grid_to_mesh's edge_neighbor_voxel_offset:
// the four voxels around each voxel's x / y / z edge, in quad order.
var trellis2EdgeVoxels = [3][4][3]int32{
	{{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0}},
	{{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}},
	{{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0}},
}

// Trellis2DualGridMesh is FlexiDualGridVaeDecoder's output head and
// o_voxel's flexible_dual_grid_to_mesh (inference: split weights given)
// for the shape decoder's features feats (M, 7) on g at resolution res:
// one vertex per voxel at (coord + (1 + 2m)·sigmoid(f[0:3]) − m) / res −
// 0.5 (m the voxel margin), and for each voxel edge flagged intersected
// (f[3 + axis] > 0) whose four surrounding voxels all exist a quad, split
// along the diagonal with the larger product of softplus(f[6]) weights
// (0-2 when w0·w2 > w1·w3, else 1-3). Inside [−0.5, 0.5]³, z up.
func Trellis2DualGridMesh(g *TrellisGrid, feats *tensor.Tensor, res int, margin float64) (*mesh.Mesh, error) {
	if feats.Rank() != 2 || feats.Dim(0) != g.N() || feats.Dim(1) != 7 {
		return nil, fmt.Errorf("trellis2 mesh: features %v, want (%d, 7)", feats.Shape(), g.N())
	}
	f, err := trellis2Host(feats)
	if err != nil {
		return nil, err
	}
	M := g.N()
	vs := float32(1) / float32(res) // (aabb[1] − aabb[0]) / grid_size
	verts := make([]float32, 3*M)
	w := make([]float64, M)
	sc, mg := float32(1+2*margin), float32(margin)
	for i, c := range g.Coords {
		for k := range 3 {
			d := sc*float32(1/(1+math.Exp(-f[7*i+k]))) - mg
			verts[3*i+k] = (float32(c[k])+d)*vs + float32(-0.5)
		}
		w[i] = trellis2Softplus(f[7*i+6])
	}
	var faces []int32
	for i, c := range g.Coords {
		for a := range 3 {
			if !(f[7*i+3+a] > 0) {
				continue
			}
			var q [4]int32
			ok := true
			for k, d := range trellis2EdgeVoxels[a] {
				j, found := g.index[trellisKey(c[0]+d[0], c[1]+d[1], c[2]+d[2])]
				if !found {
					ok = false
					break
				}
				q[k] = j
			}
			if !ok {
				continue
			}
			if float32(w[q[0]])*float32(w[q[2]]) > float32(w[q[1]])*float32(w[q[3]]) {
				faces = append(faces, q[0], q[1], q[2], q[0], q[2], q[3])
			} else {
				faces = append(faces, q[0], q[1], q[3], q[3], q[1], q[2])
			}
		}
	}
	return &mesh.Mesh{Vertices: verts, Faces: faces}, nil
}

// trellis2Softplus is F.softplus (beta 1, threshold 20) rounded to F32.
func trellis2Softplus(x float64) float64 {
	if x > 20 {
		return float64(float32(x))
	}
	return float64(float32(math.Log1p(math.Exp(x))))
}

// Trellis2SampleVoxels is MeshWithVoxel.query_attrs (FlexGEMM's
// grid_sample_3d, trilinear): the attributes (C per voxel) of the voxels
// coords at resolution res (origin −0.5, voxel 1 / res) at each point (x,
// y, z): the 8 voxels int(q ± 0.5) around q = (p + 0.5) · res weighted by
// Π(1 − |n + 0.5 − q|), present ones only, normalised by their weight
// sum (points with no voxel nearby get zeros).
func Trellis2SampleVoxels(coords [][3]int32, attrs []float32, C, res int, points []float32) []float32 {
	index := make(map[uint64]int, len(coords))
	for i, c := range coords {
		index[trellisKey(c[0], c[1], c[2])] = i
	}
	vs := float32(1) / float32(res)
	n := len(points) / 3
	out := make([]float32, n*C)
	acc := make([]float64, C)
	for p := range n {
		var q [3]float32
		for k := range 3 {
			q[k] = (points[3*p+k] + 0.5) / vs
		}
		for k := range acc {
			acc[k] = 0
		}
		wsum := float32(0)
		for s := range 8 {
			var nb [3]int32
			for k := range 3 {
				d := float32(-0.5)
				if s>>(2-k)&1 == 1 {
					d = 0.5
				}
				nb[k] = int32(q[k] + d) // .int(): toward zero
			}
			if nb[0] < 0 || nb[1] < 0 || nb[2] < 0 {
				continue
			}
			j, ok := index[trellisKey(nb[0], nb[1], nb[2])]
			if !ok {
				continue
			}
			wt := float32(1)
			for k := range 3 {
				wt *= 1 - float32(math.Abs(float64(float32(nb[k])+0.5-q[k])))
			}
			wsum += wt
			for k := range C {
				acc[k] += float64(wt) * float64(attrs[j*C+k])
			}
		}
		den := math.Max(float64(wsum), 1e-12)
		for k := range C {
			out[p*C+k] = float32(acc[k] / den)
		}
	}
	return out
}

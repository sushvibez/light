package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// AniGen's structured-latent decoder (AniGenElasticSLatMeshDecoder, the
// ckpts/anigen/slat_dae decoder): the shape latent decodes to a FlexiCubes
// mesh with colours and per-vertex skinning features, the skeleton latent to
// joints, and a small transformer turns the two sets of skinning features
// into per-vertex skin weights.
//
//	torsos     three swin sparse transformers (AniGenSparseTransformerBase;
//	           shape blocks.*.attn, skeleton / skin blocks_*.*.self_attn,
//	           no cross attention in the released config), APE inputs
//	mesh       two SparseSubdivideBlock3d (x2 each) → out_layer (101: SDF,
//	           deform, FlexiCubes weights, colour); the skin branch likewise
//	           → out_layer_skin (8 corners x skin features)
//	skeleton   on the skeleton voxel centres: out_layer_skl (joint and
//	           parent offsets from the centre, their confidences) and
//	           out_layer_skl_skin (skin features)
//	grouping   mean shift over the confident joint votes (bandwidth 0.01,
//	           clusters of ≥ 5), parents by the nearest grouped joint
//	skin       TreeTransformerSkinDecoder: per-vertex MLPs, a transformer
//	           over the joints ([feature, parent's feature]), dot products
//	           with a learned per-vertex temperature, softmax over joints
//
// The networks run on the model's device; FlexiCubes, the skeleton
// extraction and the grouping run on the host.

// AniGenSLatDecoderArgs are AniGenSLatMeshDecoder's arguments.
type AniGenSLatDecoderArgs struct {
	Resolution             int     `json:"resolution"`
	ModelChannels          int     `json:"model_channels"`
	ModelChannelsSkl       int     `json:"model_channels_skl"`
	ModelChannelsSkin      int     `json:"model_channels_skin"`
	LatentChannels         int     `json:"latent_channels"`
	LatentChannelsSkl      int     `json:"latent_channels_skl"`
	LatentChannelsVertSkin int     `json:"latent_channels_vertskin"`
	NumBlocks              int     `json:"num_blocks"`
	NumHeads               int     `json:"num_heads"`
	NumHeadChannels        int     `json:"num_head_channels"`
	NumHeadsSkl            int     `json:"num_heads_skl"`
	NumHeadsSkin           int     `json:"num_heads_skin"`
	SkinCrossFromGroupped  bool    `json:"skin_cross_from_groupped"`
	HSkinUNetLevels        int     `json:"h_skin_unet_num_levels"`
	UpsampleSkl            bool    `json:"upsample_skl"`
	SklDefinedOnCenter     bool    `json:"skl_defined_on_center"`
	MLPRatio               float64 `json:"mlp_ratio"`
	AttnMode               string  `json:"attn_mode"`
	AttnModeCross          string  `json:"attn_mode_cross"`
	WindowSize             int     `json:"window_size"`
	PEMode                 string  `json:"pe_mode"`
	QKRMSNorm              bool    `json:"qk_rms_norm"`
	SkinCrossFromGeo       bool    `json:"skin_cross_from_geo"`
	SklCrossFromGeo        bool    `json:"skl_cross_from_geo"`
	SkinSklCross           bool    `json:"skin_skl_cross"`
	NormalizeZ             bool    `json:"normalize_z"`
	JPResidualFields       bool    `json:"jp_residual_fields"`
	JPHyperContinuous      bool    `json:"jp_hyper_continuous"`
	GroupingStrategy       string  `json:"grouping_strategy"`
	VertexSkinInterpSparse bool    `json:"vertex_skin_feat_interp_sparse"`
	VertexSkinNoDeformTri  bool    `json:"vertex_skin_feat_nodeform_trilinear"`
	FlexiDisableDeform     bool    `json:"flexicube_disable_deform"`
	Rep                    struct {
		UseColor    bool `json:"use_color"`
		UseConfJP   bool `json:"use_conf_jp"`
		UseConfSkin bool `json:"use_conf_skin"`
	} `json:"representation_config"`
	SkinDecoder struct {
		ModelType          string `json:"model_type"`
		SkinFeatChannels   int    `json:"skin_feat_channels"`
		ModelChannels      int    `json:"model_channels"`
		NumHeads           int    `json:"num_heads"`
		NumBlocks          int    `json:"num_blocks"`
		VertCrossBlocksNum *int   `json:"vert_cross_blocks_num"`
	} `json:"skin_decoder_config"`
	// NumGroups is SparseSubdivideBlock3d's GroupNorm groups: 32 in AniGen
	// (not an AniGen argument; the tiny fixtures record a smaller count).
	NumGroups int `json:"num_groups"`
}

// AniGenSLatDecoder is AniGenSLatMeshDecoder.
type AniGenSLatDecoder struct {
	Args                   AniGenSLatDecoderArgs
	Shape, Skl, Skin       trellisSwinTorso
	Upsample, UpsampleSkin [2]*trellisSubdivide
	Out, OutSkin           *nn.Linear
	OutSkl, OutSklSkin     *nn.Linear
	SkinDec                *AniGenSkinDecoder
	skinCh, sklCh, meshCh  int
	confJP                 bool
}

// AniGenSkinDecoder is TreeTransformerSkinDecoder without vertex cross
// attention (vert_cross_blocks_num 0, the release).
type AniGenSkinDecoder struct {
	Root                []float32 // root_features (K,)
	InVertex, InSkin    *nn.Linear
	VertexFFN           []idolFFN
	JointBlocks         []*anigenJointBlock
	OutVertex, OutJoint idolFFN
	c                   *idolCommon
	K                   int
	dev                 device.Device
}

// anigenJointBlock is the dense TransformerBlock (no affine norms).
type anigenJointBlock struct {
	Attn *idolMHA
	FFN  idolFFN
}

// LoadAniGenSLatDecoder loads the decoder of an AniGen SLat autoencoder
// folder (ckpts/anigen/slat_dae) onto dev. Under nn.WithWeightStorage16 the
// linears keep 16-bit weights.
func LoadAniGenSLatDecoder(dir string, dev device.Device) (*AniGenSLatDecoder, error) {
	a := AniGenSLatDecoderArgs{NumHeadChannels: 64, NumHeadsSkl: 32, NumHeadsSkin: 32, HSkinUNetLevels: 4,
		SklDefinedOnCenter: true, MLPRatio: 4, AttnMode: "swin", AttnModeCross: "full", WindowSize: 8, PEMode: "ape",
		SkinCrossFromGeo: false, JPResidualFields: true, JPHyperContinuous: true, GroupingStrategy: "mean_shift", NumGroups: 32}
	a.SkinCrossFromGeo, a.SklCrossFromGeo, a.SkinSklCross = true, true, true // AniGen's defaults
	var hf map[string]*tensor.Tensor
	var err error
	for _, name := range []string{"AniGenElasticSLatMeshDecoder", "AniGenSLatMeshDecoder"} {
		if hf, err = anigenCheckpoint(dir, "decoder", name, "decoder_final", &a); err == nil {
			break
		}
	}
	if err != nil {
		return nil, err
	}
	if a.NumHeads == 0 {
		a.NumHeads = a.ModelChannels / a.NumHeadChannels
	}
	sd := a.SkinDecoder
	switch {
	case a.SkinCrossFromGroupped || a.HSkinUNetLevels >= 1:
		return nil, fmt.Errorf("anigen slat decoder: skin_cross_from_groupped / h_skin_unet variants are not supported")
	case a.SkinCrossFromGeo || a.SklCrossFromGeo || a.SkinSklCross:
		return nil, fmt.Errorf("anigen slat decoder: cross-branch attention in the decoder torsos is not supported (the release has none)")
	case a.UpsampleSkl || !a.SklDefinedOnCenter:
		return nil, fmt.Errorf("anigen slat decoder: only skeletons on the voxel centres (upsample_skl false) are supported")
	case a.NormalizeZ:
		return nil, fmt.Errorf("anigen slat decoder: normalize_z is not supported")
	case a.VertexSkinInterpSparse || a.VertexSkinNoDeformTri || a.FlexiDisableDeform:
		return nil, fmt.Errorf("anigen slat decoder: only FlexiCubes-interpolated vertex skin features are supported")
	case !a.JPHyperContinuous:
		return nil, fmt.Errorf("anigen slat decoder: only jp_hyper_continuous skeletons (confidences on joints and parents) are supported")
	case a.GroupingStrategy != "mean_shift":
		return nil, fmt.Errorf("anigen slat decoder: grouping %q (only mean_shift)", a.GroupingStrategy)
	case sd.ModelType != "tree" || (sd.VertCrossBlocksNum != nil && *sd.VertCrossBlocksNum != 0):
		return nil, fmt.Errorf("anigen slat decoder: skin decoder %q with vertex cross blocks (only tree without)", sd.ModelType)
	case a.PEMode != "ape":
		return nil, fmt.Errorf("anigen slat decoder: pe_mode %q", a.PEMode)
	}
	window := func(mode string) (int, error) {
		switch mode {
		case "swin":
			return a.WindowSize, nil
		case "full":
			return 0, nil
		}
		return 0, fmt.Errorf("anigen slat decoder: attention mode %q (swin or full)", mode)
	}
	w, err := window(a.AttnMode)
	if err != nil {
		return nil, err
	}
	wc, err := window(a.AttnModeCross)
	if err != nil {
		return nil, err
	}
	l := &idolLoader{hf: hf, dev: dev}
	m := &AniGenSLatDecoder{Args: a, confJP: a.Rep.UseConfJP || a.JPHyperContinuous}
	if m.Shape, err = l.swinTorsoAt("input_layer", "blocks", "attn", a.ModelChannels, a.NumHeads, a.NumBlocks, w, a.QKRMSNorm, dev); err != nil {
		return nil, err
	}
	if m.Skl, err = l.swinTorsoAt("input_layer_skl", "blocks_skl", "self_attn", a.ModelChannelsSkl, a.NumHeadsSkl, a.NumBlocks, wc, a.QKRMSNorm, dev); err != nil {
		return nil, err
	}
	if m.Skin, err = l.swinTorsoAt("input_layer_skin", "blocks_skin", "self_attn", a.ModelChannelsSkin, a.NumHeadsSkin, a.NumBlocks, wc, a.QKRMSNorm, dev); err != nil {
		return nil, err
	}
	sub := func(p string, in, out int) *trellisSubdivide {
		b := &trellisSubdivide{Norm1: l.norm(p + ".act_layers.0"), Norm2: l.norm(p + ".out_layers.1"),
			Conv1: l.sparseConv(p + ".out_layers.0"), Conv2: l.sparseConv(p + ".out_layers.3"), Groups: a.NumGroups}
		if in != out {
			b.Skip = l.sparseConv1(p + ".skip_connection")
		}
		return b
	}
	C := a.ModelChannels
	m.Upsample = [2]*trellisSubdivide{sub("upsample.0", C, C/4), sub("upsample.1", C/4, C/8)}
	m.UpsampleSkin = [2]*trellisSubdivide{sub("upsample_skin_net.0", a.ModelChannelsSkin, C/4), sub("upsample_skin_net.1", C/4, C/8)}
	m.Out, m.OutSkin = l.linear("out_layer"), l.linear("out_layer_skin")
	m.OutSkl, m.OutSklSkin = l.linear("out_layer_skl"), l.linear("out_layer_skl_skin")
	m.SkinDec = l.anigenSkinDecoder("skin_decoder", sd.NumHeads, sd.NumBlocks, dev)
	if l.err != nil {
		return nil, fmt.Errorf("anigen slat decoder: %w", l.err)
	}
	m.skinCh = m.SkinDec.K
	m.meshCh = trellisMeshChannels(a.Rep.UseColor)
	if n := m.Out.W.Dim(0); n != m.meshCh {
		return nil, fmt.Errorf("anigen slat decoder: out_layer has %d outputs, want %d", n, m.meshCh)
	}
	if n := m.OutSkin.W.Dim(0); n != 8*m.skinCh {
		return nil, fmt.Errorf("anigen slat decoder: out_layer_skin has %d outputs, want 8 x %d", n, m.skinCh)
	}
	m.sklCh = 6
	if m.confJP {
		m.sklCh = 8
	}
	if a.Rep.UseConfSkin && !a.JPHyperContinuous {
		m.sklCh++
	}
	if n := m.OutSkl.W.Dim(0); n != m.sklCh {
		return nil, fmt.Errorf("anigen slat decoder: out_layer_skl has %d outputs, want %d", n, m.sklCh)
	}
	return m, nil
}

func (l *idolLoader) anigenSkinDecoder(p string, heads, blocks int, dev device.Device) *AniGenSkinDecoder {
	if heads == 0 {
		heads = 4
	}
	d := &AniGenSkinDecoder{InVertex: l.linear(p + ".input_layer_vertex"), InSkin: l.linear(p + ".input_layer_skin"),
		OutVertex: idolFFN{L1: l.linear(p + ".out_layer_vertex.0"), L2: l.linear(p + ".out_layer_vertex.2")},
		OutJoint:  idolFFN{L1: l.linear(p + ".out_layer_skin.0"), L2: l.linear(p + ".out_layer_skin.2")}, dev: dev}
	d.Root = l.host(p + ".root_features")
	if blocks == 0 {
		blocks = 4
	}
	for i := range blocks {
		d.VertexFFN = append(d.VertexFFN, l.ffn(fmt.Sprintf("%s.blocks_vertex.%d", p, i)))
		q := fmt.Sprintf("%s.blocks_skin.%d", p, i)
		d.JointBlocks = append(d.JointBlocks, &anigenJointBlock{FFN: l.ffn(q + ".mlp"),
			Attn: &idolMHA{QKV: l.linear(q + ".attn.to_qkv"), Out: l.linear(q + ".attn.to_out")}})
	}
	if l.err != nil {
		return d
	}
	d.K = len(d.Root)
	C := d.InVertex.W.Dim(0)
	d.c, l.err = newIdolCommon(C, heads, dev)
	return d
}

// AniGenDecoded is the decoder's network output for one object.
type AniGenDecoded struct {
	Fine  *TrellisGrid   // the mesh cubes: the shape grid subdivided twice
	Feats *tensor.Tensor // (64N, mesh + 8K): out_layer ‖ out_layer_skin
	Skl   *tensor.Tensor // (Nskl, skeleton + K): out_layer_skl ‖ out_layer_skl_skin
}

// Forward runs the networks on the SLat x (N, latent + vertskin latent) on
// the shape voxels g and xSkl (Nskl, latent_skl) on the skeleton voxels
// gSkl (both de-normalised, as sample_slat returns them).
func (m *AniGenSLatDecoder) Forward(g, gSkl *TrellisGrid, x, xSkl *tensor.Tensor) (*AniGenDecoded, error) {
	a := m.Args
	if x.Rank() != 2 || x.Dim(0) != g.N() || x.Dim(1) != a.LatentChannels+a.LatentChannelsVertSkin {
		return nil, fmt.Errorf("anigen slat decoder: input %v, want (%d, %d)", x.Shape(), g.N(), a.LatentChannels+a.LatentChannelsVertSkin)
	}
	if xSkl.Rank() != 2 || xSkl.Dim(0) != gSkl.N() || xSkl.Dim(1) != a.LatentChannelsSkl {
		return nil, fmt.Errorf("anigen slat decoder: skeleton input %v, want (%d, %d)", xSkl.Shape(), gSkl.N(), a.LatentChannelsSkl)
	}
	o := &iop{}
	h := m.Shape.forward(o, g, o.narrow(x, 1, 0, a.LatentChannels))
	hs := m.Skin.forward(o, g, o.narrow(x, 1, a.LatentChannels, a.LatentChannelsVertSkin))
	hk := m.Skl.forward(o, gSkl, xSkl)
	skl := o.cat(1, o.lin(m.OutSkl, hk), o.lin(m.OutSklSkin, hk))
	g1s, g2s := g, g
	for _, b := range m.UpsampleSkin {
		hs, g1s = b.forward(o, g1s, hs)
	}
	for _, b := range m.Upsample {
		h, g2s = b.forward(o, g2s, h)
	}
	feats := o.cat(1, o.lin(m.Out, h), o.lin(m.OutSkin, hs))
	if o.err != nil {
		return nil, o.err
	}
	return &AniGenDecoded{Fine: g2s, Feats: feats, Skl: skl}, nil
}

// AniGenMesh is AniGenMeshExtractResult: the FlexiCubes mesh (in [-0.5,
// 0.5]³, z up) with its colours (V × 6: RGB and a normal map, sigmoid) and
// its interpolated skinning features (V × K).
type AniGenMesh struct {
	Vertices  []float32
	Faces     []int32
	Colors    []float32
	SkinFeats []float32
	K         int
}

// NumVertices is the vertex count.
func (m *AniGenMesh) NumVertices() int { return len(m.Vertices) / 3 }

// MeshResolution is the FlexiCubes grid: 4 × the latent's.
func (m *AniGenSLatDecoder) MeshResolution() int { return 4 * m.Args.Resolution }

// Mesh is to_representation on Forward's output.
func (m *AniGenSLatDecoder) Mesh(d *AniGenDecoded) (*AniGenMesh, error) {
	f, err := anigenHost(d.Feats)
	if err != nil {
		return nil, err
	}
	return AniGenFeaturesToMesh(d.Fine.Coords, f, m.MeshResolution(), m.skinCh, m.Args.Rep.UseColor)
}

// AniGenFeaturesToMesh is AniGenSparseFeatures2Mesh (FlexiCubes, the
// vertex skin features read through FlexiCubes' colour interpolation) on
// the cube features feats (N × (53 [+ 48 colour] + 8K)).
func AniGenFeaturesToMesh(coords [][3]int32, feats []float32, res, K int, color bool) (*AniGenMesh, error) {
	base := trellisMeshChannels(color)
	attrs := []flexiAttr{{Off: base, Width: K}}
	if color {
		attrs = append(attrs, flexiAttr{Off: 53, Width: 6, Pre: true})
	}
	v, f, c, err := flexiMesh(coords, feats, base+8*K, res, attrs)
	if err != nil {
		return nil, err
	}
	m := &AniGenMesh{Vertices: v, Faces: f, K: K}
	V := len(v) / 3
	X := K
	if color {
		X += 6
		m.Colors = make([]float32, 0, 6*V)
	}
	m.SkinFeats = make([]float32, 0, K*V)
	for i := range V {
		m.SkinFeats = append(m.SkinFeats, c[i*X:i*X+K]...)
		if color {
			m.Colors = append(m.Colors, c[i*X+K:i*X+X]...)
		}
	}
	return m, nil
}

func anigenHost(t *tensor.Tensor) ([]float32, error) {
	h, err := t.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if h.DType() != dtype.F32 {
		if h, err = ops.Cast(h, dtype.F32); err != nil {
			return nil, err
		}
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	return tensor.MustSlice[float32](h), nil
}

// AniGenSkeleton is AniGenSklFeatures2Skeleton's output (defined on the
// voxel centres) plus the grouping: per voxel the joint and parent votes,
// their confidences (sigmoid), the skinning features; then the grouped
// joints, their parents (−1: root) and per-joint skinning features.
type AniGenSkeleton struct {
	Positions, Joints, Parents []float32 // N × 3
	ConfJ, ConfP               []float32 // N (nil without confidences)
	SkinFeats                  []float32 // N × K
	K                          int

	JointsGrouped  []float32 // M × 3
	ParentsGrouped []int32   // M
	JointSkin      []float32 // M × K: skeleton_grouping's skin_feats_joints
}

// NumJoints is the grouped joint count.
func (s *AniGenSkeleton) NumJoints() int { return len(s.ParentsGrouped) }

// Skeleton is to_representation_skl plus skeleton_grouping on Forward's
// output for the skeleton voxels gSkl.
func (m *AniGenSLatDecoder) Skeleton(gSkl *TrellisGrid, d *AniGenDecoded) (*AniGenSkeleton, error) {
	f, err := anigenHost(d.Skl)
	if err != nil {
		return nil, err
	}
	s, err := AniGenFeaturesToSkeleton(gSkl.Coords, f, m.Args.Resolution, m.skinCh, m.confJP, m.Args.JPResidualFields)
	if err != nil {
		return nil, err
	}
	s.Group()
	return s, nil
}

// AniGenFeaturesToSkeleton is AniGenSklFeatures2Skeleton (defined on
// centres, jp_hyper_continuous) on the per-voxel features feats (N × (6
// [+ 2 confidences] + K)) of the voxels coords at resolution res.
func AniGenFeaturesToSkeleton(coords [][3]int32, feats []float32, res, K int, conf, residual bool) (*AniGenSkeleton, error) {
	W := 6 + K
	if conf {
		W += 2
	}
	N := len(coords)
	if len(feats) != N*W {
		return nil, fmt.Errorf("anigen skeleton: %d values for %d voxels × %d", len(feats), N, W)
	}
	s := &AniGenSkeleton{K: K, Positions: make([]float32, 3*N), Joints: make([]float32, 3*N), Parents: make([]float32, 3*N),
		SkinFeats: make([]float32, K*N)}
	if conf {
		s.ConfJ, s.ConfP = make([]float32, N), make([]float32, N)
	}
	for i, c := range coords {
		r := feats[i*W : (i+1)*W]
		for k := range 3 {
			p := (float32(c[k])+0.5)/float32(res) - 0.5
			s.Positions[3*i+k] = p
			s.Joints[3*i+k], s.Parents[3*i+k] = r[k], r[3+k]
			if residual {
				s.Joints[3*i+k] += p
				s.Parents[3*i+k] += p
			}
		}
		o := 6
		if conf {
			s.ConfJ[i], s.ConfP[i] = sigmoid32(r[6]), sigmoid32(r[7])
			o = 8
		}
		copy(s.SkinFeats[i*K:(i+1)*K], r[o:o+K])
	}
	return s, nil
}

// Group is skeleton_grouping: mean_shift_grouping of the votes, then each
// voxel's skinning features averaged into its nearest grouped joint,
// weighted by sigmoid(conf_skin) (conf_skin is the already-sigmoided joint
// confidence under jp_hyper_continuous, so this applies a second sigmoid,
// as AniGen does).
func (s *AniGenSkeleton) Group() {
	s.JointsGrouped, s.ParentsGrouped = AniGenMeanShiftGroup(s.Joints, s.Parents, s.ConfJ, s.ConfP)
	M, K := len(s.ParentsGrouped), s.K
	N := len(s.Positions) / 3
	sum := make([]float32, M*K)
	wsum := make([]float32, M)
	for i := range N {
		j := anigenNearest(s.Positions[3*i:3*i+3], s.JointsGrouped)
		w := float32(1)
		if s.ConfJ != nil {
			w = sigmoid32(s.ConfJ[i])
		}
		for k := range K {
			sum[j*K+k] += s.SkinFeats[i*K+k] * w
		}
		wsum[j] += w
	}
	for j := range M {
		d := max(wsum[j], 1e-6)
		for k := range K {
			sum[j*K+k] /= d
		}
	}
	s.JointSkin = sum
}

// anigenNearest is knn_points(K=1): the index of the point of pts (M × 3)
// nearest p (squared distance; the first on ties).
func anigenNearest(p, pts []float32) int {
	best, bi := float32(math.Inf(1)), 0
	for j := 0; 3*j < len(pts); j++ {
		dx, dy, dz := p[0]-pts[3*j], p[1]-pts[3*j+1], p[2]-pts[3*j+2]
		if d := dx*dx + dy*dy + dz*dz; d < best {
			best, bi = d, j
		}
	}
	return bi
}

// AniGenMeanShiftGroup is mean_shift_grouping (conf_threshold 0.5,
// bandwidth 0.01, cluster_size_threshold 5): the votes whose joint and
// parent confidences both reach 0.5 are shifted (≤ 30 iterations, a
// Gaussian kernel over each point's first 32 other neighbours within the
// bandwidth in index order, as pytorch3d's ball_query lists them, weighted
// by the joint confidence) until they move < bandwidth / 10, merged in
// order into clusters of radius bandwidth / 2, and each cluster of at least
// 5 votes (all of them when none is) becomes a joint: the
// confidence-weighted mean of its joint votes, its parent the grouped joint
// nearest the weighted mean of its parent votes (−1 when that is itself).
// conf nil means confidence 1.
func AniGenMeanShiftGroup(joints, parents, confJ, confP []float32) ([]float32, []int32) {
	const confThreshold, bandwidth, sizeThreshold = 0.5, 1.0 / 100, 5
	n := len(joints) / 3
	c := func(v []float32, i int) float32 {
		if v == nil {
			return 1
		}
		return v[i]
	}
	var keep []int
	for i := range n {
		if c(confJ, i) >= confThreshold && c(confP, i) >= confThreshold {
			keep = append(keep, i)
		}
	}
	if len(keep) == 0 {
		return make([]float32, 3), []int32{0}
	}
	N := len(keep)
	J, P := make([]float32, 3*N), make([]float32, 3*N)
	CJ, CP := make([]float32, N), make([]float32, N)
	for a, i := range keep {
		copy(J[3*a:3*a+3], joints[3*i:3*i+3])
		copy(P[3*a:3*a+3], parents[3*i:3*i+3])
		CJ[a], CP[a] = c(confJ, i), c(confP, i)
	}
	bw := float32(math.Max(bandwidth, 1e-4))
	tol := bw * 0.1
	r2 := bw * bw
	inv2s := 0.5 / (bw * bw)
	shifted := append([]float32(nil), J...)
	next := make([]float32, 3*N)
	for range 30 {
		var maxShift float32
		for i := range N {
			// ball_query(K = 33) then [:, 1:]: the first hit is dropped
			// (itself unless a lower index lies within the radius).
			var ws, sx, sy, sz float32
			hits := 0
			for j := range N {
				if hits == 33 {
					break
				}
				dx, dy, dz := shifted[3*i]-shifted[3*j], shifted[3*i+1]-shifted[3*j+1], shifted[3*i+2]-shifted[3*j+2]
				d2 := dx*dx + dy*dy + dz*dz
				if d2 >= r2 {
					continue
				}
				hits++
				if hits == 1 {
					continue
				}
				w := CJ[j] * float32(math.Exp(float64(-d2*inv2s)))
				ws += w
				sx += shifted[3*j] * w
				sy += shifted[3*j+1] * w
				sz += shifted[3*j+2] * w
			}
			u := shifted[3*i : 3*i+3]
			if ws > 0 {
				d := ws + 1e-8
				u = []float32{sx / d, sy / d, sz / d}
			}
			dx, dy, dz := u[0]-shifted[3*i], u[1]-shifted[3*i+1], u[2]-shifted[3*i+2]
			maxShift = max(maxShift, float32(math.Sqrt(float64(dx*dx+dy*dy+dz*dz))))
			copy(next[3*i:3*i+3], u)
		}
		shifted, next = next, shifted
		if maxShift <= tol {
			break
		}
	}
	// Merge: every point within bw / 2 of an unassigned point joins its
	// (new) cluster, overwriting earlier assignments as AniGen's loop does.
	cl := make([]int, N)
	for i := range cl {
		cl[i] = -1
	}
	mr := float64(bw * 0.5)
	M := 0
	for i := range N {
		if cl[i] >= 0 {
			continue
		}
		for j := range N {
			dx, dy, dz := shifted[3*j]-shifted[3*i], shifted[3*j+1]-shifted[3*i+1], shifted[3*j+2]-shifted[3*i+2]
			if math.Sqrt(float64(dx*dx+dy*dy+dz*dz)) <= mr {
				cl[j] = M
			}
		}
		M++
	}
	size := make([]int, M)
	for _, k := range cl {
		size[k]++
	}
	keepC := make([]bool, M)
	anyKept := false
	for k := range M {
		keepC[k] = size[k] >= sizeThreshold
		anyKept = anyKept || keepC[k]
	}
	if !anyKept {
		for k := range keepC {
			keepC[k] = true
		}
	}
	gj, gp := make([]float32, 3*M), make([]float32, 3*M)
	sj, sp := make([]float32, M), make([]float32, M)
	for i, k := range cl {
		for d := range 3 {
			gj[3*k+d] += J[3*i+d] * CJ[i]
			gp[3*k+d] += P[3*i+d] * CP[i]
		}
		sj[k] += CJ[i]
		sp[k] += CP[i]
	}
	var outJ, outP []float32
	for k := range M {
		if !keepC[k] {
			continue
		}
		for d := range 3 {
			outJ = append(outJ, gj[3*k+d]/(sj[k]+1e-8))
			outP = append(outP, gp[3*k+d]/(sp[k]+1e-8))
		}
	}
	if len(outJ) == 0 {
		return make([]float32, 3), []int32{0}
	}
	par := make([]int32, len(outJ)/3)
	for i := range par {
		j := anigenNearest(outP[3*i:3*i+3], outJ)
		if j == i {
			j = -1
		}
		par[i] = int32(j)
	}
	return outJ, par
}

// SkinWeights is skinweight_forward: the decoder's skin weights (V × M,
// rows summing to 1) of the mesh's vertices for the grouped joints.
func (m *AniGenSLatDecoder) SkinWeights(mesh *AniGenMesh, s *AniGenSkeleton) ([]float32, error) {
	return m.SkinDec.Weights(mesh.SkinFeats, s.JointSkin, s.ParentsGrouped)
}

// Weights is TreeTransformerSkinDecoder.forward for one object: vertex
// features vf (V × K), joint features jf (M × K), parents (−1: root).
func (d *AniGenSkinDecoder) Weights(vf, jf []float32, parents []int32) ([]float32, error) {
	K := d.K
	V, M := len(vf)/K, len(jf)/K
	if V == 0 || M == 0 || len(parents) != M {
		return nil, fmt.Errorf("anigen skin decoder: %d vertices, %d joints, %d parents", V, M, len(parents))
	}
	// h_j = [h_j, h_j[parents]] with the root's parent the learned root feature.
	jp := make([]float32, 0, 2*K*M)
	for i := range M {
		jp = append(jp, jf[i*K:(i+1)*K]...)
		if p := parents[i]; p >= 0 && int(p) < M {
			jp = append(jp, jf[int(p)*K:int(p+1)*K]...)
		} else {
			jp = append(jp, d.Root...)
		}
	}
	o := &iop{}
	hv := o.lin(d.InVertex, o.do(func() (*tensor.Tensor, error) { return tensor.New(vf, []int{V, K}, d.dev) }))
	hj := o.lin(d.InSkin, o.do(func() (*tensor.Tensor, error) { return tensor.New(jp, []int{1, M, 2 * K}, d.dev) }))
	c := d.c
	for i := range d.VertexFFN {
		hv = d.VertexFFN[i].forward(o, hv)
		b := d.JointBlocks[i]
		hj = o.add(hj, b.Attn.forward(o, c, c.norm(o, idolNorm{}, hj), nil))
		hj = o.add(hj, b.FFN.forward(o, c.norm(o, idolNorm{}, hj)))
	}
	hv = d.OutVertex.forward(o, hv)
	hj = o.reshape(d.OutJoint.forward(o, hj), M, c.C)
	C := c.C
	feat := o.narrow(hv, 1, 0, C)
	temp := o.narrow(hv, 1, C, 1)
	// inv_temp = ELU(t) + 1 + 1 (on the host: V values)
	tv := o.toHost(temp)
	if o.err != nil {
		return nil, o.err
	}
	it := make([]float32, len(tv))
	for i, x := range tv {
		if x > 0 {
			it[i] = x + 2
		} else {
			it[i] = float32(math.Expm1(float64(x))) + 2
		}
	}
	temp = o.do(func() (*tensor.Tensor, error) { return tensor.New(it, []int{V, 1}, d.dev) })
	logits := o.mul(o.matmul(o.do(func() (*tensor.Tensor, error) { return feat.Contiguous() }), o.perm(hj, 1, 0)), temp)
	w := o.do(func() (*tensor.Tensor, error) { return ops.Softmax(logits, 1) })
	if o.err != nil {
		return nil, o.err
	}
	return anigenHost(w)
}

package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The networks behind TVDetector: the ResNet-50 FPN backbone, Faster /
// Mask R-CNN's RPN and RoI heads, RetinaNet's and FCOS's dense heads.

// --- backbone -----------------------------------------------------------------

// tvFPNBackbone is BackboneWithFPN: a ResNet body, the FPN's lateral 1 x 1
// (inner) and output 3 x 3 (layer) convolutions over the returned stages,
// nearest 2x top-down merging, and LastLevelMaxPool (a stride-2 subsample
// of the last level) or LastLevelP6P7 (P6 from P5 when the widths match,
// else from C5; P7 from ReLU(P6)).
type tvFPNBackbone struct {
	Body         tvFPNBody
	Inner, Layer []*tvConv
	P6, P7       *tvConv
	UseP5        bool
}

// tvFPNBody is the network under an FPN: its stage outputs, finest first;
// the FPN takes the last len(Inner) of them.
type tvFPNBody interface {
	stages(o *iop, x *tensor.Tensor) []*tensor.Tensor
}

// tvMBFPNBody is _mobilenet_extractor's body (fpn=True): MobileNet v3's
// features returning the stage outputs: the stem, each strided bneck (C1
// .. Cn-1) and the last conv.
type tvMBFPNBody struct {
	Net *tvMBNet
	Idx []int // feature indices of the stages
}

func (b *tvMBFPNBody) stages(o *iop, x *tensor.Tensor) []*tensor.Tensor {
	return b.Net.taps(o, x, b.Idx...)
}

func (l *tvLoader) mbFPNBody(p, arch string) *tvMBFPNBody {
	b := &tvMBFPNBody{Net: l.mobileNetV3Features(p, arch, false, l.bnEps()), Idx: []int{0}}
	for i, bn := range tvMBV3Table(arch) {
		if bn.Stride > 1 {
			b.Idx = append(b.Idx, i+1)
		}
	}
	b.Idx = append(b.Idx, len(tvMBV3Table(arch))+1)
	return b
}

// convNA reads a Conv2dNormActivation at p (p.0 the conv, p.1 a BatchNorm
// when present) or, in older checkpoints, a bare conv at p.
func (l *tvLoader) convNA(p string, stride, pad int) *tvConv {
	if l.has(p + ".0.weight") {
		bn := ""
		if l.has(p + ".1.running_mean") {
			bn = p + ".1"
		}
		return l.conv(p+".0", bn, stride, pad, 1e-5)
	}
	return l.conv(p, "", stride, pad, 0)
}

func (l *tvLoader) fpnBackbone(p string) *tvFPNBackbone {
	b := &tvFPNBackbone{}
	maxLevels := 4
	if l.has(p + "body.conv1.weight") {
		b.Body = l.resnet(p+"body.", [3]bool{})
	} else {
		mb := l.mbFPNBody(p+"body.", "mobilenet_v3_large")
		b.Body, maxLevels = mb, len(mb.Idx)
	}
	n := l.count(p + "fpn.inner_blocks.")
	if n == 0 || n > maxLevels {
		l.fail("%d FPN levels under %sfpn.inner_blocks", n, p)
		return b
	}
	for i := range n {
		b.Inner = append(b.Inner, l.convNA(fmt.Sprintf("%sfpn.inner_blocks.%d", p, i), 1, 0))
		b.Layer = append(b.Layer, l.convNA(fmt.Sprintf("%sfpn.layer_blocks.%d", p, i), 1, 1))
	}
	if l.has(p + "fpn.extra_blocks.p6.weight") {
		b.P6 = l.conv(p+"fpn.extra_blocks.p6", "", 2, 1, 0)
		b.P7 = l.conv(p+"fpn.extra_blocks.p7", "", 2, 1, 0)
		if b.P6 != nil {
			b.UseP5 = b.P6.W.Dim(0) == b.P6.W.Dim(1)
		}
	}
	return b
}

// forward returns the pyramid, finest first: P2..P5 + pool (R-CNN) or
// P3..P7 (RetinaNet, FCOS).
func (b *tvFPNBackbone) forward(o *iop, x *tensor.Tensor) []*tensor.Tensor {
	cs := b.Body.stages(o, x)
	if o.err != nil {
		return nil
	}
	n := len(b.Inner)
	cs = cs[len(cs)-n:]
	res := make([]*tensor.Tensor, n)
	last := b.Inner[n-1].forward(o, cs[n-1])
	res[n-1] = b.Layer[n-1].forward(o, last)
	for i := n - 2; i >= 0; i-- {
		lat := b.Inner[i].forward(o, cs[i])
		if o.err != nil {
			return nil
		}
		sh, sw := lat.Dim(2)/last.Dim(2), lat.Dim(3)/last.Dim(3)
		if sh*last.Dim(2) != lat.Dim(2) || sw*last.Dim(3) != lat.Dim(3) {
			o.err = fmt.Errorf("torchvision FPN: %v does not upsample to %v by an integer factor", last.Shape(), lat.Shape())
			return nil
		}
		up := o.do(func() (*tensor.Tensor, error) { return ops.UpsampleNearest(last, [2]int{sh, sw}) })
		last = o.add(lat, up)
		res[i] = b.Layer[i].forward(o, last)
	}
	if b.P6 == nil {
		p := res[n-1]
		return append(res, o.do(func() (*tensor.Tensor, error) {
			return ops.MaxPool2d(p, [2]int{1, 1}, [2]int{2, 2}, [2]int{0, 0})
		}))
	}
	src := cs[n-1]
	if b.UseP5 {
		src = res[n-1]
	}
	p6 := b.P6.forward(o, src)
	p7 := b.P7.forward(o, o.un(ops.Relu, p6))
	return append(res, p6, p7)
}

// --- Faster / Mask R-CNN ----------------------------------------------------------

type tvRCNN struct {
	Backbone *tvFPNBackbone
	// RPN
	RPNConvs       []*tvConv
	RPNCls, RPNBox *tvConv
	// box head: TwoMLPHead (FCs) or FastRCNNConvFCHead (Convs, then FCs)
	BoxConvs []*tvConv
	BoxFCs   []*nn.Linear
	Cls, Reg *nn.Linear
	// mask head (Mask R-CNN)
	MaskConvs []*tvConv
	MaskUp    *tensor.Tensor // ConvTranspose2d 2 x 2 / 2 weight (in, out, 2, 2)
	MaskUpB   *tensor.Tensor
	MaskOut   *tvConv
	// keypoint head (Keypoint R-CNN): 3 x 3 convs + ReLU, then
	// kps_score_lowres (ConvTranspose2d 4 x 4 / 2, padding 1)
	KpConvs   []*tvConv
	KpUp, KpB *tensor.Tensor
	// RPN settings: pre / post NMS top-n per image, the objectness score
	// threshold, and the anchor sizes of every level (nil: one size per
	// level, 32 .. 512).
	PreNMS, PostNMS int
	RPNScore        float32
	AnchorSizes     []float32
}

func (l *tvLoader) rcnn() *tvRCNN {
	m := &tvRCNN{Backbone: l.fpnBackbone("backbone.")}
	if l.has("rpn.head.conv.weight") {
		m.RPNConvs = []*tvConv{l.conv("rpn.head.conv", "", 1, 1, 0)}
	} else {
		for _, i := range l.indices("rpn.head.conv.") {
			m.RPNConvs = append(m.RPNConvs, l.conv(fmt.Sprintf("rpn.head.conv.%d.0", i), "", 1, 1, 0))
		}
	}
	m.RPNCls = l.conv("rpn.head.cls_logits", "", 1, 0, 0)
	m.RPNBox = l.conv("rpn.head.bbox_pred", "", 1, 0, 0)
	const bh = "roi_heads.box_head."
	if l.has(bh + "fc6.weight") {
		m.BoxFCs = []*nn.Linear{l.linear(bh + "fc6"), l.linear(bh + "fc7")}
	} else {
		for _, i := range l.indices(bh) {
			p := fmt.Sprintf("%s%d", bh, i)
			switch {
			case l.has(p + ".0.weight"):
				m.BoxConvs = append(m.BoxConvs, l.convNA(p, 1, 1))
			case l.has(p + ".weight"):
				m.BoxFCs = append(m.BoxFCs, l.linear(p))
			}
		}
	}
	m.Cls = l.linear("roi_heads.box_predictor.cls_score")
	m.Reg = l.linear("roi_heads.box_predictor.bbox_pred")
	if l.has("roi_heads.mask_predictor.conv5_mask.weight") {
		const mh = "roi_heads.mask_head."
		if l.has(mh + "mask_fcn1.weight") {
			for i := 1; l.has(fmt.Sprintf("%smask_fcn%d.weight", mh, i)); i++ {
				m.MaskConvs = append(m.MaskConvs, l.conv(fmt.Sprintf("%smask_fcn%d", mh, i), "", 1, 1, 0))
			}
		} else {
			for _, i := range l.indices(mh) {
				m.MaskConvs = append(m.MaskConvs, l.convNA(fmt.Sprintf("%s%d", mh, i), 1, 1))
			}
		}
		m.MaskUp = l.param("roi_heads.mask_predictor.conv5_mask.weight")
		m.MaskUpB = l.param("roi_heads.mask_predictor.conv5_mask.bias")
		m.MaskOut = l.conv("roi_heads.mask_predictor.mask_fcn_logits", "", 1, 0, 0)
	}
	if l.has("roi_heads.keypoint_predictor.kps_score_lowres.weight") {
		for _, i := range l.indices("roi_heads.keypoint_head.") {
			m.KpConvs = append(m.KpConvs, l.conv(fmt.Sprintf("roi_heads.keypoint_head.%d", i), "", 1, 1, 0))
		}
		m.KpUp = l.param("roi_heads.keypoint_predictor.kps_score_lowres.weight")
		m.KpB = l.param("roi_heads.keypoint_predictor.kps_score_lowres.bias")
	}
	m.PreNMS, m.PostNMS = 1000, 1000
	return m
}

// torchvision's R-CNN defaults (eval).
const (
	tvRPNNMS      = 0.7
	tvRPNMinSize  = 1e-3
	tvBoxScore    = 0.05
	tvBoxNMS      = 0.5
	tvBoxDets     = 100
	tvBoxMinSize  = 1e-2
	tvRoISampling = 2
	tvBoxPool     = 7
	tvMaskPool    = 14
)

// tvRCNNAnchors are _default_anchorgen: sizes 32 .. 512, one per level,
// ratios 0.5, 1, 2.
func tvRCNNAnchors(levels int) (sizes, ratios [][]float32) {
	for i := range levels {
		sizes = append(sizes, []float32{float32(int(32) << i)})
		ratios = append(ratios, []float32{0.5, 1, 2})
	}
	return
}

func (m *tvRCNN) detect(o *iop, x *tensor.Tensor, sizes [][2]int) [][]tvRawDet {
	feats := m.Backbone.forward(o, x)
	if o.err != nil {
		return nil
	}
	N, ph, pw := x.Dim(0), x.Dim(2), x.Dim(3)
	proposals := m.rpn(o, feats, N, ph, pw, sizes)
	if o.err != nil {
		return nil
	}
	// RoI heads on P2..P5 ("0".."3"; not "pool").
	maps := feats[:len(feats)-1]
	maxH := 0
	for _, s := range sizes {
		maxH = max(maxH, s[0])
	}
	scales := make([]float32, len(maps))
	for i, f := range maps {
		scales[i] = ops.FeatureLevel(f.Dim(2), maxH)
	}
	var all []float32
	var batch []int
	for i, p := range proposals {
		all = append(all, p...)
		for range len(p) / 4 {
			batch = append(batch, i)
		}
	}
	out := make([][]tvRawDet, N)
	if len(batch) == 0 {
		return out
	}
	pooled := o.do(func() (*tensor.Tensor, error) {
		return ops.MultiScaleRoIAlign(maps, scales, all, batch, tvBoxPool, tvRoISampling)
	})
	h := pooled
	for _, c := range m.BoxConvs {
		h = o.un(ops.Relu, c.forward(o, h))
	}
	h = tvFlat(o, h)
	for _, fc := range m.BoxFCs {
		h = o.un(ops.Relu, o.lin(fc, h))
	}
	logits := o.toHost(o.lin(m.Cls, h))
	reg := o.toHost(o.lin(m.Reg, h))
	if o.err != nil {
		return nil
	}
	K := m.Cls.W.Dim(0)
	coder := ops.NewBoxCoder(10, 10, 5, 5)
	start := 0
	var detBoxes []float32
	var detBatch []int
	for i, p := range proposals {
		n := len(p) / 4
		boxes := coder.Decode(reg[4*K*start:4*K*(start+n)], p)
		ops.ClipBoxes(boxes, sizes[i][0], sizes[i][1])
		var cb, cs []float32
		var cl []int
		for r := range n {
			sm := tvSoftmax(logits[(start+r)*K : (start+r+1)*K])
			for c := 1; c < K; c++ {
				if sm[c] > tvBoxScore {
					cb = append(cb, boxes[4*(r*K+c):4*(r*K+c)+4]...)
					cs = append(cs, sm[c])
					cl = append(cl, c)
				}
			}
		}
		keep := ops.RemoveSmallBoxes(cb, tvBoxMinSize)
		cb, cs, cl = tvGather4(cb, keep), tvGatherF(cs, keep), tvGatherI(cl, keep)
		keep = ops.BatchedNMS(cb, cs, cl, tvBoxNMS)
		keep = keep[:min(tvBoxDets, len(keep))]
		for _, j := range keep {
			out[i] = append(out[i], tvRawDet{Box: [4]float32(cb[4*j : 4*j+4]), Label: cl[j], Score: cs[j]})
			detBoxes = append(detBoxes, cb[4*j:4*j+4]...)
			detBatch = append(detBatch, i)
		}
		start += n
	}
	if m.MaskOut != nil && len(detBatch) > 0 {
		m.masks(o, maps, scales, detBoxes, detBatch, out)
	}
	if m.KpUp != nil && len(detBatch) > 0 {
		m.keypoints(o, maps, scales, detBoxes, detBatch, out)
	}
	return out
}

// keypoints is the keypoint branch: RoI Align 14 x 14 on the detections,
// the head's 3 x 3 convs + ReLU, kps_score_lowres and a 2x bilinear
// upsample to heatmaps, then heatmaps_to_keypoints per detection.
func (m *tvRCNN) keypoints(o *iop, maps []*tensor.Tensor, scales []float32, boxes []float32, batch []int, out [][]tvRawDet) {
	h := o.do(func() (*tensor.Tensor, error) {
		return ops.MultiScaleRoIAlign(maps, scales, boxes, batch, tvMaskPool, tvRoISampling)
	})
	for _, c := range m.KpConvs {
		h = o.un(ops.Relu, c.forward(o, h))
	}
	h = o.do(func() (*tensor.Tensor, error) {
		return ops.ConvTranspose2d(h, m.KpUp, m.KpB, ops.ConvTranspose2dOpts{Stride: [2]int{2, 2}, Padding: [2]int{1, 1}})
	})
	if o.err != nil {
		return
	}
	h = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(h, 2*h.Dim(2), 2*h.Dim(3), false) })
	if o.err != nil {
		return
	}
	K, M := h.Dim(1), h.Dim(2)
	hm := o.toHost(h)
	if o.err != nil {
		return
	}
	k := 0
	for i := range out {
		for j := range out[i] {
			out[i][j].Keypoints, out[i][j].KpScores = tvHeatmapsToKeypoints(hm[k*K*M*M:(k+1)*K*M*M], K, M, out[i][j].Box)
			k++
		}
	}
}

// tvHeatmapsToKeypoints is heatmaps_to_keypoints for one RoI: each of the
// K M x M maps resized bicubically (torch's, align_corners false) to the
// box's ceil(w) x ceil(h), its first maximum mapped back into the box.
// Returns (x, y, 1) per keypoint and the map's value there.
func tvHeatmapsToKeypoints(maps []float32, K, M int, roi [4]float32) ([][3]float32, []float32) {
	w, h := max(roi[2]-roi[0], 1), max(roi[3]-roi[1], 1)
	wc, hc := int(math.Ceil(float64(w))), int(math.Ceil(float64(h)))
	wCorr, hCorr := w/float32(wc), h/float32(hc)
	xs, ys := tvCubicTaps(M, wc), tvCubicTaps(M, hc)
	kps, scores := make([][3]float32, K), make([]float32, K)
	for k := range K {
		src := maps[k*M*M : (k+1)*M*M]
		best, bx, by := float32(0), 0, 0
		first := true
		for y := range hc {
			ty := ys[y]
			for x := range wc {
				tx := xs[x]
				// Height outer, width inner, as torch's separable
				// interpolate: Σ_j wy_j · Σ_i wx_i · src.
				var v float32
				for j := range 4 {
					r := src[ty.idx[j]*M:]
					t := r[tx.idx[0]] * tx.w[0]
					for i := 1; i < 4; i++ {
						t += r[tx.idx[i]] * tx.w[i]
					}
					if j == 0 {
						v = t * ty.w[0]
					} else {
						v += t * ty.w[j]
					}
				}
				if first || v > best {
					best, bx, by, first = v, x, y, false
				}
			}
		}
		kps[k] = [3]float32{(float32(bx)+0.5)*wCorr + roi[0], (float32(by)+0.5)*hCorr + roi[1], 1}
		scores[k] = best
	}
	return kps, scores
}

type tvCubicTap struct {
	idx [4]int
	w   [4]float32
}

// tvCubicTaps are torch's bicubic taps (A = −0.75, align_corners false)
// for resizing in to out samples in F32: src = in/out · (dst + 0.5) −
// 0.5, guard_index_and_lambda, the four indices clamped to the edges.
func tvCubicTaps(in, out int) []tvCubicTap {
	scale := float32(in) / float32(out)
	conv1 := func(x float32) float32 { const A = -0.75; return ((A+2)*x-(A+3))*x*x + 1 }
	conv2 := func(x float32) float32 { const A = -0.75; return ((A*x-5*A)*x+8*A)*x - 4*A }
	t := make([]tvCubicTap, out)
	for i := range t {
		real := scale*(float32(i)+0.5) - 0.5
		idx := min(int(math.Floor(float64(real))), in-1)
		lam := min(max(real-float32(idx), 0), 1)
		t[i].w = [4]float32{conv2(lam + 1), conv1(lam), conv1(1 - lam), conv2(1 - lam + 1)}
		for j := range 4 {
			t[i].idx[j] = max(min(idx-1+j, in-1), 0)
		}
	}
	return t
}

// rpn is RegionProposalNetwork in eval: the head on every level, anchors,
// decoded proposals; per image the pre_nms_top_n best per level, sigmoid,
// clipped, small and low boxes dropped, NMS per level, post_nms_top_n.
func (m *tvRCNN) rpn(o *iop, feats []*tensor.Tensor, N, ph, pw int, sizes [][2]int) [][]float32 {
	asz, art := tvRCNNAnchors(len(feats))
	if m.AnchorSizes != nil {
		asz, art = nil, nil
		for range feats {
			asz = append(asz, m.AnchorSizes)
			art = append(art, []float32{0.5, 1, 2})
		}
	}
	anchors, err := tvAnchors(feats, asz, art, ph, pw)
	if err != nil {
		o.err = err
		return nil
	}
	A := len(asz[0]) * len(art[0])
	obj := make([][]float32, len(feats)) // host (N, A, H, W)
	del := make([][]float32, len(feats)) // host (N, 4A, H, W)
	for l, f := range feats {
		t := f
		for _, c := range m.RPNConvs {
			t = o.un(ops.Relu, c.forward(o, t))
		}
		obj[l] = o.toHost(m.RPNCls.forward(o, t))
		del[l] = o.toHost(m.RPNBox.forward(o, t))
	}
	if o.err != nil {
		return nil
	}
	coder := ops.NewBoxCoder(1, 1, 1, 1)
	out := make([][]float32, N)
	for n := range N {
		var boxes, scores []float32
		var levels []int
		for l, f := range feats {
			H, W := f.Dim(2), f.Dim(3)
			ob := tvHeadRows(obj[l], n, A, 1, H, W)
			// bbox_pred is (N, A·4, H, W) viewed (N, A, 4, H, W).
			dl := tvHeadRows(del[l], n, A, 4, H, W)
			idx := make([]int, len(ob))
			for i := range idx {
				idx[i] = i
			}
			top := tvTopK(ob, idx, m.PreNMS)
			b := coder.Decode(tvGather4(dl, top), tvGather4(anchors[l], top))
			for _, i := range top {
				scores = append(scores, tvSigmoid(ob[i]))
				levels = append(levels, l)
			}
			boxes = append(boxes, b...)
		}
		ops.ClipBoxes(boxes, sizes[n][0], sizes[n][1])
		keep := ops.RemoveSmallBoxes(boxes, tvRPNMinSize)
		var k2 []int
		for _, i := range keep {
			if scores[i] >= m.RPNScore {
				k2 = append(k2, i)
			}
		}
		boxes, scores, levels = tvGather4(boxes, k2), tvGatherF(scores, k2), tvGatherI(levels, k2)
		keep = ops.BatchedNMS(boxes, scores, levels, tvRPNNMS)
		keep = keep[:min(m.PostNMS, len(keep))]
		out[n] = tvGather4(boxes, keep)
	}
	return out
}

// masks is the mask branch: RoI Align 14 x 14 on the detections, the
// mask head's 3 x 3 convs + ReLU, the 2 x 2 transposed conv + ReLU, the
// 1 x 1 logits; each detection keeps its label's channel, sigmoid.
func (m *tvRCNN) masks(o *iop, maps []*tensor.Tensor, scales []float32, boxes []float32, batch []int, out [][]tvRawDet) {
	h := o.do(func() (*tensor.Tensor, error) {
		return ops.MultiScaleRoIAlign(maps, scales, boxes, batch, tvMaskPool, tvRoISampling)
	})
	for _, c := range m.MaskConvs {
		h = o.un(ops.Relu, c.forward(o, h))
	}
	h = o.do(func() (*tensor.Tensor, error) {
		return ops.ConvTranspose2d(h, m.MaskUp, m.MaskUpB, ops.ConvTranspose2dOpts{Stride: [2]int{2, 2}})
	})
	lg := o.toHost(m.MaskOut.forward(o, o.un(ops.Relu, h)))
	if o.err != nil {
		return
	}
	C, M := m.MaskOut.W.Dim(0), 2*tvMaskPool
	k := 0
	for i := range out {
		for j := range out[i] {
			src := lg[(k*C+out[i][j].Label)*M*M:]
			p := make([]float32, M*M)
			for q := range p {
				p[q] = tvSigmoid(src[q])
			}
			out[i][j].Mask = p
			k++
		}
	}
}

// tvSoftmax is F.softmax over one row in F32.
func tvSoftmax(v []float32) []float32 {
	mx := v[0]
	for _, x := range v {
		mx = max(mx, x)
	}
	out := make([]float32, len(v))
	var s float32
	for i, x := range v {
		out[i] = float32(math.Exp(float64(x - mx)))
		s += out[i]
	}
	for i := range out {
		out[i] /= s
	}
	return out
}

func tvGatherF(v []float32, idx []int) []float32 {
	out := make([]float32, len(idx))
	for j, i := range idx {
		out[j] = v[i]
	}
	return out
}

func tvGatherI(v []int, idx []int) []int {
	out := make([]int, len(idx))
	for j, i := range idx {
		out[j] = v[i]
	}
	return out
}

// --- RetinaNet and FCOS ------------------------------------------------------------

// tvDenseBranch is one tower of a dense head: four 3 x 3 convs, each with
// a norm (GroupNorm(32) in RetinaNet v2 and FCOS) and ReLU, then the
// output convs.
type tvDenseBranch struct {
	Convs []*tvConv
	GN    [][2]*tensor.Tensor // GroupNorm weight, bias per conv (nil: none)
	Outs  []*tvConv
}

// denseBranch reads a tower whose convs are either Conv2dNormActivation
// (p.conv.i.0 / p.conv.i.1: RetinaNet) or a flat Sequential of conv, norm,
// ReLU (p.conv.3i / 3i+1: FCOS).
func (l *tvLoader) denseBranch(p string, outs ...string) *tvDenseBranch {
	b := &tvDenseBranch{}
	if l.has(p + "conv.0.0.weight") {
		for _, i := range l.indices(p + "conv.") {
			q := fmt.Sprintf("%sconv.%d", p, i)
			b.Convs = append(b.Convs, l.conv(q+".0", "", 1, 1, 0))
			var gn [2]*tensor.Tensor
			if l.has(q + ".1.weight") {
				gn = [2]*tensor.Tensor{l.param(q + ".1.weight"), l.param(q + ".1.bias")}
			}
			b.GN = append(b.GN, gn)
		}
	} else if l.has(p + "conv.0.weight") {
		idx := l.indices(p + "conv.")
		for _, i := range idx {
			q := fmt.Sprintf("%sconv.%d", p, i)
			if !l.has(q+".weight") || l.hf[q+".weight"].Rank() != 4 {
				continue
			}
			b.Convs = append(b.Convs, l.conv(q, "", 1, 1, 0))
			n := fmt.Sprintf("%sconv.%d", p, i+1)
			var gn [2]*tensor.Tensor
			if l.has(n+".weight") && l.hf[n+".weight"].Rank() == 1 {
				gn = [2]*tensor.Tensor{l.param(n + ".weight"), l.param(n + ".bias")}
			}
			b.GN = append(b.GN, gn)
		}
	}
	if len(b.Convs) == 0 {
		l.fail("no convs under %sconv", p)
	}
	for _, o := range outs {
		b.Outs = append(b.Outs, l.conv(p+o, "", 1, 1, 0))
	}
	return b
}

func (b *tvDenseBranch) forward(o *iop, x *tensor.Tensor) []*tensor.Tensor {
	for i, c := range b.Convs {
		x = c.forward(o, x)
		if g := b.GN[i]; g[0] != nil {
			x = o.do(func() (*tensor.Tensor, error) { return ops.GroupNorm(x, g[0], g[1], 32, 1e-5) })
		}
		x = o.un(ops.Relu, x)
	}
	out := make([]*tensor.Tensor, len(b.Outs))
	for i, c := range b.Outs {
		out[i] = c.forward(o, x)
	}
	return out
}

type tvRetinaNet struct {
	Backbone *tvFPNBackbone
	Cls, Reg *tvDenseBranch
	A        int
	Classes  int
}

func (l *tvLoader) retinaNet() *tvRetinaNet {
	m := &tvRetinaNet{Backbone: l.fpnBackbone("backbone."), A: 9,
		Cls: l.denseBranch("head.classification_head.", "cls_logits"),
		Reg: l.denseBranch("head.regression_head.", "bbox_reg")}
	if l.err == nil {
		m.Classes = m.Cls.Outs[0].W.Dim(0) / m.A
	}
	return m
}

func (m *tvRetinaNet) detect(o *iop, x *tensor.Tensor, sizes [][2]int) [][]tvRawDet {
	feats := m.Backbone.forward(o, x)
	if o.err != nil {
		return nil
	}
	// _default_anchorgen: (x, int(x·2^(1/3)), int(x·2^(2/3))) for x = 32
	// .. 512, ratios 0.5, 1, 2.
	var asz, art [][]float32
	for i := range feats {
		s := float64(int(32) << i)
		asz = append(asz, []float32{float32(s), float32(int(s * math.Pow(2, 1.0/3))), float32(int(s * math.Pow(2, 2.0/3)))})
		art = append(art, []float32{0.5, 1, 2})
	}
	anchors, err := tvAnchors(feats, asz, art, x.Dim(2), x.Dim(3))
	if err != nil {
		o.err = err
		return nil
	}
	cls := make([][]float32, len(feats))
	reg := make([][]float32, len(feats))
	for l, f := range feats {
		cls[l] = o.toHost(m.Cls.forward(o, f)[0])
		reg[l] = o.toHost(m.Reg.forward(o, f)[0])
	}
	if o.err != nil {
		return nil
	}
	coder := ops.NewBoxCoder(1, 1, 1, 1)
	out := make([][]tvRawDet, x.Dim(0))
	for n := range out {
		scores := make([][]float32, len(feats))
		regs := make([][]float32, len(feats))
		for l, f := range feats {
			s := tvHeadRows(cls[l], n, m.A, m.Classes, f.Dim(2), f.Dim(3))
			for i := range s {
				s[i] = tvSigmoid(s[i])
			}
			scores[l] = s
			regs[l] = tvHeadRows(reg[l], n, m.A, 4, f.Dim(2), f.Dim(3))
		}
		out[n] = tvDenseDetect(scores, m.Classes, func(l int, a []int) []float32 {
			return coder.Decode(tvGather4(regs[l], a), tvGather4(anchors[l], a))
		}, 0.05, 1000, 0.5, 300, sizes[n])
	}
	return out
}

type tvFCOS struct {
	Backbone *tvFPNBackbone
	Cls, Reg *tvDenseBranch
	Classes  int
}

func (l *tvLoader) fcos() *tvFCOS {
	m := &tvFCOS{Backbone: l.fpnBackbone("backbone."),
		Cls: l.denseBranch("head.classification_head.", "cls_logits"),
		Reg: l.denseBranch("head.regression_head.", "bbox_reg", "bbox_ctrness")}
	if l.err == nil {
		m.Classes = m.Cls.Outs[0].W.Dim(0)
	}
	return m
}

func (m *tvFCOS) detect(o *iop, x *tensor.Tensor, sizes [][2]int) [][]tvRawDet {
	feats := m.Backbone.forward(o, x)
	if o.err != nil {
		return nil
	}
	var asz, art [][]float32
	for i := range feats {
		asz = append(asz, []float32{float32(int(8) << i)})
		art = append(art, []float32{1})
	}
	anchors, err := tvAnchors(feats, asz, art, x.Dim(2), x.Dim(3))
	if err != nil {
		o.err = err
		return nil
	}
	cls := make([][]float32, len(feats))
	reg := make([][]float32, len(feats))
	ctr := make([][]float32, len(feats))
	for l, f := range feats {
		cls[l] = o.toHost(m.Cls.forward(o, f)[0])
		r := m.Reg.forward(o, f)
		reg[l] = o.toHost(o.un(ops.Relu, r[0]))
		ctr[l] = o.toHost(r[1])
	}
	if o.err != nil {
		return nil
	}
	out := make([][]tvRawDet, x.Dim(0))
	for n := range out {
		scores := make([][]float32, len(feats))
		regs := make([][]float32, len(feats))
		for l, f := range feats {
			H, W := f.Dim(2), f.Dim(3)
			s := tvHeadRows(cls[l], n, 1, m.Classes, H, W)
			c := tvHeadRows(ctr[l], n, 1, 1, H, W)
			for i := range s {
				s[i] = float32(math.Sqrt(float64(tvSigmoid(s[i]) * tvSigmoid(c[i/m.Classes]))))
			}
			scores[l] = s
			regs[l] = tvHeadRows(reg[l], n, 1, 4, H, W)
		}
		out[n] = tvDenseDetect(scores, m.Classes, func(l int, a []int) []float32 {
			return ops.BoxLinearDecode(tvGather4(regs[l], a), tvGather4(anchors[l], a), true)
		}, 0.2, 1000, 0.6, 100, sizes[n])
	}
	return out
}

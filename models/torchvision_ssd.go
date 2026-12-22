package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision's SSD detectors (torchvision.models.detection.ssd / ssdlite):
// SSD300 VGG16 (VGG16's features to conv4_3, L2-normalised and rescaled,
// then conv5, the dilated fc6 / fc7 and four extra blocks) and SSDlite320
// MobileNet v3 large (the features split at the C4 bneck's expansion
// layer, four extra blocks of 1 x 1 / depthwise 3 x 3 / 1 x 1, depthwise
// prediction heads). Every image is resized to the fixed size; the
// default boxes (DefaultBoxGenerator) and the postprocess (softmax, per
// class score threshold and top-k, batched NMS) run on the host in F32 as
// torchvision. Widths, class counts and anchor counts come from the
// weights.

type tvSSDLayer struct {
	Conv    *tvConv
	Act     tvAct // after Conv (nil: none)
	Pool    bool  // a max pool: K / S / P, ceil mode
	K, S, P int
	Ceil    bool
}

func (y tvSSDLayer) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if y.Pool {
		return tvMaxPool(o, x, y.K, y.S, y.P, y.Ceil)
	}
	x = y.Conv.forward(o, x)
	if y.Act != nil {
		x = o.un(y.Act, x)
	}
	return x
}

func tvSSDRun(o *iop, x *tensor.Tensor, ls []tvSSDLayer) *tensor.Tensor {
	for _, y := range ls {
		x = y.forward(o, x)
	}
	return x
}

// tvSSDHead is one level of a scoring head: SSD's 3 x 3 conv, or
// SSDlite's depthwise 3 x 3 (BatchNorm, ReLU6) then 1 x 1 conv.
type tvSSDHead struct {
	DW, Out *tvConv
}

func (h tvSSDHead) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if h.DW != nil {
		x = o.un(tvRelu6, h.DW.forward(o, x))
	}
	return h.Out.forward(o, x)
}

type tvSSD struct {
	// SSD300 VGG16: Features to conv4_3, the L2Norm scale (1, C, 1, 1)
	// and a ones (1, C, 1, 1) kernel that sums squares over channels;
	// then the extra blocks (the first is conv5 + fc6 / fc7).
	Features   []tvSSDLayer
	Scale, One *tensor.Tensor
	// SSDlite: MobileNet v3 with the C4 bneck split in two (Split: the
	// feature index of its first half).
	MB    *tvMBNet
	Split int
	Extra [][]tvSSDLayer

	Cls, Reg []tvSSDHead
	Classes  int

	Ratios        [][]float64 // per level aspect ratios
	Scales        []float64   // DefaultBoxGenerator scales (levels + 1)
	Steps         []float64   // nil: the feature map size
	Score, NMS    float32
	TopK, MaxDets int
}

// ssd reads an SSD300 VGG16 or SSDlite320 MobileNet v3 large state_dict.
func (l *tvLoader) ssd(arch string) *tvSSD {
	m := &tvSSD{}
	lite := arch == "ssdlite320_mobilenet_v3_large"
	if lite {
		m.ssdliteBody(l)
	} else {
		m.vggBody(l)
	}
	if l.err != nil {
		return m
	}
	n := l.count("head.classification_head.module_list.")
	for i := range n {
		cp := fmt.Sprintf("head.classification_head.module_list.%d", i)
		rp := fmt.Sprintf("head.regression_head.module_list.%d", i)
		if lite {
			m.Cls = append(m.Cls, tvSSDHead{DW: l.convSame(cp+".0.0", cp+".0.1", 1, 1e-3), Out: l.conv(cp+".1", "", 1, 0, 0)})
			m.Reg = append(m.Reg, tvSSDHead{DW: l.convSame(rp+".0.0", rp+".0.1", 1, 1e-3), Out: l.conv(rp+".1", "", 1, 0, 0)})
		} else {
			m.Cls = append(m.Cls, tvSSDHead{Out: l.conv(cp, "", 1, 1, 0)})
			m.Reg = append(m.Reg, tvSSDHead{Out: l.conv(rp, "", 1, 1, 0)})
		}
	}
	if lite {
		// DefaultBoxGenerator([[2, 3]] * 6, min_ratio=0.2, max_ratio=0.95)
		for k := range n {
			m.Ratios = append(m.Ratios, []float64{2, 3})
			m.Scales = append(m.Scales, 0.2+(0.95-0.2)*float64(k)/(float64(n)-1.0))
		}
		m.Scales = append(m.Scales, 1.0)
		m.Score, m.NMS, m.TopK, m.MaxDets = 0.001, 0.55, 300, 300
	} else {
		m.Ratios = [][]float64{{2}, {2, 3}, {2, 3}, {2, 3}, {2}, {2}}
		m.Scales = []float64{0.07, 0.15, 0.33, 0.51, 0.69, 0.87, 1.05}
		m.Steps = []float64{8, 16, 32, 64, 100, 300}
		m.Score, m.NMS, m.TopK, m.MaxDets = 0.01, 0.45, 400, 200
	}
	if l.err != nil {
		return m
	}
	if n != len(m.Ratios) || len(m.Reg) != n {
		l.fail("%s: %d head levels, want %d", arch, n, len(m.Ratios))
		return m
	}
	A := 2 + 2*len(m.Ratios[0])
	m.Classes = m.Cls[0].Out.W.Dim(0) / A
	for i, h := range m.Cls {
		a := 2 + 2*len(m.Ratios[i])
		if h.Out.W.Dim(0) != a*m.Classes || m.Reg[i].Out.W.Dim(0) != 4*a {
			l.fail("%s: head level %d has %d / %d outputs for %d anchors", arch, i, h.Out.W.Dim(0), m.Reg[i].Out.W.Dim(0), a)
		}
	}
	return m
}

// vggBody reads SSDFeatureExtractorVGG: backbone.features (VGG convs +
// ReLU, a gap of one index before a conv is a 2 x 2 max pool, the third
// in ceil mode), scale_weight, extra.0 (max pool, conv5_x, then fc:
// 3 x 3 / 1 max pool, fc6 dilated 6, fc7) and extra.1.. (1 x 1, 3 x 3).
func (m *tvSSD) vggBody(l *tvLoader) {
	const p = "backbone."
	next, pools := 0, 0
	for _, i := range l.indices(p + "features.") {
		if i == next+1 {
			pools++
			m.Features = append(m.Features, tvSSDLayer{Pool: true, K: 2, S: 2, Ceil: pools == 3})
		} else if i != next {
			l.fail("unexpected SSD VGG layout at %sfeatures.%d", p, i)
			return
		}
		m.Features = append(m.Features, tvSSDLayer{Conv: l.conv(fmt.Sprintf("%sfeatures.%d", p, i), "", 1, 1, 0), Act: ops.Relu})
		next = i + 2
	}
	sw := l.host(p + "scale_weight")
	if l.err != nil {
		return
	}
	one := make([]float32, len(sw))
	for i := range one {
		one[i] = 1
	}
	if m.Scale, l.err = tensor.New(sw, []int{1, len(sw), 1, 1}, l.dev); l.err != nil {
		return
	}
	if m.One, l.err = tensor.New(one, []int{1, len(sw), 1, 1}, l.dev); l.err != nil {
		return
	}
	for _, k := range l.indices(p + "extra.") {
		e := fmt.Sprintf("%sextra.%d.", p, k)
		var ls []tvSSDLayer
		if k == 0 {
			next := 0
			for _, i := range l.indices(e) {
				q := fmt.Sprintf("%s%d", e, i)
				if i == next+1 {
					ls = append(ls, tvSSDLayer{Pool: true, K: 2, S: 2})
				}
				next = i + 2
				switch {
				case l.has(q + ".weight"):
					ls = append(ls, tvSSDLayer{Conv: l.conv(q, "", 1, 1, 0), Act: ops.Relu})
				case l.has(q + ".1.weight"):
					fc6 := l.conv(q+".1", "", 1, 6, 0)
					if fc6 != nil {
						fc6.Dil = 6
					}
					ls = append(ls, tvSSDLayer{Pool: true, K: 3, S: 1, P: 1}, tvSSDLayer{Conv: fc6, Act: ops.Relu},
						tvSSDLayer{Conv: l.conv(q+".3", "", 1, 0, 0), Act: ops.Relu})
				default:
					l.fail("unexpected layer %s", q)
					return
				}
			}
		} else {
			// conv8_2 and conv9_2 stride 2, padding 1; conv10_2 and
			// conv11_2 stride 1, no padding.
			s, pad := 2, 1
			if k > 2 {
				s, pad = 1, 0
			}
			ls = []tvSSDLayer{{Conv: l.conv(e+"0", "", 1, 0, 0), Act: ops.Relu}, {Conv: l.conv(e+"2", "", s, pad, 0), Act: ops.Relu}}
		}
		m.Extra = append(m.Extra, ls)
	}
}

// ssdliteBody reads SSDLiteFeatureExtractorMobileNet: features.0 is the
// stem, the bnecks before C4 and C4's expansion layer; features.1 the rest
// of C4 (its indices kept), the later bnecks and the last conv; extra.k
// are 1 x 1, depthwise 3 x 3 / 2, 1 x 1, each with BatchNorm and ReLU6.
func (m *tvSSD) ssdliteBody(l *tvLoader) {
	const p0, p1, eps = "backbone.features.0.", "backbone.features.1.", 1e-3
	table := tvMBV3Table("mobilenet_v3_large")
	c4 := 0 // the last strided bneck (1-based feature index)
	for i, b := range table {
		if b.Stride > 1 {
			c4 = i + 1
		}
	}
	mb := &tvMBNet{Stem: l.convSame(p0+"0.0", p0+"0.1", 2, eps), StemAct: ops.HardSwish, HeadAct: ops.HardSwish}
	for i := 1; i < c4; i++ {
		b := table[i-1]
		mb.Blocks = append(mb.Blocks, l.mbBlock(fmt.Sprintf("%s%d.block.", p0, i), b.Stride, eps, b.act(), ops.Relu, ops.HardSigmoid))
	}
	b := table[c4-1]
	mb.Blocks = append(mb.Blocks, &tvMBBlock{Act: b.act(), NoRes: true,
		Layers: []tvMBLayer{{Conv: l.convSame(fmt.Sprintf("%s%d.0", p0, c4), fmt.Sprintf("%s%d.1", p0, c4), 1, eps)}}})
	rest := l.mbBlock(p1+"0.", b.Stride, eps, b.act(), ops.Relu, ops.HardSigmoid)
	rest.NoRes = true
	mb.Blocks = append(mb.Blocks, rest)
	for i := c4 + 1; i <= len(table); i++ {
		b := table[i-1]
		mb.Blocks = append(mb.Blocks, l.mbBlock(fmt.Sprintf("%s%d.block.", p1, i-c4), b.Stride, eps, b.act(), ops.Relu, ops.HardSigmoid))
	}
	h := len(table) - c4 + 1
	mb.Head = l.convSame(fmt.Sprintf("%s%d.0", p1, h), fmt.Sprintf("%s%d.1", p1, h), 1, eps)
	m.MB, m.Split = mb, c4
	for _, k := range l.indices("backbone.extra.") {
		e := fmt.Sprintf("backbone.extra.%d.", k)
		m.Extra = append(m.Extra, []tvSSDLayer{
			{Conv: l.convSame(e+"0.0", e+"0.1", 1, eps), Act: tvRelu6},
			{Conv: l.convSame(e+"1.0", e+"1.1", 2, eps), Act: tvRelu6},
			{Conv: l.convSame(e+"2.0", e+"2.1", 1, eps), Act: tvRelu6}})
	}
}

// features returns the maps the heads see, finest first.
func (m *tvSSD) features(o *iop, x *tensor.Tensor) []*tensor.Tensor {
	var out []*tensor.Tensor
	if m.MB != nil {
		out = m.MB.taps(o, x, m.Split, len(m.MB.Blocks)+1)
		x = out[1]
	} else {
		x = tvSSDRun(o, x, m.Features)
		// scale_weight · F.normalize(x): x / max(‖x‖₂ over channels, 1e-12).
		sq := o.do(func() (*tensor.Tensor, error) {
			return ops.Conv2dGrouped(o.mul(x, x), m.One, nil, [2]int{1, 1}, [2]int{0, 0}, 1)
		})
		n := o.un(ops.Sqrt, sq)
		n = o.do(func() (*tensor.Tensor, error) { return ops.Clamp(n, 1e-12, 3e38) })
		y := o.do(func() (*tensor.Tensor, error) { return ops.Div(x, n) })
		out = append(out, o.mul(y, m.Scale))
	}
	for _, e := range m.Extra {
		x = tvSSDRun(o, x, e)
		out = append(out, x)
	}
	return out
}

func (m *tvSSD) detect(o *iop, x *tensor.Tensor, sizes [][2]int) [][]tvRawDet {
	feats := m.features(o, x)
	if o.err != nil {
		return nil
	}
	if len(feats) != len(m.Cls) {
		o.err = fmt.Errorf("torchvision SSD: %d feature maps for %d head levels", len(feats), len(m.Cls))
		return nil
	}
	cls := make([][]float32, len(feats))
	reg := make([][]float32, len(feats))
	grids := make([][2]int, len(feats))
	for l, f := range feats {
		cls[l] = o.toHost(m.Cls[l].forward(o, f))
		reg[l] = o.toHost(m.Reg[l].forward(o, f))
		grids[l] = [2]int{f.Dim(2), f.Dim(3)}
	}
	if o.err != nil {
		return nil
	}
	ih, iw := x.Dim(2), x.Dim(3)
	anchors := tvDefaultBoxes(m.Ratios, m.Scales, m.Steps, grids, ih, iw)
	K := m.Classes
	coder := ops.NewBoxCoder(10, 10, 5, 5)
	out := make([][]tvRawDet, x.Dim(0))
	for n := range out {
		var logits, deltas []float32
		for l, g := range grids {
			A := 2 + 2*len(m.Ratios[l])
			logits = append(logits, tvHeadRows(cls[l], n, A, K, g[0], g[1])...)
			deltas = append(deltas, tvHeadRows(reg[l], n, A, 4, g[0], g[1])...)
		}
		boxes := coder.Decode(deltas, anchors)
		ops.ClipBoxes(boxes, sizes[n][0], sizes[n][1])
		na := len(boxes) / 4
		scores := make([]float32, na*K)
		for a := range na {
			copy(scores[a*K:], tvSoftmax(logits[a*K:(a+1)*K]))
		}
		var cb, cs []float32
		var cl []int
		col := make([]float32, na)
		for c := 1; c < K; c++ {
			var cand []int
			for a := range na {
				col[a] = scores[a*K+c]
				if col[a] > m.Score {
					cand = append(cand, a)
				}
			}
			for _, a := range tvTopK(col, cand, m.TopK) {
				cb = append(cb, boxes[4*a:4*a+4]...)
				cs = append(cs, col[a])
				cl = append(cl, c)
			}
		}
		keep := ops.BatchedNMS(cb, cs, cl, m.NMS)
		keep = keep[:min(m.MaxDets, len(keep))]
		for _, j := range keep {
			out[n] = append(out[n], tvRawDet{Box: [4]float32(cb[4*j : 4*j+4]), Label: cl[j], Score: cs[j]})
		}
	}
	return out
}

// tvDefaultBoxes is DefaultBoxGenerator (clip=True) for feature maps of
// the given (h, w) on an ih x iw input: per level, per location (row
// major), the (1, 1), (s′, s′) and (w, h) / (h, w) per aspect ratio
// boxes, as x1, y1, x2, y2 rows in pixels with torchvision's F32 rounding
// (the scales and pairs in float64, cast; shifts (i + 0.5) / f_k in F32).
func tvDefaultBoxes(ratios [][]float64, scales, steps []float64, grids [][2]int, ih, iw int) []float32 {
	var out []float32
	for k, g := range grids {
		sk := scales[k]
		sp := math.Sqrt(scales[k] * scales[k+1])
		pairs := [][2]float64{{sk, sk}, {sp, sp}}
		for _, ar := range ratios[k] {
			sq := math.Sqrt(ar)
			w, h := sk*sq, sk/sq
			pairs = append(pairs, [2]float64{w, h}, [2]float64{h, w})
		}
		wh := make([][2]float32, len(pairs))
		for i, p := range pairs {
			wh[i] = [2]float32{min(max(float32(p[0]), 0), 1), min(max(float32(p[1]), 0), 1)}
		}
		var fy, fx float32
		if steps != nil {
			fy, fx = float32(float64(ih)/steps[k]), float32(float64(iw)/steps[k])
		} else {
			fy, fx = float32(g[0]), float32(g[1])
		}
		W, H := float32(iw), float32(ih)
		for y := range g[0] {
			cy := (float32(y) + 0.5) / fy
			for x := range g[1] {
				cx := (float32(x) + 0.5) / fx
				for _, p := range wh {
					hw, hh := float32(0.5)*p[0], float32(0.5)*p[1]
					out = append(out, (cx-hw)*W, (cy-hh)*H, (cx+hw)*W, (cy+hh)*H)
				}
			}
		}
	}
	return out
}

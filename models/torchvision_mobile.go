package models

import (
	"fmt"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision's inverted-residual families: MobileNet v2 and v3,
// EfficientNet B0-B7 (MBConv) and V2 S / M / L (FusedMBConv + MBConv), and
// MNASNet. A block is a run of Conv2dNormActivation layers (BatchNorm
// folded) and at most one SqueezeExcitation: every convolution but the
// last is followed by the block's activation (a single convolution keeps
// it: FusedMBConv with expand ratio 1), the stride sits on the first
// convolution with a kernel above 1, and the input is added back when the
// stride is 1 and the widths match. The architecture tables give each
// block's stride and activation; widths, kernels, expansion and SE come
// from the weights, so width / depth multipliers need nothing more.

func init() {
	tvRegister(buildTVMobileNetV2, "mobilenet_v2")
	tvRegister(buildTVMobileNetV3, "mobilenet_v3_large", "mobilenet_v3_small")
	tvRegister(buildTVEfficientNet, "efficientnet_b0", "efficientnet_b1", "efficientnet_b2", "efficientnet_b3",
		"efficientnet_b4", "efficientnet_b5", "efficientnet_b6", "efficientnet_b7",
		"efficientnet_v2_s", "efficientnet_v2_m", "efficientnet_v2_l")
	tvRegister(buildTVMNASNet, "mnasnet0_5", "mnasnet0_75", "mnasnet1_0", "mnasnet1_3")
}

type tvAct = func(*tensor.Tensor) (*tensor.Tensor, error)

type tvMBLayer struct {
	Conv *tvConv
	SE   *tvSE
}

type tvMBBlock struct {
	Layers []tvMBLayer
	Act    tvAct
	NoRes  bool
}

// mbBlock reads the layers under p ("....block." / ".conv." / ".layers."):
// index i is an SE (i.fc1), a Conv2dNormActivation (i.0 conv, i.1 bn) or a
// bare conv at i with its BatchNorm at i+1.
func (l *tvLoader) mbBlock(p string, stride int, eps float64, act, seAct, seGate tvAct) *tvMBBlock {
	b := &tvMBBlock{Act: act}
	idx := l.indices(p)
	for k := 0; k < len(idx); k++ {
		q := fmt.Sprintf("%s%d", p, idx[k])
		switch {
		case l.has(q + ".fc1.weight"):
			b.Layers = append(b.Layers, tvMBLayer{SE: l.se(q, seAct, seGate)})
		case l.has(q + ".0.weight"):
			b.Layers = append(b.Layers, tvMBLayer{Conv: l.convSame(q+".0", q+".1", 1, eps)})
		case l.has(q + ".weight"):
			b.Layers = append(b.Layers, tvMBLayer{Conv: l.convSame(q, fmt.Sprintf("%s%d", p, idx[k]+1), 1, eps)})
			k++ // its BatchNorm
		default:
			l.fail("unexpected layer %s", q)
			return b
		}
	}
	if l.err != nil {
		return b
	}
	for _, ly := range b.Layers {
		if ly.Conv != nil && ly.Conv.W.Dim(2) > 1 {
			ly.Conv.Stride = [2]int{stride, stride}
			break
		}
	}
	if len(b.Layers) == 0 {
		l.fail("no layers under %s", p)
	}
	return b
}

func (b *tvMBBlock) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	nconv := 0
	for _, ly := range b.Layers {
		if ly.Conv != nil {
			nconv++
		}
	}
	h, seen := x, 0
	stride1 := true
	for _, ly := range b.Layers {
		if ly.SE != nil {
			h = ly.SE.forward(o, h)
			continue
		}
		stride1 = stride1 && ly.Conv.Stride[0] == 1
		h = ly.Conv.forward(o, h)
		if seen++; seen < nconv || nconv == 1 {
			h = o.un(b.Act, h)
		}
	}
	if o.err == nil && !b.NoRes && stride1 && h.Dim(1) == x.Dim(1) {
		h = o.add(h, x)
	}
	return h
}

// tvMBNet is stem, blocks, head conv, global average and the classifier
// (one linear, or MobileNet v3's linear + Hardswish + linear).
type tvMBNet struct {
	Stem, Head *tvConv
	StemAct    tvAct
	HeadAct    tvAct
	Blocks     []*tvMBBlock
	FC, FC2    *nn.Linear
}

func (m *tvMBNet) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = o.un(m.StemAct, m.Stem.forward(o, x))
	for _, b := range m.Blocks {
		x = b.forward(o, x)
	}
	x = o.un(m.HeadAct, m.Head.forward(o, x))
	x = o.lin(m.FC, tvFlat(o, tvGAP(o, x)))
	if m.FC2 != nil {
		x = o.lin(m.FC2, o.un(ops.HardSwish, x))
	}
	return x
}

// tvLastIndex is the largest i with tensors under prefix + i + ".".
func (l *tvLoader) lastIndex(prefix string) int {
	idx := l.indices(prefix)
	if len(idx) == 0 {
		l.fail("no %s* tensors", prefix)
		return -1
	}
	return idx[len(idx)-1]
}

func buildTVMobileNetV2(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	// (repeats, stride) of torchvision's inverted_residual_setting.
	var strides []int
	for _, s := range [][2]int{{1, 1}, {2, 2}, {3, 2}, {4, 2}, {3, 1}, {3, 2}, {1, 1}} {
		for i := range s[0] {
			st := 1
			if i == 0 {
				st = s[1]
			}
			strides = append(strides, st)
		}
	}
	last := l.lastIndex("features.")
	if l.err != nil {
		return nil, l.err
	}
	if last != len(strides)+1 {
		return nil, fmt.Errorf("features.%d is the last layer, want features.%d", last, len(strides)+1)
	}
	m := &tvMBNet{Stem: l.convSame("features.0.0", "features.0.1", 2, 1e-5), StemAct: tvRelu6, HeadAct: tvRelu6,
		Head: l.convSame(fmt.Sprintf("features.%d.0", last), fmt.Sprintf("features.%d.1", last), 1, 1e-5), FC: l.linear("classifier.1")}
	for i, s := range strides {
		m.Blocks = append(m.Blocks, l.mbBlock(fmt.Sprintf("features.%d.conv.", i+1), s, 1e-5, tvRelu6, nil, nil))
	}
	return m, nil
}

func buildTVMobileNetV3(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	m := l.mobileNetV3Features("features.", arch, false, 1e-3)
	if l.err != nil {
		return nil, l.err
	}
	m.FC, m.FC2 = l.linear("classifier.0"), l.linear("classifier.3")
	return m, nil
}

// tvMBV3Bneck is one bneck of _mobilenet_v3_conf: Hardswish (else ReLU),
// stride, and whether it is in the last stage (from the C4 bneck on).
type tvMBV3Bneck struct {
	HS     bool
	Stride int
	Dil    bool
}

func tvMBV3Table(arch string) []tvMBV3Bneck {
	if arch == "mobilenet_v3_small" {
		return []tvMBV3Bneck{{false, 2, false}, {false, 2, false}, {false, 1, false}, {true, 2, false}, {true, 1, false},
			{true, 1, false}, {true, 1, false}, {true, 1, false}, {true, 2, true}, {true, 1, true}, {true, 1, true}}
	}
	return []tvMBV3Bneck{{false, 1, false}, {false, 2, false}, {false, 1, false}, {false, 2, false}, {false, 1, false},
		{false, 1, false}, {true, 2, false}, {true, 1, false}, {true, 1, false}, {true, 1, false}, {true, 1, false},
		{true, 1, false}, {true, 2, true}, {true, 1, true}, {true, 1, true}}
}

func (b tvMBV3Bneck) act() tvAct {
	if b.HS {
		return ops.HardSwish
	}
	return ops.Relu
}

// mobileNetV3Features reads MobileNet v3's features under p: the stem at
// p0, the bnecks at p1.., the last 1 x 1 conv, BatchNorm eps eps (1e-3;
// 1e-5 for the detection backbones' FrozenBatchNorm2d). dilated is the
// segmentation backbones' dilated=True: the last stage (from the C4 bneck
// on) keeps stride 1 and dilates its depthwise convolutions by 2.
func (l *tvLoader) mobileNetV3Features(p, arch string, dilated bool, eps float64) *tvMBNet {
	table := tvMBV3Table(arch)
	last := l.lastIndex(p)
	if l.err != nil {
		return nil
	}
	if last != len(table)+1 {
		l.fail("%s%d is the last layer, want %s%d (%s)", p, last, p, len(table)+1, arch)
		return nil
	}
	m := &tvMBNet{Stem: l.convSame(p+"0.0", p+"0.1", 2, eps), StemAct: ops.HardSwish, HeadAct: ops.HardSwish,
		Head: l.convSame(fmt.Sprintf("%s%d.0", p, last), fmt.Sprintf("%s%d.1", p, last), 1, eps)}
	for i, b := range table {
		blk := l.mbBlock(fmt.Sprintf("%s%d.block.", p, i+1), b.Stride, eps, b.act(), ops.Relu, ops.HardSigmoid)
		if dilated && b.Dil && l.err == nil {
			// InvertedResidual: stride 1 when dilated, padding (k−1)/2·2;
			// the residual still follows the configured stride.
			blk.NoRes = b.Stride != 1
			for _, ly := range blk.Layers {
				if ly.Conv != nil && ly.Conv.W.Dim(2) > 1 {
					ly.Conv.Stride, ly.Conv.Dil = [2]int{1, 1}, 2
					ly.Conv.Pad = [2]int{(ly.Conv.W.Dim(2) - 1) / 2 * 2, (ly.Conv.W.Dim(3) - 1) / 2 * 2}
				}
			}
		}
		m.Blocks = append(m.Blocks, blk)
	}
	return m
}

// taps runs the features (stem, blocks, head; no classifier) and returns
// the outputs after the feature indices idx (0: the stem, i: bneck i,
// len(Blocks)+1: the head), in idx order.
func (m *tvMBNet) taps(o *iop, x *tensor.Tensor, idx ...int) []*tensor.Tensor {
	out := make([]*tensor.Tensor, len(idx))
	put := func(i int, t *tensor.Tensor) {
		for k, j := range idx {
			if j == i {
				out[k] = t
			}
		}
	}
	x = o.un(m.StemAct, m.Stem.forward(o, x))
	put(0, x)
	for i, b := range m.Blocks {
		x = b.forward(o, x)
		put(i+1, x)
	}
	x = o.un(m.HeadAct, m.Head.forward(o, x))
	put(len(m.Blocks)+1, x)
	return out
}

func buildTVEfficientNet(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	strides := []int{1, 2, 2, 2, 1, 2, 1}
	eps := 1e-5
	switch arch {
	case "efficientnet_b5", "efficientnet_b6", "efficientnet_b7":
		eps = 1e-3
	case "efficientnet_v2_s":
		strides, eps = strides[:6], 1e-3
	case "efficientnet_v2_m", "efficientnet_v2_l":
		eps = 1e-3
	}
	last := l.lastIndex("features.")
	if l.err != nil {
		return nil, l.err
	}
	if last != len(strides)+1 {
		return nil, fmt.Errorf("features.%d is the last layer, want features.%d (%s)", last, len(strides)+1, arch)
	}
	m := &tvMBNet{Stem: l.convSame("features.0.0", "features.0.1", 2, eps), StemAct: ops.SiLU, HeadAct: ops.SiLU,
		Head: l.convSame(fmt.Sprintf("features.%d.0", last), fmt.Sprintf("features.%d.1", last), 1, eps), FC: l.linear("classifier.1")}
	for s, st := range strides {
		p := fmt.Sprintf("features.%d.", s+1)
		n := l.count(p)
		if n == 0 {
			return nil, fmt.Errorf("no %s* tensors", p)
		}
		for j := range n {
			stride := 1
			if j == 0 {
				stride = st
			}
			m.Blocks = append(m.Blocks, l.mbBlock(fmt.Sprintf("%s%d.block.", p, j), stride, eps, ops.SiLU, ops.SiLU, ops.Sigmoid))
		}
	}
	return m, nil
}

func buildTVMNASNet(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	m := &tvMBNet{Stem: l.conv("layers.0", "layers.1", 2, 1, 1e-5), StemAct: ops.Relu, HeadAct: ops.Relu,
		Head: l.conv("layers.14", "layers.15", 1, 0, 1e-5), FC: l.linear("classifier.1")}
	// The depthwise-separable stem block (layers 3-7), never residual.
	sep := &tvMBBlock{Act: ops.Relu, NoRes: true, Layers: []tvMBLayer{{Conv: l.conv("layers.3", "layers.4", 1, 1, 1e-5)},
		{Conv: l.conv("layers.6", "layers.7", 1, 0, 1e-5)}}}
	m.Blocks = append(m.Blocks, sep)
	for s, st := range []int{2, 2, 2, 1, 2, 1} {
		p := fmt.Sprintf("layers.%d.", s+8)
		n := l.count(p)
		if n == 0 {
			return nil, fmt.Errorf("no %s* tensors", p)
		}
		for j := range n {
			stride := 1
			if j == 0 {
				stride = st
			}
			m.Blocks = append(m.Blocks, l.mbBlock(fmt.Sprintf("%s%d.layers.", p, j), stride, 1e-5, ops.Relu, nil, nil))
		}
	}
	return m, nil
}

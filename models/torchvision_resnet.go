package models

import (
	"fmt"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision ResNet, ResNeXt and Wide ResNet (torchvision.models.resnet):
// conv1 7 x 7 / 2 + bn1 + ReLU + 3 x 3 / 2 max pool, layer1..4 of
// BasicBlock (conv1 3 x 3 carries the stride) or Bottleneck (v1.5: the
// stride is on conv2, the grouped 3 x 3), downsample.0/.1 where the shape
// changes, global average and fc. Block counts, widths and groups
// (ResNeXt's cardinality, Wide ResNet's doubled width) come from the
// weights. As a segmentation or detection backbone the same body is read
// under a prefix, optionally with replace_stride_with_dilation.

func init() {
	tvRegister(buildTVResNet, "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
		"resnext50_32x4d", "resnext101_32x8d", "resnext101_64x4d", "wide_resnet50_2", "wide_resnet101_2")
}

type tvResBlock struct {
	Convs []*tvConv // 2 (basic) or 3 (bottleneck), BN folded
	Down  *tvConv
}

type tvResNet struct {
	Stem   *tvConv
	Layers [][]*tvResBlock
	FC     *nn.Linear
}

func buildTVResNet(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	m := l.resnet("", [3]bool{})
	if l.err != nil {
		return nil, l.err
	}
	m.FC = l.linear("fc")
	return m, nil
}

// resnet reads the body (conv1 .. layer4) under prefix p. dilate is
// torchvision's replace_stride_with_dilation for layer2..4: such a layer
// keeps stride 1 and dilates its 3 x 3 convolutions instead (the first
// block with the previous dilation, the rest with the new one).
func (l *tvLoader) resnet(p string, dilate [3]bool) *tvResNet {
	m := &tvResNet{Stem: l.conv(p+"conv1", p+"bn1", 2, 3, l.bnEps())}
	eps := l.bnEps()
	dilation := 1
	for s := range 4 {
		lp := fmt.Sprintf("%slayer%d.", p, s+1)
		n := l.count(lp)
		if n == 0 {
			l.fail("no %s* tensors", lp)
			return m
		}
		stride, prev := 1, dilation
		if s > 0 {
			stride = 2
			if dilate[s-1] {
				dilation *= stride
				stride = 1
			}
		}
		var layer []*tvResBlock
		for i := range n {
			bp := fmt.Sprintf("%s%d.", lp, i)
			st, d := 1, dilation
			if i == 0 {
				st, d = stride, prev
			}
			b := &tvResBlock{}
			if l.has(bp + "conv3.weight") {
				b.Convs = []*tvConv{l.conv(bp+"conv1", bp+"bn1", 1, 0, eps), l.conv(bp+"conv2", bp+"bn2", st, d, eps),
					l.conv(bp+"conv3", bp+"bn3", 1, 0, eps)}
			} else {
				b.Convs = []*tvConv{l.conv(bp+"conv1", bp+"bn1", st, d, eps), l.conv(bp+"conv2", bp+"bn2", 1, d, eps)}
			}
			if l.err != nil {
				return m
			}
			for _, c := range b.Convs {
				if c.W.Dim(2) == 3 {
					c.Dil = d
				}
			}
			if l.has(bp + "downsample.0.weight") {
				b.Down = l.conv(bp+"downsample.0", bp+"downsample.1", st, 0, eps)
			}
			layer = append(layer, b)
		}
		m.Layers = append(m.Layers, layer)
	}
	return m
}

func (b *tvResBlock) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	h := x
	for i, c := range b.Convs {
		h = c.forward(o, h)
		if i < len(b.Convs)-1 {
			h = o.un(ops.Relu, h)
		}
	}
	id := x
	if b.Down != nil {
		id = b.Down.forward(o, x)
	}
	return o.un(ops.Relu, o.add(h, id))
}

// stages returns the outputs of layer1..layer4 (C2..C5).
func (m *tvResNet) stages(o *iop, x *tensor.Tensor) []*tensor.Tensor {
	x = tvMaxPool(o, o.un(ops.Relu, m.Stem.forward(o, x)), 3, 2, 1, false)
	var out []*tensor.Tensor
	for _, layer := range m.Layers {
		for _, b := range layer {
			x = b.forward(o, x)
		}
		out = append(out, x)
	}
	return out
}

func (m *tvResNet) features(o *iop, x *tensor.Tensor) *tensor.Tensor {
	s := m.stages(o, x)
	if o.err != nil || len(s) == 0 {
		return nil
	}
	return s[len(s)-1]
}

func (m *tvResNet) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.lin(m.FC, tvFlat(o, tvGAP(o, m.features(o, x))))
}

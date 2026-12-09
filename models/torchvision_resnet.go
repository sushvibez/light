package models

import (
	"fmt"

	"light/nn"
	"light/ops"
	"light/tensor"
)

// torchvision ResNet, ResNeXt and Wide ResNet (torchvision.models.resnet):
// conv1 7 x 7 / 2 + bn1 + ReLU + 3 x 3 / 2 max pool, layer1..4 of
// BasicBlock (conv1 3 x 3 carries the stride) or Bottleneck (v1.5: the
// stride is on conv2, the grouped 3 x 3), downsample.0/.1 where the shape
// changes, global average and fc. Block counts, widths and groups
// (ResNeXt's cardinality, Wide ResNet's doubled width) come from the
// weights.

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
	m := &tvResNet{Stem: l.conv("conv1", "bn1", 2, 3, 1e-5), FC: l.linear("fc")}
	for s := range 4 {
		p := fmt.Sprintf("layer%d.", s+1)
		n := l.count(p)
		if n == 0 {
			return nil, fmt.Errorf("no %s* tensors", p)
		}
		var layer []*tvResBlock
		for i := range n {
			bp := fmt.Sprintf("%s%d.", p, i)
			stride := 1
			if s > 0 && i == 0 {
				stride = 2
			}
			b := &tvResBlock{}
			if l.has(bp + "conv3.weight") {
				b.Convs = []*tvConv{l.conv(bp+"conv1", bp+"bn1", 1, 0, 1e-5), l.conv(bp+"conv2", bp+"bn2", stride, 1, 1e-5),
					l.conv(bp+"conv3", bp+"bn3", 1, 0, 1e-5)}
			} else {
				b.Convs = []*tvConv{l.conv(bp+"conv1", bp+"bn1", stride, 1, 1e-5), l.conv(bp+"conv2", bp+"bn2", 1, 1, 1e-5)}
			}
			if l.has(bp + "downsample.0.weight") {
				b.Down = l.conv(bp+"downsample.0", bp+"downsample.1", stride, 0, 1e-5)
			}
			layer = append(layer, b)
		}
		m.Layers = append(m.Layers, layer)
	}
	return m, nil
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

func (m *tvResNet) features(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = tvMaxPool(o, o.un(ops.Relu, m.Stem.forward(o, x)), 3, 2, 1, false)
	for _, layer := range m.Layers {
		for _, b := range layer {
			x = b.forward(o, x)
		}
	}
	return x
}

func (m *tvResNet) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.lin(m.FC, tvFlat(o, tvGAP(o, m.features(o, x))))
}

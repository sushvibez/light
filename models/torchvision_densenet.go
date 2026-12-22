package models

import (
	"fmt"
	"regexp"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision DenseNet (121 / 161 / 169 / 201): conv0 7 x 7 / 2 + norm0 +
// ReLU + 3 x 3 / 2 max pool; dense blocks whose layers each see the
// concatenation of everything before them (norm1 + ReLU + conv1 1 x 1,
// norm2 + ReLU + conv2 3 x 3 -> growth_rate channels); transitions (norm +
// ReLU + conv 1 x 1 + 2 x 2 average pool); norm5, ReLU, global average,
// classifier. norm2 folds into conv1; the pre-activation norms run as
// per-channel affines. The older checkpoints' "norm.1" names (which
// torchvision's own loader rewrites) are accepted.

func init() {
	tvRegister(buildTVDenseNet, "densenet121", "densenet161", "densenet169", "densenet201")
}

var tvDenseOldKey = regexp.MustCompile(`^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$`)

type tvDenseLayer struct {
	Norm1 *tvBN
	Conv1 *tvConv // + norm2
	Conv2 *tvConv
}

type tvDenseTrans struct {
	Norm *tvBN
	Conv *tvConv
}

type tvDenseNet struct {
	Stem   *tvConv
	Blocks [][]*tvDenseLayer
	Trans  []*tvDenseTrans
	Norm5  *tvBN
	FC     *nn.Linear
}

func buildTVDenseNet(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	for k, v := range l.hf {
		if m := tvDenseOldKey.FindStringSubmatch(k); m != nil {
			delete(l.hf, k)
			l.hf[m[1]+m[2]] = v
		}
	}
	m := &tvDenseNet{Stem: l.conv("features.conv0", "features.norm0", 2, 3, 1e-5)}
	for b := 1; ; b++ {
		p := fmt.Sprintf("features.denseblock%d.", b)
		if !l.has(p + "denselayer1.conv1.weight") {
			break
		}
		var block []*tvDenseLayer
		for i := 1; l.has(fmt.Sprintf("%sdenselayer%d.conv1.weight", p, i)); i++ {
			q := fmt.Sprintf("%sdenselayer%d.", p, i)
			block = append(block, &tvDenseLayer{Norm1: l.bn(q+"norm1", 1e-5), Conv1: l.conv(q+"conv1", q+"norm2", 1, 0, 1e-5),
				Conv2: l.conv(q+"conv2", "", 1, 1, 0)})
		}
		m.Blocks = append(m.Blocks, block)
		t := fmt.Sprintf("features.transition%d.", b)
		if l.has(t + "conv.weight") {
			m.Trans = append(m.Trans, &tvDenseTrans{Norm: l.bn(t+"norm", 1e-5), Conv: l.conv(t+"conv", "", 1, 0, 0)})
		}
	}
	if len(m.Blocks) == 0 {
		return nil, fmt.Errorf("no features.denseblock* tensors")
	}
	m.Norm5, m.FC = l.bn("features.norm5", 1e-5), l.linear("classifier")
	return m, nil
}

func (m *tvDenseNet) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = tvMaxPool(o, o.un(ops.Relu, m.Stem.forward(o, x)), 3, 2, 1, false)
	for b, block := range m.Blocks {
		feats := []*tensor.Tensor{x}
		for _, ly := range block {
			in := feats[0]
			if len(feats) > 1 {
				in = o.cat(1, feats...)
			}
			h := ly.Conv1.forward(o, o.un(ops.Relu, ly.Norm1.forward(o, in)))
			feats = append(feats, ly.Conv2.forward(o, o.un(ops.Relu, h)))
		}
		x = o.cat(1, feats...)
		if b < len(m.Trans) {
			t := m.Trans[b]
			x = t.Conv.forward(o, o.un(ops.Relu, t.Norm.forward(o, x)))
			x = o.do(func() (*tensor.Tensor, error) { return ops.AvgPool2d(x, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}) })
		}
	}
	x = o.un(ops.Relu, m.Norm5.forward(o, x))
	return o.lin(m.FC, tvFlat(o, tvGAP(o, x)))
}

package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision VGG (11 / 13 / 16 / 19, with and without BatchNorm) and
// AlexNet: a features Sequential of convolutions (+ BatchNorm) + ReLU and
// max pools, an adaptive average pool to a fixed grid, and a classifier of
// three linears with ReLU (dropout is inactive in eval).
//
// VGG's layout follows from the features indices: a conv (+ bn) + ReLU
// takes 2 (3) slots, so a gap of one more slot before the next conv is a
// 2 x 2 max pool, and the features always end with one. AlexNet's
// kernels, strides and pools are fixed.

func init() {
	tvRegister(buildTVVGG, "vgg11", "vgg11_bn", "vgg13", "vgg13_bn", "vgg16", "vgg16_bn", "vgg19", "vgg19_bn")
	tvRegister(buildTVAlexNet, "alexnet")
}

// tvSeqLayer is one step of a features stack: a conv + ReLU, or a max pool.
type tvSeqLayer struct {
	Conv         *tvConv
	PoolK, PoolS int
}

type tvVGG struct {
	Features []tvSeqLayer
	Grid     int // adaptive pool output (7 for VGG, 6 for AlexNet)
	FC       [3]*nn.Linear
}

func buildTVVGG(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	idx := l.indices("features.")
	if len(idx) == 0 {
		return nil, fmt.Errorf("no features.* tensors")
	}
	m := &tvVGG{}
	bnStep := 2
	for _, i := range idx {
		if l.has(fmt.Sprintf("features.%d.running_mean", i)) {
			bnStep = 3
			break
		}
	}
	next := 0
	for _, i := range idx {
		p := fmt.Sprintf("features.%d", i)
		if l.has(p + ".running_mean") {
			continue // the BatchNorm after a conv
		}
		if i == next+1 {
			m.Features = append(m.Features, tvSeqLayer{PoolK: 2, PoolS: 2})
		} else if i != next {
			return nil, fmt.Errorf("unexpected features layout at %s", p)
		}
		bn := ""
		if bnStep == 3 {
			bn = fmt.Sprintf("features.%d", i+1)
		}
		m.Features = append(m.Features, tvSeqLayer{Conv: l.conv(p, bn, 1, 1, 1e-5)})
		next = i + bnStep
	}
	m.Features = append(m.Features, tvSeqLayer{PoolK: 2, PoolS: 2})
	return m, m.head(l, []int{0, 3, 6})
}

// head loads the classifier linears and the pool grid they imply.
func (m *tvVGG) head(l *tvLoader, fc []int) error {
	for i, j := range fc {
		m.FC[i] = l.linear(fmt.Sprintf("classifier.%d", j))
	}
	if l.err != nil {
		return l.err
	}
	C := 0
	for _, f := range m.Features {
		if f.Conv != nil {
			C = f.Conv.W.Dim(0)
		}
	}
	in := m.FC[0].W.Dim(1)
	g := int(math.Round(math.Sqrt(float64(in / C))))
	if g*g*C != in {
		return fmt.Errorf("classifier input %d is not %d channels on a square grid", in, C)
	}
	m.Grid = g
	return nil
}

func buildTVAlexNet(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	m := &tvVGG{Features: []tvSeqLayer{
		{Conv: l.conv("features.0", "", 4, 2, 0)}, {PoolK: 3, PoolS: 2},
		{Conv: l.conv("features.3", "", 1, 2, 0)}, {PoolK: 3, PoolS: 2},
		{Conv: l.conv("features.6", "", 1, 1, 0)},
		{Conv: l.conv("features.8", "", 1, 1, 0)},
		{Conv: l.conv("features.10", "", 1, 1, 0)}, {PoolK: 3, PoolS: 2},
	}}
	if l.err != nil {
		return nil, l.err
	}
	return m, m.head(l, []int{1, 4, 6})
}

func (m *tvVGG) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	for _, f := range m.Features {
		if f.Conv != nil {
			x = o.un(ops.Relu, f.Conv.forward(o, x))
		} else {
			x = tvMaxPool(o, x, f.PoolK, f.PoolS, 0, false)
		}
	}
	x = tvFlat(o, o.do(func() (*tensor.Tensor, error) { return ops.AdaptiveAvgPool2d(x, m.Grid, m.Grid) }))
	x = o.un(ops.Relu, o.lin(m.FC[0], x))
	x = o.un(ops.Relu, o.lin(m.FC[1], x))
	return o.lin(m.FC[2], x)
}

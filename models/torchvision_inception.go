package models

import (
	"fmt"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision GoogLeNet, Inception v3 and SqueezeNet.
//
// GoogLeNet and Inception v3 are BasicConv2d stacks (conv + BatchNorm eps
// 1e-3 + ReLU) with multi-branch modules concatenated on the channels.
// Their ImageNet weights are used with transform_input (torchvision's
// builders turn it on with weights): the ImageNet-normalised input is
// re-normalised to (x − 0.5) / 0.5 per channel. The auxiliary classifiers
// (in the weights files) are not used. Inception's average pools count the
// zero padding (F.avg_pool2d's default).
//
// SqueezeNet 1.0 / 1.1: a strided conv, Fire modules (squeeze 1 x 1,
// expand 1 x 1 and 3 x 3 concatenated) and ceil-mode max pools where the
// features indices skip a slot; the classifier is a 1 x 1 conv + ReLU +
// global average.

func init() {
	tvRegister(buildTVGoogLeNet, "googlenet")
	tvRegister(buildTVInception3, "inception_v3")
	tvRegister(buildTVSqueezeNet, "squeezenet1_0", "squeezenet1_1")
}

// basicConv loads a BasicConv2d (p.conv + p.bn, eps 1e-3). pad < 0 means
// (k − 1) / 2 on each axis.
func (l *tvLoader) basicConv(p string, stride, pad int) *tvConv {
	if l.err != nil {
		return nil
	}
	w, ok := l.hf[p+".conv.weight"]
	if !ok {
		l.fail("missing %s.conv.weight", p)
		return nil
	}
	pd := [2]int{pad, pad}
	if pad < 0 {
		pd = [2]int{(w.Dim(2) - 1) / 2, (w.Dim(3) - 1) / 2}
	}
	return l.convP(p+".conv", p+".bn", [2]int{stride, stride}, pd, 1e-3)
}

func tvConvRelu(o *iop, c *tvConv, x *tensor.Tensor) *tensor.Tensor {
	return o.un(ops.Relu, c.forward(o, x))
}

// tvChain runs convs (each + ReLU) one after another.
func tvChain(o *iop, x *tensor.Tensor, cs ...*tvConv) *tensor.Tensor {
	for _, c := range cs {
		x = tvConvRelu(o, c, x)
	}
	return x
}

// tvTransformInput is GoogLeNet / Inception's _transform_input.
func tvTransformInput(o *iop, x *tensor.Tensor) *tensor.Tensor {
	mean, std := [3]float64{0.485, 0.456, 0.406}, [3]float64{0.229, 0.224, 0.225}
	ch := make([]*tensor.Tensor, 3)
	for c := range 3 {
		ch[c] = o.affine(o.f2cont(o.narrow(x, 1, c, 1)), std[c]/0.5, (mean[c]-0.5)/0.5)
	}
	return o.cat(1, ch...)
}

// --- GoogLeNet ---------------------------------------------------------------

type tvGoogLeInception struct {
	B1     *tvConv
	B2, B3 [2]*tvConv
	B4     *tvConv // after a 3 x 3 / 1 max pool
}

type tvGoogLeNet struct {
	Conv1, Conv2, Conv3 *tvConv
	Inc                 []*tvGoogLeInception // 3a 3b 4a-4e 5a 5b
	FC                  *nn.Linear
}

func buildTVGoogLeNet(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	m := &tvGoogLeNet{Conv1: l.basicConv("conv1", 2, 3), Conv2: l.basicConv("conv2", 1, 0), Conv3: l.basicConv("conv3", 1, 1),
		FC: l.linear("fc")}
	for _, n := range []string{"3a", "3b", "4a", "4b", "4c", "4d", "4e", "5a", "5b"} {
		p := "inception" + n + "."
		m.Inc = append(m.Inc, &tvGoogLeInception{B1: l.basicConv(p+"branch1", 1, 0),
			B2: [2]*tvConv{l.basicConv(p+"branch2.0", 1, 0), l.basicConv(p+"branch2.1", 1, -1)},
			B3: [2]*tvConv{l.basicConv(p+"branch3.0", 1, 0), l.basicConv(p+"branch3.1", 1, -1)},
			B4: l.basicConv(p+"branch4.1", 1, 0)})
	}
	return m, nil
}

func (b *tvGoogLeInception) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.cat(1, tvConvRelu(o, b.B1, x), tvChain(o, x, b.B2[0], b.B2[1]), tvChain(o, x, b.B3[0], b.B3[1]),
		tvConvRelu(o, b.B4, tvMaxPool(o, x, 3, 1, 1, true)))
}

func (m *tvGoogLeNet) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = tvTransformInput(o, x)
	x = tvMaxPool(o, tvConvRelu(o, m.Conv1, x), 3, 2, 0, true)
	x = tvMaxPool(o, tvChain(o, x, m.Conv2, m.Conv3), 3, 2, 0, true)
	for i, b := range m.Inc {
		x = b.forward(o, x)
		switch i {
		case 1:
			x = tvMaxPool(o, x, 3, 2, 0, true)
		case 6:
			x = tvMaxPool(o, x, 2, 2, 0, true)
		}
	}
	return o.lin(m.FC, tvFlat(o, tvGAP(o, x)))
}

// --- Inception v3 ------------------------------------------------------------

// tvMixed is one InceptionA-E module: kind 'A' .. 'E' and its convs by
// name.
type tvMixed struct {
	Kind byte
	C    map[string]*tvConv
}

type tvInception3 struct {
	Stem  []*tvConv // 1a 2a 2b | pool | 3b 4a | pool
	Mixed []*tvMixed
	FC    *nn.Linear
}

func buildTVInception3(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	m := &tvInception3{Stem: []*tvConv{l.basicConv("Conv2d_1a_3x3", 2, 0), l.basicConv("Conv2d_2a_3x3", 1, 0),
		l.basicConv("Conv2d_2b_3x3", 1, 1), l.basicConv("Conv2d_3b_1x1", 1, 0), l.basicConv("Conv2d_4a_3x3", 1, 0)},
		FC: l.linear("fc")}
	kinds := map[byte][]string{
		'A': {"branch1x1", "branch5x5_1", "branch5x5_2", "branch3x3dbl_1", "branch3x3dbl_2", "branch3x3dbl_3", "branch_pool"},
		'B': {"branch3x3", "branch3x3dbl_1", "branch3x3dbl_2", "branch3x3dbl_3"},
		'C': {"branch1x1", "branch7x7_1", "branch7x7_2", "branch7x7_3", "branch7x7dbl_1", "branch7x7dbl_2", "branch7x7dbl_3",
			"branch7x7dbl_4", "branch7x7dbl_5", "branch_pool"},
		'D': {"branch3x3_1", "branch3x3_2", "branch7x7x3_1", "branch7x7x3_2", "branch7x7x3_3", "branch7x7x3_4"},
		'E': {"branch1x1", "branch3x3_1", "branch3x3_2a", "branch3x3_2b", "branch3x3dbl_1", "branch3x3dbl_2", "branch3x3dbl_3a",
			"branch3x3dbl_3b", "branch_pool"},
	}
	// The stride-2 reductions (no padding).
	strided := map[string]bool{"B.branch3x3": true, "B.branch3x3dbl_3": true, "D.branch3x3_2": true, "D.branch7x7x3_4": true}
	for _, mx := range []struct {
		name string
		kind byte
	}{{"5b", 'A'}, {"5c", 'A'}, {"5d", 'A'}, {"6a", 'B'}, {"6b", 'C'}, {"6c", 'C'}, {"6d", 'C'}, {"6e", 'C'}, {"7a", 'D'},
		{"7b", 'E'}, {"7c", 'E'}} {
		x := &tvMixed{Kind: mx.kind, C: map[string]*tvConv{}}
		for _, c := range kinds[mx.kind] {
			if strided[string(mx.kind)+"."+c] {
				x.C[c] = l.basicConv("Mixed_"+mx.name+"."+c, 2, 0)
			} else {
				x.C[c] = l.basicConv("Mixed_"+mx.name+"."+c, 1, -1)
			}
		}
		m.Mixed = append(m.Mixed, x)
	}
	return m, nil
}

func (b *tvMixed) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	c := b.C
	pool := func() *tensor.Tensor { return tvConvRelu(o, c["branch_pool"], tvAvgPoolPad(o, x, 3, 1, 1)) }
	maxp := func() *tensor.Tensor { return tvMaxPool(o, x, 3, 2, 0, false) }
	switch b.Kind {
	case 'A':
		return o.cat(1, tvConvRelu(o, c["branch1x1"], x), tvChain(o, x, c["branch5x5_1"], c["branch5x5_2"]),
			tvChain(o, x, c["branch3x3dbl_1"], c["branch3x3dbl_2"], c["branch3x3dbl_3"]), pool())
	case 'B':
		return o.cat(1, tvConvRelu(o, c["branch3x3"], x), tvChain(o, x, c["branch3x3dbl_1"], c["branch3x3dbl_2"], c["branch3x3dbl_3"]), maxp())
	case 'C':
		return o.cat(1, tvConvRelu(o, c["branch1x1"], x), tvChain(o, x, c["branch7x7_1"], c["branch7x7_2"], c["branch7x7_3"]),
			tvChain(o, x, c["branch7x7dbl_1"], c["branch7x7dbl_2"], c["branch7x7dbl_3"], c["branch7x7dbl_4"], c["branch7x7dbl_5"]), pool())
	case 'D':
		return o.cat(1, tvChain(o, x, c["branch3x3_1"], c["branch3x3_2"]),
			tvChain(o, x, c["branch7x7x3_1"], c["branch7x7x3_2"], c["branch7x7x3_3"], c["branch7x7x3_4"]), maxp())
	}
	// E
	b3 := tvConvRelu(o, c["branch3x3_1"], x)
	d := tvChain(o, x, c["branch3x3dbl_1"], c["branch3x3dbl_2"])
	return o.cat(1, tvConvRelu(o, c["branch1x1"], x),
		o.cat(1, tvConvRelu(o, c["branch3x3_2a"], b3), tvConvRelu(o, c["branch3x3_2b"], b3)),
		o.cat(1, tvConvRelu(o, c["branch3x3dbl_3a"], d), tvConvRelu(o, c["branch3x3dbl_3b"], d)), pool())
}

func (m *tvInception3) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = tvTransformInput(o, x)
	x = tvChain(o, x, m.Stem[0], m.Stem[1], m.Stem[2])
	x = tvChain(o, tvMaxPool(o, x, 3, 2, 0, false), m.Stem[3], m.Stem[4])
	x = tvMaxPool(o, x, 3, 2, 0, false)
	for _, b := range m.Mixed {
		x = b.forward(o, x)
	}
	return o.lin(m.FC, tvFlat(o, tvGAP(o, x)))
}

// --- SqueezeNet --------------------------------------------------------------

type tvFire struct{ Squeeze, E1, E3 *tvConv }

type tvSqueezeNet struct {
	Layers []any // *tvConv (stem, + ReLU), *tvFire, nil (ceil-mode 3 x 3 / 2 max pool)
	Final  *tvConv
}

func buildTVSqueezeNet(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	idx := l.indices("features.")
	if len(idx) == 0 || idx[0] != 0 {
		return nil, fmt.Errorf("no features.0 tensors")
	}
	m := &tvSqueezeNet{Final: l.conv("classifier.1", "", 1, 0, 0)}
	have := map[int]bool{}
	for _, i := range idx {
		have[i] = true
	}
	for i := 0; i <= idx[len(idx)-1]; i++ {
		p := fmt.Sprintf("features.%d", i)
		switch {
		case l.has(p + ".weight"):
			m.Layers = append(m.Layers, l.conv(p, "", 2, 0, 0))
		case l.has(p + ".squeeze.weight"):
			m.Layers = append(m.Layers, &tvFire{Squeeze: l.conv(p+".squeeze", "", 1, 0, 0),
				E1: l.conv(p+".expand1x1", "", 1, 0, 0), E3: l.conv(p+".expand3x3", "", 1, 1, 0)})
		case i == 1: // the stem's ReLU
		case !have[i]:
			m.Layers = append(m.Layers, nil)
		}
	}
	return m, nil
}

func (m *tvSqueezeNet) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	for _, ly := range m.Layers {
		switch v := ly.(type) {
		case *tvConv:
			x = tvConvRelu(o, v, x)
		case *tvFire:
			s := tvConvRelu(o, v.Squeeze, x)
			x = o.cat(1, tvConvRelu(o, v.E1, s), tvConvRelu(o, v.E3, s))
		default:
			x = tvMaxPool(o, x, 3, 2, 0, true)
		}
	}
	return tvFlat(o, tvGAP(o, tvConvRelu(o, m.Final, x)))
}

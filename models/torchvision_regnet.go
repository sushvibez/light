package models

import (
	"fmt"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision RegNet X / Y and ShuffleNet v2.
//
// RegNet: stem 3 x 3 / 2; trunk_output.block{s}.block{s}-{i} residual
// bottlenecks (f.a 1 x 1, f.b grouped 3 x 3 carrying the stage's stride 2
// on its first block, f.se (Y: ReLU / sigmoid), f.c 1 x 1 without
// activation; proj 1 x 1 on the shortcut when the shape changes), ReLU
// after the sum; global average and fc. Groups, widths, depths and SE all
// come from the weights.
//
// ShuffleNet v2: conv1 3 x 3 / 2 + max pool, stages 2-4 whose first unit
// (stride 2) runs both branches on the input and the others split the
// channels in half and transform the second half, each unit ending with a
// channel shuffle over two groups; conv5 1 x 1, global average, fc.

func init() {
	tvRegister(buildTVRegNet, "regnet_x_400mf", "regnet_x_800mf", "regnet_x_1_6gf", "regnet_x_3_2gf", "regnet_x_8gf",
		"regnet_x_16gf", "regnet_x_32gf", "regnet_y_400mf", "regnet_y_800mf", "regnet_y_1_6gf", "regnet_y_3_2gf",
		"regnet_y_8gf", "regnet_y_16gf", "regnet_y_32gf", "regnet_y_128gf")
	tvRegister(buildTVShuffleNet, "shufflenet_v2_x0_5", "shufflenet_v2_x1_0", "shufflenet_v2_x1_5", "shufflenet_v2_x2_0")
}

type tvRegBlock struct {
	A, B, C, Proj *tvConv
	SE            *tvSE
}

type tvRegNet struct {
	Stem   *tvConv
	Blocks []*tvRegBlock
	FC     *nn.Linear
}

func buildTVRegNet(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	m := &tvRegNet{Stem: l.conv("stem.0", "stem.1", 2, 1, 1e-5), FC: l.linear("fc")}
	for s := 1; ; s++ {
		p := fmt.Sprintf("trunk_output.block%d.block%d-", s, s)
		if !l.has(p + "0.f.a.0.weight") {
			if s == 1 {
				return nil, fmt.Errorf("no trunk_output.block1 tensors")
			}
			break
		}
		for i := 0; l.has(fmt.Sprintf("%s%d.f.a.0.weight", p, i)); i++ {
			q := fmt.Sprintf("%s%d.", p, i)
			stride := 1
			if i == 0 {
				stride = 2
			}
			b := &tvRegBlock{A: l.conv(q+"f.a.0", q+"f.a.1", 1, 0, 1e-5), B: l.conv(q+"f.b.0", q+"f.b.1", stride, 1, 1e-5),
				C: l.conv(q+"f.c.0", q+"f.c.1", 1, 0, 1e-5)}
			if l.has(q + "f.se.fc1.weight") {
				b.SE = l.se(q+"f.se", ops.Relu, ops.Sigmoid)
			}
			if l.has(q + "proj.0.weight") {
				b.Proj = l.conv(q+"proj.0", q+"proj.1", stride, 0, 1e-5)
			}
			m.Blocks = append(m.Blocks, b)
		}
	}
	return m, nil
}

func (m *tvRegNet) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = o.un(ops.Relu, m.Stem.forward(o, x))
	for _, b := range m.Blocks {
		h := o.un(ops.Relu, b.A.forward(o, x))
		h = o.un(ops.Relu, b.B.forward(o, h))
		if b.SE != nil {
			h = b.SE.forward(o, h)
		}
		h = b.C.forward(o, h)
		id := x
		if b.Proj != nil {
			id = b.Proj.forward(o, x)
		}
		x = o.un(ops.Relu, o.add(id, h))
	}
	return o.lin(m.FC, tvFlat(o, tvGAP(o, x)))
}

type tvShuffleUnit struct {
	B1 [2]*tvConv // stride-2 units: depthwise (+bn), 1 x 1 (+bn) + ReLU
	B2 [3]*tvConv // 1 x 1 + ReLU, depthwise, 1 x 1 + ReLU
}

type tvShuffleNet struct {
	Conv1, Conv5 *tvConv
	Units        []*tvShuffleUnit
	FC           *nn.Linear
}

func buildTVShuffleNet(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	m := &tvShuffleNet{Conv1: l.conv("conv1.0", "conv1.1", 2, 1, 1e-5), Conv5: l.conv("conv5.0", "conv5.1", 1, 0, 1e-5),
		FC: l.linear("fc")}
	for s := 2; s <= 4; s++ {
		p := fmt.Sprintf("stage%d.", s)
		n := l.count(p)
		if n == 0 {
			return nil, fmt.Errorf("no %s* tensors", p)
		}
		for i := range n {
			q := fmt.Sprintf("%s%d.", p, i)
			stride := 1
			u := &tvShuffleUnit{}
			if i == 0 {
				stride = 2
				u.B1 = [2]*tvConv{l.conv(q+"branch1.0", q+"branch1.1", 2, 1, 1e-5), l.conv(q+"branch1.2", q+"branch1.3", 1, 0, 1e-5)}
			}
			u.B2 = [3]*tvConv{l.conv(q+"branch2.0", q+"branch2.1", 1, 0, 1e-5), l.conv(q+"branch2.3", q+"branch2.4", stride, 1, 1e-5),
				l.conv(q+"branch2.5", q+"branch2.6", 1, 0, 1e-5)}
			m.Units = append(m.Units, u)
		}
	}
	return m, nil
}

func (u *tvShuffleUnit) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	branch2 := func(h *tensor.Tensor) *tensor.Tensor {
		h = o.un(ops.Relu, u.B2[0].forward(o, h))
		return o.un(ops.Relu, u.B2[2].forward(o, u.B2[1].forward(o, h)))
	}
	var out *tensor.Tensor
	if u.B1[0] != nil {
		b1 := o.un(ops.Relu, u.B1[1].forward(o, u.B1[0].forward(o, x)))
		out = o.cat(1, b1, branch2(x))
	} else {
		C := x.Dim(1)
		x1 := o.narrow(x, 1, 0, C/2)
		x2 := o.f2cont(o.narrow(x, 1, C/2, C-C/2))
		out = o.cat(1, x1, branch2(x2))
	}
	if o.err != nil {
		return nil
	}
	B, C, H, W := out.Dim(0), out.Dim(1), out.Dim(2), out.Dim(3)
	// channel_shuffle(out, 2)
	return o.reshape(o.perm(o.reshape(out, B, 2, C/2, H, W), 0, 2, 1, 3, 4), B, C, H, W)
}

func (m *tvShuffleNet) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = tvMaxPool(o, o.un(ops.Relu, m.Conv1.forward(o, x)), 3, 2, 1, false)
	for _, u := range m.Units {
		x = u.forward(o, x)
	}
	x = o.un(ops.Relu, m.Conv5.forward(o, x))
	return o.lin(m.FC, tvFlat(o, tvGAP(o, x)))
}

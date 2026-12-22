package models

import (
	"fmt"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision ConvNeXt (tiny / small / base / large): a 4 x 4 / 4 patch
// conv + LayerNorm2d stem; stages of CNBlocks (7 x 7 depthwise conv,
// LayerNorm over channels, linear 4x, GELU, linear, times the per-channel
// layer scale, plus the input) joined by LayerNorm2d + 2 x 2 / 2 conv
// downsamples; global average, LayerNorm2d and the linear head. LayerNorm
// eps 1e-6. Stage depths and widths come from the weights.

func init() {
	tvRegister(buildTVConvNeXt, "convnext_tiny", "convnext_small", "convnext_base", "convnext_large")
}

type tvCNBlock struct {
	DW       *tvConv
	Norm     idolNorm
	FC1, FC2 *nn.Linear
	Scale    *tensor.Tensor // (C,)
}

type tvConvNeXt struct {
	Stem      *tvConv
	StemNorm  idolNorm
	Stages    [][]*tvCNBlock
	DownNorms []idolNorm
	Downs     []*tvConv
	HeadNorm  idolNorm
	FC        *nn.Linear
}

const tvCNEps = 1e-6

// tvLN2d is LayerNorm2d: a LayerNorm over the channels of (B, C, H, W).
func tvLN2d(o *iop, n idolNorm, x *tensor.Tensor, eps float64) *tensor.Tensor {
	h := o.ln(o.f2cont(o.perm(x, 0, 2, 3, 1)), n.W, n.B, eps)
	return o.f2cont(o.perm(h, 0, 3, 1, 2))
}

func buildTVConvNeXt(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	m := &tvConvNeXt{Stem: l.conv("features.0.0", "", 4, 0, 0), StemNorm: l.norm("features.0.1"),
		HeadNorm: l.norm("classifier.0"), FC: l.linear("classifier.2")}
	for s := 1; ; s += 2 {
		p := fmt.Sprintf("features.%d.", s)
		n := l.count(p)
		if n == 0 {
			break
		}
		var st []*tvCNBlock
		for j := range n {
			q := fmt.Sprintf("%s%d.", p, j)
			b := &tvCNBlock{DW: l.conv(q+"block.0", "", 1, 3, 0), Norm: l.norm(q + "block.2"), FC1: l.linear(q + "block.3"),
				FC2: l.linear(q + "block.5")}
			if g := l.param(q + "layer_scale"); g != nil {
				b.Scale, l.err = g.Reshape(g.NumElements())
			}
			st = append(st, b)
		}
		m.Stages = append(m.Stages, st)
		d := fmt.Sprintf("features.%d.", s+1)
		if l.has(d + "1.weight") {
			m.DownNorms = append(m.DownNorms, l.norm(d+"0"))
			m.Downs = append(m.Downs, l.conv(d+"1", "", 2, 0, 0))
		}
	}
	if len(m.Stages) == 0 {
		return nil, fmt.Errorf("no features.1.* tensors")
	}
	return m, nil
}

func (b *tvCNBlock) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	h := o.f2cont(o.perm(b.DW.forward(o, x), 0, 2, 3, 1))
	h = o.ln(h, b.Norm.W, b.Norm.B, tvCNEps)
	h = o.lin(b.FC2, o.un(ops.GeluErf, o.lin(b.FC1, h)))
	h = o.f2cont(o.perm(o.mul(h, b.Scale), 0, 3, 1, 2))
	return o.add(x, h)
}

func (m *tvConvNeXt) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = tvLN2d(o, m.StemNorm, m.Stem.forward(o, x), tvCNEps)
	for i, st := range m.Stages {
		for _, b := range st {
			x = b.forward(o, x)
		}
		if i < len(m.Downs) {
			x = m.Downs[i].forward(o, tvLN2d(o, m.DownNorms[i], x, tvCNEps))
		}
	}
	x = tvLN2d(o, m.HeadNorm, tvGAP(o, x), tvCNEps)
	return o.lin(m.FC, tvFlat(o, x))
}

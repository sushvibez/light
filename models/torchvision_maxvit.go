package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision MaxViT (maxvit_t): a two-conv stem, then blocks of MaxVit
// layers, each an MBConv (BatchNorm pre-norm, 1 x 1 expand, depthwise 3 x
// 3 carrying the stride, SE with SiLU, 1 x 1 project; shortcut through a
// 3 x 3 / 2 average pool (zero padding counted) and a 1 x 1 conv when the
// shape changes) followed by window attention (non-overlapping P x P
// windows) and grid attention (a P x P grid of strided positions), each a
// pre-norm relative-position attention (scores scaled by the feature
// width, not the head width) and a GELU MLP. Classifier: global average,
// LayerNorm, linear, tanh, linear. BatchNorm eps 1e-3; heads, partition
// size and widths come from the weights. The input side must be a
// multiple of 32 · P / 2 (224 for P = 7).

func init() {
	tvRegister(buildTVMaxViT, "maxvit_t")
}

type tvMaxMB struct {
	PreNorm       *tvBN
	A, B, C, Proj *tvConv
	SE            *tvSE
	Stride        int
}

type tvMaxAttn struct {
	Norm1, Norm2 idolNorm
	QKV, Merge   *nn.Linear
	FC1, FC2     *nn.Linear
	Bias         *tensor.Tensor // (heads, P², P²)
	Heads, P     int
	Grid         bool
}

type tvMaxLayer struct {
	MB           *tvMaxMB
	Window, Grid *tvMaxAttn
}

type tvMaxViT struct {
	Stem0, Stem1 *tvConv
	Layers       []*tvMaxLayer
	Norm         idolNorm
	FC1, FC2     *nn.Linear
}

func (l *tvLoader) maxAttn(p string, grid bool) *tvMaxAttn {
	a := &tvMaxAttn{Norm1: l.norm(p + "attn_layer.0"), QKV: l.linear(p + "attn_layer.1.to_qkv"),
		Merge: l.linear(p + "attn_layer.1.merge"), Norm2: l.norm(p + "mlp_layer.0"), FC1: l.linear(p + "mlp_layer.1"),
		FC2: l.linear(p + "mlp_layer.3"), Grid: grid}
	tp := p + "attn_layer.1.relative_position_bias_table"
	tab, ok := l.hf[tp]
	if !ok {
		l.fail("missing %s", tp)
		return a
	}
	s, sq := tvWindowOf(tab.Dim(0))
	if !sq {
		l.fail("%s %v is not square", tp, tab.Shape())
		return a
	}
	a.Heads, a.P = tab.Dim(1), s
	if tv := l.host(tp); l.err == nil {
		a.Bias, l.err = swinRelBias(tv, a.Heads, s, l.dev)
	}
	return a
}

func buildTVMaxViT(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	const eps = 1e-3
	m := &tvMaxViT{Stem0: l.conv("stem.0.0", "stem.0.1", 2, 1, eps), Stem1: l.conv("stem.1.0", "", 1, 1, 0),
		Norm: l.norm("classifier.2"), FC1: l.linear("classifier.3"), FC2: l.linear("classifier.5")}
	nb := l.count("blocks.")
	if nb == 0 {
		return nil, fmt.Errorf("no blocks.* tensors")
	}
	for b := range nb {
		for i := range l.count(fmt.Sprintf("blocks.%d.layers.", b)) {
			p := fmt.Sprintf("blocks.%d.layers.%d.layers.", b, i)
			q := p + "MBconv."
			stride := 1
			if i == 0 {
				stride = 2
			}
			mb := &tvMaxMB{PreNorm: l.bn(q+"layers.pre_norm", eps), A: l.conv(q+"layers.conv_a.0", q+"layers.conv_a.1", 1, 0, eps),
				B:  l.conv(q+"layers.conv_b.0", q+"layers.conv_b.1", stride, 1, eps),
				SE: l.se(q+"layers.squeeze_excitation", ops.SiLU, ops.Sigmoid), C: l.conv(q+"layers.conv_c", "", 1, 0, 0), Stride: stride}
			switch {
			case l.has(q + "proj.1.weight"):
				mb.Proj = l.conv(q+"proj.1", "", 1, 0, 0)
			case l.has(q + "proj.0.weight"):
				mb.Proj = l.conv(q+"proj.0", "", 1, 0, 0)
			}
			m.Layers = append(m.Layers, &tvMaxLayer{MB: mb, Window: l.maxAttn(p+"window_attention.", false),
				Grid: l.maxAttn(p+"grid_attention.", true)})
		}
	}
	return m, nil
}

func (b *tvMaxMB) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	res := x
	if b.Stride == 2 {
		res = tvAvgPoolPad(o, res, 3, 2, 1)
	}
	if b.Proj != nil {
		res = b.Proj.forward(o, res)
	}
	h := b.PreNorm.forward(o, x)
	h = o.un(ops.GeluErf, b.A.forward(o, h))
	h = o.un(ops.GeluErf, b.B.forward(o, h))
	h = b.C.forward(o, b.SE.forward(o, h))
	return o.add(res, h)
}

// forward partitions x (B, C, H, W) into windows (or a grid), attends
// within each and departitions.
func (a *tvMaxAttn) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, C, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	p := a.P // window side
	if a.Grid {
		p = H / a.P // torchvision: n_partitions from the height
	}
	if p <= 0 || H%p != 0 || W%p != 0 {
		o.err = fmt.Errorf("maxvit: %d x %d map does not split into %d x %d partitions", H, W, p, p)
		return nil
	}
	hp, wp := H/p, W/p
	// WindowPartition: (B, hp·wp, p·p, C).
	t := o.reshape(o.perm(o.reshape(x, B, C, hp, p, wp, p), 0, 2, 4, 3, 5, 1), B, hp*wp, p*p, C)
	G, P := hp*wp, p*p
	if a.Grid {
		t = o.f2cont(o.perm(t, 0, 2, 1, 3))
		G, P = P, G
	}
	if P != a.P*a.P {
		o.err = fmt.Errorf("maxvit: %d positions per partition, the bias is for %d", P, a.P*a.P)
		return nil
	}
	flat := o.reshape(t, B*G, P, C)
	h := o.ln(flat, a.Norm1.W, a.Norm1.B, 1e-5)
	D := C / a.Heads
	qkv := o.perm(o.reshape(o.lin(a.QKV, h), B*G, P, 3, a.Heads, D), 2, 0, 3, 1, 4)
	q := o.reshape(o.narrow(qkv, 0, 0, 1), B*G, a.Heads, P, D)
	k := o.reshape(o.narrow(qkv, 0, 1, 1), B*G, a.Heads, P, D)
	v := o.reshape(o.narrow(qkv, 0, 2, 1), B*G, a.Heads, P, D)
	at := o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, a.Bias, 1/math.Sqrt(float64(C))) })
	flat = o.add(flat, o.lin(a.Merge, o.reshape(o.perm(at, 0, 2, 1, 3), B*G, P, C)))
	m := o.lin(a.FC2, o.un(ops.GeluErf, o.lin(a.FC1, o.ln(flat, a.Norm2.W, a.Norm2.B, 1e-5))))
	t = o.reshape(o.add(flat, m), B, G, P, C)
	if a.Grid {
		t = o.f2cont(o.perm(t, 0, 2, 1, 3))
	}
	// WindowDepartition back to (B, C, H, W).
	return o.reshape(o.perm(o.reshape(t, B, hp, wp, p, p, C), 0, 5, 1, 3, 2, 4), B, C, H, W)
}

func (m *tvMaxViT) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = m.Stem1.forward(o, o.un(ops.GeluErf, m.Stem0.forward(o, x)))
	for _, ly := range m.Layers {
		x = ly.Grid.forward(o, ly.Window.forward(o, ly.MB.forward(o, x)))
	}
	x = tvFlat(o, tvGAP(o, x))
	x = o.un(ops.Tanh, o.lin(m.FC1, o.ln(x, m.Norm.W, m.Norm.B, 1e-5)))
	return o.lin(m.FC2, x)
}

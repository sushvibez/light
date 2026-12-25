package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Torchvision's Multiscale Vision Transformers (torchvision.models.video
// mvit_v1_b, mvit_v2_s): a (3, 7, 7) Conv3d patch embedding with stride
// (2, 4, 4), a class token, 16 multiscale blocks with pooling attention
// (depthwise Conv3d + LayerNorm on q, k and v, the class token passed
// through the pooling), the class token through norm and head.
//
// v1 adds learned absolute (temporal + spatial + class) positions and
// projects the residual after the attention's norm2; v2 adds the
// decomposed relative positions (rel_pos_h / w / t) to the attention
// logits, the pooled q to the attention output (residual pooling, class
// token excluded) and projects norm1's output for the residual. Widths,
// heads (attention width / the pooling conv's channels) and the clip size
// come from the weights; the q and kv strides are the 16-block schedule
// both builders share (q (1, 2, 2) at blocks 1, 3 and 14; kv (1, 8, 8),
// (1, 4, 4) twice, (1, 2, 2) eleven times, (1, 1, 1) twice). The clip must
// be the size the weights were built for (16 x 224 x 224 for the
// releases).

var tvVideoMViT = TVVideoTransform{Crop: [2]int{224, 224}, Resize: [2]int{256, 0},
	Mean: [3]float32{0.45, 0.45, 0.45}, Std: [3]float32{0.225, 0.225, 0.225}}

func init() {
	tvVideoArchs["mvit_v1_b"] = buildTVMViT
	tvVideoArchs["mvit_v2_s"] = buildTVMViT
	tvVideoWeightsTable = append(tvVideoWeightsTable,
		TVVideoWeights{Arch: "mvit_v1_b", Name: "KINETICS400_V1", URL: "https://download.pytorch.org/models/mvit_v1_b-dbeb1030.pth",
			Transform: tvVideoMViT, Acc1: 78.477, Params: 36610672, Default: true},
		TVVideoWeights{Arch: "mvit_v2_s", Name: "KINETICS400_V1", URL: "https://download.pytorch.org/models/mvit_v2_s-ae3be167.pth",
			Transform: tvVideoMViT, Acc1: 80.757, Params: 34537744, Default: true},
	)
}

var (
	tvMViTStrideQ  = map[int]bool{1: true, 3: true, 14: true}
	tvMViTStrideKV = []int{8, 4, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1}
)

// tvDWConv3 is a depthwise Conv3d (no bias) as per-channel taps.
type tvDWConv3 struct {
	K, S, P [3]int
	taps    []*tensor.Tensor // (1, C, 1, 1, 1) per tap
}

func (l *tvLoader) dwConv3(name string, s [3]int) *tvDWConv3 {
	if l.err != nil {
		return nil
	}
	wt, ok := l.hf[name+".weight"]
	if !ok {
		l.fail("missing %s.weight", name)
		return nil
	}
	d := wt.Shape().Dims()
	if len(d) != 5 || d[1] != 1 {
		l.fail("%s.weight %v is not a depthwise 3-D kernel", name, d)
		return nil
	}
	c := &tvDWConv3{K: [3]int{d[2], d[3], d[4]}, S: s, P: [3]int{d[2] / 2, d[3] / 2, d[4] / 2}}
	w := l.host(name + ".weight")
	C, n := d[0], d[2]*d[3]*d[4]
	for t := range n {
		v := make([]float32, C)
		for ch := range C {
			v[ch] = w[ch*n+t]
		}
		tp, err := tensor.New(v, []int{1, C, 1, 1, 1}, l.dev)
		if err != nil {
			l.err = err
			return nil
		}
		c.taps = append(c.taps, tp)
	}
	return c
}

// forward convolves x (B, C, T, H, W): the zero-padded input split into
// its spatial stride phases once, each tap a shifted window of one phase
// times the tap's per-channel weights (temporal stride 1).
func (c *tvDWConv3) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	if c.S[0] != 1 {
		o.err = fmt.Errorf("mvit: temporal pooling stride %d", c.S[0])
		return nil
	}
	B, C, T, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	var out, need [3]int
	in := [3]int{T, H, W}
	for a := range 3 {
		out[a] = (in[a]+2*c.P[a]-c.K[a])/c.S[a] + 1
		need[a] = max(in[a]+2*c.P[a], c.K[a]-1+c.S[a]*(out[a]-1)+1)
		need[a] = (need[a] + c.S[a] - 1) / c.S[a] * c.S[a]
	}
	p := x
	for a := range 3 {
		if need[a] != in[a] {
			p = o.do(func() (*tensor.Tensor, error) { return ops.Pad(p, 2+a, c.P[a], need[a]-in[a]-c.P[a]) })
		}
	}
	sh, sw := c.S[1], c.S[2]
	Tp, Hp, Wp := need[0], need[1], need[2]
	phases := map[[2]int]*tensor.Tensor{}
	phase := func(py, px int) *tensor.Tensor {
		if sh == 1 && sw == 1 {
			return p
		}
		if t, ok := phases[[2]int{py, px}]; ok {
			return t
		}
		r := o.reshape(p, B, C*Tp, Hp/sh, sh, Wp/sw, sw)
		r = o.narrow(o.narrow(r, 3, py, 1), 5, px, 1)
		t := o.reshape(r, B, C, Tp, Hp/sh, Wp/sw)
		phases[[2]int{py, px}] = t
		return t
	}
	var acc *tensor.Tensor
	for kt := range c.K[0] {
		for ky := range c.K[1] {
			for kx := range c.K[2] {
				ph := phase(ky%sh, kx%sw)
				win := o.f2cont(o.narrow(o.narrow(o.narrow(ph, 2, kt, out[0]), 3, ky/sh, out[1]), 4, kx/sw, out[2]))
				t := o.mul(win, c.taps[(kt*c.K[1]+ky)*c.K[2]+kx])
				if acc == nil {
					acc = t
				} else {
					acc = o.add(acc, t)
				}
			}
		}
	}
	return acc
}

// tvMViTPool is Pool: the depthwise conv on every token but the class
// token, then the LayerNorm on all of them.
type tvMViTPool struct {
	Conv *tvDWConv3
	Norm idolNorm
}

// forward pools t (B, heads, 1 + T·H·W, D) on the thw grid.
func (p *tvMViTPool) forward(o *iop, t *tensor.Tensor, thw [3]int) (*tensor.Tensor, [3]int) {
	if o.err != nil {
		return nil, thw
	}
	B, h, N, D := t.Dim(0), t.Dim(1), t.Dim(2), t.Dim(3)
	cls := o.narrow(t, 2, 0, 1)
	x := o.perm(o.narrow(t, 2, 1, N-1), 0, 1, 3, 2)
	x = o.reshape(x, B*h, D, thw[0], thw[1], thw[2])
	x = p.Conv.forward(o, x)
	if o.err != nil {
		return nil, thw
	}
	nt := [3]int{x.Dim(2), x.Dim(3), x.Dim(4)}
	x = o.perm(o.reshape(x, B, h, D, nt[0]*nt[1]*nt[2]), 0, 1, 3, 2)
	x = o.cat(2, o.f2cont(cls), o.f2cont(x))
	return o.ln(x, p.Norm.W, p.Norm.B, 1e-6), nt
}

type tvMViTBlock struct {
	Norm1, Norm2        idolNorm
	QKV, Proj           *nn.Linear // attn.qkv, attn.project.0
	PoolQ, PoolK, PoolV *tvMViTPool
	FC1, FC2            *nn.Linear
	Project             *nn.Linear // the residual's width change, or nil
	SkipStride          [3]int     // pool_skip's MaxPool3d stride ((0, 0, 0): none)
	Heads, D            int
	RelH, RelW, RelT    []float32 // v2: (2·max(q, k) − 1, D) tables
	relCache            map[[6]int][3]*tensor.Tensor
}

type tvMViT struct {
	Patch    *tvConv3
	ClassTok *tensor.Tensor // (1, 1, C)
	Pos      *tensor.Tensor // v1: (1, 1 + T·H·W, C)
	PosTHW   [3]int
	Blocks   []*tvMViTBlock
	Norm     idolNorm
	Head     *nn.Linear
	V2       bool
	dev      device.Device
}

func buildTVMViT(l *tvLoader, _ string, _ TVOptions) (tvNet, error) {
	m := &tvMViT{Patch: l.conv3("conv_proj", "", 1, 0), Norm: l.norm("norm"), Head: l.linear("head.1"), dev: l.dev}
	if l.err != nil {
		return nil, l.err
	}
	for i, s := range []int{2, 4, 4} {
		m.Patch.Stride[i], m.Patch.Pad[i] = s, m.Patch.W.Dim(2+i)/2
	}
	cls := l.host("pos_encoding.class_token")
	if l.err != nil {
		return nil, l.err
	}
	C := len(cls)
	if m.ClassTok, l.err = tensor.New(cls, []int{1, 1, C}, l.dev); l.err != nil {
		return nil, l.err
	}
	m.V2 = l.has("blocks.0.attn.rel_pos_h")
	if !m.V2 {
		sp, tp, cp := l.host("pos_encoding.spatial_pos"), l.host("pos_encoding.temporal_pos"), l.host("pos_encoding.class_pos")
		if l.err != nil {
			return nil, l.err
		}
		hw, T := len(sp)/C, len(tp)/C
		side := int(math.Round(math.Sqrt(float64(hw))))
		if side*side != hw {
			return nil, fmt.Errorf("mvit: spatial_pos has %d positions, not a square", hw)
		}
		m.PosTHW = [3]int{T, side, side}
		pos := make([]float32, (1+T*hw)*C)
		copy(pos, cp)
		for t := range T {
			for s := range hw {
				row := pos[(1+t*hw+s)*C:]
				for c := range C {
					row[c] = tp[t*C+c] + sp[s*C+c]
				}
			}
		}
		if m.Pos, l.err = tensor.New(pos, []int{1, 1 + T*hw, C}, l.dev); l.err != nil {
			return nil, l.err
		}
	}
	n := l.count("blocks.")
	if n != len(tvMViTStrideKV) {
		return nil, fmt.Errorf("mvit: %d blocks; the stride schedule is for %d", n, len(tvMViTStrideKV))
	}
	for i := range n {
		q := fmt.Sprintf("blocks.%d.", i)
		b := &tvMViTBlock{Norm1: l.norm(q + "norm1"), Norm2: l.norm(q + "norm2"), QKV: l.linear(q + "attn.qkv"),
			Proj: l.linear(q + "attn.project.0"), FC1: l.linear(q + "mlp.0"), FC2: l.linear(q + "mlp.3")}
		sq := [3]int{1, 1, 1}
		if tvMViTStrideQ[i] {
			sq = [3]int{1, 2, 2}
			b.SkipStride = sq
		}
		skv := [3]int{1, tvMViTStrideKV[i], tvMViTStrideKV[i]}
		pool := func(name string, s [3]int) *tvMViTPool {
			p := q + "attn." + name
			if !l.has(p + ".pool.weight") {
				return nil
			}
			return &tvMViTPool{Conv: l.dwConv3(p+".pool", s), Norm: l.norm(p + ".norm_act.0")}
		}
		b.PoolQ, b.PoolK, b.PoolV = pool("pool_q", sq), pool("pool_k", skv), pool("pool_v", skv)
		if l.has(q + "project.weight") {
			b.Project = l.linear(q + "project")
		}
		if m.V2 {
			b.RelH, b.RelW, b.RelT = l.host(q+"attn.rel_pos_h"), l.host(q+"attn.rel_pos_w"), l.host(q+"attn.rel_pos_t")
		}
		if l.err != nil {
			return nil, l.err
		}
		if b.PoolK == nil {
			return nil, fmt.Errorf("mvit: %sattn.pool_k missing (needed for the head width)", q)
		}
		b.D = b.PoolK.Conv.taps[0].Dim(1)
		b.Heads = b.QKV.W.Dim(0) / 3 / b.D
		m.Blocks = append(m.Blocks, b)
	}
	return m, l.err
}

// relPos returns the (qt, D, kt), (qh, D, kh), (qw, D, kw) gathered
// relative position tables of _add_rel_pos (no interpolation: the tables
// must be 2·max(q, k) − 1 long).
func (b *tvMViTBlock) relPos(qthw, kthw [3]int, dev device.Device) ([3]*tensor.Tensor, error) {
	key := [6]int{qthw[0], qthw[1], qthw[2], kthw[0], kthw[1], kthw[2]}
	if r, ok := b.relCache[key]; ok {
		return r, nil
	}
	var out [3]*tensor.Tensor
	for a, tab := range [3][]float32{b.RelT, b.RelH, b.RelW} {
		qn, kn := qthw[a], kthw[a]
		L := len(tab) / b.D
		if L != 2*max(qn, kn)-1 {
			return out, fmt.Errorf("mvit: relative position table of %d for %d queries and %d keys (the clip must be the size the weights were built for)", L, qn, kn)
		}
		qr := math.Max(float64(kn)/float64(qn), 1)
		kr := math.Max(float64(qn)/float64(kn), 1)
		g := make([]float32, qn*b.D*kn) // (q, D, k)
		for i := range qn {
			for j := range kn {
				d := int(float32(float64(i)*qr - (float64(j)+(1-float64(kn)))*kr))
				for c := range b.D {
					g[(i*b.D+c)*kn+j] = tab[d*b.D+c]
				}
			}
		}
		t, err := tensor.New(g, []int{qn, b.D, kn}, dev)
		if err != nil {
			return out, err
		}
		out[a] = t
	}
	if b.relCache == nil {
		b.relCache = map[[6]int][3]*tensor.Tensor{}
	}
	b.relCache[key] = out
	return out, nil
}

// relBias is _add_rel_pos's addition as an attention mask (B, heads, Nq, Nk)
// (zero on the class token's row and column).
func (b *tvMViTBlock) relBias(o *iop, q *tensor.Tensor, qthw, kthw [3]int, dev device.Device) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	R, err := b.relPos(qthw, kthw, dev)
	if err != nil {
		o.err = err
		return nil
	}
	B, h, D := q.Dim(0), q.Dim(1), q.Dim(3)
	nq := qthw[0] * qthw[1] * qthw[2]
	kt, kh, kw := kthw[0], kthw[1], kthw[2]
	rq := o.reshape(o.narrow(q, 2, 1, nq), B, h, qthw[0], qthw[1], qthw[2], D)
	// The einsum along query axis a (rq's axis 2 + a): (q_a, rest, D) @
	// (q_a, D, k_a), then q_a back in place: (B·h, nq, k_a).
	along := func(a int, r *tensor.Tensor, kn int) *tensor.Tensor {
		perm := []int{2 + a, 0, 1}
		dims := []int{qthw[a], B, h}
		back := []int{1, 2}
		for i := range 3 {
			if i == a {
				back = append(back, 0)
				continue
			}
			perm = append(perm, 2+i)
			dims = append(dims, qthw[i])
			back = append(back, len(dims)-1)
		}
		perm, dims, back = append(perm, 5), append(dims, kn), append(back, 5)
		x := o.reshape(o.perm(rq, perm...), qthw[a], B*h*nq/qthw[a], D)
		y := o.do(func() (*tensor.Tensor, error) { return ops.MatMul(x, r) })
		return o.reshape(o.perm(o.reshape(y, dims...), back...), B*h, nq, kn)
	}
	rt := o.reshape(along(0, R[0], kt), B*h, nq, kt, 1, 1)
	rh := o.reshape(along(1, R[1], kh), B*h, nq, 1, kh, 1)
	rw := o.reshape(along(2, R[2], kw), B*h, nq, 1, 1, kw)
	rel := o.add(o.add(rh, rw), rt)
	rel = o.reshape(rel, B, h, nq, kt*kh*kw)
	rel = o.do(func() (*tensor.Tensor, error) { return ops.Pad(rel, 2, 1, 0) })
	return o.do(func() (*tensor.Tensor, error) { return ops.Pad(rel, 3, 1, 0) })
}

// attn is MultiscaleAttention on xn (B, N, C).
func (m *tvMViT) attn(o *iop, b *tvMViTBlock, xn *tensor.Tensor, thw [3]int) (*tensor.Tensor, [3]int) {
	if o.err != nil {
		return nil, thw
	}
	B, N := xn.Dim(0), xn.Dim(1)
	t := o.perm(o.reshape(o.lin(b.QKV, xn), B, N, 3, b.Heads, b.D), 2, 0, 3, 1, 4)
	q := o.reshape(o.narrow(t, 0, 0, 1), B, b.Heads, N, b.D)
	k := o.reshape(o.narrow(t, 0, 1, 1), B, b.Heads, N, b.D)
	v := o.reshape(o.narrow(t, 0, 2, 1), B, b.Heads, N, b.D)
	kthw := thw
	if b.PoolK != nil {
		k, kthw = b.PoolK.forward(o, k, thw)
	}
	if b.PoolV != nil {
		v, _ = b.PoolV.forward(o, v, thw)
	}
	if b.PoolQ != nil {
		q, thw = b.PoolQ.forward(o, q, thw)
	}
	var mask *tensor.Tensor
	if m.V2 {
		mask = b.relBias(o, q, thw, kthw, m.dev)
	}
	a := o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, mask, 1/math.Sqrt(float64(b.D))) })
	if o.err != nil {
		return nil, thw
	}
	nq := a.Dim(2)
	if m.V2 { // residual pooling, the class token excluded
		body := o.add(o.narrow(a, 2, 1, nq-1), o.narrow(q, 2, 1, nq-1))
		a = o.cat(2, o.f2cont(o.narrow(a, 2, 0, 1)), body)
	}
	a = o.reshape(o.perm(a, 0, 2, 1, 3), B, nq, b.Heads*b.D)
	return o.lin(b.Proj, a), thw
}

// skip is pool_skip: MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)) on every
// token of x (B, N, C) but the class token.
func (b *tvMViTBlock) skip(o *iop, x *tensor.Tensor, thw [3]int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, N, C := x.Dim(0), x.Dim(1), x.Dim(2)
	cls := o.f2cont(o.narrow(x, 1, 0, 1))
	y := o.reshape(o.perm(o.narrow(x, 1, 1, N-1), 0, 2, 1), B, C, thw[0], thw[1], thw[2])
	k := [3]int{1, 1, 1}
	p := [3]int{}
	for a, s := range b.SkipStride {
		if s > 1 {
			k[a], p[a] = s+1, (s+1)/2
		}
	}
	y = tvMaxPool3d(o, y, k, b.SkipStride, p)
	if o.err != nil {
		return nil
	}
	n := y.Dim(2) * y.Dim(3) * y.Dim(4)
	y = o.f2cont(o.perm(o.reshape(y, B, C, n), 0, 2, 1))
	return o.cat(1, cls, y)
}

func (m *tvMViT) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = m.Patch.forward(o, x)
	if o.err != nil {
		return nil
	}
	B, C := x.Dim(0), x.Dim(1)
	thw := [3]int{x.Dim(2), x.Dim(3), x.Dim(4)}
	if !m.V2 && thw != m.PosTHW {
		o.err = fmt.Errorf("mvit: %v tokens, the position embedding is for %v (the clip must be the size the weights were built for)", thw, m.PosTHW)
		return nil
	}
	t := o.f2cont(o.perm(o.reshape(x, B, C, thw[0]*thw[1]*thw[2]), 0, 2, 1))
	cls := m.ClassTok
	if B > 1 {
		cs := make([]*tensor.Tensor, B)
		for i := range cs {
			cs[i] = cls
		}
		cls = o.cat(0, cs...)
	}
	t = o.cat(1, cls, t)
	if m.Pos != nil {
		t = o.add(t, m.Pos)
	}
	for _, b := range m.Blocks {
		xn := o.ln(t, b.Norm1.W, b.Norm1.B, 1e-6)
		xa, nthw := m.attn(o, b, xn, thw)
		if b.Project != nil && m.V2 {
			t = o.lin(b.Project, xn)
		}
		if b.SkipStride[0] > 0 {
			t = b.skip(o, t, thw)
		}
		t = o.add(t, xa)
		xn2 := o.ln(t, b.Norm2.W, b.Norm2.B, 1e-6)
		if b.Project != nil && !m.V2 {
			t = o.lin(b.Project, xn2)
		}
		t = o.add(t, o.lin(b.FC2, o.un(ops.GeluErf, o.lin(b.FC1, xn2))))
		thw = nthw
	}
	t = o.ln(t, m.Norm.W, m.Norm.B, 1e-6)
	if o.err != nil {
		return nil
	}
	return o.lin(m.Head, o.reshape(o.narrow(t, 1, 0, 1), B, t.Dim(2)))
}

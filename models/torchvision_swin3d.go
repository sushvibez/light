package models

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Torchvision's Video Swin Transformer (torchvision.models.video.swin3d_t /
// s / b): a (2, 4, 4) patch Conv3d (input zero-padded to a multiple) +
// LayerNorm, stages of 3-D shifted window attention blocks (pre-norm, v1
// relative position bias) joined by 2-D patch merging on each frame, norm,
// the mean over (T, H, W), head. On an axis whose size fits in one window
// the window shrinks to the size and the shift drops to 0; the shrunk
// window's bias is the original relative_position_index's top-left corner,
// as torchvision takes it. Window size, heads and widths come from the
// weights.

var (
	tvImageNetMean = [3]float32{0.485, 0.456, 0.406}
	tvImageNetStd  = [3]float32{0.229, 0.224, 0.225}
	tvVideoSwin3D  = TVVideoTransform{Crop: [2]int{224, 224}, Resize: [2]int{256, 0}, Mean: tvImageNetMean, Std: tvImageNetStd}
)

func init() {
	for _, a := range []string{"swin3d_t", "swin3d_s", "swin3d_b"} {
		tvVideoArchs[a] = buildTVSwin3D
	}
	tvVideoWeightsTable = append(tvVideoWeightsTable,
		TVVideoWeights{Arch: "swin3d_t", Name: "KINETICS400_V1", URL: "https://download.pytorch.org/models/swin3d_t-7615ae03.pth",
			Transform: tvVideoSwin3D, Acc1: 77.715, Params: 28158070, Default: true},
		TVVideoWeights{Arch: "swin3d_s", Name: "KINETICS400_V1", URL: "https://download.pytorch.org/models/swin3d_s-da41c237.pth",
			Transform: tvVideoSwin3D, Acc1: 79.521, Params: 49816678, Default: true},
		TVVideoWeights{Arch: "swin3d_b", Name: "KINETICS400_V1", URL: "https://download.pytorch.org/models/swin3d_b_1k-24f7c7c6.pth",
			Transform: tvVideoSwin3D, Acc1: 79.427, Params: 88048984, Default: true},
		TVVideoWeights{Arch: "swin3d_b", Name: "KINETICS400_IMAGENET22K_V1", URL: "https://download.pytorch.org/models/swin3d_b_22k-7c6ae6fa.pth",
			Transform: tvVideoSwin3D, Acc1: 81.643, Params: 88048984},
	)
}

type tvSwin3DBlock struct {
	Norm1, Norm2 idolNorm
	QKV, Proj    *nn.Linear
	FC1, FC2     *nn.Linear
	Heads        int
	Odd          bool      // shifted by half a window
	table        []float32 // relative_position_bias_table (T, heads)
	bias         map[[3]int]*tensor.Tensor
}

type tvSwin3D struct {
	Patch     *tvConv3
	PatchNorm idolNorm
	Stages    [][]*tvSwin3DBlock
	Merges    []*nn.Linear
	MergeNorm []idolNorm
	Norm      idolNorm
	Head      *nn.Linear
	Win       [3]int
	index     []int // relative_position_index (V, V) of Win
	masks     map[[9]int]*tensor.Tensor
	dev       device.Device
}

// swin3DIndex is define_relative_position_index for window w: (V, V).
func swin3DIndex(w [3]int) []int {
	V := w[0] * w[1] * w[2]
	co := make([][3]int, V)
	for i := range V {
		co[i] = [3]int{i / (w[1] * w[2]), i / w[2] % w[1], i % w[2]}
	}
	idx := make([]int, V*V)
	for i := range V {
		for j := range V {
			d := co[i][0] - co[j][0] + w[0] - 1
			h := co[i][1] - co[j][1] + w[1] - 1
			x := co[i][2] - co[j][2] + w[2] - 1
			idx[i*V+j] = d*(2*w[1]-1)*(2*w[2]-1) + h*(2*w[2]-1) + x
		}
	}
	return idx
}

// swin3DWindow finds the window whose index has V x V entries and whose
// bias table has T rows, checked against the stored index when present.
// Without the index (V 0) it takes the square window (b == c) with the
// largest side whose table has T rows.
func swin3DWindow(V, T int, stored []float32) ([3]int, bool) {
	if V == 0 {
		for c := T; c >= 1; c-- {
			sq := (2*c - 1) * (2*c - 1)
			if sq > T || T%sq != 0 || (T/sq)%2 == 0 {
				continue
			}
			return [3]int{(T/sq + 1) / 2, c, c}, true
		}
		return [3]int{}, false
	}
	for a := 1; a <= V; a++ {
		for b := 1; a*b <= V; b++ {
			if V%(a*b) != 0 {
				continue
			}
			c := V / (a * b)
			w := [3]int{a, b, c}
			if (2*a-1)*(2*b-1)*(2*c-1) != T {
				continue
			}
			if stored == nil {
				return w, true
			}
			ok := true
			for i, v := range swin3DIndex(w) {
				if int(stored[i]) != v {
					ok = false
					break
				}
			}
			if ok {
				return w, true
			}
		}
	}
	return [3]int{}, false
}

func buildTVSwin3D(l *tvLoader, _ string, _ TVOptions) (tvNet, error) {
	m := &tvSwin3D{Patch: l.conv3("patch_embed.proj", "", 1, 0), PatchNorm: l.norm("patch_embed.norm"), Norm: l.norm("norm"),
		Head: l.linear("head"), dev: l.dev}
	if l.err != nil {
		return nil, l.err
	}
	for i := range 3 {
		m.Patch.Stride[i], m.Patch.Pad[i] = m.Patch.W.Dim(2+i), 0
	}
	const p0 = "features.0.0.attn."
	tab, ok := l.hf[p0+"relative_position_bias_table"]
	if !ok {
		return nil, fmt.Errorf("no %srelative_position_bias_table", p0)
	}
	var stored []float32
	V := 0
	if it, ok := l.hf[p0+"relative_position_index"]; ok {
		V = it.Dim(0)
		stored = l.host(p0 + "relative_position_index")
	}
	if m.Win, ok = swin3DWindow(V, tab.Dim(0), stored); !ok {
		return nil, fmt.Errorf("no 3-D window has %d tokens and a %d-row bias table", V, tab.Dim(0))
	}
	m.index = swin3DIndex(m.Win)
	for s := 0; l.count(fmt.Sprintf("features.%d.", s)) > 0; s += 2 {
		p := fmt.Sprintf("features.%d.", s)
		var st []*tvSwin3DBlock
		for j := range l.count(p) {
			q := fmt.Sprintf("%s%d.", p, j)
			b := &tvSwin3DBlock{Norm1: l.norm(q + "norm1"), Norm2: l.norm(q + "norm2"), QKV: l.linear(q + "attn.qkv"),
				Proj: l.linear(q + "attn.proj"), FC1: l.linear(q + "mlp.0"), FC2: l.linear(q + "mlp.3"), Odd: j%2 == 1}
			if t, ok := l.hf[q+"attn.relative_position_bias_table"]; ok && t.Dim(0) == tab.Dim(0) {
				b.Heads = t.Dim(1)
				b.table = l.host(q + "attn.relative_position_bias_table")
			} else {
				l.fail("%sattn.relative_position_bias_table missing or not %d rows", q, tab.Dim(0))
			}
			st = append(st, b)
		}
		if l.err != nil {
			return nil, l.err
		}
		m.Stages = append(m.Stages, st)
		d := fmt.Sprintf("features.%d.", s+1)
		if l.has(d + "reduction.weight") {
			m.Merges = append(m.Merges, l.linear(d+"reduction"))
			m.MergeNorm = append(m.MergeNorm, l.norm(d+"norm"))
		}
	}
	if len(m.Stages) == 0 {
		return nil, fmt.Errorf("no features.0.* tensors")
	}
	return m, l.err
}

// biasFor is the block's (heads, v, v) bias for window w (v = its volume):
// the table gathered by the full window's index, top-left v x v.
func (m *tvSwin3D) biasFor(b *tvSwin3DBlock, w [3]int) (*tensor.Tensor, error) {
	if t, ok := b.bias[w]; ok {
		return t, nil
	}
	V := m.Win[0] * m.Win[1] * m.Win[2]
	v := w[0] * w[1] * w[2]
	out := make([]float32, b.Heads*v*v)
	for i := range v {
		for j := range v {
			r := m.index[i*V+j] * b.Heads
			for h := range b.Heads {
				out[(h*v+i)*v+j] = b.table[r+h]
			}
		}
	}
	t, err := tensor.New(out, []int{b.Heads, v, v}, m.dev)
	if err != nil {
		return nil, err
	}
	if b.bias == nil {
		b.bias = map[[3]int]*tensor.Tensor{}
	}
	b.bias[w] = t
	return t, nil
}

// mask is _compute_attention_mask_3d for the padded size p, window w and
// shift s: 0 within a region, −100 across, (nW, 1, v, v).
func (m *tvSwin3D) mask(p, w, s [3]int) (*tensor.Tensor, error) {
	key := [9]int{p[0], p[1], p[2], w[0], w[1], w[2], s[0], s[1], s[2]}
	if t, ok := m.masks[key]; ok {
		return t, nil
	}
	// Python slices (0, −w), (−w, −s), (−s, None) per axis, assigned in
	// order; −0 is 0, so a zero shift leaves one region.
	var sl [3][3][2]int
	for a := range 3 {
		lo := p[a] - s[a]
		if s[a] == 0 {
			lo = 0
		}
		sl[a] = [3][2]int{{0, p[a] - w[a]}, {p[a] - w[a], lo}, {lo, p[a]}}
	}
	lab := make([]int, p[0]*p[1]*p[2])
	cnt := 0
	for _, d := range sl[0] {
		for _, h := range sl[1] {
			for _, x := range sl[2] {
				for z := d[0]; z < d[1]; z++ {
					for y := h[0]; y < h[1]; y++ {
						for xx := x[0]; xx < x[1]; xx++ {
							lab[(z*p[1]+y)*p[2]+xx] = cnt
						}
					}
				}
				cnt++
			}
		}
	}
	n := [3]int{p[0] / w[0], p[1] / w[1], p[2] / w[2]}
	v := w[0] * w[1] * w[2]
	nW := n[0] * n[1] * n[2]
	out := make([]float32, nW*v*v)
	win := make([]int, v)
	for wi := range nW {
		wz, wy, wx := wi/(n[1]*n[2]), wi/n[2]%n[1], wi%n[2]
		for t := range v {
			tz, ty, tx := t/(w[1]*w[2]), t/w[2]%w[1], t%w[2]
			win[t] = lab[((wz*w[0]+tz)*p[1]+wy*w[1]+ty)*p[2]+wx*w[2]+tx]
		}
		base := wi * v * v
		for i := range v {
			for j := range v {
				if win[i] != win[j] {
					out[base+i*v+j] = -100
				}
			}
		}
	}
	t, err := tensor.New(out, []int{nW, 1, v, v}, m.dev)
	if err != nil {
		return nil, err
	}
	if m.masks == nil {
		m.masks = map[[9]int]*tensor.Tensor{}
	}
	m.masks[key] = t
	return t, nil
}

// attn is shifted_window_attention_3d on x (B, T, H, W, C).
func (m *tvSwin3D) attn(o *iop, b *tvSwin3DBlock, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, C := x.Dim(0), x.Dim(4)
	size := [3]int{x.Dim(1), x.Dim(2), x.Dim(3)}
	w, s := m.Win, [3]int{}
	for a := range 3 {
		if b.Odd {
			s[a] = w[a] / 2
		}
		if size[a] <= w[a] {
			w[a], s[a] = size[a], 0
		}
	}
	var p [3]int
	for a := range 3 {
		p[a] = size[a] + (w[a]-size[a]%w[a])%w[a]
		if p[a] > size[a] {
			x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 1+a, 0, p[a]-size[a]) })
		}
	}
	shifted := s[0]+s[1]+s[2] > 0
	for a := range 3 {
		if s[a] > 0 {
			x = swinRoll(o, x, -s[a], 1+a)
		}
	}
	n := [3]int{p[0] / w[0], p[1] / w[1], p[2] / w[2]}
	v, nW := w[0]*w[1]*w[2], n[0]*n[1]*n[2]
	// (B·nt, wt, nh, wh, nw, ww·C) -> (B·nt, nh, nw, wt, wh, ww·C)
	win := o.perm(o.reshape(x, B*n[0], w[0], n[1], w[1], n[2], w[2]*C), 0, 2, 4, 1, 3, 5)
	win = o.reshape(win, B*nW, v, C)
	mask := o.do(func() (*tensor.Tensor, error) { return m.biasFor(b, w) })
	if shifted {
		sm := o.do(func() (*tensor.Tensor, error) { return m.mask(p, w, s) })
		mask = o.add(sm, mask) // (nW, heads, v, v)
		if B > 1 {
			ms := make([]*tensor.Tensor, B)
			for i := range ms {
				ms[i] = mask
			}
			mask = o.cat(0, ms...)
		}
	}
	a := o.lin(b.Proj, tvAttend(o, b.QKV, win, b.Heads, mask))
	h := o.perm(o.reshape(a, B*n[0], n[1], n[2], w[0], w[1], w[2]*C), 0, 3, 1, 4, 2, 5)
	h = o.reshape(h, B, p[0], p[1], p[2], C)
	for ax := range 3 {
		if s[ax] > 0 {
			h = swinRoll(o, h, s[ax], 1+ax)
		}
	}
	if p != size {
		h = o.f2cont(o.narrow(o.narrow(o.narrow(h, 1, 0, size[0]), 2, 0, size[1]), 3, 0, size[2]))
	}
	return h
}

// merge is PatchMerging on each frame of x (B, T, H, W, C).
func (m *tvSwin3D) merge(o *iop, i int, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, T := x.Dim(0), x.Dim(1)
	x = o.reshape(x, B*T, x.Dim(2), x.Dim(3), x.Dim(4))
	if x.Dim(1)%2 == 1 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 1, 0, 1) })
	}
	if x.Dim(2)%2 == 1 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, 0, 1) })
	}
	H, W, C := x.Dim(1), x.Dim(2), x.Dim(3)
	t := o.reshape(o.perm(o.reshape(x, B*T, H/2, 2, W/2, 2, C), 0, 1, 3, 4, 2, 5), B, T, H/2, W/2, 4*C)
	n := m.MergeNorm[i]
	return o.lin(m.Merges[i], o.ln(t, n.W, n.B, 1e-5))
}

func (m *tvSwin3D) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	for a := range 3 {
		k, n := m.Patch.Stride[a], x.Dim(2+a)
		if pad := (k - n%k) % k; pad > 0 {
			x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2+a, 0, pad) })
		}
	}
	x = o.f2cont(o.perm(m.Patch.forward(o, x), 0, 2, 3, 4, 1))
	x = o.ln(x, m.PatchNorm.W, m.PatchNorm.B, 1e-5)
	mlp := func(b *tvSwin3DBlock, h *tensor.Tensor) *tensor.Tensor {
		return o.lin(b.FC2, o.un(ops.GeluErf, o.lin(b.FC1, h)))
	}
	for i, st := range m.Stages {
		for _, b := range st {
			x = o.add(x, m.attn(o, b, o.ln(x, b.Norm1.W, b.Norm1.B, 1e-5)))
			x = o.add(x, mlp(b, o.ln(x, b.Norm2.W, b.Norm2.B, 1e-5)))
		}
		if i < len(m.Merges) {
			x = m.merge(o, i, x)
		}
	}
	x = o.ln(x, m.Norm.W, m.Norm.B, 1e-5)
	if o.err != nil {
		return nil
	}
	B, C := x.Dim(0), x.Dim(4)
	g := o.reshape(x, B, x.NumElements()/(B*C), C)
	g = o.do(func() (*tensor.Tensor, error) { return ops.Mean(g, ops.ReduceOptions{Axes: []int{1}}) })
	return o.lin(m.Head, o.reshape(g, B, C))
}

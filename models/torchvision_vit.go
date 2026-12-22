package models

import (
	"fmt"
	"math"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision ViT (b_16, b_32, l_16, l_32, h_14) and Swin Transformer v1 /
// v2 (t, s, b).
//
// ViT: conv_proj patches, the class token prepended, pos_embedding added
// (its length fixes the image size: 224, or 384 / 512 / 518 for the SWAG
// weights), pre-norm encoder layers (ln_1, nn.MultiheadAttention, ln_2,
// MLP with exact GELU), encoder.ln (eps 1e-6), the class token through
// heads.head (after heads.pre_logits + tanh when present). Heads per layer
// come from the architecture (12 for B, 16 for L and H) or TVOptions.Heads.
//
// Swin: 4 x 4 patch conv + LayerNorm, stages of window attention blocks
// (shifted by half a window on odd blocks; the shift drops to 0 on an axis
// whose padded size fits in one window) joined by patch merging, norm,
// global average, head. v1 is pre-norm with a learned relative position
// bias; v2 is post-norm with cosine attention (per-head logit scale), a
// continuous position bias MLP (16 · sigmoid), the key bias zeroed, and
// merging's norm after the reduction. Heads and window sizes come from the
// weights.

func init() {
	tvRegister(buildTVViT, "vit_b_16", "vit_b_32", "vit_l_16", "vit_l_32", "vit_h_14")
	tvRegister(buildTVSwin, "swin_t", "swin_s", "swin_b", "swin_v2_t", "swin_v2_s", "swin_v2_b")
}

// --- ViT ---------------------------------------------------------------------

type tvViTLayer struct {
	LN1, LN2 idolNorm
	QKV, Out *nn.Linear
	FC1, FC2 *nn.Linear
}

type tvViT struct {
	Patch     *tvConv
	ClassTok  *tensor.Tensor // (1, 1, C)
	Pos       *tensor.Tensor // (1, N+1, C)
	Layers    []*tvViTLayer
	LN        idolNorm
	PreLogits *nn.Linear
	Head      *nn.Linear
	Heads     int
}

func buildTVViT(l *tvLoader, arch string, opt TVOptions) (tvNet, error) {
	heads := opt.Heads
	if heads == 0 {
		heads = 16
		if strings.HasPrefix(arch, "vit_b") {
			heads = 12
		}
	}
	// nn.MultiheadAttention's in_proj_weight / _bias as a linear; the older
	// MLPBlock names linear_1 / linear_2.
	for k, v := range l.hf {
		nk := strings.Replace(strings.Replace(k, "in_proj_weight", "in_proj.weight", 1), "in_proj_bias", "in_proj.bias", 1)
		nk = strings.Replace(strings.Replace(nk, ".mlp.linear_1.", ".mlp.0.", 1), ".mlp.linear_2.", ".mlp.3.", 1)
		if nk != k {
			delete(l.hf, k)
			l.hf[nk] = v
		}
	}
	p := l.conv("conv_proj", "", 0, 0, 0)
	if l.err != nil {
		return nil, l.err
	}
	k := p.W.Dim(2)
	p.Stride = [2]int{k, k}
	m := &tvViT{Patch: p, ClassTok: l.param("class_token"), Pos: l.param("encoder.pos_embedding"), LN: l.norm("encoder.ln"),
		Head: l.linear("heads.head"), Heads: heads}
	if l.has("heads.pre_logits.weight") {
		m.PreLogits = l.linear("heads.pre_logits")
	}
	for i := 0; l.has(fmt.Sprintf("encoder.layers.encoder_layer_%d.ln_1.weight", i)); i++ {
		q := fmt.Sprintf("encoder.layers.encoder_layer_%d.", i)
		m.Layers = append(m.Layers, &tvViTLayer{LN1: l.norm(q + "ln_1"), LN2: l.norm(q + "ln_2"),
			QKV: l.linear(q + "self_attention.in_proj"), Out: l.linear(q + "self_attention.out_proj"),
			FC1: l.linear(q + "mlp.0"), FC2: l.linear(q + "mlp.3")})
	}
	if len(m.Layers) == 0 {
		return nil, fmt.Errorf("no encoder layers")
	}
	if C := m.ClassTok.Dim(2); C%heads != 0 {
		return nil, fmt.Errorf("width %d is not a multiple of %d heads", C, heads)
	}
	return m, nil
}

// tvAttend is multi-head self-attention of x (B, N, C) with a fused qkv
// linear: (B, N, C) before the output projection.
func tvAttend(o *iop, qkv *nn.Linear, x *tensor.Tensor, heads int, mask *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, N, C := x.Dim(0), x.Dim(1), x.Dim(2)
	D := C / heads
	t := o.perm(o.reshape(o.lin(qkv, x), B, N, 3, heads, D), 2, 0, 3, 1, 4)
	q := o.reshape(o.narrow(t, 0, 0, 1), B, heads, N, D)
	k := o.reshape(o.narrow(t, 0, 1, 1), B, heads, N, D)
	v := o.reshape(o.narrow(t, 0, 2, 1), B, heads, N, D)
	a := o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, mask, 1/math.Sqrt(float64(D))) })
	return o.reshape(o.perm(a, 0, 2, 1, 3), B, N, C)
}

func (m *tvViT) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	t := m.Patch.forward(o, x)
	if o.err != nil {
		return nil
	}
	B, C := t.Dim(0), t.Dim(1)
	n := t.Dim(2) * t.Dim(3)
	if n+1 != m.Pos.Dim(1) {
		o.err = fmt.Errorf("vit: %d patches, the position embedding has %d (image size %d x %d)", n, m.Pos.Dim(1)-1, x.Dim(2), x.Dim(3))
		return nil
	}
	t = o.f2cont(o.perm(o.reshape(t, B, C, n), 0, 2, 1))
	cls := m.ClassTok
	if B > 1 {
		cs := make([]*tensor.Tensor, B)
		for i := range cs {
			cs[i] = cls
		}
		cls = o.cat(0, cs...)
	}
	t = o.add(o.cat(1, cls, t), m.Pos)
	for _, ly := range m.Layers {
		h := o.ln(t, ly.LN1.W, ly.LN1.B, 1e-6)
		t = o.add(t, o.lin(ly.Out, tvAttend(o, ly.QKV, h, m.Heads, nil)))
		h = o.ln(t, ly.LN2.W, ly.LN2.B, 1e-6)
		t = o.add(t, o.lin(ly.FC2, o.un(ops.GeluErf, o.lin(ly.FC1, h))))
	}
	t = o.ln(t, m.LN.W, m.LN.B, 1e-6)
	c := o.reshape(o.narrow(t, 1, 0, 1), B, C)
	if m.PreLogits != nil {
		c = o.un(ops.Tanh, o.lin(m.PreLogits, c))
	}
	return o.lin(m.Head, c)
}

// --- Swin --------------------------------------------------------------------

type tvSwinBlock struct {
	Norm1, Norm2 idolNorm
	QKV, Proj    *nn.Linear
	FC1, FC2     *nn.Linear
	Heads, Win   int
	Odd          bool           // shifted by half a window
	Bias         *tensor.Tensor // (heads, N, N)
	Scale        *tensor.Tensor // v2: (1, heads, 1, 1) exp(clamped logit scale)
}

type tvSwin struct {
	Patch     *tvConv
	PatchNorm idolNorm
	Stages    [][]*tvSwinBlock
	Merges    []*nn.Linear
	MergeNorm []idolNorm
	Norm      idolNorm
	Head      *nn.Linear
	V2        bool
	ones      map[int]*tensor.Tensor
	masks     map[[5]int]*tensor.Tensor
	dev       device.Device
}

func buildTVSwin(l *tvLoader, arch string, _ TVOptions) (tvNet, error) {
	m := &tvSwin{Patch: l.conv("features.0.0", "", 0, 0, 0), PatchNorm: l.norm("features.0.2"), Norm: l.norm("norm"),
		Head: l.linear("head"), V2: strings.Contains(arch, "v2"), dev: l.dev}
	if l.err != nil {
		return nil, l.err
	}
	k := m.Patch.W.Dim(2)
	m.Patch.Stride = [2]int{k, k}
	for s := 1; l.count(fmt.Sprintf("features.%d.", s)) > 0; s += 2 {
		p := fmt.Sprintf("features.%d.", s)
		var st []*tvSwinBlock
		for j := range l.count(p) {
			q := fmt.Sprintf("%s%d.", p, j)
			b := &tvSwinBlock{Norm1: l.norm(q + "norm1"), Norm2: l.norm(q + "norm2"), QKV: l.linear(q + "attn.qkv"),
				Proj: l.linear(q + "attn.proj"), FC1: l.linear(q + "mlp.0"), FC2: l.linear(q + "mlp.3"), Odd: j%2 == 1}
			if m.V2 {
				l.swinV2Bias(q+"attn.", b)
			} else {
				l.swinV1Bias(q+"attn.", b)
			}
			st = append(st, b)
		}
		m.Stages = append(m.Stages, st)
		d := fmt.Sprintf("features.%d.", s+1)
		if l.has(d + "reduction.weight") {
			m.Merges = append(m.Merges, l.linear(d+"reduction"))
			m.MergeNorm = append(m.MergeNorm, l.norm(d+"norm"))
		}
	}
	if len(m.Stages) == 0 {
		return nil, fmt.Errorf("no features.1.* tensors")
	}
	return m, nil
}

func tvWindowOf(T int) (int, bool) {
	w := (int(math.Round(math.Sqrt(float64(T)))) + 1) / 2
	return w, (2*w-1)*(2*w-1) == T
}

func (l *tvLoader) swinV1Bias(p string, b *tvSwinBlock) {
	tab, ok := l.hf[p+"relative_position_bias_table"]
	if !ok {
		l.fail("missing %srelative_position_bias_table", p)
		return
	}
	w, sq := tvWindowOf(tab.Dim(0))
	if !sq {
		l.fail("%s: bias table %v is not square", p, tab.Shape())
		return
	}
	b.Heads, b.Win = tab.Dim(1), w
	if tv := l.host(p + "relative_position_bias_table"); l.err == nil {
		b.Bias, l.err = swinRelBias(tv, b.Heads, w, l.dev)
	}
}

// swinV2Bias evaluates the continuous position bias MLP on the log-spaced
// relative coordinates (host, F32) and the per-head logit scales.
func (l *tvLoader) swinV2Bias(p string, b *tvSwinBlock) {
	ls := l.host(p + "logit_scale")
	w1, b1 := l.host(p+"cpb_mlp.0.weight"), l.host(p+"cpb_mlp.0.bias")
	w2 := l.host(p + "cpb_mlp.2.weight")
	if l.err != nil {
		return
	}
	heads, hid := len(ls), len(b1)
	b.Heads = heads
	var coords []float32
	if l.has(p + "relative_coords_table") {
		ct := l.hf[p+"relative_coords_table"]
		w, sq := tvWindowOf(ct.NumElements() / 2)
		if !sq {
			l.fail("%s: relative_coords_table %v is not square", p, ct.Shape())
			return
		}
		b.Win, coords = w, l.host(p+"relative_coords_table")
	} else {
		l.fail("missing %srelative_coords_table (needed for the window size)", p)
		return
	}
	T := len(coords) / 2
	table := make([]float32, T*heads)
	h := make([]float32, hid)
	for t := range T {
		for j := range hid {
			v := b1[j] + w1[2*j]*coords[2*t] + w1[2*j+1]*coords[2*t+1]
			h[j] = max(v, 0)
		}
		for o := range heads {
			var s float32
			for j := range hid {
				s += w2[o*hid+j] * h[j]
			}
			table[t*heads+o] = s
		}
	}
	bias, err := swinRelBias(table, heads, b.Win, device.CPU())
	if err != nil {
		l.err = err
		return
	}
	bv := tensor.MustSlice[float32](bias)
	for i, v := range bv {
		bv[i] = float32(16 / (1 + math.Exp(-float64(v))))
	}
	if b.Bias, l.err = tensor.New(bv, []int{heads, b.Win * b.Win, b.Win * b.Win}, l.dev); l.err != nil {
		return
	}
	sc := make([]float32, heads)
	for i, v := range ls {
		sc[i] = float32(math.Exp(math.Min(float64(v), math.Log(100))))
	}
	b.Scale, l.err = tensor.New(sc, []int{1, heads, 1, 1}, l.dev)
	// The key bias is zeroed in the forward pass.
	if b.QKV != nil && b.QKV.B != nil {
		// (the loaded linear took the tensor out of the map)
		hb, err := b.QKV.B.To(device.CPU())
		if err == nil {
			hb, err = hb.Contiguous()
		}
		if err != nil {
			l.err = err
			return
		}
		bb := append([]float32(nil), tensor.MustSlice[float32](hb)...)
		C := len(bb) / 3
		for i := C; i < 2*C; i++ {
			bb[i] = 0
		}
		var nb *tensor.Tensor
		if nb, l.err = tensor.New(bb, []int{len(bb)}, l.dev); l.err == nil {
			b.QKV.B = nb
		}
	}
}

// swinMask is shifted_window_attention's mask for a (Hp, Wp) map, window
// ws and shifts (sh, sw): 0 within a region, −100 across, (nW, 1, N, N).
func (m *tvSwin) swinMask(Hp, Wp, ws, sh, sw int) (*tensor.Tensor, error) {
	key := [5]int{Hp, Wp, ws, sh, sw}
	if t, ok := m.masks[key]; ok {
		return t, nil
	}
	// Python slices (0, −ws), (−ws, −shift), (−shift, None), assigned in
	// order (an empty or full slice when shift is 0, as in torchvision).
	slices := func(n, shift int) [3][2]int {
		lo := n - shift // -shift as a start or stop; -0 is 0
		if shift == 0 {
			lo = 0
		}
		return [3][2]int{{0, n - ws}, {n - ws, lo}, {lo, n}}
	}
	hs, wsl := slices(Hp, sh), slices(Wp, sw)
	lab := make([]int, Hp*Wp)
	cnt := 0
	for _, h := range hs {
		for _, w := range wsl {
			for y := h[0]; y < h[1]; y++ {
				for x := w[0]; x < w[1]; x++ {
					lab[y*Wp+x] = cnt
				}
			}
			cnt++
		}
	}
	nh, nw, N := Hp/ws, Wp/ws, ws*ws
	out := make([]float32, nh*nw*N*N)
	win := make([]int, N)
	for wy := range nh {
		for wx := range nw {
			for t := range N {
				win[t] = lab[(wy*ws+t/ws)*Wp+wx*ws+t%ws]
			}
			base := (wy*nw + wx) * N * N
			for i := range N {
				for j := range N {
					if win[i] != win[j] {
						out[base+i*N+j] = -100
					}
				}
			}
		}
	}
	t, err := tensor.New(out, []int{nh * nw, 1, N, N}, m.dev)
	if err != nil {
		return nil, err
	}
	if m.masks == nil {
		m.masks = map[[5]int]*tensor.Tensor{}
	}
	m.masks[key] = t
	return t, nil
}

// onesD is a ones vector of length D (cosine attention's normalisation).
func (m *tvSwin) onesD(D int) (*tensor.Tensor, error) {
	if t, ok := m.ones[D]; ok {
		return t, nil
	}
	v := make([]float32, D)
	for i := range v {
		v[i] = float32(1 / math.Sqrt(float64(D)))
	}
	t, err := tensor.New(v, []int{D}, m.dev)
	if err != nil {
		return nil, err
	}
	if m.ones == nil {
		m.ones = map[int]*tensor.Tensor{}
	}
	m.ones[D] = t
	return t, nil
}

// attn is shifted_window_attention on x (B, H, W, C).
func (m *tvSwin) attn(o *iop, b *tvSwinBlock, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, H, W, C := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	ws := b.Win
	pr, pb := (ws-W%ws)%ws, (ws-H%ws)%ws
	if pb > 0 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 1, 0, pb) })
	}
	if pr > 0 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, 0, pr) })
	}
	Hp, Wp := H+pb, W+pr
	sh, sw := 0, 0
	if b.Odd {
		sh, sw = ws/2, ws/2
		if ws >= Hp {
			sh = 0
		}
		if ws >= Wp {
			sw = 0
		}
	}
	shifted := sh+sw > 0
	if sh > 0 {
		x = swinRoll(o, x, -sh, 1)
	}
	if sw > 0 {
		x = swinRoll(o, x, -sw, 2)
	}
	nh, nw, N := Hp/ws, Wp/ws, ws*ws
	Bw := B * nh * nw
	win := o.reshape(o.perm(o.reshape(x, B, nh, ws, nw, ws, C), 0, 1, 3, 2, 4, 5), Bw, N, C)
	mask := b.Bias
	if shifted {
		sm := o.do(func() (*tensor.Tensor, error) { return m.swinMask(Hp, Wp, ws, sh, sw) })
		mask = o.add(sm, b.Bias) // (nW, heads, N, N)
		if B > 1 {
			ms := make([]*tensor.Tensor, B)
			for i := range ms {
				ms[i] = mask
			}
			mask = o.cat(0, ms...)
		}
	}
	var a *tensor.Tensor
	if !m.V2 {
		a = tvAttend(o, b.QKV, win, b.Heads, mask)
	} else {
		D := C / b.Heads
		t := o.perm(o.reshape(o.lin(b.QKV, win), Bw, N, 3, b.Heads, D), 2, 0, 3, 1, 4)
		q := o.reshape(o.narrow(t, 0, 0, 1), Bw, b.Heads, N, D)
		k := o.reshape(o.narrow(t, 0, 1, 1), Bw, b.Heads, N, D)
		v := o.reshape(o.narrow(t, 0, 2, 1), Bw, b.Heads, N, D)
		ones := o.do(func() (*tensor.Tensor, error) { return m.onesD(D) })
		// F.normalize: x / ‖x‖ (RMSNorm times 1/√D).
		q = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(q, ones, 1e-30) })
		k = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(k, ones, 1e-30) })
		q = o.mul(q, b.Scale)
		a = o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, mask, 1) })
		a = o.reshape(o.perm(a, 0, 2, 1, 3), Bw, N, C)
	}
	a = o.lin(b.Proj, a)
	h := o.reshape(o.perm(o.reshape(a, B, nh, nw, ws, ws, C), 0, 1, 3, 2, 4, 5), B, Hp, Wp, C)
	if sh > 0 {
		h = swinRoll(o, h, sh, 1)
	}
	if sw > 0 {
		h = swinRoll(o, h, sw, 2)
	}
	if pb > 0 || pr > 0 {
		h = o.f2cont(o.narrow(o.narrow(h, 1, 0, H), 2, 0, W))
	}
	return h
}

func (m *tvSwin) block(o *iop, b *tvSwinBlock, x *tensor.Tensor) *tensor.Tensor {
	mlp := func(h *tensor.Tensor) *tensor.Tensor {
		return o.lin(b.FC2, o.un(ops.GeluErf, o.lin(b.FC1, h)))
	}
	if m.V2 {
		x = o.add(x, o.ln(m.attn(o, b, x), b.Norm1.W, b.Norm1.B, 1e-5))
		return o.add(x, o.ln(mlp(x), b.Norm2.W, b.Norm2.B, 1e-5))
	}
	x = o.add(x, m.attn(o, b, o.ln(x, b.Norm1.W, b.Norm1.B, 1e-5)))
	return o.add(x, mlp(o.ln(x, b.Norm2.W, b.Norm2.B, 1e-5)))
}

// merge is PatchMerging (v2: PatchMergingV2) on x (B, H, W, C), odd sizes
// zero-padded.
func (m *tvSwin) merge(o *iop, i int, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	if x.Dim(1)%2 == 1 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 1, 0, 1) })
	}
	if x.Dim(2)%2 == 1 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, 0, 1) })
	}
	B, H, W, C := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	// x0 (0,0), x1 (1,0), x2 (0,1), x3 (1,1) (row, column) on the channels.
	t := o.reshape(o.perm(o.reshape(x, B, H/2, 2, W/2, 2, C), 0, 1, 3, 4, 2, 5), B, H/2, W/2, 4*C)
	n := m.MergeNorm[i]
	if m.V2 {
		return o.ln(o.lin(m.Merges[i], t), n.W, n.B, 1e-5)
	}
	return o.lin(m.Merges[i], o.ln(t, n.W, n.B, 1e-5))
}

func (m *tvSwin) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = o.f2cont(o.perm(m.Patch.forward(o, x), 0, 2, 3, 1))
	x = o.ln(x, m.PatchNorm.W, m.PatchNorm.B, 1e-5)
	for i, st := range m.Stages {
		for _, b := range st {
			x = m.block(o, b, x)
		}
		if i < len(m.Merges) {
			x = m.merge(o, i, x)
		}
	}
	x = o.ln(x, m.Norm.W, m.Norm.B, 1e-5)
	if o.err != nil {
		return nil
	}
	x = tvGAP(o, o.f2cont(o.perm(x, 0, 3, 1, 2)))
	return o.lin(m.Head, tvFlat(o, x))
}

package models

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// DSINE (Bae & Davison, "Rethinking Inductive Biases for Surface Normal
// Estimation", CVPR 2024; hugoycj/DSINE-hub, the torch.hub repo AniGen's
// load_dsine uses, ckpts/dsine/dsine.pt): per-pixel camera-space surface
// normals of an RGB image. AniGen feeds DINOv2 the normal map (x flipped,
// mapped to [0, 1]) as stage 1's conditioning.
//
//	encoder   geffnet's tf_efficientnet_b5_ap (stem, 7 stages of
//	          depthwise-separable / inverted-residual blocks with
//	          squeeze-excite, SiLU, BN eps 1e-3, TF "same" padding: static
//	          k/2 at stride 1, dynamic asymmetric at stride 2), features
//	          after stages 2 and 4 and conv_head's (pre-BN) output
//	decoder   1x1 conv on [conv_head, uv/32], two bilinear-upsampling
//	          blocks (weight-standardised 3x3 convs, GroupNorm(8),
//	          LeakyReLU) to 1/8 resolution, three heads (3x3, ReLU, 1x1,
//	          ReLU, 1x1): normal, feature, GRU hidden state
//	refine    5 ConvGRU (5x5) steps: each pixel's 5x5 neighbours' normals
//	          rotated about an axis fixed by the predicted (dx, dy) and
//	          the ray geometry by a predicted angle, weighted and summed,
//	          then convex-upsampled x8 (softmax over 3x3 per sub-pixel)
//	ray ReLU  the normal kept at least 0.01 towards the camera ray
//
// The input is zero-padded to multiples of 32 (centred) and normalised with
// the ImageNet mean / std; the intrinsics default to a 60° field of view
// over the unpadded image (Predictor.infer_tensor). The convolutions run on
// the model's device; the depthwise convolutions, the refinement geometry
// and the convex upsampling run on the host.

// DSINE is the loaded network.
type DSINE struct {
	stem    dsConv
	blocks  [][]*dsBlock
	head    dsConv // conv_head (its BN is not used: the decoder reads the conv output)
	conv2   dsConv
	up      [2]dsUpGN
	normal  dsHead
	feature dsHead
	hidden  dsHead
	gru     [3]dsConv // convz, convr, convq
	prob    dsHead
	xy      dsHead
	angle   dsHead
	upProb  dsHead
	hid     int
	dev     device.Device
}

// dsConv is a 2-D convolution with any BatchNorm folded in. Depthwise
// convolutions (groups = channels) keep a host copy and run on the host.
type dsConv struct {
	W, B   *tensor.Tensor
	k, s   int
	same   bool // TF "same" padding (geffnet, pad_type same); else k/2
	dw     []float32
	dwBias []float32
	C      int
}

type dsBlock struct {
	ds       bool // DepthwiseSeparableConv (else InvertedResidual)
	pw, dw   dsConv
	pwl      dsConv
	seR, seE dsConv
	residual bool
}

type dsUpGN struct {
	c1, c2   dsConv // weight-standardised
	g1, g2   [2]*tensor.Tensor
	features int
}

type dsHead [3]dsConv

// LoadDSINE loads a DSINE checkpoint (dsine.pt: {"model": state dict}, or a
// bare state dict) onto dev.
func LoadDSINE(path string, dev device.Device) (*DSINE, error) {
	sd, err := pth.Load(path, "model", device.CPU())
	if err != nil {
		if sd, err = pth.Load(path, "", device.CPU()); err != nil {
			return nil, err
		}
	}
	l := &dsLoader{sd: sd, dev: dev}
	m := &DSINE{dev: dev}
	const e = "encoder.original_model."
	m.stem = l.conv(e+"conv_stem", e+"bn1", 2, true, false)
	// blocks.<stage>.<i>.*
	stages := map[int]int{}
	for k := range sd {
		if !strings.HasPrefix(k, e+"blocks.") {
			continue
		}
		f := strings.Split(k[len(e+"blocks."):], ".")
		s, err1 := strconv.Atoi(f[0])
		i, err2 := strconv.Atoi(f[1])
		if err1 != nil || err2 != nil {
			return nil, fmt.Errorf("dsine: unexpected key %s", k)
		}
		stages[s] = max(stages[s], i+1)
	}
	if len(stages) != 7 {
		return nil, fmt.Errorf("dsine: %d encoder stages, want 7 (EfficientNet)", len(stages))
	}
	strides := [7]int{1, 2, 2, 2, 1, 2, 1} // the EfficientNet arch's first-block strides
	for s := range 7 {
		var st []*dsBlock
		for i := range stages[s] {
			p := fmt.Sprintf("%sblocks.%d.%d.", e, s, i)
			stride := 1
			if i == 0 {
				stride = strides[s]
			}
			b := &dsBlock{}
			if _, ok := sd[p+"conv_pwl.weight"]; ok {
				b.pw = l.conv(p+"conv_pw", p+"bn1", 1, true, false)
				b.dw = l.conv(p+"conv_dw", p+"bn2", stride, true, true)
				b.pwl = l.conv(p+"conv_pwl", p+"bn3", 1, true, false)
				b.residual = stride == 1 && l.in(p+"conv_pw") == l.out(p+"conv_pwl")
			} else {
				b.ds = true
				b.dw = l.conv(p+"conv_dw", p+"bn1", stride, true, true)
				b.pwl = l.conv(p+"conv_pw", p+"bn2", 1, true, false)
				b.residual = stride == 1 && l.out(p+"conv_dw") == l.out(p+"conv_pw")
			}
			b.seR = l.conv(p+"se.conv_reduce", "", 1, false, false)
			b.seE = l.conv(p+"se.conv_expand", "", 1, false, false)
			st = append(st, b)
		}
		m.blocks = append(m.blocks, st)
	}
	m.head = l.conv(e+"conv_head", "", 1, true, false)
	m.conv2 = l.conv("decoder.conv2", "", 1, false, false)
	for i := range 2 {
		p := fmt.Sprintf("decoder.up%d._net.", i+1)
		u := dsUpGN{c1: l.convWS(p + "0"), c2: l.convWS(p + "3")}
		u.g1 = [2]*tensor.Tensor{l.t(p + "1.weight"), l.t(p + "1.bias")}
		u.g2 = [2]*tensor.Tensor{l.t(p + "4.weight"), l.t(p + "4.bias")}
		u.features = l.out(p + "0")
		m.up[i] = u
	}
	m.normal, m.feature, m.hidden = l.head("decoder.normal_head"), l.head("decoder.feature_head"), l.head("decoder.hidden_head")
	m.gru = [3]dsConv{l.conv("gru.convz", "", 1, false, false), l.conv("gru.convr", "", 1, false, false), l.conv("gru.convq", "", 1, false, false)}
	m.prob, m.xy, m.angle, m.upProb = l.head("prob_head"), l.head("xy_head"), l.head("angle_head"), l.head("up_prob_head")
	if l.err != nil {
		return nil, fmt.Errorf("dsine: %w", l.err)
	}
	m.hid = l.out("gru.convz")
	if n := l.out("up_prob_head.4"); n != 9*64 {
		return nil, fmt.Errorf("dsine: up_prob_head has %d outputs, want 576 (x8 convex upsampling)", n)
	}
	if n := l.out("prob_head.4"); n != 25 {
		return nil, fmt.Errorf("dsine: prob_head has %d outputs, want 25 (5x5 neighbours)", n)
	}
	return m, nil
}

type dsLoader struct {
	sd  map[string]*tensor.Tensor
	dev device.Device
	err error
}

func (l *dsLoader) host(name string) ([]float32, []int) {
	t, ok := l.sd[name]
	if !ok {
		if l.err == nil {
			l.err = fmt.Errorf("missing %s", name)
		}
		return nil, nil
	}
	if t.DType() != dtype.F32 {
		var err error
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			l.err = err
			return nil, nil
		}
	}
	c, err := t.Contiguous()
	if err != nil {
		l.err = err
		return nil, nil
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...), t.Shape().Dims()
}

func (l *dsLoader) up(v []float32, dims ...int) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	t, err := tensor.New(v, dims, l.dev)
	if err != nil {
		l.err = err
	}
	return t
}

func (l *dsLoader) t(name string) *tensor.Tensor {
	v, d := l.host(name)
	return l.up(v, d...)
}

func (l *dsLoader) out(conv string) int {
	if t, ok := l.sd[conv+".weight"]; ok {
		return t.Dim(0)
	}
	return 0
}

func (l *dsLoader) in(conv string) int {
	if t, ok := l.sd[conv+".weight"]; ok {
		return t.Dim(1)
	}
	return 0
}

// conv loads <name>.weight (out, in, k, k) (+ .bias) with the eval-mode
// BatchNorm <bn> (eps 1e-3, geffnet's TF default) folded in.
func (l *dsLoader) conv(name, bn string, stride int, same, depthwise bool) dsConv {
	w, d := l.host(name + ".weight")
	if l.err != nil {
		return dsConv{}
	}
	O, k := d[0], d[2]
	per := len(w) / O
	b := make([]float32, O)
	if _, ok := l.sd[name+".bias"]; ok {
		b, _ = l.host(name + ".bias")
	}
	if bn != "" {
		g, _ := l.host(bn + ".weight")
		beta, _ := l.host(bn + ".bias")
		mean, _ := l.host(bn + ".running_mean")
		vr, _ := l.host(bn + ".running_var")
		if l.err != nil {
			return dsConv{}
		}
		for o := range O {
			s := float64(g[o]) / math.Sqrt(float64(vr[o])+1e-3)
			for i := range per {
				w[o*per+i] = float32(float64(w[o*per+i]) * s)
			}
			b[o] = float32(float64(beta[o]) + (float64(b[o])-float64(mean[o]))*s)
		}
	}
	c := dsConv{k: k, s: stride, same: same, C: O}
	if depthwise {
		if d[1] != 1 {
			l.err = fmt.Errorf("%s: weight %v is not depthwise", name, d)
		}
		c.dw, c.dwBias = w, b
		return c
	}
	c.W, c.B = l.up(w, d...), l.up(b, O)
	return c
}

// convWS is DSINE's Conv2d_WS: the weight standardised per output channel
// (minus its mean, over its unbiased std + 1e-5), padding 1.
func (l *dsLoader) convWS(name string) dsConv {
	w, d := l.host(name + ".weight")
	b, _ := l.host(name + ".bias")
	if l.err != nil {
		return dsConv{}
	}
	O := d[0]
	per := len(w) / O
	for o := range O {
		r := w[o*per : (o+1)*per]
		m := 0.0
		for _, v := range r {
			m += float64(v)
		}
		m /= float64(per)
		ss := 0.0
		for _, v := range r {
			ss += (float64(v) - m) * (float64(v) - m)
		}
		sd := math.Sqrt(ss/float64(per-1)) + 1e-5
		for i, v := range r {
			r[i] = float32((float64(v) - m) / sd)
		}
	}
	return dsConv{W: l.up(w, d...), B: l.up(b, O), k: d[2], s: 1, C: O}
}

// head is get_prediction_head: conv 3x3, ReLU, conv 1x1, ReLU, conv 1x1.
func (l *dsLoader) head(p string) dsHead {
	return dsHead{l.conv(p+".0", "", 1, false, false), l.conv(p+".2", "", 1, false, false), l.conv(p+".4", "", 1, false, false)}
}

// samePad is geffnet's pad_same: total max((⌈i/s⌉ − 1)·s + k − i, 0), the
// smaller half first.
func samePad(i, k, s int) (int, int) {
	p := max((i+s-1)/s*s-s+k-i, 0)
	return p / 2, p - p/2
}

func (o *iop) dsConv(c *dsConv, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	pt, pb, pl, pr := c.k/2, c.k/2, c.k/2, c.k/2
	if c.same && c.s > 1 {
		pt, pb = samePad(x.Dim(2), c.k, c.s)
		pl, pr = samePad(x.Dim(3), c.k, c.s)
	}
	if c.dw != nil {
		return o.do(func() (*tensor.Tensor, error) { return dsDepthwise(x, c, pt, pb, pl, pr) })
	}
	if pt == pb && pl == pr {
		return o.do(func() (*tensor.Tensor, error) { return ops.Conv2d(x, c.W, c.B, [2]int{c.s, c.s}, [2]int{pt, pl}) })
	}
	x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, pt, pb) })
	x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 3, pl, pr) })
	return o.do(func() (*tensor.Tensor, error) { return ops.Conv2d(x, c.W, c.B, [2]int{c.s, c.s}, [2]int{0, 0}) })
}

// dsDepthwise is a depthwise convolution (groups = channels) on the host,
// zero padding (top, bottom, left, right), batch 1.
func dsDepthwise(x *tensor.Tensor, c *dsConv, pt, pb, pl, pr int) (*tensor.Tensor, error) {
	if x.Dim(0) != 1 || x.Dim(1) != c.C {
		return nil, fmt.Errorf("dsine: depthwise conv of %v, want (1, %d, H, W)", x.Shape(), c.C)
	}
	h, err := x.To(device.CPU())
	if err == nil {
		h, err = h.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	in := tensor.MustSlice[float32](h)
	C, H, W, k, s := c.C, x.Dim(2), x.Dim(3), c.k, c.s
	OH, OW := (H+pt+pb-k)/s+1, (W+pl+pr-k)/s+1
	out := make([]float32, C*OH*OW)
	var wg sync.WaitGroup
	sem := make(chan struct{}, 16)
	for ch := range C {
		wg.Add(1)
		sem <- struct{}{}
		go func(ch int) {
			defer wg.Done()
			defer func() { <-sem }()
			src := in[ch*H*W : (ch+1)*H*W]
			w := c.dw[ch*k*k : (ch+1)*k*k]
			dst := out[ch*OH*OW : (ch+1)*OH*OW]
			for oy := range OH {
				for ox := range OW {
					acc := c.dwBias[ch]
					for ky := range k {
						iy := oy*s + ky - pt
						if iy < 0 || iy >= H {
							continue
						}
						for kx := range k {
							ix := ox*s + kx - pl
							if ix < 0 || ix >= W {
								continue
							}
							acc += w[ky*k+kx] * src[iy*W+ix]
						}
					}
					dst[oy*OW+ox] = acc
				}
			}
		}(ch)
	}
	wg.Wait()
	return tensor.New(out, []int{1, C, OH, OW}, x.Device())
}

func (o *iop) dsHead(h *dsHead, x *tensor.Tensor) *tensor.Tensor {
	x = o.un(ops.Relu, o.dsConv(&h[0], x))
	x = o.un(ops.Relu, o.dsConv(&h[1], x))
	return o.dsConv(&h[2], x)
}

func (b *dsBlock) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	in := x
	if !b.ds {
		x = o.un(ops.SiLU, o.dsConv(&b.pw, x))
	}
	x = o.un(ops.SiLU, o.dsConv(&b.dw, x))
	se := o.do(func() (*tensor.Tensor, error) {
		return ops.Mean(x, ops.ReduceOptions{Axes: []int{2, 3}, KeepDims: true})
	})
	se = o.un(ops.SiLU, o.dsConv(&b.seR, se))
	se = o.un(ops.Sigmoid, o.dsConv(&b.seE, se))
	x = o.dsConv(&b.pwl, o.mul(x, se))
	if b.residual {
		x = o.add(x, in)
	}
	return x
}

func (u *dsUpGN) forward(o *iop, x, skip *tensor.Tensor) *tensor.Tensor {
	x = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(x, skip.Dim(2), skip.Dim(3), false) })
	x = o.cat(1, x, skip)
	gn := func(x *tensor.Tensor, g [2]*tensor.Tensor) *tensor.Tensor {
		x = o.do(func() (*tensor.Tensor, error) { return ops.GroupNorm(x, g[0], g[1], 8, 1e-5) })
		return o.do(func() (*tensor.Tensor, error) { return ops.LeakyReLU(x, 0.01) })
	}
	x = gn(o.dsConv(&u.c1, x), u.g1)
	return gn(o.dsConv(&u.c2, x), u.g2)
}

// DSINEIntrinsics is get_intrins_from_fov: fx = fy = (max(H, W) / 2) /
// tan(fov / 2), principal point (W / 2 − 0.5, H / 2 − 0.5).
func DSINEIntrinsics(fovDeg float64, H, W int) [4]float64 {
	f := float64(max(H, W)) / 2 / math.Tan(fovDeg*math.Pi/360)
	return [4]float64{f, f, float64(W)/2 - 0.5, float64(H)/2 - 0.5}
}

// Normals is Predictor.infer_tensor: the unit normals (1, 3, H, W) of the
// image (1, 3, H, W) in [0, 1] (camera frame: x right, y down, z towards
// the camera... as DSINE predicts them), with the 60° field-of-view
// intrinsics. Batch 1.
func (m *DSINE) Normals(img *tensor.Tensor) (*tensor.Tensor, error) {
	if img.Rank() != 4 || img.Dim(0) != 1 || img.Dim(1) != 3 {
		return nil, fmt.Errorf("dsine: image %v, want (1, 3, H, W)", img.Shape())
	}
	H, W := img.Dim(2), img.Dim(3)
	return m.NormalsWithIntrinsics(img, DSINEIntrinsics(60, H, W))
}

// NormalsWithIntrinsics is Normals with (fx, fy, cx, cy) of the unpadded
// image.
func (m *DSINE) NormalsWithIntrinsics(img *tensor.Tensor, intr [4]float64) (*tensor.Tensor, error) {
	H, W := img.Dim(2), img.Dim(3)
	pad := func(n int) (int, int) {
		if n%32 == 0 {
			return 0, 0
		}
		p := 32*(n/32+1) - n
		return p / 2, p - p/2
	}
	l, r := pad(W)
	t, b := pad(H)
	o := &iop{}
	x := o.do(func() (*tensor.Tensor, error) { return img.To(m.dev) })
	if x != nil && x.DType() != dtype.F32 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Cast(x, dtype.F32) })
	}
	x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 3, l, r) })
	x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, t, b) })
	mean := o.do(func() (*tensor.Tensor, error) {
		return tensor.New([]float32{0.485, 0.456, 0.406}, []int{1, 3, 1, 1}, m.dev)
	})
	std := o.do(func() (*tensor.Tensor, error) {
		return tensor.New([]float32{1 / 0.229, 1 / 0.224, 1 / 0.225}, []int{1, 3, 1, 1}, m.dev)
	})
	x = o.mul(o.sub(x, mean), std)
	if o.err != nil {
		return nil, o.err
	}
	// forward: intrins[:, :2, 2] += 0.5 after the padding shift.
	in := [4]float64{intr[0], intr[1], intr[2] + float64(l) + 0.5, intr[3] + float64(t) + 0.5}
	full, err := m.forward(x, in)
	if err != nil {
		return nil, err
	}
	PH, PW := H+t+b, W+l+r
	out := make([]float32, 3*H*W)
	for c := range 3 {
		for y := range H {
			copy(out[(c*H+y)*W:(c*H+y+1)*W], full[(c*PH+y+t)*PW+l:(c*PH+y+t)*PW+l+W])
		}
	}
	return tensor.New(out, []int{1, 3, H, W}, img.Device())
}

// dsRays holds get_ray's per-pixel (u, v) and unit ray at one resolution.
type dsRays struct {
	H, W   int
	fu, fv float64
	cu, cv float64
	uv     []float32 // (2, H, W)
	ray    []float32 // (3, H, W), unit
}

func dsGetRays(in [4]float64, H, W, oH, oW int) *dsRays {
	r := &dsRays{H: H, W: W}
	sx, sy := float64(W)/float64(oW), float64(H)/float64(oH)
	r.fu, r.cu = in[0]*sx, in[2]*sx
	r.fv, r.cv = in[1]*sy, in[3]*sy
	r.uv = make([]float32, 2*H*W)
	r.ray = make([]float32, 3*H*W)
	for y := range H {
		for x := range W {
			u := float32((float64(x) + 0.5 - r.cu) / r.fu)
			v := float32((float64(y) + 0.5 - r.cv) / r.fv)
			i := y*W + x
			r.uv[i], r.uv[H*W+i] = u, v
			n := float32(math.Sqrt(float64(u*u + v*v + 1)))
			n = max(n, 1e-12)
			r.ray[i], r.ray[H*W+i], r.ray[2*H*W+i] = u/n, v/n, 1/n
		}
	}
	return r
}

func (m *DSINE) forward(x *tensor.Tensor, in [4]float64) ([]float32, error) {
	o := &iop{}
	oH, oW := x.Dim(2), x.Dim(3)
	// Encoder: features after stages 2 (1/8) and 4 (1/16), conv_head (1/32).
	h := o.un(ops.SiLU, o.dsConv(&m.stem, x))
	var f8, f16 *tensor.Tensor
	for s, st := range m.blocks {
		for _, b := range st {
			h = b.forward(o, h)
		}
		switch s {
		case 2:
			f8 = h
		case 4:
			f16 = h
		}
	}
	f32 := o.dsConv(&m.head, h)
	if o.err != nil {
		return nil, o.err
	}
	rays := func(div int) (*dsRays, *tensor.Tensor) {
		r := dsGetRays(in, oH/div, oW/div, oH, oW)
		t := o.do(func() (*tensor.Tensor, error) { return tensor.New(r.uv, []int{1, 2, r.H, r.W}, m.dev) })
		return r, t
	}
	_, uv32 := rays(32)
	_, uv16 := rays(16)
	r8, uv8 := rays(8)
	// Decoder.
	d0 := o.dsConv(&m.conv2, o.cat(1, f32, uv32))
	d1 := m.up[0].forward(o, d0, o.cat(1, f16, uv16))
	feat := m.up[1].forward(o, d1, o.cat(1, f8, uv8))
	feat = o.cat(1, feat, uv8)
	nrm := o.toHost(o.dsHead(&m.normal, feat))
	fmap := o.cat(1, o.dsHead(&m.feature, feat), uv8)
	hid := o.dsHead(&m.hidden, feat)
	if o.err != nil {
		return nil, o.err
	}
	H, W := r8.H, r8.W
	HW := H * W
	pred := make([]float32, 3*HW)
	for i := range HW {
		v := dsNormalize([3]float32{nrm[i], nrm[HW+i], nrm[2*HW+i]})
		v = dsRayReLU(v, [3]float32{r8.ray[i], r8.ray[HW+i], r8.ray[2*HW+i]})
		pred[i], pred[HW+i], pred[2*HW+i] = v[0], v[1], v[2]
	}
	var up []float32
	for range 5 {
		hx := o.cat(1, hid, fmap)
		z := o.un(ops.Sigmoid, o.dsConv(&m.gru[0], hx))
		rr := o.un(ops.Sigmoid, o.dsConv(&m.gru[1], hx))
		q := o.un(ops.Tanh, o.dsConv(&m.gru[2], o.cat(1, o.mul(rr, hid), fmap)))
		// h = (1 − z)·h + z·q = h + z·(q − h)
		hid = o.add(hid, o.mul(z, o.sub(q, hid)))
		hu := o.cat(1, hid, uv8)
		prob := o.toHost(o.un(ops.Sigmoid, o.dsHead(&m.prob, hu)))
		xy := o.toHost(o.dsHead(&m.xy, hu))
		ang := o.toHost(o.un(ops.Sigmoid, o.dsHead(&m.angle, hu)))
		mask := o.toHost(o.dsHead(&m.upProb, hu))
		if o.err != nil {
			return nil, o.err
		}
		pred = dsRefine(pred, prob, xy, ang, r8)
		up = dsConvexUp(pred, mask, H, W, 8)
	}
	return up, nil
}

func dsNormalize(v [3]float32) [3]float32 {
	n := float32(math.Sqrt(float64(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])))
	n = max(n, 1e-12)
	return [3]float32{v[0] / n, v[1] / n, v[2] / n}
}

// dsRayReLU is RayReLU(eps 0.01): n + ray·(max(cos − ε, 0) + ε − cos),
// normalised, with cos the cosine similarity of n and the ray.
func dsRayReLU(n, ray [3]float32) [3]float32 {
	nn := math.Sqrt(float64(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]))
	rn := math.Sqrt(float64(ray[0]*ray[0] + ray[1]*ray[1] + ray[2]*ray[2]))
	dot := float64(n[0]*ray[0] + n[1]*ray[1] + n[2]*ray[2])
	cos := float32(dot / math.Max(nn, 1e-8) / math.Max(rn, 1e-8))
	d := max(cos-0.01, 0) + 0.01 - cos
	return dsNormalize([3]float32{n[0] + ray[0]*d, n[1] + ray[1]*d, n[2] + ray[2]*d})
}

// dsRefine is the geometry of DSINE.refine for one step: each pixel's
// 5x5 neighbours' normals (replicate padding) rotated, ray-ReLU'd and
// averaged with the predicted weights.
func dsRefine(pred, prob, xy, ang []float32, r *dsRays) []float32 {
	H, W := r.H, r.W
	HW := H * W
	out := make([]float32, 3*HW)
	var wg sync.WaitGroup
	for y0 := 0; y0 < H; y0 += 8 {
		wg.Add(1)
		go func(y0 int) {
			defer wg.Done()
			for y := y0; y < min(y0+8, H); y++ {
				for x := range W {
					i := y*W + x
					ray := [3]float32{r.ray[i], r.ray[HW+i], r.ray[2*HW+i]}
					var acc [3]float32
					for k := range 25 {
						yy := min(max(y+k/5-2, 0), H-1)
						xx := min(max(x+k%5-2, 0), W-1)
						j := yy*W + xx
						n := [3]float32{pred[j], pred[HW+j], pred[2*HW+j]}
						dx, dy := xy[k*HW+i], xy[(25+k)*HW+i]
						dn := max(float32(math.Sqrt(float64(dx*dx+dy*dy))), 1e-12)
						dx, dy = dx/dn, dy/dn
						fu, fv := float32(r.fu), float32(r.fv)
						du, dv := dx/fu, dy/fv
						tu := (float32(xx) + 0.5 + dx - float32(r.cu)) / fu
						tv := (float32(yy) + 0.5 + dy - float32(r.cv)) / fv
						num := -(du*n[0] + dv*n[1])
						den := tu*n[0] + tv*n[1] + n[2]
						if den > -1e-8 && den < 1e-8 {
							switch {
							case den > 0:
								den = 1e-8
							case den < 0:
								den = -1e-8
							}
						}
						dz := num / den
						ax := [3]float32{du + dz*tu, dv + dz*tv, dz}
						an := float32(math.Sqrt(float64(ax[0]*ax[0] + ax[1]*ax[1] + ax[2]*ax[2])))
						an = max(an, 1e-12)
						ax = [3]float32{ax[0] / an, ax[1] / an, ax[2] / an}
						for _, v := range ax {
							if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
								ax = [3]float32{}
								break
							}
						}
						a := ang[k*HW+i] * math.Pi
						rot := dsAxisAngle([3]float32{ax[0] * a, ax[1] * a, ax[2] * a})
						v := [3]float32{
							rot[0]*n[0] + rot[1]*n[1] + rot[2]*n[2],
							rot[3]*n[0] + rot[4]*n[1] + rot[5]*n[2],
							rot[6]*n[0] + rot[7]*n[1] + rot[8]*n[2],
						}
						v = dsRayReLU(dsNormalize(v), ray)
						p := prob[k*HW+i]
						acc[0] += p * v[0]
						acc[1] += p * v[1]
						acc[2] += p * v[2]
					}
					v := dsNormalize(acc)
					out[i], out[HW+i], out[2*HW+i] = v[0], v[1], v[2]
				}
			}
		}(y0)
	}
	wg.Wait()
	return out
}

// dsAxisAngle is PyTorch3D's axis_angle_to_matrix (via the quaternion),
// row-major 3x3.
func dsAxisAngle(aa [3]float32) [9]float32 {
	ang := float32(math.Sqrt(float64(aa[0]*aa[0] + aa[1]*aa[1] + aa[2]*aa[2])))
	half := ang * 0.5
	var s float32
	if ang < 1e-6 {
		s = 0.5 - ang*ang/48
	} else {
		s = float32(math.Sin(float64(half))) / ang
	}
	r, i, j, k := float32(math.Cos(float64(half))), aa[0]*s, aa[1]*s, aa[2]*s
	ts := 2 / (r*r + i*i + j*j + k*k)
	return [9]float32{
		1 - ts*(j*j+k*k), ts * (i*j - k*r), ts * (i*k + j*r),
		ts * (i*j + k*r), 1 - ts*(i*i+k*k), ts * (j*k - i*r),
		ts * (i*k - j*r), ts * (j*k + i*r), 1 - ts*(i*i+j*j),
	}
}

// dsConvexUp is convex_upsampling (x k) followed by F.normalize: each
// sub-pixel a softmax-weighted (over 9) sum of the replicate-padded 3x3
// neighbourhood.
func dsConvexUp(pred, mask []float32, H, W, k int) []float32 {
	HW := H * W
	OH, OW := H*k, W*k
	out := make([]float32, 3*OH*OW)
	var wg sync.WaitGroup
	for y0 := 0; y0 < H; y0 += 4 {
		wg.Add(1)
		go func(y0 int) {
			defer wg.Done()
			var w [9]float32
			for y := y0; y < min(y0+4, H); y++ {
				for x := range W {
					i := y*W + x
					var nb [9][3]float32
					for n := range 9 {
						yy := min(max(y+n/3-1, 0), H-1)
						xx := min(max(x+n%3-1, 0), W-1)
						j := yy*W + xx
						nb[n] = [3]float32{pred[j], pred[HW+j], pred[2*HW+j]}
					}
					for a := range k {
						for b := range k {
							mx := float32(math.Inf(-1))
							for n := range 9 {
								w[n] = mask[((n*k+a)*k+b)*HW+i]
								mx = max(mx, w[n])
							}
							var sum float32
							for n := range 9 {
								w[n] = float32(math.Exp(float64(w[n] - mx)))
								sum += w[n]
							}
							var v [3]float32
							for n := range 9 {
								p := w[n] / sum
								v[0] += p * nb[n][0]
								v[1] += p * nb[n][1]
								v[2] += p * nb[n][2]
							}
							v = dsNormalize(v)
							o := (y*k+a)*OW + x*k + b
							out[o], out[OH*OW+o], out[2*OH*OW+o] = v[0], v[1], v[2]
						}
					}
				}
			}
		}(y0)
	}
	wg.Wait()
	return out
}

// AniGenNormalMap is AniGen's estimate_normal on DSINE's normals (1, 3, H,
// W): x negated, then (n + 1) / 2, in [0, 1].
func AniGenNormalMap(n *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := n.To(device.CPU())
	if err == nil {
		h, err = h.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	v := tensor.MustSlice[float32](h)
	out := make([]float32, len(v))
	S := len(v) / 3
	for i, x := range v {
		if i < S {
			x = -x
		}
		out[i] = (x + 1) / 2
	}
	return tensor.New(out, n.Shape().Dims(), n.Device())
}

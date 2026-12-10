package models

import (
	"fmt"
	"image"
	"math"
	"strings"

	"light/device"
	"light/ops"
	"light/tensor"
)

// Multi-style transfer (ROADMAP 1.4 #4).
//
// StyleNet is Johnson et al.'s fast-neural-style transformer as in
// pytorch/examples (reflection-padded convs, instance norm, five residual
// blocks, nearest-upsample convs) with conditional instance norm (Dumoulin
// et al., "A Learned Representation for Artistic Style"): each norm keeps
// one gamma / beta per style, and a style vector mixes them, so one network
// switches or blends styles at no extra cost. Loads
// kewellcjj/pytorch-multiple-style-transfer checkpoints (in1.inns.<s>.*,
// residual norms shared), pytorch/examples single-style ones (in1.weight,
// one style) and (S, C) gamma / beta tensors (every norm conditional).
//
// AdaIN is Huang and Belongie's arbitrary style transfer as in
// naoto0804/pytorch-AdaIN: VGG-19 to relu4_1, adaptive instance norm to a
// style image's per-channel mean and std, a mirrored decoder.

// styleNorm is one (conditional) instance norm.
type styleNorm struct {
	gamma, beta [][]float32 // per style, (C,) each; one entry when shared
	g, b        *tensor.Tensor
}

type styleConv struct {
	w, b     *tensor.Tensor
	stride   int
	upsample int
}

// StyleNet is the conditional-instance-norm transformer.
type StyleNet struct {
	Styles int
	Dev    device.Device
	// Mix is the current style vector (len Styles).
	Mix   []float64
	convs map[string]*styleConv
	norms map[string]*styleNorm
}

var styleNetConvs = []struct {
	name             string
	stride, upsample int
}{
	{"conv1", 1, 0}, {"conv2", 2, 0}, {"conv3", 2, 0},
	{"deconv1", 1, 2}, {"deconv2", 1, 2}, {"deconv3", 1, 0},
}

// LoadStyleNet reads a TransformerNet state dict (.pth / .model /
// .safetensors) and selects style 0.
func LoadStyleNet(path string, dev device.Device) (*StyleNet, error) {
	sd, err := loadStateDictF32(path)
	if err != nil {
		return nil, err
	}
	n := &StyleNet{Dev: dev, convs: map[string]*styleConv{}, norms: map[string]*styleNorm{}}
	convNames := []string{}
	for _, c := range styleNetConvs {
		convNames = append(convNames, c.name)
	}
	for i := 1; i <= 5; i++ {
		convNames = append(convNames, fmt.Sprintf("res%d.conv1", i), fmt.Sprintf("res%d.conv2", i))
	}
	for _, name := range convNames {
		w, err := sdGet(sd, name+".conv2d.weight", 4)
		if err != nil {
			return nil, fmt.Errorf("stylenet: %w", err)
		}
		b, err := sdGet(sd, name+".conv2d.bias", 1)
		if err != nil {
			return nil, fmt.Errorf("stylenet: %w", err)
		}
		c := &styleConv{stride: 1}
		for _, s := range styleNetConvs {
			if s.name == name {
				c.stride, c.upsample = s.stride, s.upsample
			}
		}
		if c.w, err = w.To(dev); err != nil {
			return nil, err
		}
		if c.b, err = b.To(dev); err != nil {
			return nil, err
		}
		n.convs[name] = c
	}
	normNames := []string{"in1", "in2", "in3", "in4", "in5"}
	for i := 1; i <= 5; i++ {
		normNames = append(normNames, fmt.Sprintf("res%d.in1", i), fmt.Sprintf("res%d.in2", i))
	}
	for _, name := range normNames {
		nm, err := loadStyleNorm(sd, name)
		if err != nil {
			return nil, fmt.Errorf("stylenet: %w", err)
		}
		if s := len(nm.gamma); s > 1 {
			if n.Styles > 1 && n.Styles != s {
				return nil, fmt.Errorf("stylenet: %s has %d styles, other norms %d", name, s, n.Styles)
			}
			n.Styles = s
		}
		n.norms[name] = nm
	}
	if n.Styles == 0 {
		n.Styles = 1
	}
	mix := make([]float64, n.Styles)
	mix[0] = 1
	if err := n.SetMix(mix); err != nil {
		return nil, err
	}
	return n, nil
}

func styleHostF32(t *tensor.Tensor) ([]float32, error) {
	c, err := t.Contiguous()
	if err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...), nil
}

// loadStyleNorm reads <name>.inns.<s>.{weight,bias} (one InstanceNorm2d per
// style), <name>.{weight,bias} of shape (C,) (shared) or (S, C).
func loadStyleNorm(sd map[string]*tensor.Tensor, name string) (*styleNorm, error) {
	nm := &styleNorm{}
	if _, ok := sd[name+".inns.0.weight"]; ok {
		for s := 0; ; s++ {
			w, ok := sd[fmt.Sprintf("%s.inns.%d.weight", name, s)]
			if !ok {
				break
			}
			b, ok := sd[fmt.Sprintf("%s.inns.%d.bias", name, s)]
			if !ok {
				return nil, fmt.Errorf("missing %s.inns.%d.bias", name, s)
			}
			g, err := styleHostF32(w)
			if err != nil {
				return nil, err
			}
			bb, err := styleHostF32(b)
			if err != nil {
				return nil, err
			}
			nm.gamma, nm.beta = append(nm.gamma, g), append(nm.beta, bb)
		}
		return nm, nil
	}
	w, ok := sd[name+".weight"]
	if !ok {
		return nil, fmt.Errorf("missing %s.weight or %s.inns.0.weight", name, name)
	}
	b, ok := sd[name+".bias"]
	if !ok || !b.Shape().Equal(w.Shape()) || w.Rank() > 2 {
		return nil, fmt.Errorf("%s: bias missing or not shaped like weight %v", name, w.Shape())
	}
	g, err := styleHostF32(w)
	if err != nil {
		return nil, err
	}
	bb, err := styleHostF32(b)
	if err != nil {
		return nil, err
	}
	S, C := 1, w.Dim(-1)
	if w.Rank() == 2 {
		S = w.Dim(0)
	}
	for s := range S {
		nm.gamma = append(nm.gamma, g[s*C:(s+1)*C])
		nm.beta = append(nm.beta, bb[s*C:(s+1)*C])
	}
	return nm, nil
}

// SetMix selects a style vector: one weight per style (normally summing to
// 1); every conditional norm's gamma and beta become the weighted sums.
func (n *StyleNet) SetMix(w []float64) error {
	if len(w) != n.Styles {
		return fmt.Errorf("stylenet: %d style weights for %d styles", len(w), n.Styles)
	}
	for _, nm := range n.norms {
		C := len(nm.gamma[0])
		g, b := make([]float32, C), make([]float32, C)
		if len(nm.gamma) == 1 {
			copy(g, nm.gamma[0])
			copy(b, nm.beta[0])
		} else {
			for c := range C {
				var sg, sb float64
				for s, ws := range w {
					sg += ws * float64(nm.gamma[s][c])
					sb += ws * float64(nm.beta[s][c])
				}
				g[c], b[c] = float32(sg), float32(sb)
			}
		}
		var err error
		if nm.g, err = upload(g, n.Dev); err != nil {
			return err
		}
		if nm.b, err = upload(b, n.Dev); err != nil {
			return err
		}
	}
	n.Mix = append([]float64(nil), w...)
	return nil
}

func upload(v []float32, dev device.Device) (*tensor.Tensor, error) {
	t, err := tensor.New(v, []int{len(v)}, device.CPU())
	if err != nil {
		return nil, err
	}
	return t.To(dev)
}

// SetStyle selects one style.
func (n *StyleNet) SetStyle(s int) error {
	if s < 0 || s >= n.Styles {
		return fmt.Errorf("stylenet: style %d of %d", s, n.Styles)
	}
	w := make([]float64, n.Styles)
	w[s] = 1
	return n.SetMix(w)
}

func (n *StyleNet) conv(name string, x *tensor.Tensor) (*tensor.Tensor, error) {
	c := n.convs[name]
	var err error
	if c.upsample > 0 {
		if x, err = ops.UpsampleNearest(x, [2]int{c.upsample, c.upsample}); err != nil {
			return nil, err
		}
	}
	p := c.w.Dim(2) / 2
	if x, err = ops.ReflectionPad2d(x, p, p, p, p); err != nil {
		return nil, err
	}
	return ops.Conv2d(x, c.w, c.b, [2]int{c.stride, c.stride}, [2]int{0, 0})
}

func (n *StyleNet) norm(name string, x *tensor.Tensor, relu bool) (*tensor.Tensor, error) {
	nm := n.norms[name]
	y, err := ops.InstanceNorm2d(x, nm.g, nm.b, 1e-5)
	if err != nil || !relu {
		return y, err
	}
	return ops.Relu(y)
}

// Forward stylizes (N, 3, H, W) RGB in [0, 255] (as pytorch/examples feeds
// it) with the current style vector; the output is RGB in about [0, 255],
// unclamped.
func (n *StyleNet) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 4 || x.Dim(1) != 3 {
		return nil, fmt.Errorf("stylenet: want (N, 3, H, W), got %v", x.Shape())
	}
	y := x
	var err error
	step := func(conv, norm string) {
		if err != nil {
			return
		}
		if y, err = n.conv(conv, y); err == nil {
			y, err = n.norm(norm, y, true)
		}
	}
	step("conv1", "in1")
	step("conv2", "in2")
	step("conv3", "in3")
	for i := 1; i <= 5 && err == nil; i++ {
		res := y
		p := fmt.Sprintf("res%d.", i)
		var h *tensor.Tensor
		if h, err = n.conv(p+"conv1", y); err != nil {
			break
		}
		if h, err = n.norm(p+"in1", h, true); err != nil {
			break
		}
		if h, err = n.conv(p+"conv2", h); err != nil {
			break
		}
		if h, err = n.norm(p+"in2", h, false); err != nil {
			break
		}
		y, err = ops.Add(h, res)
	}
	step("deconv1", "in4")
	step("deconv2", "in5")
	if err != nil {
		return nil, fmt.Errorf("stylenet: %w", err)
	}
	return n.conv("deconv3", y)
}

// StylizeImage runs the network on an image (0..255 floats) and saves as
// pytorch/examples does: clamp to [0, 255], truncate to uint8.
func (n *StyleNet) StylizeImage(img image.Image) (*image.RGBA, error) {
	x, _, _, err := imagePlanes(img, false, n.Dev)
	if err != nil {
		return nil, err
	}
	y, err := n.Forward(x)
	if err != nil {
		return nil, err
	}
	return planesImage(y, func(v float32) uint8 { return uint8(min(max(v, 0), 255)) })
}

// imagePlanes is img as (1, 3, H, W) F32 on dev: bytes as they are (0..255),
// or divided by 255 when unit is set (ToTensor).
func imagePlanes(img image.Image, unit bool, dev device.Device) (*tensor.Tensor, int, int, error) {
	rgb, w, h := rgbBytes(img)
	planes := make([]float32, 3*w*h)
	for i := range w * h {
		for c := range 3 {
			if !unit {
				planes[c*w*h+i] = float32(rgb[i*3+c])
			} else {
				planes[c*w*h+i] = float32(rgb[i*3+c]) / 255
			}
		}
	}
	x, err := tensor.New(planes, []int{1, 3, h, w}, device.CPU())
	if err != nil {
		return nil, 0, 0, err
	}
	x, err = x.To(dev)
	return x, w, h, err
}

// planesImage turns (1, 3, H, W) into an RGBA image with conv per value.
func planesImage(y *tensor.Tensor, conv func(float32) uint8) (*image.RGBA, error) {
	c, err := y.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if c, err = c.Contiguous(); err != nil {
		return nil, err
	}
	H, W := c.Dim(2), c.Dim(3)
	v := tensor.MustSlice[float32](c)
	dst := image.NewRGBA(image.Rect(0, 0, W, H))
	for i := range W * H {
		for ch := range 3 {
			dst.Pix[i*4+ch] = conv(v[ch*W*H+i])
		}
		dst.Pix[i*4+3] = 255
	}
	return dst, nil
}

// AdaIN is the VGG encoder (to relu4_1) and decoder of pytorch-AdaIN.
type AdaIN struct {
	Dev     device.Device
	enc     []adainLayer
	dec     []adainLayer
	feats   int // relu4_1 channels
	targetG *tensor.Tensor
	targetB *tensor.Tensor
	// Alpha blends the stylized features with the content's (1: full style).
	Alpha float64
}

type adainLayer struct {
	kind string // conv (pad + conv [+ relu]), conv1x1, pool, up
	w, b *tensor.Tensor
	relu bool
}

// The layer plan of net.vgg[:31] and net.decoder: indices of the
// nn.Sequential entries holding weights.
var (
	adainEncPlan = []string{"c0", "pcr2", "pcr5", "M", "pcr9", "pcr12", "M", "pcr16", "pcr19", "pcr22", "pcr25", "M", "pcr29"}
	adainDecPlan = []string{"pcr1", "U", "pcr5", "pcr8", "pcr11", "pcr14", "U", "pcr18", "pcr21", "U", "pcr25", "pc28"}
)

func adainLayers(sd map[string]*tensor.Tensor, plan []string, dev device.Device) ([]adainLayer, error) {
	var out []adainLayer
	for _, p := range plan {
		switch p {
		case "M":
			out = append(out, adainLayer{kind: "pool"})
			continue
		case "U":
			out = append(out, adainLayer{kind: "up"})
			continue
		}
		l := adainLayer{kind: "conv"}
		idx := strings.TrimLeft(p, "pcr")
		if p == "c0" {
			l.kind = "conv1x1"
		}
		l.relu = strings.HasPrefix(p, "pcr")
		w, err := sdGet(sd, idx+".weight", 4)
		if err != nil {
			return nil, err
		}
		b, err := sdGet(sd, idx+".bias", 1)
		if err != nil {
			return nil, err
		}
		if l.kind == "conv" && (w.Dim(2) != 3 || w.Dim(3) != 3) {
			return nil, fmt.Errorf("%s.weight: kernel %v, want 3x3", idx, w.Shape())
		}
		if l.w, err = w.To(dev); err != nil {
			return nil, err
		}
		if l.b, err = b.To(dev); err != nil {
			return nil, err
		}
		out = append(out, l)
	}
	return out, nil
}

// LoadAdaIN reads vgg_normalised.pth (the full VGG-19; layers past relu4_1
// are ignored) and decoder.pth.
func LoadAdaIN(vggPath, decoderPath string, dev device.Device) (*AdaIN, error) {
	vsd, err := loadStateDictF32(vggPath)
	if err != nil {
		return nil, err
	}
	dsd, err := loadStateDictF32(decoderPath)
	if err != nil {
		return nil, err
	}
	a := &AdaIN{Dev: dev, Alpha: 1}
	if a.enc, err = adainLayers(vsd, adainEncPlan, dev); err != nil {
		return nil, fmt.Errorf("adain vgg: %w", err)
	}
	if a.dec, err = adainLayers(dsd, adainDecPlan, dev); err != nil {
		return nil, fmt.Errorf("adain decoder: %w", err)
	}
	a.feats = a.enc[len(a.enc)-1].w.Dim(0)
	if a.dec[0].w.Dim(1) != a.feats {
		return nil, fmt.Errorf("adain: decoder takes %d channels, encoder gives %d", a.dec[0].w.Dim(1), a.feats)
	}
	return a, nil
}

func adainRun(layers []adainLayer, x *tensor.Tensor) (*tensor.Tensor, error) {
	var err error
	for _, l := range layers {
		switch l.kind {
		case "conv1x1":
			x, err = ops.Conv2d(x, l.w, l.b, [2]int{1, 1}, [2]int{0, 0})
		case "conv":
			if x, err = ops.ReflectionPad2d(x, 1, 1, 1, 1); err == nil {
				if x, err = ops.Conv2d(x, l.w, l.b, [2]int{1, 1}, [2]int{0, 0}); err == nil && l.relu {
					x, err = ops.Relu(x)
				}
			}
		case "pool":
			// MaxPool2d(2, 2, ceil_mode=True): an odd edge's last window
			// holds one row / column, so repeating that edge gives the
			// same maximum.
			if r, b := x.Dim(3)%2, x.Dim(2)%2; r+b > 0 {
				if x, err = ops.ReplicationPad2d(x, 0, r, 0, b); err != nil {
					break
				}
			}
			x, err = ops.MaxPool2d(x, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0})
		case "up":
			x, err = ops.UpsampleNearest(x, [2]int{2, 2})
		}
		if err != nil {
			return nil, err
		}
	}
	return x, nil
}

// Encode returns the relu4_1 features of (N, 3, H, W) RGB in [0, 1].
func (a *AdaIN) Encode(x *tensor.Tensor) (*tensor.Tensor, error) { return adainRun(a.enc, x) }

// StyleStats returns the per-channel mean and std of a style image's
// relu4_1 features as calc_mean_std computes them (unbiased variance plus
// 1e-5, square root).
func (a *AdaIN) StyleStats(style *tensor.Tensor) (mean, std []float64, err error) {
	f, err := a.Encode(style)
	if err != nil {
		return nil, nil, err
	}
	if f, err = f.To(device.CPU()); err != nil {
		return nil, nil, err
	}
	if f, err = f.Contiguous(); err != nil {
		return nil, nil, err
	}
	C, n := f.Dim(1), f.Dim(2)*f.Dim(3)
	if n < 2 {
		return nil, nil, fmt.Errorf("adain: style features are %dx%d, too small for a variance", f.Dim(2), f.Dim(3))
	}
	v := tensor.MustSlice[float32](f)
	mean, std = make([]float64, C), make([]float64, C)
	for c := range C {
		row := v[c*n : (c+1)*n]
		var s float64
		for _, x := range row {
			s += float64(x)
		}
		m := s / float64(n)
		var ss float64
		for _, x := range row {
			d := float64(x) - m
			ss += d * d
		}
		mean[c], std[c] = m, math.Sqrt(ss/float64(n-1)+1e-5)
	}
	return mean, std, nil
}

// SetStyles sets the target statistics: the weighted sums of each style's
// mean and std (test.py's interpolation weights; adaptive instance norm is
// linear in them, so blending the statistics equals blending the
// stylized features).
func (a *AdaIN) SetStyles(styles []*tensor.Tensor, weights []float64) error {
	if len(styles) == 0 || len(weights) != len(styles) {
		return fmt.Errorf("adain: %d styles, %d weights", len(styles), len(weights))
	}
	g, b := make([]float32, a.feats), make([]float32, a.feats)
	gs, bs := make([]float64, a.feats), make([]float64, a.feats)
	for i, s := range styles {
		m, sd, err := a.StyleStats(s)
		if err != nil {
			return err
		}
		for c := range a.feats {
			gs[c] += weights[i] * sd[c]
			bs[c] += weights[i] * m[c]
		}
	}
	for c := range a.feats {
		g[c], b[c] = float32(gs[c]), float32(bs[c])
	}
	var err error
	if a.targetG, err = upload(g, a.Dev); err != nil {
		return err
	}
	a.targetB, err = upload(b, a.Dev)
	return err
}

// Forward stylizes (1, 3, H, W) RGB in [0, 1] with the styles set by
// SetStyles; the output is RGB in about [0, 1], unclamped, (H, W) rounded
// up to multiples of 8.
func (a *AdaIN) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if a.targetG == nil {
		return nil, fmt.Errorf("adain: no style set")
	}
	f, err := a.Encode(x)
	if err != nil {
		return nil, err
	}
	// (f - μ) / √(var_unbiased + ε) = √((n-1)/n) · (f - μ) / √(var + ε·(n-1)/n):
	// instance norm (biased variance) with gamma scaled by √((n-1)/n).
	n := float64(f.Dim(2) * f.Dim(3))
	if n < 2 {
		return nil, fmt.Errorf("adain: content features are %dx%d, too small", f.Dim(2), f.Dim(3))
	}
	k := math.Sqrt((n - 1) / n)
	g, err := ops.Affine(a.targetG, k, 0)
	if err != nil {
		return nil, err
	}
	t, err := ops.InstanceNorm2d(f, g, a.targetB, 1e-5*(n-1)/n)
	if err != nil {
		return nil, err
	}
	if a.Alpha != 1 {
		if t, err = ops.Affine(t, a.Alpha, 0); err != nil {
			return nil, err
		}
		fa, err := ops.Affine(f, 1-a.Alpha, 0)
		if err != nil {
			return nil, err
		}
		if t, err = ops.Add(t, fa); err != nil {
			return nil, err
		}
	}
	return adainRun(a.dec, t)
}

// ImageTensor is img as (1, 3, H, W) F32 in [0, 1] on dev (ToTensor).
func (a *AdaIN) ImageTensor(img image.Image) (*tensor.Tensor, error) {
	x, _, _, err := imagePlanes(img, true, a.Dev)
	return x, err
}

// StylizeImage runs Forward on an image and saves as torchvision's
// save_image does: ×255, +0.5, clamp, truncate.
func (a *AdaIN) StylizeImage(img image.Image) (*image.RGBA, error) {
	x, err := a.ImageTensor(img)
	if err != nil {
		return nil, err
	}
	y, err := a.Forward(x)
	if err != nil {
		return nil, err
	}
	return planesImage(y, func(v float32) uint8 { return uint8(min(max(v*255+0.5, 0), 255)) })
}

package models

import (
	_ "embed"
	"fmt"
	"image"
	"math"
	"path/filepath"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Torchvision's ImageNet classifiers (torchvision.models), loaded from the
// state_dict files torchvision downloads (.pth, zip or legacy format) or a
// safetensors copy of them. The architecture name (as torchvision's
// builder, e.g. "resnet50", "efficientnet_v2_s", "swin_v2_t") picks the
// family and whatever the weights cannot tell (activations, strides, block
// tables, attention heads); every width, depth, group count and kernel size
// comes from the tensors, so any width multiplier or depth works.
// BatchNorms (eval) are folded into the convolution before them; a
// BatchNorm that follows no convolution runs as a per-channel affine.

//go:embed torchvision_imagenet_classes.txt
var tvImageNetClassesRaw string

// TVImageNetClasses are the 1000 ImageNet-1K labels of torchvision's
// weights meta["categories"], in class order.
var TVImageNetClasses = strings.Split(strings.TrimSpace(tvImageNetClassesRaw), "\n")

// TVTransform is torchvision's ImageClassification preset (each weights
// enum's transforms()): resize the shorter side to Resize (bilinear or
// bicubic, antialiased), center crop Crop x Crop, scale to [0, 1] and
// normalise with Mean / Std.
type TVTransform struct {
	Crop, Resize int
	Bicubic      bool
	Mean, Std    [3]float32
}

// TVWeights is one torchvision weights enum: its file (URL), preset,
// ImageNet top-1 accuracy and parameter count; Default marks the
// architecture's Weights.DEFAULT.
type TVWeights struct {
	Arch, Name, URL string
	Transform       TVTransform
	Acc1            float64
	Params          int
	Default         bool
}

// File is the weights' file name (the URL's last element).
func (w TVWeights) File() string { return w.URL[strings.LastIndex(w.URL, "/")+1:] }

// TVWeightsFor lists the ImageNet weights torchvision publishes for arch.
func TVWeightsFor(arch string) []TVWeights {
	var out []TVWeights
	for _, w := range tvWeightsTable {
		if w.Arch == arch {
			out = append(out, w)
		}
	}
	return out
}

// TVMatchWeights picks arch's weights enum for a weights file: the one
// whose file name it carries (torchvision's cache keeps the URL's name),
// else Weights.DEFAULT. ok is false when arch has no ImageNet weights.
func TVMatchWeights(arch, path string) (TVWeights, bool) {
	base := strings.ToLower(filepath.Base(path))
	ws := TVWeightsFor(arch)
	for _, w := range ws {
		f := strings.ToLower(strings.TrimSuffix(w.File(), ".pth"))
		if strings.HasPrefix(base, f) {
			return w, true
		}
	}
	for _, w := range ws {
		if w.Default {
			return w, true
		}
	}
	return TVWeights{}, false
}

// TVArchs lists the architecture names LoadTorchvision accepts.
func TVArchs() []string {
	out := make([]string, 0, len(tvArchs))
	for a := range tvArchs {
		out = append(out, a)
	}
	sort.Strings(out)
	return out
}

// Apply preprocesses row-major RGB bytes (w x h) into CHW F32 pixels
// (Crop x Crop) as transforms() does on a uint8 image tensor
// (torchvision.io.decode_image): resized in F32 and rounded back. pil
// selects the PIL.Image path instead (Pillow's resize; the two differ by
// at most one level on some pixels).
func (t TVTransform) Apply(rgb []uint8, w, h int, pil bool) []float32 {
	if t.Resize > 0 {
		// _compute_resized_output_size: the shorter side to Resize, the
		// longer one int(Resize · long / short).
		short, long := min(w, h), max(w, h)
		ns, nl := t.Resize, int(float64(t.Resize)*float64(long)/float64(short))
		ow, oh := ns, nl
		if w > h {
			ow, oh = nl, ns
		}
		if ow != w || oh != h {
			switch {
			case !pil:
				rgb = tvResizeTensor(rgb, w, h, ow, oh, t.Bicubic)
			case t.Bicubic:
				rgb = pilResizeRGB(rgb, w, h, ow, oh)
			default:
				rgb = pilResizeRGBWith(rgb, w, h, ow, oh, func(in, out int) ([]int, [][]int32) {
					return pilCoeffsWith(in, out, pilTriangle, 1)
				})
			}
			w, h = ow, oh
		}
	}
	rgb, w, h = tvCenterCrop(rgb, w, h, t.Crop)
	out := make([]float32, 3*w*h)
	for c := range 3 {
		for i := range w * h {
			out[c*w*h+i] = (float32(rgb[3*i+c])/255 - t.Mean[c]) / t.Std[c]
		}
	}
	return out
}

// tvResizeTensor is torchvision's v1 F.resize on a uint8 image tensor: the
// image cast to F32, torch's antialiased separable interpolation
// (horizontal pass, then vertical, F32 weights and sums), rounded half to
// even (and clamped for bicubic) back to uint8.
func tvResizeTensor(src []uint8, w, h, ow, oh int, bicubic bool) []uint8 {
	coeffs := func(in, out int) ([]int, [][]float32) {
		filter, interp := func(x float32) float32 {
			if x < 0 {
				x = -x
			}
			if x < 1 {
				return 1 - x
			}
			return 0
		}, float32(2)
		if bicubic {
			filter = func(x float32) float32 {
				const a = -0.5
				if x < 0 {
					x = -x
				}
				switch {
				case x < 1:
					return ((a+2)*x-(a+3))*x*x + 1
				case x < 2:
					return (((x-5)*x+8)*x - 4) * a
				}
				return 0
			}
			interp = 4
		}
		scale := float32(in) / float32(out)
		support := interp * 0.5
		invscale := float32(1)
		if scale >= 1 {
			support *= scale
			invscale = 1 / scale
		}
		maxInterp := int(math.Ceil(float64(support)))*2 + 1
		starts, ws := make([]int, out), make([][]float32, out)
		for i := range out {
			center := scale * (float32(i) + 0.5)
			xmin := max(int(center-support+0.5), 0)
			xsize := min(int(center+support+0.5), in) - xmin
			xsize = max(0, min(xsize, maxInterp))
			wt := make([]float32, xsize)
			var total float32
			for j := range xsize {
				wt[j] = filter((float32(j+xmin) - center + 0.5) * invscale)
				total += wt[j]
			}
			if total != 0 {
				for j := range wt {
					wt[j] /= total
				}
			}
			starts[i], ws[i] = xmin, wt
		}
		return starts, ws
	}
	cur := make([]float32, len(src))
	for i, v := range src {
		cur[i] = float32(v)
	}
	cw := w
	if ow != w {
		starts, ws := coeffs(w, ow)
		out := make([]float32, ow*h*3)
		for y := range h {
			for x := range ow {
				for c := range 3 {
					var t float32
					for i, k := range ws[x] {
						t += cur[(y*cw+starts[x]+i)*3+c] * k
					}
					out[(y*ow+x)*3+c] = t
				}
			}
		}
		cur, cw = out, ow
	}
	if oh != h {
		starts, ws := coeffs(h, oh)
		out := make([]float32, cw*oh*3)
		for y := range oh {
			for x := range cw {
				for c := range 3 {
					var t float32
					for i, k := range ws[y] {
						t += cur[((starts[y]+i)*cw+x)*3+c] * k
					}
					out[(y*cw+x)*3+c] = t
				}
			}
		}
		cur = out
	}
	dst := make([]uint8, len(cur))
	for i, v := range cur {
		dst[i] = uint8(math.Min(math.Max(math.RoundToEven(float64(v)), 0), 255))
	}
	return dst
}

// tvCenterCrop is F.center_crop: zero padding first when the image is
// smaller (left / top get the floor half), then the crop at
// round((size − crop) / 2) (Python's round, half to even).
func tvCenterCrop(rgb []uint8, w, h, c int) ([]uint8, int, int) {
	if c <= 0 || (c == w && c == h) {
		return rgb, w, h
	}
	if c > w || c > h {
		pw, ph := max(w, c), max(h, c)
		l, t := (pw-w)/2, (ph-h)/2
		out := make([]uint8, pw*ph*3)
		for y := range h {
			copy(out[((y+t)*pw+l)*3:((y+t)*pw+l+w)*3], rgb[y*w*3:(y+1)*w*3])
		}
		rgb, w, h = out, pw, ph
	}
	top := int(math.RoundToEven(float64(h-c) / 2))
	left := int(math.RoundToEven(float64(w-c) / 2))
	out := make([]uint8, c*c*3)
	for y := range c {
		copy(out[y*c*3:(y+1)*c*3], rgb[((top+y)*w+left)*3:((top+y)*w+left+c)*3])
	}
	return out, c, c
}

// tvNet is one family's network: logits (B, classes) for normalised
// images (B, 3, H, W).
type tvNet interface {
	forward(o *iop, x *tensor.Tensor) *tensor.Tensor
}

// TVOptions are what neither the architecture name nor the weights fix,
// for models built with other settings (and the reduced test models).
type TVOptions struct {
	Heads int // ViT attention heads (0: the architecture's)
}

type tvBuilder func(l *tvLoader, arch string, opt TVOptions) (tvNet, error)

// tvArchs maps every architecture name to its family's builder; each
// family file registers its names in init.
var tvArchs = map[string]tvBuilder{}

func tvRegister(b tvBuilder, archs ...string) {
	for _, a := range archs {
		tvArchs[a] = b
	}
}

// TVClassifier is a torchvision ImageNet classifier with its preset.
type TVClassifier struct {
	Arch      string
	Weights   TVWeights // the matched enum (zero when arch has none)
	Transform TVTransform
	Labels    []string
	net       tvNet
	dev       device.Device
}

// LoadTorchvision loads a torchvision classifier: arch is the builder's
// name (TVArchs) and path its state_dict (.pth as torchvision saves it,
// zip or legacy, or .safetensors). The preset and labels are those of the
// weights enum the file name matches (TVMatchWeights), else the default.
func LoadTorchvision(arch, path string, dev device.Device) (*TVClassifier, error) {
	return LoadTorchvisionWith(arch, path, dev, TVOptions{})
}

// LoadTorchvisionWith is LoadTorchvision with options.
func LoadTorchvisionWith(arch, path string, dev device.Device, opt TVOptions) (*TVClassifier, error) {
	b, ok := tvArchs[arch]
	if !ok {
		return nil, fmt.Errorf("torchvision: unknown architecture %q (have %s)", arch, strings.Join(TVArchs(), ", "))
	}
	l, err := newTVLoader(path, dev)
	if err != nil {
		return nil, err
	}
	net, err := b(l, arch, opt)
	if err == nil {
		err = l.err
	}
	if err != nil {
		return nil, fmt.Errorf("torchvision %s: %w", arch, err)
	}
	c := &TVClassifier{Arch: arch, Labels: TVImageNetClasses, net: net, dev: dev}
	if w, ok := TVMatchWeights(arch, path); ok {
		c.Weights, c.Transform = w, w.Transform
	} else {
		c.Transform = TVTransform{Crop: 224, Resize: 256, Mean: [3]float32{0.485, 0.456, 0.406}, Std: [3]float32{0.229, 0.224, 0.225}}
	}
	return c, nil
}

// Forward returns the logits (B, classes) for normalised images x (B, 3,
// H, W).
func (c *TVClassifier) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	o := &iop{}
	y := c.net.forward(o, x)
	return y, o.err
}

// TVPrediction is one class of a classification.
type TVPrediction struct {
	Class int
	Label string
	Prob  float64 // softmax over all classes
	Logit float32
}

// Classify preprocesses img with the classifier's preset and returns the
// k most likely classes.
func (c *TVClassifier) Classify(img image.Image, k int) ([]TVPrediction, error) {
	rgb, w, h := rgbBytes(img)
	px := c.Transform.Apply(rgb, w, h, false)
	s := c.Transform.Crop
	x, err := tensor.New(px, []int{1, 3, s, s}, c.dev)
	if err != nil {
		return nil, err
	}
	y, err := c.Forward(x)
	if err != nil {
		return nil, err
	}
	if y, err = y.To(device.CPU()); err == nil {
		y, err = y.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	return TVTopK(tensor.MustSlice[float32](y), c.Labels, k), nil
}

// TVTopK returns the k largest logits with their softmax probabilities.
func TVTopK(logits []float32, labels []string, k int) []TVPrediction {
	mx := math.Inf(-1)
	for _, v := range logits {
		mx = math.Max(mx, float64(v))
	}
	sum := 0.0
	for _, v := range logits {
		sum += math.Exp(float64(v) - mx)
	}
	idx := make([]int, len(logits))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return logits[idx[a]] > logits[idx[b]] })
	k = min(k, len(idx))
	out := make([]TVPrediction, k)
	for i := range k {
		j := idx[i]
		p := TVPrediction{Class: j, Logit: logits[j], Prob: math.Exp(float64(logits[j])-mx) / sum}
		if j < len(labels) {
			p.Label = labels[j]
		}
		out[i] = p
	}
	return out
}

// --- loading -----------------------------------------------------------------

// tvLoader builds layers from a torchvision state_dict.
type tvLoader struct {
	*idolLoader
	// eps overrides the ResNet / MobileNet bodies' BatchNorm eps (1e-5):
	// torchvision sets FrozenBatchNorm2d's to 0 for some COCO_V1 weights.
	eps *float64
}

// bnEps is the body BatchNorm eps: the override, else 1e-5.
func (l *tvLoader) bnEps() float64 {
	if l.eps != nil {
		return *l.eps
	}
	return 1e-5
}

func newTVLoader(path string, dev device.Device) (*tvLoader, error) {
	var hf map[string]*tensor.Tensor
	var err error
	if strings.HasSuffix(strings.ToLower(path), ".safetensors") {
		hf, _, err = safetensors.LoadFiles([]string{path}, device.CPU())
	} else {
		hf, err = pth.Load(path, "", device.CPU())
	}
	if err != nil {
		return nil, err
	}
	// DataParallel checkpoints prefix every name with "module.".
	strip := len(hf) > 0
	for k := range hf {
		strip = strip && strings.HasPrefix(k, "module.")
	}
	if strip {
		m := make(map[string]*tensor.Tensor, len(hf))
		for k, v := range hf {
			m[strings.TrimPrefix(k, "module.")] = v
		}
		hf = m
	}
	return &tvLoader{idolLoader: &idolLoader{hf: hf, dev: dev}}, nil
}

func (l *tvLoader) has(name string) bool {
	_, ok := l.hf[name]
	return ok
}

// count is the number of consecutive indices i (from 0) with some tensor
// under prefix + i + ".".
func (l *tvLoader) count(prefix string) int {
	n := 0
	for {
		p := fmt.Sprintf("%s%d.", prefix, n)
		found := false
		for k := range l.hf {
			if strings.HasPrefix(k, p) {
				found = true
				break
			}
		}
		if !found {
			return n
		}
		n++
	}
}

// indices lists the integer i with a tensor under prefix + i + ".", sorted.
func (l *tvLoader) indices(prefix string) []int {
	seen := map[int]bool{}
	for k := range l.hf {
		if !strings.HasPrefix(k, prefix) {
			continue
		}
		rest := k[len(prefix):]
		dot := strings.IndexByte(rest, '.')
		if dot <= 0 {
			continue
		}
		var i int
		if _, err := fmt.Sscanf(rest[:dot], "%d", &i); err == nil && fmt.Sprint(i) == rest[:dot] {
			seen[i] = true
		}
	}
	out := make([]int, 0, len(seen))
	for i := range seen {
		out = append(out, i)
	}
	sort.Ints(out)
	return out
}

func (l *tvLoader) fail(format string, a ...any) {
	if l.err == nil {
		l.err = fmt.Errorf(format, a...)
	}
}

// tvConv is a convolution (any groups) with the BatchNorm after it folded
// in. Depthwise convolutions (one input channel per group) run as k·k
// shifted multiply-adds on the device (taps).
type tvConv struct {
	W, B   *tensor.Tensor
	Stride [2]int
	Pad    [2]int
	Dil    int
	taps   []*tensor.Tensor // (1, C, 1, 1) per kernel tap, depthwise only
	tapB   *tensor.Tensor   // (1, C, 1, 1)
}

// conv loads conv name (+ BatchNorm bn with eps, when bn is set) with a
// symmetric stride and padding.
func (l *tvLoader) conv(name, bn string, stride, pad int, eps float64) *tvConv {
	return l.convP(name, bn, [2]int{stride, stride}, [2]int{pad, pad}, eps)
}

// convSame is conv with padding (k − 1) / 2 · dilation (Conv2dNormActivation).
func (l *tvLoader) convSame(name, bn string, stride int, eps float64) *tvConv {
	if l.err != nil {
		return nil
	}
	w, ok := l.hf[name+".weight"]
	if !ok {
		l.fail("missing %s.weight", name)
		return nil
	}
	return l.convP(name, bn, [2]int{stride, stride}, [2]int{(w.Dim(2) - 1) / 2, (w.Dim(3) - 1) / 2}, eps)
}

func (l *tvLoader) convP(name, bn string, stride, pad [2]int, eps float64) *tvConv {
	if l.err != nil {
		return nil
	}
	wt, ok := l.hf[name+".weight"]
	if !ok {
		l.fail("missing %s.weight", name)
		return nil
	}
	dims := wt.Shape().Dims()
	if len(dims) != 4 {
		l.fail("%s.weight %v is not a 2-D convolution", name, dims)
		return nil
	}
	O, per := dims[0], wt.NumElements()/dims[0]
	w := l.host(name + ".weight")
	var b []float32
	if l.has(name + ".bias") {
		b = l.host(name + ".bias")
	}
	if bn != "" {
		g, beta := l.host(bn+".weight"), l.host(bn+".bias")
		mean, vr := l.host(bn+".running_mean"), l.host(bn+".running_var")
		if l.err != nil {
			return nil
		}
		if b == nil {
			b = make([]float32, O)
		}
		for i := range O {
			s := float32(float64(g[i]) / math.Sqrt(float64(vr[i])+eps))
			for j := range per {
				w[i*per+j] *= s
			}
			b[i] = (b[i]-mean[i])*s + beta[i]
		}
	}
	if l.err != nil {
		return nil
	}
	c := &tvConv{Stride: stride, Pad: pad, Dil: 1}
	if c.W, l.err = tensor.New(w, dims, l.dev); l.err != nil {
		return nil
	}
	if b != nil {
		if c.B, l.err = tensor.New(b, []int{O}, l.dev); l.err != nil {
			return nil
		}
	}
	if dims[1] == 1 && O > 1 {
		k := dims[2] * dims[3]
		c.taps = make([]*tensor.Tensor, k)
		for t := range k {
			v := make([]float32, O)
			for i := range O {
				v[i] = w[i*k+t]
			}
			if c.taps[t], l.err = tensor.New(v, []int{1, O, 1, 1}, l.dev); l.err != nil {
				return nil
			}
		}
		if b != nil {
			c.tapB, l.err = tensor.New(b, []int{1, O, 1, 1}, l.dev)
		}
	}
	return c
}

func (c *tvConv) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	if c.taps != nil && x.Dim(1) == c.W.Dim(0) {
		return c.depthwise(o, x)
	}
	g := x.Dim(1) / c.W.Dim(1)
	if c.Dil > 1 && c.W.Dim(2)*c.W.Dim(3) > 1 {
		return o.do(func() (*tensor.Tensor, error) {
			return ops.Conv2dDilated(x, c.W, c.B, c.Stride, c.Pad, [2]int{c.Dil, c.Dil}, g)
		})
	}
	return o.do(func() (*tensor.Tensor, error) { return ops.Conv2dGrouped(x, c.W, c.B, c.Stride, c.Pad, g) })
}

// depthwise is the depthwise convolution as k·k taps: the zero-padded
// input is split into its stride x stride phases once, and each tap is a
// shifted window of one phase times the tap's per-channel weights.
func (c *tvConv) depthwise(o *iop, x *tensor.Tensor) *tensor.Tensor {
	B, C, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	kh, kw := c.W.Dim(2), c.W.Dim(3)
	sh, sw := c.Stride[0], c.Stride[1]
	d := c.Dil
	OH := (H+2*c.Pad[0]-d*(kh-1)-1)/sh + 1
	OW := (W+2*c.Pad[1]-d*(kw-1)-1)/sw + 1
	if OH <= 0 || OW <= 0 {
		o.err = fmt.Errorf("torchvision: depthwise conv output %d x %d", OH, OW)
		return nil
	}
	// Padded extent: a multiple of the stride covering every tap.
	needH := max(H+2*c.Pad[0], d*(kh-1)+sh*(OH-1)+1)
	needW := max(W+2*c.Pad[1], d*(kw-1)+sw*(OW-1)+1)
	Hp, Wp := (needH+sh-1)/sh*sh, (needW+sw-1)/sw*sw
	p := x
	if Hp != H || c.Pad[0] != 0 {
		p = o.do(func() (*tensor.Tensor, error) { return ops.Pad(p, 2, c.Pad[0], Hp-H-c.Pad[0]) })
	}
	if Wp != W || c.Pad[1] != 0 {
		p = o.do(func() (*tensor.Tensor, error) { return ops.Pad(p, 3, c.Pad[1], Wp-W-c.Pad[1]) })
	}
	phases := map[[2]int]*tensor.Tensor{}
	phase := func(py, px int) *tensor.Tensor {
		if sh == 1 && sw == 1 {
			return p
		}
		if t, ok := phases[[2]int{py, px}]; ok {
			return t
		}
		r := o.reshape(p, B, C, Hp/sh, sh, Wp/sw, sw)
		r = o.narrow(o.narrow(r, 3, py, 1), 5, px, 1)
		t := o.reshape(r, B, C, Hp/sh, Wp/sw)
		phases[[2]int{py, px}] = t
		return t
	}
	var acc *tensor.Tensor
	for ky := range kh {
		for kx := range kw {
			oy, ox := ky*d, kx*d
			ph := phase(oy%sh, ox%sw)
			win := o.f2cont(o.narrow(o.narrow(ph, 2, oy/sh, OH), 3, ox/sw, OW))
			t := o.mul(win, c.taps[ky*kw+kx])
			if acc == nil {
				acc = t
			} else {
				acc = o.add(acc, t)
			}
		}
	}
	if c.tapB != nil {
		acc = o.add(acc, c.tapB)
	}
	return acc
}

// tvBN is an eval BatchNorm that follows no convolution: x·scale + shift
// per channel.
type tvBN struct{ Scale, Shift *tensor.Tensor }

func (l *tvLoader) bn(name string, eps float64) *tvBN {
	g, beta := l.host(name+".weight"), l.host(name+".bias")
	mean, vr := l.host(name+".running_mean"), l.host(name+".running_var")
	if l.err != nil {
		return nil
	}
	C := len(g)
	sc, sh := make([]float32, C), make([]float32, C)
	for i := range C {
		s := float32(float64(g[i]) / math.Sqrt(float64(vr[i])+eps))
		sc[i], sh[i] = s, beta[i]-mean[i]*s
	}
	b := &tvBN{}
	if b.Scale, l.err = tensor.New(sc, []int{1, C, 1, 1}, l.dev); l.err == nil {
		b.Shift, l.err = tensor.New(sh, []int{1, C, 1, 1}, l.dev)
	}
	return b
}

func (b *tvBN) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.add(o.mul(x, b.Scale), b.Shift)
}

// tvSE is torchvision's SqueezeExcitation: global average, 1 x 1 conv,
// act, 1 x 1 conv, gate, times the input.
type tvSE struct {
	FC1, FC2  *tvConv
	Act, Gate func(*tensor.Tensor) (*tensor.Tensor, error)
}

func (l *tvLoader) se(p string, act, gate func(*tensor.Tensor) (*tensor.Tensor, error)) *tvSE {
	return &tvSE{FC1: l.conv(p+".fc1", "", 1, 0, 0), FC2: l.conv(p+".fc2", "", 1, 0, 0), Act: act, Gate: gate}
}

func (s *tvSE) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	g := tvGAP(o, x)
	g = o.un(s.Gate, s.FC2.forward(o, o.un(s.Act, s.FC1.forward(o, g))))
	return o.mul(x, g)
}

// tvGAP is AdaptiveAvgPool2d(1): (B, C, H, W) -> (B, C, 1, 1).
func tvGAP(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.AdaptiveAvgPool2d(x, 1, 1) })
}

// tvFlat is torch.flatten(x, 1).
func tvFlat(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	return o.reshape(x, x.Dim(0), x.NumElements()/x.Dim(0))
}

func tvRelu6(x *tensor.Tensor) (*tensor.Tensor, error) { return ops.Clamp(x, 0, 6) }

// tvMaxPool is nn.MaxPool2d(k, s, p, ceil_mode): ceil mode pads the right
// and bottom with a large negative value so the last partial windows count.
func tvMaxPool(o *iop, x *tensor.Tensor, k, s, p int, ceil bool) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	if ceil {
		ext := func(n int) int {
			out := (n+2*p-k+s-1)/s + 1
			if (out-1)*s >= n+p { // the last window must start inside
				out--
			}
			return max((out-1)*s+k-(n+2*p), 0)
		}
		eh, ew := ext(x.Dim(2)), ext(x.Dim(3))
		if eh > 0 || ew > 0 {
			x = tvPadConst(o, x, eh, ew, -3e38)
		}
	}
	return o.do(func() (*tensor.Tensor, error) { return ops.MaxPool2d(x, [2]int{k, k}, [2]int{s, s}, [2]int{p, p}) })
}

// tvPadConst pads x (B, C, H, W) at the bottom by eh rows and on the right
// by ew columns of v.
func tvPadConst(o *iop, x *tensor.Tensor, eh, ew int, v float32) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, C, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	fill := func(dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = v
		}
		return o.do(func() (*tensor.Tensor, error) { return tensor.New(vals, dims, x.Device()) })
	}
	if ew > 0 {
		x = o.cat(3, x, fill(B, C, H, ew))
	}
	if eh > 0 {
		x = o.cat(2, x, fill(B, C, eh, W+ew))
	}
	return x
}

// tvAvgPoolPad is nn.AvgPool2d(k, s, p) with count_include_pad (the
// default): zero padding is averaged in.
func tvAvgPoolPad(o *iop, x *tensor.Tensor, k, s, p int) *tensor.Tensor {
	if p > 0 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, p, p) })
		x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 3, p, p) })
	}
	return o.do(func() (*tensor.Tensor, error) { return ops.AvgPool2d(x, [2]int{k, k}, [2]int{s, s}, [2]int{0, 0}) })
}

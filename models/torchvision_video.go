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
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Torchvision's Kinetics-400 video classifiers (torchvision.models.video):
// the ResNet-3D family (r3d_18, mc3_18, r2plus1d_18: VideoResNet with
// Conv3DSimple, Conv3DNoTemporal or Conv2Plus1D blocks), S3D
// (torchvision_s3d.go), the Video Swin Transformer (torchvision_swin3d.go)
// and MViT v1 / v2 (torchvision_mvit.go), loaded from the state_dict files torchvision downloads. Kernel shapes and widths
// come from the tensors: a convolution's stride (in the first block of a
// stage) and padding (k / 2) apply along each axis its kernel spans, as
// torchvision's builders set them. BatchNorm3d (eval) is folded into the
// convolution before it. The input is (B, 3, T, H, W) as VideoClassification
// makes it.

//go:embed torchvision_kinetics400_classes.txt
var tvKinetics400Raw string

// TVKinetics400Classes are the 400 Kinetics labels of torchvision's video
// weights meta["categories"], in class order.
var TVKinetics400Classes = strings.Split(strings.TrimSpace(strings.ReplaceAll(tvKinetics400Raw, "\r", "")), "\n")

// TVVideoTransform is torchvision's VideoClassification preset: every
// frame resized to exactly Resize (H, W), or with its shorter side to
// Resize[0] when Resize[1] is 0 (resize_size=(s,); the longer side
// truncated as torchvision does), bilinear without antialiasing on the
// uint8 frames cast to F32 and rounded back; center cropped to Crop (H,
// W), scaled to [0, 1] and normalised with Mean / Std; the clip as (3, T,
// H, W).
type TVVideoTransform struct {
	Crop, Resize [2]int
	Mean, Std    [3]float32
}

// TVVideoWeights is one torchvision video weights enum.
type TVVideoWeights struct {
	Arch, Name, URL string
	Transform       TVVideoTransform
	Acc1            float64 // Kinetics-400 top-1
	Params          int
	Default         bool
}

// File is the weights' file name (the URL's last element).
func (w TVVideoWeights) File() string { return w.URL[strings.LastIndex(w.URL, "/")+1:] }

var (
	tvKineticsMean = [3]float32{0.43216, 0.394666, 0.37645}
	tvKineticsStd  = [3]float32{0.22803, 0.22145, 0.216989}
	tvVideoR3D     = TVVideoTransform{Crop: [2]int{112, 112}, Resize: [2]int{128, 171}, Mean: tvKineticsMean, Std: tvKineticsStd}
)

// tvVideoWeightsTable lists torchvision 0.29's Kinetics-400 weights for the
// ported architectures.
var tvVideoWeightsTable = []TVVideoWeights{
	{Arch: "r3d_18", Name: "KINETICS400_V1", URL: "https://download.pytorch.org/models/r3d_18-b3b3357e.pth", Transform: tvVideoR3D, Acc1: 63.2, Params: 33371472, Default: true},
	{Arch: "mc3_18", Name: "KINETICS400_V1", URL: "https://download.pytorch.org/models/mc3_18-a90a0ba3.pth", Transform: tvVideoR3D, Acc1: 63.96, Params: 11695440, Default: true},
	{Arch: "r2plus1d_18", Name: "KINETICS400_V1", URL: "https://download.pytorch.org/models/r2plus1d_18-91a641e6.pth", Transform: tvVideoR3D, Acc1: 67.463, Params: 31505325, Default: true},
}

// TVVideoWeightsFor lists the Kinetics weights torchvision publishes for arch.
func TVVideoWeightsFor(arch string) []TVVideoWeights {
	var out []TVVideoWeights
	for _, w := range tvVideoWeightsTable {
		if w.Arch == arch {
			out = append(out, w)
		}
	}
	return out
}

// tvVideoArchs maps each video architecture to its builder.
var tvVideoArchs = map[string]tvBuilder{
	"r3d_18": buildTVVideoResNet, "mc3_18": buildTVVideoResNet, "r2plus1d_18": buildTVVideoResNet,
}

// TVVideoArchs lists the architecture names LoadTorchvisionVideo accepts.
func TVVideoArchs() []string {
	out := make([]string, 0, len(tvVideoArchs))
	for a := range tvVideoArchs {
		out = append(out, a)
	}
	sort.Strings(out)
	return out
}

// IsTVVideoArch reports whether arch is a torchvision video classifier.
func IsTVVideoArch(arch string) bool {
	_, ok := tvVideoArchs[arch]
	return ok
}

// TVVideoClassifier is a torchvision Kinetics-400 video classifier with its
// preset.
type TVVideoClassifier struct {
	Arch      string
	Weights   TVVideoWeights
	Transform TVVideoTransform
	Labels    []string
	net       tvNet
	dev       device.Device
}

// LoadTorchvisionVideo loads a torchvision video classifier: arch is the
// builder's name (TVVideoArchs) and path its state_dict (.pth or
// .safetensors). The preset is the one of arch's weights enum.
func LoadTorchvisionVideo(arch, path string, dev device.Device) (*TVVideoClassifier, error) {
	b, ok := tvVideoArchs[arch]
	if !ok {
		return nil, fmt.Errorf("torchvision: unknown video architecture %q (have %s)", arch, strings.Join(TVVideoArchs(), ", "))
	}
	l, err := newTVLoader(path, dev)
	if err != nil {
		return nil, err
	}
	net, err := b(l, arch, TVOptions{})
	if err == nil {
		err = l.err
	}
	if err != nil {
		return nil, fmt.Errorf("torchvision %s: %w", arch, err)
	}
	c := &TVVideoClassifier{Arch: arch, Labels: TVKinetics400Classes, net: net, dev: dev}
	base := strings.ToLower(filepath.Base(path))
	for _, w := range TVVideoWeightsFor(arch) {
		if w.Default || strings.HasPrefix(base, strings.TrimSuffix(w.File(), ".pth")) {
			c.Weights, c.Transform = w, w.Transform
		}
	}
	return c, nil
}

// Forward returns the logits (B, classes) for a normalised clip x (B, 3,
// T, H, W).
func (c *TVVideoClassifier) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	o := &iop{}
	y := c.net.forward(o, x)
	return y, o.err
}

// Preprocess turns frames (all the same size) into the normalised clip
// (1, 3, T, H, W) of the preset.
func (c *TVVideoClassifier) Preprocess(frames []image.Image) (*tensor.Tensor, error) {
	if len(frames) == 0 {
		return nil, fmt.Errorf("torchvision: no frames")
	}
	rgbs := make([][]uint8, len(frames))
	var w, h int
	for i, f := range frames {
		var fw, fh int
		rgbs[i], fw, fh = rgbBytes(f)
		if i == 0 {
			w, h = fw, fh
		} else if fw != w || fh != h {
			return nil, fmt.Errorf("torchvision: frame %d is %dx%d, frame 0 %dx%d", i, fw, fh, w, h)
		}
	}
	px := c.Transform.Apply(rgbs, w, h)
	return tensor.New(px, []int{1, 3, len(frames), c.Transform.Crop[0], c.Transform.Crop[1]}, c.dev)
}

// Classify runs the preset and the network on frames and returns the k
// most likely classes.
func (c *TVVideoClassifier) Classify(frames []image.Image, k int) ([]TVPrediction, error) {
	x, err := c.Preprocess(frames)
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

// Apply preprocesses T frames of row-major RGB bytes (w x h each) into
// CHW-ordered F32 pixels (3, T, Crop[0], Crop[1]).
func (t TVVideoTransform) Apply(frames [][]uint8, w, h int) []float32 {
	ch, cw := t.Crop[0], t.Crop[1]
	T := len(frames)
	out := make([]float32, 3*T*ch*cw)
	rh, rw := t.ResizedSize(w, h)
	for fi, rgb := range frames {
		fw, fh := w, h
		if rh != h || rw != w {
			rgb = tvResizeBilinearNoAA(rgb, w, h, rw, rh)
			fw, fh = rw, rh
		}
		rgb = tvCenterCropRect(rgb, fw, fh, cw, ch)
		for c := range 3 {
			dst := out[(c*T+fi)*ch*cw:]
			for i := range ch * cw {
				dst[i] = (float32(rgb[3*i+c])/255 - t.Mean[c]) / t.Std[c]
			}
		}
	}
	return out
}

// ResizedSize is the (H, W) a w x h frame is resized to (w, h when the
// preset does not resize).
func (t TVVideoTransform) ResizedSize(w, h int) (int, int) {
	switch {
	case t.Resize[0] <= 0:
		return h, w
	case t.Resize[1] > 0:
		return t.Resize[0], t.Resize[1]
	}
	s := t.Resize[0]
	if w <= h {
		return int(float64(s*h) / float64(w)), s
	}
	return s, int(float64(s*w) / float64(h))
}

// String describes the preset's resize and crop.
func (t TVVideoTransform) String() string {
	r := fmt.Sprintf("resize %dx%d", t.Resize[0], t.Resize[1])
	if t.Resize[1] == 0 {
		r = fmt.Sprintf("resize short side %d", t.Resize[0])
	}
	return fmt.Sprintf("%s, crop %dx%d", r, t.Crop[0], t.Crop[1])
}

// tvResizeBilinearNoAA is F.resize(antialias=False) on a uint8 image
// tensor: torch's bilinear upsample (align_corners=False) in F32, rounded
// half to even back to uint8. Products are rounded before each add, as
// torch does, so arm64 does not fuse them into FMAs.
func tvResizeBilinearNoAA(src []uint8, w, h, ow, oh int) []uint8 {
	idx := func(in, out int) ([]int, []int, []float32, []float32) {
		scale := float32(in) / float32(out)
		i0, i1 := make([]int, out), make([]int, out)
		l0, l1 := make([]float32, out), make([]float32, out)
		for d := range out {
			s := float32(scale*(float32(d)+0.5)) - 0.5
			if s < 0 {
				s = 0
			}
			k := int(s)
			lam := min(max(s-float32(k), 0), 1)
			i0[d] = k
			i1[d] = k
			if k < in-1 {
				i1[d] = k + 1
			}
			l0[d], l1[d] = 1-lam, lam
		}
		return i0, i1, l0, l1
	}
	x0, x1, wx0, wx1 := idx(w, ow)
	y0, y1, wy0, wy1 := idx(h, oh)
	dst := make([]uint8, ow*oh*3)
	for y := range oh {
		r0, r1 := y0[y]*w, y1[y]*w
		for x := range ow {
			for c := range 3 {
				a := float32(float32(src[(r0+x0[x])*3+c])*wx0[x]) + float32(float32(src[(r0+x1[x])*3+c])*wx1[x])
				b := float32(float32(src[(r1+x0[x])*3+c])*wx0[x]) + float32(float32(src[(r1+x1[x])*3+c])*wx1[x])
				v := float32(a*wy0[y]) + float32(b*wy1[y])
				dst[(y*ow+x)*3+c] = uint8(math.Min(math.Max(math.RoundToEven(float64(v)), 0), 255))
			}
		}
	}
	return dst
}

// tvCenterCropRect is F.center_crop to cw x ch (zero padding first when
// the image is smaller).
func tvCenterCropRect(rgb []uint8, w, h, cw, ch int) []uint8 {
	if cw > w || ch > h {
		pw, ph := max(w, cw), max(h, ch)
		l, t := (pw-w)/2, (ph-h)/2
		out := make([]uint8, pw*ph*3)
		for y := range h {
			copy(out[((y+t)*pw+l)*3:((y+t)*pw+l+w)*3], rgb[y*w*3:(y+1)*w*3])
		}
		rgb, w, h = out, pw, ph
	}
	if cw == w && ch == h {
		return rgb
	}
	top := int(math.RoundToEven(float64(h-ch) / 2))
	left := int(math.RoundToEven(float64(w-cw) / 2))
	out := make([]uint8, cw*ch*3)
	for y := range ch {
		copy(out[y*cw*3:(y+1)*cw*3], rgb[((top+y)*w+left)*3:((top+y)*w+left+cw)*3])
	}
	return out
}

// --- 3-D layers -------------------------------------------------------------

// tvConv3 is a Conv3d with the BatchNorm3d after it folded in.
type tvConv3 struct {
	W, B        *tensor.Tensor
	Stride, Pad [3]int
}

// conv3 loads Conv3d name (+ BatchNorm bn with eps when bn is set): along
// each axis the kernel spans (k > 1), stride s and padding k / 2.
func (l *tvLoader) conv3(name, bn string, s int, eps float64) *tvConv3 {
	if l.err != nil {
		return nil
	}
	wt, ok := l.hf[name+".weight"]
	if !ok {
		l.fail("missing %s.weight", name)
		return nil
	}
	dims := wt.Shape().Dims()
	if len(dims) != 5 {
		l.fail("%s.weight %v is not a 3-D convolution", name, dims)
		return nil
	}
	c := &tvConv3{Stride: [3]int{1, 1, 1}}
	for i := range 3 {
		if k := dims[2+i]; k > 1 {
			c.Stride[i], c.Pad[i] = s, k/2
		}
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
			sc := float32(float64(g[i]) / math.Sqrt(float64(vr[i])+eps))
			for j := range per {
				w[i*per+j] *= sc
			}
			b[i] = float32((b[i]-mean[i])*sc) + beta[i]
		}
	}
	if l.err != nil {
		return nil
	}
	if c.W, l.err = tensor.New(w, dims, l.dev); l.err != nil {
		return nil
	}
	if b != nil {
		c.B, l.err = tensor.New(b, []int{O}, l.dev)
	}
	return c
}

func (c *tvConv3) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.Conv3d(x, c.W, c.B, c.Stride, c.Pad) })
}

// tvMaxPool3d is nn.MaxPool3d(k, s, p) (padding never wins, as -inf):
// the spatial window by MaxPool2d over (B·C·T) planes, then the temporal
// one by MaxPool2d over (T, H·W); max is separable.
func tvMaxPool3d(o *iop, x *tensor.Tensor, k, s, p [3]int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, C, T, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	if k[1] > 1 || k[2] > 1 || s[1] > 1 || s[2] > 1 {
		y := o.reshape(x, B, C*T, H, W)
		y = o.do(func() (*tensor.Tensor, error) {
			return ops.MaxPool2d(y, [2]int{k[1], k[2]}, [2]int{s[1], s[2]}, [2]int{p[1], p[2]})
		})
		if o.err != nil {
			return nil
		}
		H, W = y.Dim(2), y.Dim(3)
		x = o.reshape(y, B, C, T, H, W)
	}
	if k[0] > 1 || s[0] > 1 {
		y := o.reshape(x, B*C, 1, T, H*W)
		y = o.do(func() (*tensor.Tensor, error) {
			return ops.MaxPool2d(y, [2]int{k[0], 1}, [2]int{s[0], 1}, [2]int{p[0], 0})
		})
		if o.err != nil {
			return nil
		}
		x = o.reshape(y, B, C, y.Dim(2), H, W)
	}
	return x
}

// tvGAP3 is AdaptiveAvgPool3d(1) flattened: (B, C, T, H, W) -> (B, C).
func tvGAP3(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, C := x.Dim(0), x.Dim(1)
	y := o.reshape(x, B, C, x.NumElements()/(B*C))
	y = o.do(func() (*tensor.Tensor, error) { return ops.Mean(y, ops.ReduceOptions{Axes: []int{2}}) })
	return o.reshape(y, B, C)
}

// --- VideoResNet --------------------------------------------------------------

// tvConvUnit is one conv_builder output with the BatchNorm after it: a
// single Conv3d (Conv3DSimple, Conv3DNoTemporal or a plain 1 x 1 x 1), or
// Conv2Plus1D's spatial conv + BN + ReLU + temporal conv.
type tvConvUnit struct {
	Spatial, Temporal *tvConv3 // Spatial is nil for a single conv (in Temporal)
}

// convUnit loads the unit under p (p.weight, or p.0 / p.1 / p.3) with the
// BatchNorm bn after it.
func (l *tvLoader) convUnit(p, bn string, s int) *tvConvUnit {
	if l.has(p + ".weight") {
		return &tvConvUnit{Temporal: l.conv3(p, bn, s, 1e-5)}
	}
	return &tvConvUnit{Spatial: l.conv3(p+".0", p+".1", s, 1e-5), Temporal: l.conv3(p+".3", bn, s, 1e-5)}
}

// temporalKernel reports whether the unit convolves along time.
func (u *tvConvUnit) temporalKernel() bool {
	for _, c := range []*tvConv3{u.Spatial, u.Temporal} {
		if c != nil && c.W.Dim(2) > 1 {
			return true
		}
	}
	return false
}

func (u *tvConvUnit) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if u.Spatial != nil {
		x = o.un(ops.Relu, u.Spatial.forward(o, x))
	}
	return u.Temporal.forward(o, x)
}

type tvVideoBlock struct {
	Convs []*tvConvUnit // conv1, conv2 (BasicBlock) or conv1..conv3 (Bottleneck)
	Down  *tvConv3
}

type tvVideoResNet struct {
	Stem   []*tvConv3 // each followed by ReLU
	Layers [][]*tvVideoBlock
	FC     *nn.Linear
}

func buildTVVideoResNet(l *tvLoader, _ string, _ TVOptions) (tvNet, error) {
	m := &tvVideoResNet{}
	// BasicStem: stem.0 (3 x 7 x 7); R2Plus1dStem: stem.0 (1 x 7 x 7), stem.3 (3 x 1 x 1).
	for _, i := range []int{0, 3} {
		p := fmt.Sprintf("stem.%d", i)
		if !l.has(p + ".weight") {
			continue
		}
		c := l.conv3(p, fmt.Sprintf("stem.%d", i+1), 1, 1e-5)
		if c != nil && c.W.Dim(3) > 1 { // the spatial conv strides (1, 2, 2)
			c.Stride[1], c.Stride[2] = 2, 2
		}
		m.Stem = append(m.Stem, c)
	}
	if len(m.Stem) == 0 {
		return nil, fmt.Errorf("no stem.0.weight")
	}
	for s := range 4 {
		lp := fmt.Sprintf("layer%d.", s+1)
		n := l.count(lp)
		if n == 0 {
			return nil, fmt.Errorf("no %s* tensors", lp)
		}
		var layer []*tvVideoBlock
		for i := range n {
			bp := fmt.Sprintf("%s%d.", lp, i)
			stride := 1
			if i == 0 && s > 0 {
				stride = 2
			}
			b := &tvVideoBlock{}
			builder := 0 // index of the conv_builder unit (carries the stride)
			if l.has(bp + "conv3.0.weight") {
				b.Convs = []*tvConvUnit{l.convUnit(bp+"conv1.0", bp+"conv1.1", 1), l.convUnit(bp+"conv2.0", bp+"conv2.1", stride),
					l.convUnit(bp+"conv3.0", bp+"conv3.1", 1)}
				builder = 1
			} else {
				b.Convs = []*tvConvUnit{l.convUnit(bp+"conv1.0", bp+"conv1.1", stride), l.convUnit(bp+"conv2.0", bp+"conv2.1", 1)}
			}
			if l.err != nil {
				return nil, l.err
			}
			if l.has(bp + "downsample.0.weight") {
				b.Down = l.conv3(bp+"downsample.0", bp+"downsample.1", 1, 1e-5)
				if b.Down != nil {
					// get_downsample_stride: (s, s, s), or (1, s, s) for Conv3DNoTemporal.
					b.Down.Stride = [3]int{1, stride, stride}
					if b.Convs[builder].temporalKernel() {
						b.Down.Stride[0] = stride
					}
				}
			}
			layer = append(layer, b)
		}
		m.Layers = append(m.Layers, layer)
	}
	m.FC = l.linear("fc")
	return m, l.err
}

func (m *tvVideoResNet) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	for _, c := range m.Stem {
		x = o.un(ops.Relu, c.forward(o, x))
	}
	for _, layer := range m.Layers {
		for _, b := range layer {
			y := x
			for i, c := range b.Convs {
				y = c.forward(o, y)
				if i < len(b.Convs)-1 {
					y = o.un(ops.Relu, y)
				}
			}
			r := x
			if b.Down != nil {
				r = b.Down.forward(o, x)
			}
			x = o.un(ops.Relu, o.add(y, r))
		}
	}
	return o.lin(m.FC, tvGAP3(o, x))
}

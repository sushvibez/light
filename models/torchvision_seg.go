package models

import (
	"fmt"
	"image"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// torchvision's semantic segmentation models
// (torchvision.models.segmentation): FCN and DeepLab v3 on a dilated
// ResNet-50 / 101 (replace_stride_with_dilation [False, True, True],
// output stride 8), DeepLab v3 and LRASPP on a dilated MobileNet v3 Large
// (output stride 16). The logits are upsampled bilinearly (align_corners
// false) to the input size. The auxiliary classifiers (aux_classifier.*)
// only train and are not loaded. Widths and class counts come from the
// weights; DeepLab's atrous rates are torchvision's (12, 24, 36).

// TVVOCClasses are the 21 labels of torchvision's segmentation weights
// (COCO trained on the Pascal VOC categories).
var TVVOCClasses = []string{"__background__", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
	"chair", "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train",
	"tvmonitor"}

// tvSegWeights are the files torchvision publishes, for matching a file
// name to its architecture.
var tvSegWeights = map[string]string{
	"fcn_resnet50":                 "fcn_resnet50_coco-1167a1af.pth",
	"fcn_resnet101":                "fcn_resnet101_coco-7ecb50ca.pth",
	"deeplabv3_resnet50":           "deeplabv3_resnet50_coco-cd0a2569.pth",
	"deeplabv3_resnet101":          "deeplabv3_resnet101_coco-586e9e4e.pth",
	"deeplabv3_mobilenet_v3_large": "deeplabv3_mobilenet_v3_large-fc3c493d.pth",
	"lraspp_mobilenet_v3_large":    "lraspp_mobilenet_v3_large-d234d4ea.pth",
}

// TVSegArchs lists the segmentation architectures.
func TVSegArchs() []string {
	out := make([]string, 0, len(tvSegWeights))
	for a := range tvSegWeights {
		out = append(out, a)
	}
	sort.Strings(out)
	return out
}

// TVSegWeightsFile is the weights file torchvision downloads for arch.
func TVSegWeightsFile(arch string) string { return tvSegWeights[arch] }

// TVSegmenter is a torchvision segmentation model with its preset
// (SemanticSegmentation: shorter side to 520, ImageNet normalisation).
type TVSegmenter struct {
	Arch      string
	Classes   int
	Labels    []string
	Transform TVTransform
	net       tvSegNet
	dev       device.Device
}

type tvSegNet interface {
	forward(o *iop, x *tensor.Tensor) *tensor.Tensor // logits at the feature resolution
}

// LoadTorchvisionSegmentation loads a segmentation model: arch is the
// builder's name (TVSegArchs) and path its state_dict (.pth or
// .safetensors).
func LoadTorchvisionSegmentation(arch, path string, dev device.Device) (*TVSegmenter, error) {
	if _, ok := tvSegWeights[arch]; !ok {
		return nil, fmt.Errorf("torchvision: unknown segmentation architecture %q (have %s)", arch, strings.Join(TVSegArchs(), ", "))
	}
	l, err := newTVLoader(path, dev)
	if err != nil {
		return nil, err
	}
	var net tvSegNet
	var classes int
	switch {
	case strings.HasPrefix(arch, "fcn_"):
		n := &tvFCN{Body: l.resnet("backbone.", [3]bool{false, true, true}), Head: l.fcnHead("classifier.")}
		net, classes = n, tvOutChannels(n.Head.Out)
	case strings.HasPrefix(arch, "deeplabv3_resnet"):
		n := &tvDeepLab{Body: l.resnet("backbone.", [3]bool{false, true, true}), Head: l.deepLabHead("classifier.")}
		net, classes = n, tvOutChannels(n.Head.Out)
	case arch == "deeplabv3_mobilenet_v3_large":
		n := &tvDeepLab{MB: l.mobileNetV3Features("backbone.", "mobilenet_v3_large", true, 1e-3), Head: l.deepLabHead("classifier.")}
		net, classes = n, tvOutChannels(n.Head.Out)
	case arch == "lraspp_mobilenet_v3_large":
		n := &tvLRASPP{MB: l.mobileNetV3Features("backbone.", "mobilenet_v3_large", true, 1e-3),
			CBR: l.conv("classifier.cbr.0", "classifier.cbr.1", 1, 0, 1e-5), Scale: l.conv("classifier.scale.1", "", 1, 0, 0),
			Low: l.conv("classifier.low_classifier", "", 1, 0, 0), High: l.conv("classifier.high_classifier", "", 1, 0, 0)}
		net, classes = n, tvOutChannels(n.Low)
	}
	if l.err != nil {
		return nil, fmt.Errorf("torchvision %s: %w", arch, l.err)
	}
	s := &TVSegmenter{Arch: arch, Classes: classes, net: net, dev: dev,
		Transform: TVTransform{Resize: 520, Mean: [3]float32{0.485, 0.456, 0.406}, Std: [3]float32{0.229, 0.224, 0.225}}}
	if classes == len(TVVOCClasses) {
		s.Labels = TVVOCClasses
	}
	return s, nil
}

func tvOutChannels(c *tvConv) int {
	if c == nil || c.W == nil {
		return 0
	}
	return c.W.Dim(0)
}

// Forward returns the logits (B, classes, H, W) for normalised images x
// (B, 3, H, W), as the model's result["out"].
func (s *TVSegmenter) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	o := &iop{}
	y := s.net.forward(o, x)
	if o.err != nil {
		return nil, o.err
	}
	return tvResize(o, y, x.Dim(2), x.Dim(3)), o.err
}

// TVSegmentation is a per-pixel class map at the image's size.
type TVSegmentation struct {
	W, H    int
	Classes []int     // row-major, len W·H
	Logits  []float32 // (classes, H, W) at the image's size
}

// Segment preprocesses img with the preset, runs the model and resizes
// the logits back to the image (bilinear) before the per-pixel argmax.
func (s *TVSegmenter) Segment(img image.Image) (*TVSegmentation, error) {
	rgb, w, h := rgbBytes(img)
	px := s.Transform.Apply(rgb, w, h, false)
	rh, rw := h, w
	if s.Transform.Resize > 0 {
		short, long := min(w, h), max(w, h)
		ns, nl := s.Transform.Resize, int(float64(s.Transform.Resize)*float64(long)/float64(short))
		rw, rh = ns, nl
		if w > h {
			rw, rh = nl, ns
		}
	}
	x, err := tensor.New(px, []int{1, 3, rh, rw}, s.dev)
	if err != nil {
		return nil, err
	}
	y, err := s.Forward(x)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	if rh != h || rw != w {
		y = tvResize(o, y, h, w)
	}
	if o.err != nil {
		return nil, o.err
	}
	if y, err = y.To(device.CPU()); err == nil {
		y, err = y.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	lg := tensor.MustSlice[float32](y)
	C := y.Dim(1)
	cls := make([]int, w*h)
	for i := range cls {
		best := 0
		for c := 1; c < C; c++ {
			if lg[c*w*h+i] > lg[best*w*h+i] {
				best = c
			}
		}
		cls[i] = best
	}
	return &TVSegmentation{W: w, H: h, Classes: cls, Logits: lg}, nil
}

// tvResize is F.interpolate(x, size=(h, w), mode="bilinear",
// align_corners=False).
func tvResize(o *iop, x *tensor.Tensor, h, w int) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(x, h, w, false) })
}

// tvFCNHead is FCNHead: 3 x 3 conv + BN + ReLU (dropout) and a 1 x 1
// conv to the classes.
type tvFCNHead struct{ Conv, Out *tvConv }

func (l *tvLoader) fcnHead(p string) *tvFCNHead {
	return &tvFCNHead{Conv: l.conv(p+"0", p+"1", 1, 1, 1e-5), Out: l.conv(p+"4", "", 1, 0, 0)}
}

func (h *tvFCNHead) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return h.Out.forward(o, o.un(ops.Relu, h.Conv.forward(o, x)))
}

type tvFCN struct {
	Body *tvResNet
	Head *tvFCNHead
}

func (m *tvFCN) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return m.Head.forward(o, m.Body.features(o, x))
}

// tvDeepLabHead is DeepLabHead: ASPP (a 1 x 1 branch, three dilated 3 x 3
// branches, image pooling; concatenated and projected), 3 x 3 conv + BN +
// ReLU and the 1 x 1 classifier.
type tvDeepLabHead struct {
	Branches []*tvConv // convs.0 .. convs.3 (BN folded)
	Pool     *tvConv   // convs.4.1 (+ convs.4.2)
	Project  *tvConv
	Conv     *tvConv
	Out      *tvConv
}

func (l *tvLoader) deepLabHead(p string) *tvDeepLabHead {
	h := &tvDeepLabHead{Branches: []*tvConv{l.conv(p+"0.convs.0.0", p+"0.convs.0.1", 1, 0, 1e-5)}}
	for i, rate := range []int{12, 24, 36} {
		c := l.conv(fmt.Sprintf("%s0.convs.%d.0", p, i+1), fmt.Sprintf("%s0.convs.%d.1", p, i+1), 1, rate, 1e-5)
		if c != nil {
			c.Dil = rate
		}
		h.Branches = append(h.Branches, c)
	}
	h.Pool = l.conv(p+"0.convs.4.1", p+"0.convs.4.2", 1, 0, 1e-5)
	h.Project = l.conv(p+"0.project.0", p+"0.project.1", 1, 0, 1e-5)
	h.Conv = l.conv(p+"1", p+"2", 1, 1, 1e-5)
	h.Out = l.conv(p+"4", "", 1, 0, 0)
	return h
}

func (h *tvDeepLabHead) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	var res []*tensor.Tensor
	for _, b := range h.Branches {
		res = append(res, o.un(ops.Relu, b.forward(o, x)))
	}
	if o.err != nil {
		return nil
	}
	p := o.un(ops.Relu, h.Pool.forward(o, tvGAP(o, x)))
	res = append(res, tvResize(o, p, x.Dim(2), x.Dim(3)))
	y := o.un(ops.Relu, h.Project.forward(o, o.cat(1, res...)))
	y = o.un(ops.Relu, h.Conv.forward(o, y))
	return h.Out.forward(o, y)
}

// tvDeepLab is DeepLab v3 on a dilated ResNet (Body) or MobileNet v3 (MB,
// its last feature).
type tvDeepLab struct {
	Body *tvResNet
	MB   *tvMBNet
	Head *tvDeepLabHead
}

func (m *tvDeepLab) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	var f *tensor.Tensor
	if m.Body != nil {
		f = m.Body.features(o, x)
	} else {
		f = m.MB.taps(o, x, len(m.MB.Blocks)+1)[0]
	}
	return m.Head.forward(o, f)
}

// tvLRASPP is LRASPP on MobileNet v3 Large: the head's high branch (1 x 1
// conv + BN + ReLU, gated by a sigmoid of the pooled input) upsampled to
// the C2 ("low", output stride 8) features, each side through its own
// 1 x 1 classifier, summed.
type tvLRASPP struct {
	MB                    *tvMBNet
	CBR, Scale, Low, High *tvConv
}

func (m *tvLRASPP) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	// stage_indices[-4]: the bneck that ends C2 (stride 8), feature 4.
	f := m.MB.taps(o, x, 4, len(m.MB.Blocks)+1)
	if o.err != nil {
		return nil
	}
	low, high := f[0], f[1]
	y := o.un(ops.Relu, m.CBR.forward(o, high))
	s := o.un(ops.Sigmoid, m.Scale.forward(o, tvGAP(o, high)))
	y = tvResize(o, o.mul(y, s), low.Dim(2), low.Dim(3))
	return o.add(m.Low.forward(o, low), m.High.forward(o, y))
}

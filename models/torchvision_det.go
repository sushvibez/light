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
	"github.com/sushvibez/light/tensor"
)

// torchvision's detection models (torchvision.models.detection): Faster
// R-CNN (ResNet-50 FPN v1 / v2, MobileNet v3 large FPN and 320 FPN), Mask
// R-CNN and Keypoint R-CNN (ResNet-50 FPN), RetinaNet (v1, v2), FCOS, SSD300
// VGG16 and SSDlite320 MobileNet v3, with GeneralizedRCNNTransform in
// front (normalise, resize so the shorter side is min_size unless the
// longer one would pass max_size, zero-pad the batch to multiples of 32;
// SSD: resize to its fixed size) and its postprocess after (boxes and
// keypoints scaled back to each image, Mask R-CNN's masks pasted into it). The networks run on the device; anchors, box decoding,
// score thresholds, top-k and NMS run on the host with torchvision's F32
// arithmetic (ops.BatchedNMS etc.), so the kept sets and their order
// match. Widths, class counts, FPN levels and v1 / v2 layouts (BatchNorm
// or GroupNorm heads, conv box heads) come from the weights; checkpoints
// in torchvision's older key layout (FPN inner_blocks.i.weight, RPN
// head.conv.weight, mask_head.mask_fcn1) load too.

//go:embed torchvision_coco_classes.txt
var tvCOCOClassesRaw string

// TVCOCOClasses are the 91 labels of torchvision's COCO detection weights
// (index 0 "__background__", "N/A" for unused ids).
var TVCOCOClasses = strings.Split(strings.TrimSpace(tvCOCOClassesRaw), "\n")

// TVCOCOKeypoints are COCO's 17 person keypoints.
var TVCOCOKeypoints = []string{"nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
	"right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
	"right_knee", "left_ankle", "right_ankle"}

// tvDetArch is one detection builder: its weights file and defaults.
// Fixed is SSD's fixed input size (the transform resizes every image to
// it, no padding). Eps0 marks the builders whose COCO_V1 weights run with
// FrozenBatchNorm2d eps 0 (overwrite_eps); Legacy is a weights file that
// keeps 1e-5.
type tvDetArch struct {
	File             string
	MinSize, MaxSize int
	Fixed            int
	Eps0             bool
	Legacy           string
}

var tvDetArchs = map[string]tvDetArch{
	"fasterrcnn_resnet50_fpn":               {File: "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth", MinSize: 800, MaxSize: 1333, Eps0: true},
	"fasterrcnn_resnet50_fpn_v2":            {File: "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth", MinSize: 800, MaxSize: 1333},
	"fasterrcnn_mobilenet_v3_large_fpn":     {File: "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth", MinSize: 800, MaxSize: 1333},
	"fasterrcnn_mobilenet_v3_large_320_fpn": {File: "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth", MinSize: 320, MaxSize: 640},
	"maskrcnn_resnet50_fpn":                 {File: "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth", MinSize: 800, MaxSize: 1333, Eps0: true},
	"maskrcnn_resnet50_fpn_v2":              {File: "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth", MinSize: 800, MaxSize: 1333},
	"keypointrcnn_resnet50_fpn": {File: "keypointrcnn_resnet50_fpn_coco-fc266e95.pth", MinSize: 800, MaxSize: 1333, Eps0: true,
		Legacy: "keypointrcnn_resnet50_fpn_coco-9f466800"},
	"retinanet_resnet50_fpn":        {File: "retinanet_resnet50_fpn_coco-eeacb38b.pth", MinSize: 800, MaxSize: 1333, Eps0: true},
	"retinanet_resnet50_fpn_v2":     {File: "retinanet_resnet50_fpn_v2_coco-5905b1c5.pth", MinSize: 800, MaxSize: 1333},
	"fcos_resnet50_fpn":             {File: "fcos_resnet50_fpn_coco-99b0c9b7.pth", MinSize: 800, MaxSize: 1333},
	"ssd300_vgg16":                  {File: "ssd300_vgg16_coco-b556d3b4.pth", Fixed: 300},
	"ssdlite320_mobilenet_v3_large": {File: "ssdlite320_mobilenet_v3_large_coco-a79551df.pth", Fixed: 320},
}

// TVCOCOPersonClasses are Keypoint R-CNN's labels.
var TVCOCOPersonClasses = []string{"no person", "person"}

// TVDetArchs lists the detection architectures.
func TVDetArchs() []string {
	out := make([]string, 0, len(tvDetArchs))
	for a := range tvDetArchs {
		out = append(out, a)
	}
	sort.Strings(out)
	return out
}

// TVDetWeightsFile is the weights file torchvision downloads for arch.
func TVDetWeightsFile(arch string) string { return tvDetArchs[arch].File }

// TVDetOptions override the transform's sizes (0: the architecture's)
// and the backbone's FrozenBatchNorm2d eps (nil: as torchvision loads the
// weights: 0 for the COCO_V1 weights of Faster / Mask / Keypoint R-CNN
// and RetinaNet v1, else 1e-5).
type TVDetOptions struct {
	MinSize, MaxSize int
	BNEps            *float64
}

// TVDetector is a torchvision detector with its transform.
type TVDetector struct {
	Arch             string
	Classes          int // including the background (R-CNN, SSD) or not (RetinaNet, FCOS), as the weights
	Labels           []string
	MinSize, MaxSize int
	Fixed            int // SSD: every image resized to Fixed x Fixed
	Mean, Std        [3]float32
	Keypoints        []string // Keypoint R-CNN's keypoint names
	net              tvDetNet
	dev              device.Device
}

// ResizedSize is the transform's resized (h, w) of an h x w image.
func (d *TVDetector) ResizedSize(h, w int) (int, int) {
	if d.Fixed > 0 {
		return d.Fixed, d.Fixed
	}
	return TVDetResizedSize(h, w, d.MinSize, d.MaxSize)
}

// TVMask is a Mask R-CNN mask pasted into the image: probabilities for
// the W x H region at (X0, Y0); the rest of the image is 0.
type TVMask struct {
	X0, Y0, W, H int
	Prob         []float32
}

// At is the mask's probability at image pixel (x, y).
func (m *TVMask) At(x, y int) float32 {
	if x < m.X0 || y < m.Y0 || x >= m.X0+m.W || y >= m.Y0+m.H {
		return 0
	}
	return m.Prob[(y-m.Y0)*m.W+x-m.X0]
}

// TVDetection is one detected object in original image coordinates.
type TVDetection struct {
	Box   [4]float32 // x1, y1, x2, y2
	Label int
	Name  string
	Score float32
	Mask  *TVMask
	// Keypoint R-CNN: (x, y, visibility 1) per keypoint in image pixels,
	// and each keypoint's heatmap score.
	Keypoints      [][3]float32
	KeypointScores []float32
}

// tvDetNet runs a padded, normalised batch (N, 3, H, W) of images whose
// resized sizes are sizes[i] = (h, w) and returns the detections in those
// resized coordinates (masks not yet pasted: 28 x 28 probabilities).
type tvDetNet interface {
	detect(o *iop, x *tensor.Tensor, sizes [][2]int) [][]tvRawDet
}

type tvRawDet struct {
	Box   [4]float32
	Label int
	Score float32
	Mask  []float32 // M x M, Mask R-CNN
	// Keypoint R-CNN, in resized coordinates
	Keypoints [][3]float32
	KpScores  []float32
}

// LoadTorchvisionDetection loads a detector: arch is the builder's name
// (TVDetArchs) and path its state_dict (.pth or .safetensors).
func LoadTorchvisionDetection(arch, path string, dev device.Device) (*TVDetector, error) {
	return LoadTorchvisionDetectionWith(arch, path, dev, TVDetOptions{})
}

// LoadTorchvisionDetectionWith is LoadTorchvisionDetection with options.
func LoadTorchvisionDetectionWith(arch, path string, dev device.Device, opt TVDetOptions) (*TVDetector, error) {
	a, ok := tvDetArchs[arch]
	if !ok {
		return nil, fmt.Errorf("torchvision: unknown detection architecture %q (have %s)", arch, strings.Join(TVDetArchs(), ", "))
	}
	l, err := newTVLoader(path, dev)
	if err != nil {
		return nil, err
	}
	switch {
	case opt.BNEps != nil:
		l.eps = opt.BNEps
	case a.Eps0 && (a.Legacy == "" || !strings.HasPrefix(filepath.Base(path), a.Legacy)):
		l.eps = new(float64)
	}
	d := &TVDetector{Arch: arch, MinSize: a.MinSize, MaxSize: a.MaxSize, Fixed: a.Fixed, dev: dev,
		Mean: [3]float32{0.485, 0.456, 0.406}, Std: [3]float32{0.229, 0.224, 0.225}}
	switch {
	case strings.HasPrefix(arch, "fasterrcnn"), strings.HasPrefix(arch, "maskrcnn"), strings.HasPrefix(arch, "keypointrcnn"):
		n := l.rcnn()
		d.net = n
		if n.Cls != nil {
			d.Classes = n.Cls.W.Dim(0)
		}
		if strings.HasPrefix(arch, "fasterrcnn_mobilenet") {
			// _fasterrcnn_mobilenet_v3_large_fpn: 5 anchor sizes on
			// every level, rpn_score_thresh 0.05; the 320 model keeps
			// 150 proposals.
			n.AnchorSizes, n.RPNScore = []float32{32, 64, 128, 256, 512}, 0.05
			if strings.Contains(arch, "_320_") {
				n.PreNMS, n.PostNMS = 150, 150
			}
		}
		if n.KpUp != nil {
			d.Keypoints = TVCOCOKeypoints
		}
	case strings.HasPrefix(arch, "ssd"):
		n := l.ssd(arch)
		d.net = n
		d.Classes = n.Classes
		if arch == "ssd300_vgg16" {
			d.Mean, d.Std = [3]float32{0.48235, 0.45882, 0.40784}, [3]float32{1.0 / 255, 1.0 / 255, 1.0 / 255}
		} else {
			d.Mean, d.Std = [3]float32{0.5, 0.5, 0.5}, [3]float32{0.5, 0.5, 0.5}
		}
	case strings.HasPrefix(arch, "retinanet"):
		n := l.retinaNet()
		d.net = n
		d.Classes = n.Classes
	case strings.HasPrefix(arch, "fcos"):
		n := l.fcos()
		d.net = n
		d.Classes = n.Classes
	}
	if l.err != nil {
		return nil, fmt.Errorf("torchvision %s: %w", arch, l.err)
	}
	if opt.MinSize > 0 {
		d.MinSize = opt.MinSize
	}
	if opt.MaxSize > 0 {
		d.MaxSize = opt.MaxSize
	}
	switch {
	case d.Classes == len(TVCOCOClasses):
		d.Labels = TVCOCOClasses
	case d.Keypoints != nil && d.Classes == len(TVCOCOPersonClasses):
		d.Labels = TVCOCOPersonClasses
	}
	return d, nil
}

// TVDetResizedSize is GeneralizedRCNNTransform's resized (h, w) of an h x
// w image: scale = min(minSize / short, maxSize / long) in float64, each
// side floor(side · scale).
func TVDetResizedSize(h, w, minSize, maxSize int) (int, int) {
	scale := math.Min(float64(minSize)/float64(min(h, w)), float64(maxSize)/float64(max(h, w)))
	return int(math.Floor(float64(h) * scale)), int(math.Floor(float64(w) * scale))
}

// Detect runs the detector on images, each (3, H, W) F32 values in [0, 1]
// (row-major CHW, sizes[i] = (H, W)), as model(images) in eval: the
// transform, the network, the postprocess. Returns each image's
// detections, best first.
func (d *TVDetector) Detect(images [][]float32, sizes [][2]int) ([][]TVDetection, error) {
	x, resized, err := d.transform(images, sizes)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	raw := d.net.detect(o, x, resized)
	if o.err != nil {
		return nil, o.err
	}
	out := make([][]TVDetection, len(images))
	for i, dets := range raw {
		// transform.postprocess: resize_boxes with F32 ratios, then
		// paste_masks_in_image on the rescaled boxes.
		rh := float32(sizes[i][0]) / float32(resized[i][0])
		rw := float32(sizes[i][1]) / float32(resized[i][1])
		for _, r := range dets {
			det := TVDetection{Box: [4]float32{r.Box[0] * rw, r.Box[1] * rh, r.Box[2] * rw, r.Box[3] * rh}, Label: r.Label, Score: r.Score}
			if r.Label < len(d.Labels) {
				det.Name = d.Labels[r.Label]
			}
			if r.Mask != nil {
				det.Mask = tvPasteMask(r.Mask, det.Box, sizes[i][0], sizes[i][1])
			}
			if r.Keypoints != nil {
				// resize_keypoints: x and y by the same F32 ratios.
				det.Keypoints = make([][3]float32, len(r.Keypoints))
				for k, p := range r.Keypoints {
					det.Keypoints[k] = [3]float32{p[0] * rw, p[1] * rh, p[2]}
				}
				det.KeypointScores = r.KpScores
			}
			out[i] = append(out[i], det)
		}
	}
	return out, nil
}

// DetectImage runs Detect on one image.
func (d *TVDetector) DetectImage(img image.Image) ([]TVDetection, error) {
	rgb, w, h := rgbBytes(img)
	px := make([]float32, 3*w*h)
	for c := range 3 {
		for i := range w * h {
			px[c*w*h+i] = float32(rgb[3*i+c]) / 255
		}
	}
	dets, err := d.Detect([][]float32{px}, [][2]int{{h, w}})
	if err != nil {
		return nil, err
	}
	return dets[0], nil
}

// transform is GeneralizedRCNNTransform in eval: each image normalised,
// resized bilinearly (align_corners false), then the batch zero-padded to
// a multiple of 32.
func (d *TVDetector) transform(images [][]float32, sizes [][2]int) (*tensor.Tensor, [][2]int, error) {
	o := &iop{}
	var ts []*tensor.Tensor
	resized := make([][2]int, len(images))
	maxH, maxW := 0, 0
	for i, px := range images {
		h, w := sizes[i][0], sizes[i][1]
		norm := make([]float32, len(px))
		for c := range 3 {
			for j := range h * w {
				norm[c*h*w+j] = (px[c*h*w+j] - d.Mean[c]) / d.Std[c]
			}
		}
		x := o.do(func() (*tensor.Tensor, error) { return tensor.New(norm, []int{1, 3, h, w}, d.dev) })
		rh, rw := d.ResizedSize(h, w)
		if rh != h || rw != w {
			x = tvResize(o, x, rh, rw)
		}
		resized[i] = [2]int{rh, rw}
		maxH, maxW = max(maxH, rh), max(maxW, rw)
		ts = append(ts, x)
	}
	ph, pw := (maxH+31)/32*32, (maxW+31)/32*32
	if d.Fixed > 0 { // size_divisible 1
		ph, pw = maxH, maxW
	}
	for i, x := range ts {
		if o.err != nil {
			break
		}
		if r := ph - x.Dim(2); r > 0 {
			x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 2, 0, r) })
		}
		if r := pw - x.Dim(3); r > 0 {
			x = o.do(func() (*tensor.Tensor, error) { return ops.Pad(x, 3, 0, r) })
		}
		ts[i] = x
	}
	if o.err != nil {
		return nil, nil, o.err
	}
	if len(ts) == 1 {
		return ts[0], resized, nil
	}
	return o.cat(0, ts...), resized, o.err
}

// tvPasteMask is paste_masks_in_image (padding 1) for one M x M mask:
// padded to M + 2, its box scaled by (M + 2) / M about the centre and
// truncated to integers, the mask resized bilinearly to the box's w x h
// (box size + 1) and the part inside the image kept.
func tvPasteMask(m []float32, box [4]float32, imH, imW int) *TVMask {
	M := int(math.Sqrt(float64(len(m))))
	P := M + 2
	pad := make([]float32, P*P)
	for y := range M {
		copy(pad[(y+1)*P+1:(y+1)*P+1+M], m[y*M:(y+1)*M])
	}
	scale := float32(float64(P) / float64(M))
	half := float32(0.5)
	wh, hh := (box[2]-box[0])*half, (box[3]-box[1])*half
	xc, yc := (box[2]+box[0])*half, (box[3]+box[1])*half
	wh, hh = wh*scale, hh*scale
	b := [4]int{int(xc - wh), int(yc - hh), int(xc + wh), int(yc + hh)}
	w, h := max(b[2]-b[0]+1, 1), max(b[3]-b[1]+1, 1)
	x0, x1 := max(b[0], 0), min(b[2]+1, imW)
	y0, y1 := max(b[1], 0), min(b[3]+1, imH)
	out := &TVMask{X0: x0, Y0: y0, W: max(x1-x0, 0), H: max(y1-y0, 0)}
	out.Prob = make([]float32, out.W*out.H)
	if out.W == 0 || out.H == 0 {
		return out
	}
	ys, xs := tvLinearTaps(P, h), tvLinearTaps(P, w)
	for y := y0; y < y1; y++ {
		ty := ys[y-b[1]]
		for x := x0; x < x1; x++ {
			tx := xs[x-b[0]]
			a, bb := pad[ty.i0*P+tx.i0], pad[ty.i0*P+tx.i1]
			c, dd := pad[ty.i1*P+tx.i0], pad[ty.i1*P+tx.i1]
			out.Prob[(y-y0)*out.W+x-x0] = ty.w0*(tx.w0*a+tx.w1*bb) + ty.w1*(tx.w0*c+tx.w1*dd)
		}
	}
	return out
}

type tvTap struct {
	i0, i1 int
	w0, w1 float32
}

// tvLinearTaps are torch's bilinear source taps (align_corners false) for
// resizing in to out samples, in F32: src = max(in/out · (dst + 0.5) −
// 0.5, 0).
func tvLinearTaps(in, out int) []tvTap {
	scale := float32(in) / float32(out)
	t := make([]tvTap, out)
	for i := range t {
		s := max(scale*(float32(i)+0.5)-0.5, 0)
		i0 := int(s)
		i1 := i0
		if i0 < in-1 {
			i1 = i0 + 1
		}
		l1 := s - float32(i0)
		t[i] = tvTap{i0, i1, 1 - l1, l1}
	}
	return t
}

// --- host-side helpers ---------------------------------------------------------

// tvHeadRows reorders one image's head output (A·C, H, W) - the n-th of a
// (N, A·C, H, W) host slice - into rows (H, W, A) of C values, as
// permute_and_flatten.
func tvHeadRows(v []float32, n, A, C, H, W int) []float32 {
	out := make([]float32, H*W*A*C)
	base := n * A * C * H * W
	for a := range A {
		for c := range C {
			src := v[base+(a*C+c)*H*W:]
			for p := range H * W {
				out[(p*A+a)*C+c] = src[p]
			}
		}
	}
	return out
}

func tvSigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

// tvTopK returns the indices of the k largest values, largest first
// (stable for equal values).
func tvTopK(v []float32, idx []int, k int) []int {
	s := append([]int(nil), idx...)
	sort.SliceStable(s, func(a, b int) bool { return v[s[a]] > v[s[b]] })
	return s[:min(k, len(s))]
}

func tvGather4(boxes []float32, idx []int) []float32 {
	out := make([]float32, 0, 4*len(idx))
	for _, i := range idx {
		out = append(out, boxes[4*i:4*i+4]...)
	}
	return out
}

// tvAnchors are AnchorGenerator's anchors over the feature maps (sizes
// and ratios per level) of a batch padded to ph x pw: per level the
// stride is the padded size over the map size (integer division).
func tvAnchors(feats []*tensor.Tensor, sizes, ratios [][]float32, ph, pw int) ([][]float32, error) {
	if len(feats) != len(sizes) {
		return nil, fmt.Errorf("torchvision: %d feature maps for %d anchor sizes", len(feats), len(sizes))
	}
	out := make([][]float32, len(feats))
	for i, f := range feats {
		gh, gw := f.Dim(2), f.Dim(3)
		out[i] = ops.GridAnchors(ops.CellAnchors(sizes[i], ratios[i]), gh, gw, ph/gh, pw/gw)
	}
	return out, nil
}

// tvDenseDetect is the RetinaNet / FCOS postprocess for one image: per
// level the scores above thresh, the topk best (flattened anchor x
// class), decoded and clipped; then batched NMS over all levels and the
// first maxDets.
func tvDenseDetect(scores [][]float32, classes int, decode func(level int, anchors []int) []float32,
	thresh float32, topk int, nms float32, maxDets int, size [2]int) []tvRawDet {
	var boxes, sc []float32
	var labels []int
	for l, s := range scores {
		var cand []int
		for i, v := range s {
			if v > thresh {
				cand = append(cand, i)
			}
		}
		cand = tvTopK(s, cand, topk)
		anchors := make([]int, len(cand))
		for j, i := range cand {
			anchors[j] = i / classes
			labels = append(labels, i%classes)
			sc = append(sc, s[i])
		}
		b := decode(l, anchors)
		ops.ClipBoxes(b, size[0], size[1])
		boxes = append(boxes, b...)
	}
	keep := ops.BatchedNMS(boxes, sc, labels, nms)
	keep = keep[:min(maxDets, len(keep))]
	out := make([]tvRawDet, len(keep))
	for j, i := range keep {
		out[j] = tvRawDet{Box: [4]float32(boxes[4*i : 4*i+4]), Label: labels[i], Score: sc[i]}
	}
	return out
}

package ops

import (
	"math"
	"sort"
)

// Box utilities of torchvision.ops and torchvision.models.detection
// (_utils.BoxCoder, anchor_utils.AnchorGenerator, poolers.LevelMapper).
// They work on host slices: boxes are rows of (x1, y1, x2, y2), F32, and
// every step does the same F32 arithmetic in the same order as torch on
// the CPU, so the kept sets and their order match torchvision's.

// NMS is torchvision.ops.nms: the boxes sorted by score, descending and
// stable (equal scores keep their input order), each kept box suppressing
// every later one whose IoU with it is above iou. Returns the kept
// indices in that order.
func NMS(boxes, scores []float32, iou float32) []int {
	n := len(scores)
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return scores[order[a]] > scores[order[b]] })
	areas := make([]float32, n)
	for i := range n {
		areas[i] = (boxes[4*i+2] - boxes[4*i]) * (boxes[4*i+3] - boxes[4*i+1])
	}
	suppressed := make([]bool, n)
	var keep []int
	for a, i := range order {
		if suppressed[i] {
			continue
		}
		keep = append(keep, i)
		ix1, iy1, ix2, iy2 := boxes[4*i], boxes[4*i+1], boxes[4*i+2], boxes[4*i+3]
		for _, j := range order[a+1:] {
			if suppressed[j] {
				continue
			}
			xx1, yy1 := max(ix1, boxes[4*j]), max(iy1, boxes[4*j+1])
			xx2, yy2 := min(ix2, boxes[4*j+2]), min(iy2, boxes[4*j+3])
			w, h := max(0, xx2-xx1), max(0, yy2-yy1)
			inter := w * h
			if inter/(areas[i]+areas[j]-inter) > iou {
				suppressed[j] = true
			}
		}
	}
	return keep
}

// BatchedNMS is torchvision.ops.batched_nms on the CPU: NMS within each
// class (classes[i]) only, the kept indices by descending score. Up to
// 1000 boxes it uses torchvision's coordinate trick (each class's boxes
// shifted by class · (max coordinate + 1) in F32, then one NMS, so the
// IoUs are those of the shifted F32 boxes); above, NMS per class and a
// stable sort of the kept boxes by score.
func BatchedNMS(boxes, scores []float32, classes []int, iou float32) []int {
	n := len(scores)
	if n == 0 {
		return nil
	}
	if 4*n <= 4000 {
		mx := boxes[0]
		for _, v := range boxes[:4*n] {
			mx = max(mx, v)
		}
		shifted := make([]float32, 4*n)
		for i := range n {
			off := float32(classes[i]) * (mx + 1)
			for k := range 4 {
				shifted[4*i+k] = boxes[4*i+k] + off
			}
		}
		return NMS(shifted, scores, iou)
	}
	byClass := map[int][]int{}
	for i, c := range classes[:n] {
		byClass[c] = append(byClass[c], i)
	}
	keepMask := make([]bool, n)
	for _, idx := range byClass {
		b, s := make([]float32, 4*len(idx)), make([]float32, len(idx))
		for j, i := range idx {
			copy(b[4*j:4*j+4], boxes[4*i:4*i+4])
			s[j] = scores[i]
		}
		for _, j := range NMS(b, s, iou) {
			keepMask[idx[j]] = true
		}
	}
	var keep []int
	for i, k := range keepMask {
		if k {
			keep = append(keep, i)
		}
	}
	sort.SliceStable(keep, func(a, b int) bool { return scores[keep[a]] > scores[keep[b]] })
	return keep
}

// BoxCoder is torchvision's detection _utils.BoxCoder: weights (wx, wy,
// ww, wh) and the clamp of dw / dh (log(1000 / 16) by default).
type BoxCoder struct {
	Weights [4]float32
	Clip    float32
}

// NewBoxCoder is BoxCoder with bbox_xform_clip = log(1000 / 16).
func NewBoxCoder(wx, wy, ww, wh float32) BoxCoder {
	return BoxCoder{Weights: [4]float32{wx, wy, ww, wh}, Clip: float32(math.Log(1000.0 / 16))}
}

// Decode is BoxCoder.decode_single: rel holds k deltas (dx, dy, dw, dh)
// per reference box (len(rel) = 4·k·len(ref)/4), the result the k decoded
// boxes per reference box in the same layout.
func (c BoxCoder) Decode(rel, ref []float32) []float32 {
	nb := len(ref) / 4
	if nb == 0 {
		return nil
	}
	k := len(rel) / 4 / nb
	out := make([]float32, len(rel))
	half := float32(0.5)
	for i := range nb {
		w := ref[4*i+2] - ref[4*i]
		h := ref[4*i+3] - ref[4*i+1]
		cx := ref[4*i] + half*w
		cy := ref[4*i+1] + half*h
		for j := range k {
			r := rel[4*(i*k+j):]
			dx, dy := r[0]/c.Weights[0], r[1]/c.Weights[1]
			dw, dh := min(r[2]/c.Weights[2], c.Clip), min(r[3]/c.Weights[3], c.Clip)
			pcx, pcy := dx*w+cx, dy*h+cy
			pw := float32(math.Exp(float64(dw))) * w
			ph := float32(math.Exp(float64(dh))) * h
			hw, hh := half*pw, half*ph
			o := out[4*(i*k+j):]
			o[0], o[1], o[2], o[3] = pcx-hw, pcy-hh, pcx+hw, pcy+hh
		}
	}
	return out
}

// BoxLinearDecode is torchvision's BoxLinearCoder.decode (FCOS): ref's
// centre minus / plus the distances rel (left, top, right, bottom), scaled
// by ref's width and height when normalize.
func BoxLinearDecode(rel, ref []float32, normalize bool) []float32 {
	out := make([]float32, len(rel))
	for i := range len(ref) / 4 {
		b, r := ref[4*i:4*i+4], rel[4*i:4*i+4]
		cx, cy := float32(0.5)*(b[0]+b[2]), float32(0.5)*(b[1]+b[3])
		l, t, rr, bb := r[0], r[1], r[2], r[3]
		if normalize {
			w, h := b[2]-b[0], b[3]-b[1]
			l, t, rr, bb = l*w, t*h, rr*w, bb*h
		}
		o := out[4*i:]
		o[0], o[1], o[2], o[3] = cx-l, cy-t, cx+rr, cy+bb
	}
	return out
}

// ClipBoxes is torchvision.ops.clip_boxes_to_image: x to [0, w], y to
// [0, h], in place.
func ClipBoxes(boxes []float32, h, w int) {
	for i := range len(boxes) / 4 {
		b := boxes[4*i : 4*i+4]
		b[0] = min(max(b[0], 0), float32(w))
		b[2] = min(max(b[2], 0), float32(w))
		b[1] = min(max(b[1], 0), float32(h))
		b[3] = min(max(b[3], 0), float32(h))
	}
}

// RemoveSmallBoxes is torchvision.ops.remove_small_boxes: the indices of
// the boxes whose width and height are both at least minSize.
func RemoveSmallBoxes(boxes []float32, minSize float32) []int {
	var keep []int
	for i := range len(boxes) / 4 {
		if boxes[4*i+2]-boxes[4*i] >= minSize && boxes[4*i+3]-boxes[4*i+1] >= minSize {
			keep = append(keep, i)
		}
	}
	return keep
}

// CellAnchors is AnchorGenerator.generate_anchors: for every aspect ratio
// (outer) and size (inner), (-w, -h, w, h) / 2 rounded half to even, with
// h = sqrt(ratio)·size and w = size / sqrt(ratio), in F32.
func CellAnchors(sizes, ratios []float32) []float32 {
	var out []float32
	for _, r := range ratios {
		hr := float32(math.Sqrt(float64(r)))
		wr := 1 / hr
		for _, s := range sizes {
			w, h := wr*s, hr*s
			for _, v := range []float32{-w, -h, w, h} {
				out = append(out, float32(math.RoundToEven(float64(v/2))))
			}
		}
	}
	return out
}

// GridAnchors is AnchorGenerator.grid_anchors for one feature map: the
// cell anchors shifted to every location (row-major, stride apart), the
// cell's anchors innermost.
func GridAnchors(cell []float32, gh, gw, strideH, strideW int) []float32 {
	a := len(cell) / 4
	out := make([]float32, 0, gh*gw*a*4)
	for y := range gh {
		for x := range gw {
			sx, sy := float32(x*strideW), float32(y*strideH)
			for k := range a {
				c := cell[4*k:]
				out = append(out, sx+c[0], sy+c[1], sx+c[2], sy+c[3])
			}
		}
	}
	return out
}

// LevelMapper is torchvision's poolers.LevelMapper (FPN paper eq. 1): the
// pyramid level of each box, floor(4 + log2(sqrt(area) / 224) + 1e-6)
// clamped to [kMin, kMax], minus kMin. F32 throughout.
func LevelMapper(boxes []float32, kMin, kMax int) []int {
	out := make([]int, len(boxes)/4)
	for i := range out {
		b := boxes[4*i:]
		area := (b[2] - b[0]) * (b[3] - b[1])
		s := float32(math.Sqrt(float64(area)))
		l := float32(math.Floor(float64(float32(4) + float32(math.Log2(float64(s/224))) + float32(1e-6))))
		l = min(max(l, float32(kMin)), float32(kMax))
		out[i] = int(l) - kMin
	}
	return out
}

// FeatureLevel is the level 2^k of a feature map of size feat for an
// image of size img as MultiScaleRoIAlign's infer_scale: k = round(log2(
// feat / img)), the map's scale 2^k.
func FeatureLevel(feat, img int) float32 {
	approx := float32(float64(feat) / float64(img))
	return float32(math.Exp2(math.RoundToEven(math.Log2(float64(approx)))))
}

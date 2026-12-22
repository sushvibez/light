package ops

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// RoIAlign is torchvision.ops.roi_align: x (N, C, H, W) F32 and rois (K,
// 5) F32 rows (batch index, x1, y1, x2, y2) in image coordinates on the
// same device; the result (K, C, outH, outW). Each output bin averages
// sampling x sampling bilinear samples (sampling <= 0: ceil(roi size /
// out) per RoI) of the RoI scaled by spatialScale; aligned shifts the RoI
// by -0.5 pixel, otherwise RoIs are at least 1 x 1. CPU, CUDA and WebGPU
// kernels; other devices go through the CPU.
func RoIAlign(x, rois *tensor.Tensor, outH, outW int, spatialScale float32, sampling int, aligned bool) (*tensor.Tensor, error) {
	if x.Rank() != 4 || rois.Rank() != 2 || rois.Dim(1) != 5 {
		return nil, fmt.Errorf("RoIAlign: want x (N, C, H, W) and rois (K, 5); got %v, %v", x.Shape(), rois.Shape())
	}
	if x.DType() != dtype.F32 || rois.DType() != dtype.F32 {
		return nil, fmt.Errorf("RoIAlign: F32 only (x %v, rois %v)", x.DType(), rois.DType())
	}
	if !x.Device().SameAs(rois.Device()) {
		return nil, fmt.Errorf("RoIAlign: x on %v, rois on %v", x.Device(), rois.Device())
	}
	if outH <= 0 || outW <= 0 {
		return nil, fmt.Errorf("RoIAlign: output size %d x %d", outH, outW)
	}
	if k := x.Device().Kind(); k != device.KindCPU && k != device.KindWebGPU && k != device.KindCUDA {
		xc, err := x.To(device.CPU())
		if err != nil {
			return nil, err
		}
		rc, err := rois.To(device.CPU())
		if err != nil {
			return nil, err
		}
		y, err := RoIAlign(xc, rc, outH, outW, spatialScale, sampling, aligned)
		if err != nil {
			return nil, err
		}
		return y.To(x.Device())
	}
	xs, err := ensureContig(x)
	if err != nil {
		return nil, err
	}
	rs, err := ensureContig(rois)
	if err != nil {
		return nil, err
	}
	out, err := tensor.Zeros(dtype.F32, []int{rois.Dim(0), x.Dim(1), outH, outW}, x.Device())
	if err != nil {
		return nil, err
	}
	if rois.Dim(0) == 0 {
		return out, nil
	}
	k, err := registry.Lookup(registry.Key{Op: "roi_align", Dev: x.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{
		Inputs: []*tensor.Tensor{xs, rs},
		Output: out,
		Attrs:  map[string]any{"spatial_scale": spatialScale, "sampling_ratio": sampling, "aligned": aligned},
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// MultiScaleRoIAlign is torchvision.ops.MultiScaleRoIAlign: each box
// (x1, y1, x2, y2 rows of boxes, of image batch[i]) is pooled from the
// pyramid level LevelMapper gives it, with roi_align (aligned false) at
// that level's scale. feats are the levels finest first, scales their
// FeatureLevel; one level skips the mapping. Returns (K, C, out, out) in
// the boxes' order.
func MultiScaleRoIAlign(feats []*tensor.Tensor, scales []float32, boxes []float32, batch []int, out, sampling int) (*tensor.Tensor, error) {
	if len(feats) == 0 || len(feats) != len(scales) {
		return nil, fmt.Errorf("MultiScaleRoIAlign: %d feature maps, %d scales", len(feats), len(scales))
	}
	K := len(boxes) / 4
	dev := feats[0].Device()
	rois := func(idx []int) (*tensor.Tensor, error) {
		r := make([]float32, 0, 5*len(idx))
		for _, i := range idx {
			b := 0
			if batch != nil {
				b = batch[i]
			}
			r = append(r, float32(b), boxes[4*i], boxes[4*i+1], boxes[4*i+2], boxes[4*i+3])
		}
		return tensor.New(r, []int{len(idx), 5}, dev)
	}
	all := make([]int, K)
	for i := range all {
		all[i] = i
	}
	if len(feats) == 1 {
		r, err := rois(all)
		if err != nil {
			return nil, err
		}
		return RoIAlign(feats[0], r, out, out, scales[0], sampling, false)
	}
	kMin := int(math.Round(-math.Log2(float64(scales[0]))))
	kMax := int(math.Round(-math.Log2(float64(scales[len(scales)-1]))))
	levels := LevelMapper(boxes, kMin, kMax)
	var parts []*tensor.Tensor
	var order []int
	for l, f := range feats {
		var idx []int
		for i, lv := range levels {
			if lv == l {
				idx = append(idx, i)
			}
		}
		if len(idx) == 0 {
			continue
		}
		r, err := rois(idx)
		if err != nil {
			return nil, err
		}
		y, err := RoIAlign(f, r, out, out, scales[l], sampling, false)
		if err != nil {
			return nil, err
		}
		parts = append(parts, y)
		order = append(order, idx...)
	}
	if len(parts) == 0 {
		return tensor.Zeros(dtype.F32, []int{0, feats[0].Dim(1), out, out}, dev)
	}
	y := parts[0]
	if len(parts) > 1 {
		var err error
		if y, err = Concat(parts, 0); err != nil {
			return nil, err
		}
	}
	// Row j of y is box order[j]; gather back into box order.
	inv := make([]int64, K)
	sorted := true
	for j, i := range order {
		inv[i] = int64(j)
		sorted = sorted && i == j
	}
	if sorted {
		return y, nil
	}
	it, err := tensor.New(inv, []int{K}, dev)
	if err != nil {
		return nil, err
	}
	return IndexSelect(y, it)
}

package ops

import (
	"fmt"

	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// ReflectionPad2d pads the last two axes of (N, C, H, W) with
// mode="reflect" (PyTorch `ReflectionPad2d((left, right, top, bottom))`):
// the edge row or column is not repeated, so each pad must be smaller than
// its axis. One gather kernel on the CPU and WebGPU; elsewhere it is
// composed from Narrow and Concat.
func ReflectionPad2d(a *tensor.Tensor, left, right, top, bottom int) (*tensor.Tensor, error) {
	if a.Rank() != 4 {
		return nil, fmt.Errorf("ReflectionPad2d: want (N, C, H, W), got %v", a.Shape())
	}
	if left < 0 || right < 0 || top < 0 || bottom < 0 {
		return nil, fmt.Errorf("ReflectionPad2d: negative padding")
	}
	N, C, H, W := a.Dim(0), a.Dim(1), a.Dim(2), a.Dim(3)
	if left >= W || right >= W || top >= H || bottom >= H {
		return nil, fmt.Errorf("ReflectionPad2d: padding (%d, %d, %d, %d) must be smaller than the input %dx%d", left, right, top, bottom, H, W)
	}
	src, err := ensureContig(a)
	if err != nil {
		return nil, err
	}
	if left == 0 && right == 0 && top == 0 && bottom == 0 {
		return src, nil
	}
	k, err := registry.Lookup(registry.Key{Op: "reflection_pad2d", Dev: src.Device().Kind(), DType: src.DType()})
	if err != nil {
		x, err := reflectEdges(src, 3, left, right)
		if err != nil {
			return nil, err
		}
		return reflectEdges(x, 2, top, bottom)
	}
	out, err := tensor.Empty(src.DType(), []int{N, C, H + top + bottom, W + left + right}, src.Device())
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{
		Inputs: []*tensor.Tensor{src},
		Output: out,
		Attrs:  map[string]any{"left": left, "top": top},
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// reflectEdges reflect-pads one axis by concatenating mirrored slices.
func reflectEdges(x *tensor.Tensor, dim, before, after int) (*tensor.Tensor, error) {
	if before == 0 && after == 0 {
		return x, nil
	}
	n := x.Dim(dim)
	var parts []*tensor.Tensor
	for i := before; i >= 1; i-- {
		s, err := x.Narrow(dim, i, 1)
		if err != nil {
			return nil, err
		}
		parts = append(parts, s)
	}
	parts = append(parts, x)
	for i := 1; i <= after; i++ {
		s, err := x.Narrow(dim, n-1-i, 1)
		if err != nil {
			return nil, err
		}
		parts = append(parts, s)
	}
	return Concat(parts, dim)
}

// PReLU is nn.PReLU: x where x >= 0, else w·x, with one slope per channel
// (axis 1) or a single shared slope.
//
//	x: (N, C, ...)
//	w: (C,) or (1,), same dtype and device as x
//
// One elementwise kernel on the CPU and WebGPU; elsewhere it is
// relu(x) + w·min(x, 0) from broadcast ops.
func PReLU(x, w *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() < 2 {
		return nil, fmt.Errorf("PReLU: want (N, C, ...), got %v", x.Shape())
	}
	if w.Rank() != 1 || (w.Dim(0) != 1 && w.Dim(0) != x.Dim(1)) {
		return nil, fmt.Errorf("PReLU: weight %v for %d channels", w.Shape(), x.Dim(1))
	}
	if !x.Device().SameAs(w.Device()) || x.DType() != w.DType() {
		return nil, fmt.Errorf("PReLU: x and weight differ in device or dtype")
	}
	src, err := ensureContig(x)
	if err != nil {
		return nil, err
	}
	wc, err := ensureContig(w)
	if err != nil {
		return nil, err
	}
	inner := 1
	for _, d := range src.Shape().Dims()[2:] {
		inner *= d
	}
	k, err := registry.Lookup(registry.Key{Op: "prelu", Dev: src.Device().Kind(), DType: src.DType()})
	if err != nil {
		dims := make([]int, src.Rank())
		for i := range dims {
			dims[i] = 1
		}
		dims[1] = w.Dim(0)
		wb, err := wc.Reshape(dims...)
		if err != nil {
			return nil, err
		}
		pos, err := Relu(src)
		if err != nil {
			return nil, err
		}
		neg, err := Sub(src, pos)
		if err != nil {
			return nil, err
		}
		if neg, err = Mul(neg, wb); err != nil {
			return nil, err
		}
		return Add(pos, neg)
	}
	out, err := tensor.Empty(src.DType(), src.Shape().Dims(), src.Device())
	if err != nil {
		return nil, err
	}
	if out.NumElements() == 0 {
		return out, nil
	}
	if err := k(&registry.Context{
		Inputs: []*tensor.Tensor{src, wc},
		Output: out,
		Attrs:  map[string]any{"channels": src.Dim(1), "inner": inner, "shared": w.Dim(0) == 1},
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// WarpBilinear backward-warps x by a motion field: out[n, c, y, x] is x
// sampled bilinearly at (x + flow[n, 0, y, x], y + flow[n, 1, y, x]), in
// pixels, with the coordinates clamped to the image (border padding).
// It is `F.grid_sample(x, grid, padding_mode="border",
// align_corners=True)` with the grid built from pixel offsets, as
// TecoGAN's and SPyNet's backward_warp do: it moves the last output frame
// onto the new one with a frame's motion vectors.
//
//	x:    (N, C, H, W)
//	flow: (N, 2, H, W), same dtype and device; channel 0 is x, 1 is y
//
// One gather kernel on the CPU, CUDA and WebGPU.
func WarpBilinear(x, flow *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 4 || flow.Rank() != 4 {
		return nil, fmt.Errorf("WarpBilinear: want (N, C, H, W) and (N, 2, H, W), got %v and %v", x.Shape(), flow.Shape())
	}
	if flow.Dim(0) != x.Dim(0) || flow.Dim(1) != 2 || flow.Dim(2) != x.Dim(2) || flow.Dim(3) != x.Dim(3) {
		return nil, fmt.Errorf("WarpBilinear: flow %v for input %v, want (N, 2, H, W)", flow.Shape(), x.Shape())
	}
	if !x.Device().SameAs(flow.Device()) || x.DType() != flow.DType() {
		return nil, fmt.Errorf("WarpBilinear: x and flow differ in device or dtype")
	}
	src, err := ensureContig(x)
	if err != nil {
		return nil, err
	}
	fc, err := ensureContig(flow)
	if err != nil {
		return nil, err
	}
	k, err := registry.Lookup(registry.Key{Op: "warp_bilinear", Dev: src.Device().Kind(), DType: src.DType()})
	if err != nil {
		return nil, fmt.Errorf("WarpBilinear: %w", err)
	}
	out, err := tensor.Empty(src.DType(), src.Shape().Dims(), src.Device())
	if err != nil {
		return nil, err
	}
	if out.NumElements() == 0 {
		return out, nil
	}
	if err := k(&registry.Context{Inputs: []*tensor.Tensor{src, fc}, Output: out}); err != nil {
		return nil, err
	}
	return out, nil
}

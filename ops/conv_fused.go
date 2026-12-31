package ops

import (
	"errors"
	"fmt"
	"slices"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// ConvFusion is what Conv2dFused (and Conv3dFused) does around the
// convolution. Before it, on the input: a nearest upsample by Upsample, then
// a reflection pad of ReflectPad on every side (StyleNet's upsample-and-pad
// convs); PadEnd zero rows and columns past the bottom and right edges, on
// top of the conv's own zero padding (a sub-pixel 2x2 conv), and for 3-D
// CausalPad zero frames in front. After it, in this order: the activation
// (on the conv's channels), a pixel shuffle, then the residual.
type ConvFusion struct {
	Upsample   int    // nearest upsample factor of the input; 0 or 1: none
	ReflectPad int    // reflection padding of the (upsampled) input, before the conv's zero padding
	PadEnd     [2]int // 2-D: extra zero rows (bottom) and columns (right)
	CausalPad  int    // 3-D: extra zero frames in front

	Act     string         // "", "relu", "prelu", "leaky" or "silu"
	Slope   *tensor.Tensor // prelu: (C,) or (1,), like PReLU's weight
	Alpha   float64        // leaky: the negative slope
	Shuffle int            // PixelShuffle factor after the activation; 0 or 1: none
	// Residual, when set, is added last, nearest-upsampled by Shuffle:
	// (N, Cout/Shuffle², Hout, Wout) on the conv's own output grid (SRVGG's
	// upsampled input).
	Residual *tensor.Tensor

	// OutF32, with a BF16 / F16 input and weight: the output is F32, and so
	// are the bias, Slope and Residual (a 16-bit convolution between F32
	// activations, nn.Conv2d's mixed precision). The separate ops are the
	// convolution without its bias, a Cast to F32, then the bias added in
	// F32 and the rest. No effect on an F32 input.
	OutF32 bool
}

// outDType is the output's dtype for an input of dtype dt.
func (f ConvFusion) outDType(dt dtype.DType) dtype.DType {
	if f.OutF32 && (dt == dtype.BF16 || dt == dtype.F16) {
		return dtype.F32
	}
	return dt
}

// convBiasF32 is Conv2d / Conv3d (conv) of x and w without the bias, cast
// to F32, plus bias (F32, or nil) broadcast over the channels: the separate
// ops of ConvFusion.OutF32.
func convBiasF32(conv func(b *tensor.Tensor) (*tensor.Tensor, error), bias *tensor.Tensor, rank int) (*tensor.Tensor, error) {
	y, err := conv(nil)
	if err != nil {
		return nil, err
	}
	if y, err = Cast(y, dtype.F32); err != nil || bias == nil {
		return y, err
	}
	sh := make([]int, rank)
	for i := range sh {
		sh[i] = 1
	}
	sh[1] = bias.Dim(0)
	b, err := bias.Reshape(sh...)
	if err != nil {
		return nil, err
	}
	return Add(y, b)
}

// Conv2dFused is Conv2d (stride, padding, dilation 1, one group) with the
// fusion's input and output steps: one kernel on WebGPU when the tiled conv
// takes the shape (not SiLU) and on CUDA (F32: Light's convolution kernel
// with the output steps in its epilogue, or cuDNN's and one epilogue
// kernel; BF16 / F16 on 8.0 and newer: Light's tensor-core kernel; the
// input upsample and pad as separate ops), else the separate ops
// (UpsampleNearest, ReflectionPad2d, Conv2d, the activation, PixelShuffle,
// Add), with the same result (in 16 bits up to rounding: the fused kernel
// rounds once).
func Conv2dFused(input, weight, bias *tensor.Tensor, stride, padding [2]int, f ConvFusion) (*tensor.Tensor, error) {
	switch f.Act {
	case "", "relu", "leaky", "silu":
	case "prelu":
		if f.Slope == nil {
			return nil, fmt.Errorf("Conv2dFused: prelu without slopes")
		}
	default:
		return nil, fmt.Errorf("Conv2dFused: unknown activation %q", f.Act)
	}
	if f.Upsample < 0 || f.ReflectPad < 0 || f.Shuffle < 0 || f.PadEnd[0] < 0 || f.PadEnd[1] < 0 {
		return nil, fmt.Errorf("Conv2dFused: negative upsample, pad or shuffle")
	}
	if f.CausalPad != 0 {
		return nil, fmt.Errorf("Conv2dFused: CausalPad is 3-D only")
	}
	r := max(f.Shuffle, 1)
	if y, ok, err := conv2dFusedKernel(input, weight, bias, stride, padding, f, r); ok || err != nil {
		return y, err
	}
	x := input
	var err error
	if f.PadEnd != [2]int{} {
		// The pads as ops, before the kernel is tried again without them.
		if f.Upsample > 1 || f.ReflectPad > 0 {
			return nil, fmt.Errorf("Conv2dFused: PadEnd with an input upsample or reflection pad")
		}
		if x, err = Pad(x, 3, 0, f.PadEnd[1]); err != nil {
			return nil, err
		}
		if x, err = Pad(x, 2, 0, f.PadEnd[0]); err != nil {
			return nil, err
		}
		f.PadEnd = [2]int{}
		return Conv2dFused(x, weight, bias, stride, padding, f)
	}
	if f.Upsample > 1 {
		if x, err = UpsampleNearest(x, [2]int{f.Upsample, f.Upsample}); err != nil {
			return nil, err
		}
	}
	if p := f.ReflectPad; p > 0 {
		if x, err = ReflectionPad2d(x, p, p, p, p); err != nil {
			return nil, err
		}
	}
	var y *tensor.Tensor
	if f.outDType(x.DType()) != x.DType() {
		y, err = convBiasF32(func(b *tensor.Tensor) (*tensor.Tensor, error) { return Conv2d(x, weight, b, stride, padding) }, bias, 4)
	} else {
		y, err = Conv2d(x, weight, bias, stride, padding)
	}
	if err != nil {
		return nil, err
	}
	switch f.Act {
	case "relu":
		y, err = Relu(y)
	case "prelu":
		y, err = PReLU(y, f.Slope)
	case "leaky":
		y, err = LeakyReLU(y, f.Alpha)
	case "silu":
		y, err = SiLU(y)
	}
	if err == nil && r > 1 {
		y, err = PixelShuffle(y, r)
	}
	if err != nil || f.Residual == nil {
		return y, err
	}
	res := f.Residual
	if r > 1 {
		if res, err = UpsampleNearest(res, [2]int{r, r}); err != nil {
			return nil, err
		}
	}
	return Add(y, res)
}

// conv2dFusedKernel runs the device's conv2d_fused kernel; ok=false when
// the device has none or it declines the shape.
func conv2dFusedKernel(input, weight, bias *tensor.Tensor, stride, padding [2]int, f ConvFusion, r int) (*tensor.Tensor, bool, error) {
	k, err := registry.Lookup(registry.Key{Op: "conv2d_fused", Dev: input.Device().Kind(), DType: input.DType()})
	if err != nil || input.Rank() != 4 || weight.Rank() != 4 || input.Dim(1) != weight.Dim(1) {
		return nil, false, nil
	}
	if !input.Device().SameAs(weight.Device()) || input.DType() != weight.DType() {
		return nil, false, nil
	}
	up, rp := max(f.Upsample, 1), f.ReflectPad
	N, H, W := input.Dim(0), input.Dim(2)*up, input.Dim(3)*up
	if rp >= H || rp >= W { // ReflectionPad2d's limit
		return nil, false, nil
	}
	H, W = H+2*rp+f.PadEnd[0], W+2*rp+f.PadEnd[1]
	Cout, kH, kW := weight.Dim(0), weight.Dim(2), weight.Dim(3)
	if stride[0] <= 0 || stride[1] <= 0 || Cout%(r*r) != 0 {
		return nil, false, nil
	}
	Hout := (H+2*padding[0]-kH)/stride[0] + 1
	Wout := (W+2*padding[1]-kW)/stride[1] + 1
	if Hout <= 0 || Wout <= 0 {
		return nil, false, nil
	}
	odt := f.outDType(input.DType())
	if bias != nil && (bias.Rank() != 1 || bias.Dim(0) != Cout || bias.DType() != odt) {
		return nil, false, nil
	}
	if f.Slope != nil && (f.Slope.Rank() != 1 || (f.Slope.Dim(0) != 1 && f.Slope.Dim(0) != Cout) ||
		f.Slope.DType() != odt || !f.Slope.Device().SameAs(input.Device())) {
		return nil, false, nil
	}
	contig := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		if t == nil {
			return nil, nil
		}
		return ensureContig(t)
	}
	src, err := contig(input)
	if err != nil {
		return nil, true, err
	}
	wC, err := contig(weight)
	if err != nil {
		return nil, true, err
	}
	bC, err := contig(bias)
	if err != nil {
		return nil, true, err
	}
	var sC *tensor.Tensor
	if f.Act == "prelu" {
		if sC, err = contig(f.Slope); err != nil {
			return nil, true, err
		}
	}
	var rC *tensor.Tensor
	if res := f.Residual; res != nil {
		if !slices.Equal(res.Shape().Dims(), []int{N, Cout / (r * r), Hout, Wout}) ||
			res.DType() != odt || !res.Device().SameAs(input.Device()) {
			return nil, false, nil
		}
		if rC, err = contig(res); err != nil {
			return nil, true, err
		}
	}
	out, err := tensor.Empty(odt, []int{N, Cout / (r * r), Hout * r, Wout * r}, input.Device())
	if err != nil {
		return nil, true, err
	}
	err = k(&registry.Context{
		Inputs: []*tensor.Tensor{src, wC, bC, sC, rC},
		Output: out,
		Attrs: map[string]any{
			"stride": stride, "padding": padding, "act": f.Act, "alpha": f.Alpha, "shuffle": r,
			"upsample": up, "reflect_pad": rp, "pad_end": f.PadEnd,
		},
	})
	if errors.Is(err, registry.ErrUnsupported) {
		return nil, false, nil
	}
	return out, err == nil, err
}

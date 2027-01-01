package ops

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Conv1d runs a 1-D convolution: (N, Cin, L) × (Cout, Cin, kL) → (N, Cout, Lout).
func Conv1d(input, weight, bias *tensor.Tensor, stride, padding int) (*tensor.Tensor, error) {
	return conv1d(input, weight, bias, stride, padding, padding)
}

// Conv1dPad is Conv1d with left and right zero padding of their own, the
// same as Pad(input, 2, left, right) then Conv1d without padding. The CPU
// kernels read the zeros in place (causal codec convs skip the padded
// copy); other devices pad first.
func Conv1dPad(input, weight, bias *tensor.Tensor, stride, left, right int) (*tensor.Tensor, error) {
	if left < 0 || right < 0 {
		return nil, fmt.Errorf("Conv1dPad: negative padding")
	}
	if input.Device().Kind() != device.KindCPU {
		p, err := Pad(input, 2, left, right)
		if err != nil {
			return nil, err
		}
		return Conv1d(p, weight, bias, stride, 0)
	}
	return conv1d(input, weight, bias, stride, left, right)
}

// conv1d: the CPU kernels take the left padding as "padding" and bound the
// right side by the output length, so asymmetric padding needs no kernel
// change there.
func conv1d(input, weight, bias *tensor.Tensor, stride, padding, padRight int) (*tensor.Tensor, error) {
	if input.Rank() != 3 {
		return nil, fmt.Errorf("Conv1d: input must be (N, Cin, L)")
	}
	if weight.Rank() != 3 {
		return nil, fmt.Errorf("Conv1d: weight must be (Cout, Cin, kL)")
	}
	if !input.Device().SameAs(weight.Device()) || input.DType() != weight.DType() {
		return nil, fmt.Errorf("Conv1d: device/dtype mismatch")
	}
	if stride <= 0 {
		return nil, fmt.Errorf("Conv1d: stride must be positive")
	}
	inDims := input.Shape().Dims()
	wDims := weight.Shape().Dims()
	if inDims[1] != wDims[1] {
		return nil, fmt.Errorf("Conv1d: Cin mismatch")
	}
	N, _, L := inDims[0], inDims[1], inDims[2]
	Cout := wDims[0]
	kL := wDims[2]
	Lout := (L+padding+padRight-kL)/stride + 1
	if Lout <= 0 {
		return nil, fmt.Errorf("Conv1d: output dim non-positive")
	}

	src, err := ensureContig(input)
	if err != nil {
		return nil, err
	}
	wC, err := ensureContig(weight)
	if err != nil {
		return nil, err
	}
	inputs := []*tensor.Tensor{src, wC}
	if bias != nil {
		if bias.Rank() != 1 || bias.Dim(0) != Cout {
			return nil, fmt.Errorf("Conv1d: bias must be (Cout,)")
		}
		bC, err := biasAs(bias, input)
		if err != nil {
			return nil, err
		}
		inputs = append(inputs, bC)
	}
	out, err := tensor.Zeros(input.DType(), []int{N, Cout, Lout}, input.Device())
	if err != nil {
		return nil, err
	}
	k, err := registry.Lookup(registry.Key{Op: "conv1d", Dev: input.Device().Kind(), DType: input.DType()})
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{
		Inputs: inputs,
		Output: out,
		Attrs:  map[string]any{"stride": stride, "padding": padding},
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// UpsampleNearest doubles/triples/etc. the last two spatial dimensions by
// integer factors using nearest-neighbor replication.
//
//	input: (N, C, H, W)  → output (N, C, H*scale[0], W*scale[1])
func UpsampleNearest(input *tensor.Tensor, scale [2]int) (*tensor.Tensor, error) {
	if input.Rank() != 4 {
		return nil, fmt.Errorf("UpsampleNearest: input must be (N, C, H, W)")
	}
	if scale[0] <= 0 || scale[1] <= 0 {
		return nil, fmt.Errorf("UpsampleNearest: scale must be positive")
	}
	src, err := ensureContig(input)
	if err != nil {
		return nil, err
	}
	dims := input.Shape().Dims()
	out, err := tensor.Zeros(input.DType(),
		[]int{dims[0], dims[1], dims[2] * scale[0], dims[3] * scale[1]},
		input.Device())
	if err != nil {
		return nil, err
	}
	k, err := registry.Lookup(registry.Key{Op: "upsample_nearest", Dev: input.Device().Kind(), DType: input.DType()})
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{
		Inputs: []*tensor.Tensor{src},
		Output: out,
		Attrs:  map[string]any{"scale": scale},
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// biasAs is bias contiguous in x's dtype (cast when it differs): the
// conv1d and transposed-convolution kernels read the bias as their input's
// dtype.
func biasAs(bias, x *tensor.Tensor) (*tensor.Tensor, error) {
	if bias.DType() != x.DType() {
		return Cast(bias, x.DType())
	}
	return ensureContig(bias)
}

// Conv2d runs a 2-D convolution.
//
//	input:   (N, Cin, H, W)
//	weight:  (Cout, Cin, kH, kW)
//	bias:    (Cout,) or nil
//	stride:  [sH, sW]
//	padding: [pH, pW]
//
// Returns output of shape (N, Cout, Hout, Wout) where
// `Hout = (H + 2*pH - kH) / sH + 1`.
func Conv2d(input, weight, bias *tensor.Tensor, stride, padding [2]int) (*tensor.Tensor, error) {
	return conv2dDil(input, weight, bias, stride, padding, [2]int{1, 1})
}

// Conv2dDilated is nn.Conv2d with dilation and groups: the kernel taps are
// dilation apart, so Hout = (H + 2*pH - dH*(kH-1) - 1) / sH + 1. The CPU
// WebGPU and CUDA (cuDNN) kernels take the dilation directly; on other
// devices a dilated convolution runs through the CPU (dilation 1 stays on
// the device).
func Conv2dDilated(input, weight, bias *tensor.Tensor, stride, padding, dilation [2]int, groups int) (*tensor.Tensor, error) {
	if dilation[0] <= 0 || dilation[1] <= 0 {
		return nil, fmt.Errorf("Conv2dDilated: dilation must be positive, got %v", dilation)
	}
	conv := func(x, w, b *tensor.Tensor) (*tensor.Tensor, error) {
		return conv2dDil(x, w, b, stride, padding, dilation)
	}
	if k := input.Device().Kind(); dilation != [2]int{1, 1} && k != device.KindCPU && k != device.KindWebGPU && k != device.KindCUDA && k != device.KindMetal {
		conv = func(x, w, b *tensor.Tensor) (*tensor.Tensor, error) {
			host := func(t *tensor.Tensor) (*tensor.Tensor, error) {
				if t == nil {
					return nil, nil
				}
				return t.To(device.CPU())
			}
			xc, err := host(x)
			if err != nil {
				return nil, err
			}
			wc, err := host(w)
			if err != nil {
				return nil, err
			}
			bc, err := host(b)
			if err != nil {
				return nil, err
			}
			y, err := conv2dDil(xc, wc, bc, stride, padding, dilation)
			if err != nil {
				return nil, err
			}
			return y.To(x.Device())
		}
	}
	if groups == 1 {
		return conv(input, weight, bias)
	}
	return conv2dGroups(input, weight, bias, groups, conv)
}

func conv2dDil(input, weight, bias *tensor.Tensor, stride, padding, dilation [2]int) (*tensor.Tensor, error) {
	if input.Rank() != 4 {
		return nil, fmt.Errorf("Conv2d: input must be (N, Cin, H, W); got rank %d", input.Rank())
	}
	if weight.Rank() != 4 {
		return nil, fmt.Errorf("Conv2d: weight must be (Cout, Cin, kH, kW)")
	}
	if !input.Device().SameAs(weight.Device()) {
		return nil, fmt.Errorf("Conv2d: device mismatch input vs weight")
	}
	if input.DType() != weight.DType() {
		return nil, fmt.Errorf("Conv2d: dtype mismatch input vs weight (%v vs %v)", input.DType(), weight.DType())
	}
	// Bias is allowed to stay F32 even when input/weight are BF16 — that's
	// what the BF16 launcher expects (per-channel additive constants
	// benefit from full precision and the tensor is tiny). All other
	// combinations must match.
	if bias != nil && bias.DType() != input.DType() && bias.DType() != dtype.F32 {
		return nil, fmt.Errorf("Conv2d: bias dtype %v not allowed for %v input", bias.DType(), input.DType())
	}
	inDims := input.Shape().Dims()
	wDims := weight.Shape().Dims()
	if inDims[1] != wDims[1] {
		return nil, fmt.Errorf("Conv2d: input Cin=%d != weight Cin=%d", inDims[1], wDims[1])
	}
	N, Cin, H, W := inDims[0], inDims[1], inDims[2], inDims[3]
	Cout := wDims[0]
	kH := wDims[2]
	kW := wDims[3]
	sH, sW := stride[0], stride[1]
	pH, pW := padding[0], padding[1]
	if sH <= 0 || sW <= 0 {
		return nil, fmt.Errorf("Conv2d: stride must be positive")
	}
	Hout := (H+2*pH-dilation[0]*(kH-1)-1)/sH + 1
	Wout := (W+2*pW-dilation[1]*(kW-1)-1)/sW + 1
	if Hout <= 0 || Wout <= 0 {
		return nil, fmt.Errorf("Conv2d: output dims non-positive (H=%d W=%d)", Hout, Wout)
	}
	_ = Cin

	src, err := ensureContig(input)
	if err != nil {
		return nil, err
	}
	wC, err := ensureContig(weight)
	if err != nil {
		return nil, err
	}
	inputs := []*tensor.Tensor{src, wC}
	if bias != nil {
		if bias.Rank() != 1 || bias.Dim(0) != Cout {
			return nil, fmt.Errorf("Conv2d: bias must be (Cout,)")
		}
		bC, err := ensureContig(bias)
		if err != nil {
			return nil, err
		}
		inputs = append(inputs, bC)
	}

	alloc := tensor.Zeros
	if input.Device().Kind() == device.KindCUDA {
		alloc = tensor.Empty // cuDNN writes all of it
	}
	out, err := alloc(input.DType(), []int{N, Cout, Hout, Wout}, input.Device())
	if err != nil {
		return nil, err
	}
	k, err := registry.Lookup(registry.Key{Op: "conv2d", Dev: input.Device().Kind(), DType: input.DType()})
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{
		Inputs: inputs,
		Output: out,
		Attrs:  convAttrs(stride, padding, dilation),
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// convAttrs carries "dilation" only when it is not 1 (the kernels read 1
// when it is absent).
func convAttrs(stride, padding, dilation [2]int) map[string]any {
	a := map[string]any{"stride": stride, "padding": padding}
	if dilation != [2]int{1, 1} {
		a["dilation"] = dilation
	}
	return a
}

// MaxPool2d applies max-pooling over a 2-D window.
//
//	input: (N, C, H, W) → output (N, C, Hout, Wout).
//	Hout = (H + 2*pH - kH) / sH + 1
func MaxPool2d(input *tensor.Tensor, kernel, stride, padding [2]int) (*tensor.Tensor, error) {
	return pool2dDispatch("maxpool2d", input, kernel, stride, padding)
}

// AvgPool2d applies average-pooling over a 2-D window (average is over the
// elements that land inside the unpadded region).
func AvgPool2d(input *tensor.Tensor, kernel, stride, padding [2]int) (*tensor.Tensor, error) {
	return pool2dDispatch("avgpool2d", input, kernel, stride, padding)
}

func pool2dDispatch(op string, input *tensor.Tensor, kernel, stride, padding [2]int) (*tensor.Tensor, error) {
	if input.Rank() != 4 {
		return nil, fmt.Errorf("%s: input must be (N, C, H, W); got rank %d", op, input.Rank())
	}
	inDims := input.Shape().Dims()
	N, C, H, W := inDims[0], inDims[1], inDims[2], inDims[3]
	kH, kW := kernel[0], kernel[1]
	sH, sW := stride[0], stride[1]
	pH, pW := padding[0], padding[1]
	if sH <= 0 || sW <= 0 || kH <= 0 || kW <= 0 {
		return nil, fmt.Errorf("%s: stride/kernel must be positive", op)
	}
	Hout := (H+2*pH-kH)/sH + 1
	Wout := (W+2*pW-kW)/sW + 1
	if Hout <= 0 || Wout <= 0 {
		return nil, fmt.Errorf("%s: output dims non-positive", op)
	}

	src, err := ensureContig(input)
	if err != nil {
		return nil, err
	}
	out, err := tensor.Zeros(input.DType(), []int{N, C, Hout, Wout}, input.Device())
	if err != nil {
		return nil, err
	}
	k, err := registry.Lookup(registry.Key{Op: op, Dev: input.Device().Kind(), DType: input.DType()})
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{
		Inputs: []*tensor.Tensor{src},
		Output: out,
		Attrs:  map[string]any{"kernel": kernel, "stride": stride, "padding": padding},
	}); err != nil {
		return nil, err
	}
	return out, nil
}

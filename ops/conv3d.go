package ops

import (
	"errors"
	"fmt"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Conv3d runs a 3-D convolution (cross-correlation, PyTorch semantics).
//
//	input:   (N, Cin, D, H, W)
//	weight:  (Cout, Cin, kD, kH, kW)
//	bias:    (Cout,) or nil
//	stride:  [sD, sH, sW]
//	padding: [pD, pH, pW]
//
// Returns (N, Cout, Dout, Hout, Wout) with Dout = (D + 2*pD - kD)/sD + 1 etc.
func Conv3d(input, weight, bias *tensor.Tensor, stride, padding [3]int) (*tensor.Tensor, error) {
	return conv3dOp("conv3d", input, weight, bias, stride, padding, ConvFusion{})
}

// Conv3dFused is Conv3d over the input with the fusion's CausalPad zero
// frames in front, followed by its activation ("", "relu", "leaky" or
// "silu") and residual (the output's shape): one kernel on CUDA (F32,
// Light's convolution kernel; cuDNN's and one epilogue kernel when there is
// no causal pad; BF16 / F16 on 8.0 and newer, Light's tensor-core kernel),
// else Pad, Conv3d, the activation and Add, with the same result up to
// 16-bit rounding (the fused kernel rounds once). Upsample, ReflectPad,
// PadEnd, Shuffle and PReLU are not taken; OutF32 is.
func Conv3dFused(input, weight, bias *tensor.Tensor, stride, padding [3]int, f ConvFusion) (*tensor.Tensor, error) {
	switch f.Act {
	case "", "relu", "leaky", "silu":
	default:
		return nil, fmt.Errorf("Conv3dFused: activation %q not supported", f.Act)
	}
	if f.Upsample > 1 || f.ReflectPad > 0 || f.Shuffle > 1 || f.PadEnd != [2]int{} {
		return nil, fmt.Errorf("Conv3dFused: upsample, reflection pad, end pad and shuffle are 2-D only")
	}
	if f.CausalPad < 0 {
		return nil, fmt.Errorf("Conv3dFused: negative causal pad")
	}
	y, err := conv3dOp("conv3d_fused", input, weight, bias, stride, padding, f)
	if err == nil || !errors.Is(err, registry.ErrUnsupported) && !errors.Is(err, registry.ErrKernelNotFound) {
		return y, err
	}
	if f.CausalPad > 0 {
		// The pad as an op, before the kernel is tried again without it
		// (16-bit: zero frames by concatenation; not every device pads
		// 16-bit tensors).
		var x *tensor.Tensor
		if input.DType() == dtype.F32 {
			x, err = Pad(input, 2, f.CausalPad, 0)
		} else {
			sh := input.Shape().Dims()
			sh[2] = f.CausalPad
			var z *tensor.Tensor
			if z, err = tensor.Zeros(input.DType(), sh, input.Device()); err == nil {
				x, err = Concat([]*tensor.Tensor{z, input}, 2)
			}
		}
		if err != nil {
			return nil, err
		}
		f.CausalPad = 0
		return Conv3dFused(x, weight, bias, stride, padding, f)
	}
	if f.outDType(input.DType()) != input.DType() {
		y, err = convBiasF32(func(b *tensor.Tensor) (*tensor.Tensor, error) { return Conv3d(input, weight, b, stride, padding) }, bias, 5)
	} else {
		y, err = Conv3d(input, weight, bias, stride, padding)
	}
	if err != nil {
		return nil, err
	}
	switch f.Act {
	case "relu":
		y, err = Relu(y)
	case "leaky":
		y, err = LeakyReLU(y, f.Alpha)
	case "silu":
		y, err = SiLU(y)
	}
	if err != nil || f.Residual == nil {
		return y, err
	}
	return Add(y, f.Residual)
}

func conv3dOp(op string, input, weight, bias *tensor.Tensor, stride, padding [3]int, f ConvFusion) (*tensor.Tensor, error) {
	if input.Rank() != 5 {
		return nil, fmt.Errorf("Conv3d: input must be (N, Cin, D, H, W); got rank %d", input.Rank())
	}
	if weight.Rank() != 5 {
		return nil, fmt.Errorf("Conv3d: weight must be (Cout, Cin, kD, kH, kW); got rank %d", weight.Rank())
	}
	if !input.Device().SameAs(weight.Device()) {
		return nil, fmt.Errorf("Conv3d: device mismatch input vs weight")
	}
	if input.DType() != weight.DType() {
		return nil, fmt.Errorf("Conv3d: dtype mismatch input vs weight (%v vs %v)", input.DType(), weight.DType())
	}
	inDims := input.Shape().Dims()
	wDims := weight.Shape().Dims()
	if inDims[1] != wDims[1] {
		return nil, fmt.Errorf("Conv3d: input Cin=%d != weight Cin=%d", inDims[1], wDims[1])
	}
	for i := range 3 {
		if stride[i] <= 0 {
			return nil, fmt.Errorf("Conv3d: stride must be positive")
		}
		if padding[i] < 0 {
			return nil, fmt.Errorf("Conv3d: padding must be >= 0")
		}
	}
	N, Cout := inDims[0], wDims[0]
	outSp := [3]int{}
	for i := range 3 {
		front := 0
		if i == 0 {
			front = f.CausalPad
		}
		outSp[i] = (inDims[2+i]+front+2*padding[i]-wDims[2+i])/stride[i] + 1
		if outSp[i] <= 0 {
			return nil, fmt.Errorf("Conv3d: output spatial dim %d non-positive", i)
		}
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
	odt := f.outDType(input.DType())
	if bias != nil {
		if bias.Rank() != 1 || bias.Dim(0) != Cout {
			return nil, fmt.Errorf("Conv3d: bias must be (Cout,)")
		}
		if !bias.Device().SameAs(input.Device()) || bias.DType() != odt {
			return nil, fmt.Errorf("Conv3d: bias device/dtype mismatch")
		}
		bC, err := ensureContig(bias)
		if err != nil {
			return nil, err
		}
		inputs = append(inputs, bC)
	}
	outDims := []int{N, Cout, outSp[0], outSp[1], outSp[2]}
	attrs := map[string]any{"stride": stride, "padding": padding}
	if op == "conv3d_fused" {
		var bC, rC *tensor.Tensor
		if bias != nil {
			bC = inputs[2]
		}
		if r := f.Residual; r != nil {
			if !slices.Equal(r.Shape().Dims(), outDims) || r.DType() != odt || !r.Device().SameAs(input.Device()) {
				return nil, fmt.Errorf("Conv3dFused: residual %v, want %v", r.Shape(), outDims)
			}
			if rC, err = ensureContig(r); err != nil {
				return nil, err
			}
		}
		inputs = []*tensor.Tensor{src, wC, bC, rC}
		attrs["act"], attrs["alpha"], attrs["causal_pad"] = f.Act, f.Alpha, f.CausalPad
	}
	k, err := registry.Lookup(registry.Key{Op: op, Dev: input.Device().Kind(), DType: input.DType()})
	if err != nil {
		return nil, err
	}
	alloc := tensor.Zeros
	if input.Device().Kind() == device.KindCUDA {
		alloc = tensor.Empty // cuDNN and Light's kernels write all of it
	}
	out, err := alloc(odt, outDims, input.Device())
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{Inputs: inputs, Output: out, Attrs: attrs}); err != nil {
		return nil, err
	}
	return out, nil
}

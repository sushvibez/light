//go:build darwin && arm64 && !nometal

package metal

import (
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

func init() {
	registry.Register(key("conv2d", dtype.F32), conv2dF32)
}

// conv2dF32: ops.Conv2d / Conv2dDilated with groups 1 — input (N, Cin, H, W),
// weight (Cout, Cin, KH, KW), optional bias (Cout), Attrs "stride",
// "padding" and optionally "dilation" ([2]int). Implicit GEMM (conv.metal).
func conv2dF32(ctx *registry.Context) error {
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	var bias *tensor.Tensor
	if len(ctx.Inputs) > 2 {
		bias = ctx.Inputs[2]
	}
	if in.DType() != dtype.F32 || w.DType() != dtype.F32 || (bias != nil && bias.DType() != dtype.F32) ||
		in.Rank() != 4 || w.Rank() != 4 || w.Dim(1) != in.Dim(1) {
		return onCPU("conv2d", ctx)
	}
	stride, _ := ctx.Attrs["stride"].([2]int)
	pad, _ := ctx.Attrs["padding"].([2]int)
	dil := [2]int{1, 1}
	if v, ok := ctx.Attrs["dilation"].([2]int); ok {
		dil = v
	}
	ins := []*tensor.Tensor{in, w}
	if bias != nil {
		ins = append(ins, bias)
	}
	ts, err := contigAll(ins...)
	if err != nil {
		return err
	}
	in, w = ts[0], ts[1]
	N, Cin, H, W := in.Dim(0), in.Dim(1), in.Dim(2), in.Dim(3)
	Cout, KH, KW := w.Dim(0), w.Dim(2), w.Dim(3)
	OH, OW := out.Dim(2), out.Dim(3)
	M := N * OH * OW
	if M == 0 || Cout == 0 {
		return nil
	}
	if err := checkU32("conv2d", N*Cin*H*W, Cout*Cin*KH*KW, N*Cout*OH*OW); err != nil {
		return err
	}
	biasArg, hasBias := arg(in), uint32(0) // a dummy binding without bias
	if bias != nil {
		biasArg, hasBias = arg(ts[2]), 1
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return d.Run("conv", source("conv"), "conv2d",
		[]metaldev.Arg{arg(in), arg(w), biasArg, arg(out), words(
			uint32(N), uint32(Cin), uint32(H), uint32(W),
			uint32(Cout), uint32(KH), uint32(KW), uint32(OH),
			uint32(OW), uint32(stride[0]), uint32(stride[1]), uint32(pad[0]),
			uint32(pad[1]), uint32(dil[0]), uint32(dil[1]), hasBias)},
		[3]int{ceilDiv(M, tile), ceilDiv(Cout, tile), 1}, [3]int{tile, tile, 1})
}

func init() {
	registry.Register(key("conv1d", dtype.F32), conv1dF32)
	registry.Register(key("conv3d", dtype.F32), conv3dF32)
	registry.Register(key("causal_conv1d_depthwise", dtype.F32), causalConv1dF32)
	registry.Register(key("gated_delta_rule", dtype.F32), gatedDeltaF32)
}

// convArgs makes input, weight and the optional bias contiguous F32; with
// no bias the input is bound in its place (hasBias 0). ok is false for
// other dtypes.
func convArgs(ins []*tensor.Tensor) (in, w, bias *tensor.Tensor, hasBias uint32, ok bool, err error) {
	if ins[0].DType() != dtype.F32 || ins[1].DType() != dtype.F32 {
		return nil, nil, nil, 0, false, nil
	}
	var b *tensor.Tensor
	if len(ins) > 2 && ins[2] != nil {
		if ins[2].DType() != dtype.F32 {
			return nil, nil, nil, 0, false, nil
		}
		b = ins[2]
	}
	ts := []*tensor.Tensor{ins[0], ins[1]}
	if b != nil {
		ts = append(ts, b)
	}
	if ts, err = contigAll(ts...); err != nil {
		return nil, nil, nil, 0, false, err
	}
	in, w, bias = ts[0], ts[1], ts[0]
	if b != nil {
		bias, hasBias = ts[2], 1
	}
	return in, w, bias, hasBias, true, nil
}

// conv1dF32: ops.Conv1d — input (N, Cin, L), weight (Cout, Cin, kL),
// optional bias, Attrs "stride" and "padding" (int). Direct, one thread
// per output.
func conv1dF32(ctx *registry.Context) error {
	in, w, bias, hasBias, ok, err := convArgs(ctx.Inputs)
	if err != nil {
		return err
	}
	if !ok || in.Rank() != 3 || w.Rank() != 3 {
		return onCPU("conv1d", ctx)
	}
	out := ctx.Output
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	if err := checkU32("conv1d", n, in.NumElements(), w.NumElements()); err != nil {
		return err
	}
	stride, _ := ctx.Attrs["stride"].(int)
	padding, _ := ctx.Attrs["padding"].(int)
	d, err := dev()
	if err != nil {
		return err
	}
	return run1D(d, "convnd", "conv1d", []metaldev.Arg{arg(in), arg(w), arg(bias), arg(out), words(
		uint32(n), uint32(in.Dim(1)), uint32(in.Dim(2)), uint32(w.Dim(0)),
		uint32(w.Dim(2)), uint32(stride), uint32(padding), uint32(out.Dim(2)),
		hasBias, 0, 0, 0)}, n)
}

// conv3dF32: ops.Conv3d — input (N, Cin, D, H, W), weight (Cout, Cin, kD,
// kH, kW), optional bias, Attrs "stride" and "padding" ([3]int). Direct,
// one thread per output.
func conv3dF32(ctx *registry.Context) error {
	in, w, bias, hasBias, ok, err := convArgs(ctx.Inputs)
	if err != nil {
		return err
	}
	if !ok || in.Rank() != 5 || w.Rank() != 5 || w.Dim(1) != in.Dim(1) {
		return onCPU("conv3d", ctx)
	}
	out := ctx.Output
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	if err := checkU32("conv3d", n, in.NumElements(), w.NumElements()); err != nil {
		return err
	}
	stride, _ := ctx.Attrs["stride"].([3]int)
	pad, _ := ctx.Attrs["padding"].([3]int)
	iD, wD, oD := in.Shape().Dims(), w.Shape().Dims(), out.Shape().Dims()
	d, err := dev()
	if err != nil {
		return err
	}
	u := func(v int) uint32 { return uint32(v) }
	return run1D(d, "convnd", "conv3d", []metaldev.Arg{arg(in), arg(w), arg(bias), arg(out), words(
		u(iD[0]), u(iD[1]), u(wD[0]), u(iD[2]),
		u(iD[3]), u(iD[4]), u(wD[2]), u(wD[3]),
		u(wD[4]), u(stride[0]), u(stride[1]), u(stride[2]),
		u(pad[0]), u(pad[1]), u(pad[2]), u(oD[2]),
		u(oD[3]), u(oD[4]), hasBias, u(n))}, n)
}

// causalConv1dF32: ops.CausalConv1dDepthwise.
//
//	Inputs: x (B,C,T), w (C,K), state (B,C,K-1), new state (B,C,K-1) written
//	Output: (B,C,T)
func causalConv1dF32(ctx *registry.Context) error {
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2])
	if err != nil {
		return err
	}
	x, w, st, nst := ts[0], ts[1], ts[2], ctx.Inputs[3]
	B, C, T, K := x.Dim(0), x.Dim(1), x.Dim(2), w.Dim(1)
	if K < 2 || !nst.IsContiguous() || !ctx.Output.IsContiguous() {
		return onCPU("causal_conv1d_depthwise", ctx)
	}
	if err := checkU32("causal_conv1d_depthwise", B*C*T, B*C*K); err != nil {
		return err
	}
	silu := uint32(0)
	if v, _ := ctx.Attrs["silu"].(bool); v {
		silu = 1
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return run1D(d, "convnd", "causal_conv1d", []metaldev.Arg{arg(x), arg(w), arg(st), arg(nst), arg(ctx.Output),
		words(uint32(B*C), uint32(C), uint32(T), uint32(K), silu, 0, 0, 0)}, B*C)
}

// gatedDeltaF32: ops.GatedDeltaRule, always the recurrent form (the chunked
// form computes the same function), for head dims up to 128.
//
//	Inputs: q, k (B,T,H,dk), v (B,T,H,dv), g, beta (B,T,H), state, final (B,H,dk,dv)
//	Output: (B,T,H,dv)
func gatedDeltaF32(ctx *registry.Context) error {
	q, v := ctx.Inputs[0], ctx.Inputs[2]
	B, T, H, dk, dv := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3), v.Dim(3)
	if dk > 128 || dv > 128 || !ctx.Inputs[6].IsContiguous() || !ctx.Output.IsContiguous() {
		return onCPU("gated_delta_rule", ctx)
	}
	ts, err := contigAll(ctx.Inputs[:6]...)
	if err != nil {
		return err
	}
	if err := checkU32("gated_delta_rule", B*T*H*max(dk, dv), B*H*dk*dv); err != nil {
		return err
	}
	l2 := uint32(0)
	if v, _ := ctx.Attrs["l2norm"].(bool); v {
		l2 = 1
	}
	d, err := dev()
	if err != nil {
		return err
	}
	if B*H == 0 {
		return nil
	}
	args := make([]metaldev.Arg, 0, 9)
	for _, t := range ts {
		args = append(args, arg(t))
	}
	args = append(args, arg(ctx.Inputs[6]), arg(ctx.Output), words(uint32(T), uint32(H), uint32(dk), uint32(dv), l2, 0, 0, 0))
	return d.Run("delta", source("delta"), "gated_delta", args, [3]int{B * H, 1, 1}, [3]int{128, 1, 1})
}

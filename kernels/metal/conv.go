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

//go:build darwin && arm64 && !nometal

package metal

import (
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// BF16 / F16 conv1d, conv2d (conv16b.metal) and GroupNorm (gnorm16.metal):
// f32 arithmetic over the widened values, each output rounded once. The
// CPU has no 16-bit kernel for these; the contract is the F32 op on the
// widened inputs, rounded (CUDA's Light kernels compute the same).

func init() {
	for _, dt := range halfTypes {
		registry.Register(key("conv1d", dt), conv1d16)
		registry.Register(key("conv2d", dt), conv2d16)
		registry.Register(key("groupnorm", dt), groupnorm16)
	}
}

// conv16Args makes input, weight and the optional bias contiguous; the
// input and weight must share a 16-bit dtype, the bias may be that dtype
// or (f32Bias) F32. With no bias the input is bound in its place.
func conv16Args(ins []*tensor.Tensor, f32Bias bool) (in, w, bias *tensor.Tensor, hasBias, c, bc uint32, ok bool, err error) {
	x, wt := ins[0], ins[1]
	c, ok = dcode(x.DType())
	if !ok || c == 0 || wt.DType() != x.DType() {
		return nil, nil, nil, 0, 0, 0, false, nil
	}
	ts := []*tensor.Tensor{x, wt}
	bc = c
	if len(ins) > 2 && ins[2] != nil {
		b := ins[2]
		switch {
		case b.DType() == x.DType():
		case f32Bias && b.DType() == dtype.F32:
			bc = 0
		default:
			return nil, nil, nil, 0, 0, 0, false, nil
		}
		ts = append(ts, b)
	}
	if ts, err = contigAll(ts...); err != nil {
		return nil, nil, nil, 0, 0, 0, false, err
	}
	in, w, bias = ts[0], ts[1], ts[0]
	if len(ts) > 2 {
		bias, hasBias = ts[2], 1
	}
	return in, w, bias, hasBias, c, bc, true, nil
}

// conv1d16: ops.Conv1d on BF16 / F16 (the bias already in the input's
// dtype), Attrs "stride" and "padding" (int).
func conv1d16(ctx *registry.Context) error {
	in, w, bias, hasBias, c, bc, ok, err := conv16Args(ctx.Inputs, false)
	if err != nil {
		return err
	}
	out := ctx.Output
	if !ok || in.Rank() != 3 || w.Rank() != 3 || w.Dim(1) != in.Dim(1) || out.DType() != in.DType() || !out.IsContiguous() {
		return onCPU("conv1d", ctx)
	}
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
	return run1D(d, "conv16b", "conv1dx", []metaldev.Arg{arg(in), arg(w), arg(bias), arg(out), words(
		uint32(n), uint32(in.Dim(1)), uint32(in.Dim(2)), uint32(w.Dim(0)),
		uint32(w.Dim(2)), uint32(stride), uint32(padding), uint32(out.Dim(2)),
		hasBias, c, bc, 0)}, n)
}

// conv2d16: ops.Conv2d / Conv2dDilated on BF16 / F16 with groups 1; the
// bias in the input's dtype or F32 (added to the f32 sums before the one
// rounding). Attrs "stride", "padding", optional "dilation" ([2]int).
func conv2d16(ctx *registry.Context) error {
	in, w, bias, hasBias, c, bc, ok, err := conv16Args(ctx.Inputs, true)
	if err != nil {
		return err
	}
	out := ctx.Output
	if !ok || in.Rank() != 4 || w.Rank() != 4 || w.Dim(1) != in.Dim(1) || out.DType() != in.DType() || !out.IsContiguous() {
		return onCPU("conv2d", ctx)
	}
	stride, _ := ctx.Attrs["stride"].([2]int)
	pad, _ := ctx.Attrs["padding"].([2]int)
	dil := [2]int{1, 1}
	if v, ok := ctx.Attrs["dilation"].([2]int); ok {
		dil = v
	}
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
	d, err := dev()
	if err != nil {
		return err
	}
	return d.Run("conv16b", source("conv16b"), "conv2dx",
		[]metaldev.Arg{arg(in), arg(w), arg(bias), arg(out), words(
			uint32(N), uint32(Cin), uint32(H), uint32(W),
			uint32(Cout), uint32(KH), uint32(KW), uint32(OH),
			uint32(OW), uint32(stride[0]), uint32(stride[1]), uint32(pad[0]),
			uint32(pad[1]), uint32(dil[0]), uint32(dil[1]), hasBias,
			c, bc, 0, 0)},
		[3]int{ceilDiv(M, tile), ceilDiv(Cout, tile), 1}, [3]int{tile, tile, 1})
}

// groupnorm16: ops.GroupNorm on BF16 / F16 x, gamma and beta (one dtype,
// as ops.GroupNorm requires), Attrs "groups" and "eps".
func groupnorm16(ctx *registry.Context) error {
	G, _ := ctx.Attrs["groups"].(int)
	eps, _ := ctx.Attrs["eps"].(float64)
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2])
	if err != nil {
		return err
	}
	x, g, b, out := ts[0], ts[1], ts[2], ctx.Output
	c, ok := dcode(x.DType())
	if !ok || c == 0 || !same(x.DType(), g, b, out) || !out.IsContiguous() || x.Rank() != 4 || G <= 0 || x.Dim(1)%G != 0 {
		return onCPU("groupnorm", ctx)
	}
	N, C, HW := x.Dim(0), x.Dim(1), x.Dim(2)*x.Dim(3)
	if N*C*HW == 0 {
		return nil
	}
	M := (C / G) * HW
	if err := checkU32("groupnorm", M, N*G, N*C*HW); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return runRows(d, "gnorm16", "groupnorm16", []metaldev.Arg{arg(x), arg(g), arg(b), arg(out),
		words(uint32(M), uint32(N*G), f32w(float32(eps)), uint32(HW), uint32(G), c, 0, 0)}, N*G)
}

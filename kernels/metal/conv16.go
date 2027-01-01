//go:build darwin && arm64 && !nometal

package metal

import (
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

func init() {
	for _, dt := range halfTypes {
		registry.Register(key("conv3d", dt), conv3d16)
	}
}

// conv3d16: ops.Conv3d on BF16 / F16 input, weight and optional bias (all
// one dtype), conv16.metal's direct kernel: F32 accumulation, each output
// rounded once, as the CPU's conv3dHalf.
func conv3d16(ctx *registry.Context) error {
	x, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	c, ok := dcode(x.DType())
	var b *tensor.Tensor
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
		b = ctx.Inputs[2]
		ok = ok && b.DType() == x.DType()
	}
	if !ok || c == 0 || w.DType() != x.DType() || out.DType() != x.DType() || !out.IsContiguous() ||
		x.Rank() != 5 || w.Rank() != 5 || w.Dim(1) != x.Dim(1) {
		return onCPU("conv3d", ctx)
	}
	ts := []*tensor.Tensor{x, w}
	if b != nil {
		ts = append(ts, b)
	}
	ts, err := contigAll(ts...)
	if err != nil {
		return err
	}
	in, wt, bias, hasBias := ts[0], ts[1], ts[0], uint32(0)
	if b != nil {
		bias, hasBias = ts[2], 1
	}
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	if err := checkU32("conv3d", n, in.NumElements(), wt.NumElements()); err != nil {
		return err
	}
	stride, _ := ctx.Attrs["stride"].([3]int)
	pad, _ := ctx.Attrs["padding"].([3]int)
	iD, wD, oD := in.Shape().Dims(), wt.Shape().Dims(), out.Shape().Dims()
	d, err := dev()
	if err != nil {
		return err
	}
	u := func(v int) uint32 { return uint32(v) }
	return run1D(d, "conv16", "conv3dx", []metaldev.Arg{arg(in), arg(wt), arg(bias), arg(out), words(
		u(iD[0]), u(iD[1]), u(wD[0]), u(iD[2]),
		u(iD[3]), u(iD[4]), u(wD[2]), u(wD[3]),
		u(wD[4]), u(stride[0]), u(stride[1]), u(stride[2]),
		u(pad[0]), u(pad[1]), u(pad[2]), u(oD[2]),
		u(oD[3]), u(oD[4]), hasBias, u(n),
		c, 0, 0, 0)}, n)
}

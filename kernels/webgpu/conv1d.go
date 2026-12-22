//go:build !nowebgpu

package webgpu

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/tensor"
)

func init() {
	registry.Register(registry.Key{Op: "conv1d", Dev: device.KindWebGPU, DType: dtype.F32}, conv1dF32)
	registry.Register(registry.Key{Op: "conv_transpose2d", Dev: device.KindWebGPU, DType: dtype.F32}, convTranspose2dF32)
}

// convInputs makes input, weight and the optional bias contiguous; with no
// bias the input is bound in its place (hasBias 0).
func convInputs(op string, ins []*tensor.Tensor) (in, w, bias *tensor.Tensor, hasBias uint32, err error) {
	if in, err = contig(ins[0]); err != nil {
		return
	}
	if w, err = contig(ins[1]); err != nil {
		return
	}
	bias = in
	if len(ins) > 2 && ins[2] != nil {
		if ins[2].DType() != dtype.F32 {
			err = fmt.Errorf("webgpu %s: bias must be F32", op)
			return
		}
		if bias, err = contig(ins[2]); err != nil {
			return
		}
		hasBias = 1
	}
	return
}

// conv1dF32: ops.Conv1d, one thread per output (n, co, o).
//
//	input (N, Cin, L), weight (Cout, Cin, kL), bias (Cout,) or nil
//	params: [N·Cout·Lout, Cin, L, Cout], [kL, stride, padding, Lout], [hasBias, 0, 0, 0]
func conv1dF32(ctx *registry.Context) error {
	in, w, bias, hasBias, err := convInputs("conv1d", ctx.Inputs)
	if err != nil {
		return err
	}
	out := ctx.Output
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	params, err := d.Uniform(uint32(n), uint32(in.Dim(1)), uint32(in.Dim(2)), uint32(w.Dim(0)),
		uint32(w.Dim(2)), uint32(ctx.Attrs["stride"].(int)), uint32(ctx.Attrs["padding"].(int)), uint32(out.Dim(2)),
		hasBias, 0, 0, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "conv1d", []wgpudev.Binding{rd(raw(in)), rd(raw(w)), rd(raw(bias)), rw(raw(out)), uni(params)}, n)
}

// convTranspose2dF32: ops.ConvTranspose2d, one thread per output pixel
// gathering every (input pixel, tap) pair that lands on it, as the CPU does.
//
//	input (N, Cin, H, W), weight (Cin, Cout/g, kH, kW), bias (Cout,) or nil
func convTranspose2dF32(ctx *registry.Context) error {
	in, w, bias, hasBias, err := convInputs("conv_transpose2d", ctx.Inputs)
	if err != nil {
		return err
	}
	out := ctx.Output
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	stride := ctx.Attrs["stride"].([2]int)
	pad := ctx.Attrs["padding"].([2]int)
	dil := ctx.Attrs["dilation"].([2]int)
	groups := ctx.Attrs["groups"].(int)
	if !naiveConv {
		var b *tensor.Tensor
		if hasBias == 1 {
			b = bias
		}
		if ok, err := convTransposeTiled(in, w, b, out, stride, pad, dil, groups); ok || err != nil {
			return err
		}
	}
	d, err := dev()
	if err != nil {
		return err
	}
	u := func(v int) uint32 { return uint32(v) }
	params, err := d.Uniform(
		u(n), u(in.Dim(1)), u(in.Dim(2)), u(in.Dim(3)),
		u(w.Dim(1)), u(w.Dim(2)), u(w.Dim(3)), u(out.Dim(1)),
		u(out.Dim(2)), u(out.Dim(3)), u(stride[0]), u(stride[1]),
		u(pad[0]), u(pad[1]), u(dil[0]), u(dil[1]),
		u(in.Dim(1)/groups), hasBias, 0, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "conv_transpose2d", []wgpudev.Binding{rd(raw(in)), rd(raw(w)), rd(raw(bias)), rw(raw(out)), uni(params)}, n)
}

//go:build !nowebgpu

package webgpu

import (
	"fmt"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/tensor"
)

func init() {
	registry.Register(registry.Key{Op: "conv2d", Dev: device.KindWebGPU, DType: dtype.F32}, conv2dF32)
	registry.Register(registry.Key{Op: "conv2d_fused", Dev: device.KindWebGPU, DType: dtype.F32}, conv2dFusedF32)
	registry.Register(registry.Key{Op: "maxpool2d", Dev: device.KindWebGPU, DType: dtype.F32}, pool2dLauncher(0))
	registry.Register(registry.Key{Op: "avgpool2d", Dev: device.KindWebGPU, DType: dtype.F32}, pool2dLauncher(1))
	registry.Register(registry.Key{Op: "adaptive_avgpool2d", Dev: device.KindWebGPU, DType: dtype.F32}, adaptiveAvgPool2dF32)
	registry.Register(registry.Key{Op: "batchnorm_eval", Dev: device.KindWebGPU, DType: dtype.F32}, batchnormEvalF32)
}

func conv2dF32(ctx *registry.Context) error {
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	stride := ctx.Attrs["stride"].([2]int)
	pad := ctx.Attrs["padding"].([2]int)
	if in.DType() != dtype.F32 || w.DType() != dtype.F32 {
		return fmt.Errorf("webgpu conv2d: F32 only (in=%v w=%v)", in.DType(), w.DType())
	}
	dil := [2]int{1, 1}
	if v, ok := ctx.Attrs["dilation"].([2]int); ok {
		dil = v
	}
	if !naiveConv {
		var bias *tensor.Tensor
		if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
			bias = ctx.Inputs[2]
		}
		k := tileCfg{KH: w.Dim(2), KW: w.Dim(3), SH: stride[0], SW: stride[1], DH: dil[0], DW: dil[1]}
		ok, err := runTiled(k, in, w, out, pad, out.Dim(2), out.Dim(3),
			tileEpilogue{bias: bias, r: 1, oh: out.Dim(2), ow: out.Dim(3)})
		if ok || err != nil {
			return err
		}
	}
	d, err := dev()
	if err != nil {
		return err
	}
	inD, wD, outD := in.Shape().Dims(), w.Shape().Dims(), out.Shape().Dims()
	biasBuf := raw(in) // dummy binding when there is no bias
	hasBias := uint32(0)
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
		if ctx.Inputs[2].DType() != dtype.F32 {
			return fmt.Errorf("webgpu conv2d: bias must be F32")
		}
		biasBuf = raw(ctx.Inputs[2])
		hasBias = 1
	}
	p0, err := d.Uniform(uint32(inD[0]), uint32(inD[1]), uint32(wD[0]), uint32(inD[2]))
	if err != nil {
		return err
	}
	defer p0.Release()
	p1, err := d.Uniform(uint32(inD[3]), uint32(wD[2]), uint32(wD[3]), uint32(stride[0]))
	if err != nil {
		return err
	}
	defer p1.Release()
	p2, err := d.Uniform(uint32(stride[1]), uint32(pad[0]), uint32(pad[1]), uint32(outD[2]))
	if err != nil {
		return err
	}
	defer p2.Release()
	p3, err := d.Uniform(uint32(outD[3]), hasBias, uint32(dil[0]), uint32(dil[1]))
	if err != nil {
		return err
	}
	defer p3.Release()
	n := out.NumElements()
	return run1D(d, "conv2d", []wgpudev.Binding{
		rd(raw(in)), rd(raw(w)), rd(biasBuf), rw(raw(out)), uni(p0), uni(p1), uni(p2), uni(p3),
	}, n)
}

// naiveConv (LIGHT_CONV_NAIVE=1) keeps conv2d and conv_transpose2d on the
// one-thread-per-output kernels: for A/B timing and debugging.
var naiveConv = os.Getenv("LIGHT_CONV_NAIVE") != ""

// conv2dFusedF32 is ops.Conv2dFused: a conv with its activation and pixel
// shuffle in the tiled kernel's epilogue. Inputs: x, w, bias or nil, PReLU
// slopes or nil; attrs as conv2d plus "act" (relu, prelu, leaky or ""),
// "alpha" (float64) and "shuffle" (int). ErrUnsupported when the tiled
// kernel does not take the shape.
func conv2dFusedF32(ctx *registry.Context) error {
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	if in.DType() != dtype.F32 || w.DType() != dtype.F32 || naiveConv {
		return registry.ErrUnsupported
	}
	if pe, _ := ctx.Attrs["pad_end"].([2]int); pe != [2]int{} {
		return registry.ErrUnsupported // ops pads, then calls again without
	}
	stride := ctx.Attrs["stride"].([2]int)
	pad := ctx.Attrs["padding"].([2]int)
	dil := [2]int{1, 1}
	if v, ok := ctx.Attrs["dilation"].([2]int); ok {
		dil = v
	}
	ep := tileEpilogue{r: 1, bias: ctx.Inputs[2]}
	if v, ok := ctx.Attrs["shuffle"].(int); ok && v > 1 {
		ep.r = v
	}
	switch act, _ := ctx.Attrs["act"].(string); act {
	case "":
	case "relu":
		ep.act = 1
	case "prelu":
		ep.act, ep.slope = 2, ctx.Inputs[3]
	case "leaky":
		a, _ := ctx.Attrs["alpha"].(float64)
		ep.act, ep.alpha = 3, float32(a)
	case "silu":
		return registry.ErrUnsupported
	default:
		return fmt.Errorf("webgpu conv2d_fused: unknown activation %q", act)
	}
	if len(ctx.Inputs) > 4 {
		ep.resid = ctx.Inputs[4]
	}
	ep.up, _ = ctx.Attrs["upsample"].(int)
	ep.rp, _ = ctx.Attrs["reflect_pad"].(int)
	ep.oh, ep.ow = out.Dim(2), out.Dim(3)
	k := tileCfg{KH: w.Dim(2), KW: w.Dim(3), SH: stride[0], SW: stride[1], DH: dil[0], DW: dil[1]}
	ok, err := runTiled(k, in, w, out, pad, out.Dim(2)/ep.r, out.Dim(3)/ep.r, ep)
	if !ok && err == nil {
		return registry.ErrUnsupported
	}
	return err
}

func pool2dLauncher(mode uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		in, out := ctx.Inputs[0], ctx.Output
		k := ctx.Attrs["kernel"].([2]int)
		s := ctx.Attrs["stride"].([2]int)
		p := ctx.Attrs["padding"].([2]int)
		d, err := dev()
		if err != nil {
			return err
		}
		inD, outD := in.Shape().Dims(), out.Shape().Dims()
		p0, err := d.Uniform(uint32(inD[0]), uint32(inD[1]), uint32(inD[2]), uint32(inD[3]))
		if err != nil {
			return err
		}
		defer p0.Release()
		p1, err := d.Uniform(uint32(outD[2]), uint32(outD[3]), uint32(k[0]), uint32(k[1]))
		if err != nil {
			return err
		}
		defer p1.Release()
		p2, err := d.Uniform(uint32(s[0]), uint32(s[1]), uint32(p[0]), uint32(p[1]))
		if err != nil {
			return err
		}
		defer p2.Release()
		p3, err := d.Uniform(mode, 0, 0, 0)
		if err != nil {
			return err
		}
		defer p3.Release()
		return run1D(d, "pool2d", []wgpudev.Binding{rd(raw(in)), rw(raw(out)), uni(p0), uni(p1), uni(p2), uni(p3)}, out.NumElements())
	}
}

func adaptiveAvgPool2dF32(ctx *registry.Context) error {
	in, out := ctx.Inputs[0], ctx.Output
	d, err := dev()
	if err != nil {
		return err
	}
	inD, outD := in.Shape().Dims(), out.Shape().Dims()
	p0, err := d.Uniform(uint32(inD[0]), uint32(inD[1]), uint32(inD[2]), uint32(inD[3]))
	if err != nil {
		return err
	}
	defer p0.Release()
	p1, err := d.Uniform(uint32(outD[2]), uint32(outD[3]), 0, 0)
	if err != nil {
		return err
	}
	defer p1.Release()
	return run1D(d, "adaptive_avgpool2d", []wgpudev.Binding{rd(raw(in)), rw(raw(out)), uni(p0), uni(p1)}, out.NumElements())
}

// batchnormEvalF32 applies per-channel running statistics to a contiguous
// (N, C, H, W) input. Inputs: x, gamma, beta, running_mean, running_var.
// Attrs: "eps" float64, "xhat" bool (write (x-mean)/sigma without affine).
func batchnormEvalF32(ctx *registry.Context) error {
	x, g, b, rm, rv, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4], ctx.Output
	eps, _ := ctx.Attrs["eps"].(float64)
	xhat, _ := ctx.Attrs["xhat"].(bool)
	mode := uint32(0)
	if xhat {
		mode = 1
	}
	d, err := dev()
	if err != nil {
		return err
	}
	dims := x.Shape().Dims()
	C := dims[1]
	HW := dims[2] * dims[3]
	n := x.NumElements()
	if n == 0 {
		return nil
	}
	p0, err := d.Uniform(uint32(C), uint32(HW), f32bits(float32(eps)), mode)
	if err != nil {
		return err
	}
	defer p0.Release()
	p1, err := d.Uniform(uint32(n), 0, 0, 0)
	if err != nil {
		return err
	}
	defer p1.Release()
	return run1D(d, "batchnorm", []wgpudev.Binding{
		rd(raw(x)), rd(raw(g)), rd(raw(b)), rd(raw(rm)), rd(raw(rv)), rw(raw(out)), uni(p0), uni(p1),
	}, n)
}

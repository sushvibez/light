//go:build !nowebgpu

package webgpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
)

func init() {
	registry.Register(registry.Key{Op: "reflection_pad2d", Dev: device.KindWebGPU, DType: dtype.F32}, reflectionPad2dF32)
	registry.Register(registry.Key{Op: "prelu", Dev: device.KindWebGPU, DType: dtype.F32}, preluF32)
	registry.Register(registry.Key{Op: "warp_bilinear", Dev: device.KindWebGPU, DType: dtype.F32}, warpBilinearF32)
}

// warpBilinearF32: ops.WarpBilinear on contiguous (N, C, H, W) and
// (N, 2, H, W) F32, one invocation per output element.
func warpBilinearF32(ctx *registry.Context) error {
	x, flow, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	d, err := dev()
	if err != nil {
		return err
	}
	params, err := d.Uniform(uint32(x.Dim(1)), uint32(x.Dim(2)), uint32(x.Dim(3)), 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "warp_bilinear", []wgpudev.Binding{rd(raw(x)), rd(raw(flow)), rw(raw(out)), uni(params)}, out.NumElements())
}

// reflectionPad2dF32: ops.ReflectionPad2d on a contiguous (N, C, H, W) F32,
// one invocation per output element.
func reflectionPad2dF32(ctx *registry.Context) error {
	x, out := ctx.Inputs[0], ctx.Output
	left, top := ctx.Attrs["left"].(int), ctx.Attrs["top"].(int)
	d, err := dev()
	if err != nil {
		return err
	}
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	p0, err := d.Uniform(uint32(x.Dim(2)), uint32(x.Dim(3)), uint32(out.Dim(2)), uint32(out.Dim(3)))
	if err != nil {
		return err
	}
	defer p0.Release()
	p1, err := d.Uniform(uint32(left), uint32(top), 0, 0)
	if err != nil {
		return err
	}
	defer p1.Release()
	return run1D(d, "reflection_pad2d", []wgpudev.Binding{rd(raw(x)), rw(raw(out)), uni(p0), uni(p1)}, n)
}

// preluF32: ops.PReLU on a contiguous (N, C, inner) F32 view.
func preluF32(ctx *registry.Context) error {
	x, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	C, inner := ctx.Attrs["channels"].(int), ctx.Attrs["inner"].(int)
	shared := uint32(0)
	if ctx.Attrs["shared"].(bool) {
		shared = 1
	}
	d, err := dev()
	if err != nil {
		return err
	}
	params, err := d.Uniform(uint32(C), uint32(inner), shared, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "prelu", []wgpudev.Binding{rd(raw(x)), rd(raw(w)), rw(raw(out)), uni(params)}, out.NumElements())
}

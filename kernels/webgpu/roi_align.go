//go:build !nowebgpu

package webgpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
)

func init() {
	registry.Register(registry.Key{Op: "roi_align", Dev: device.KindWebGPU, DType: dtype.F32}, roiAlignF32)
}

// roiAlignF32: ops.RoIAlign, one invocation per output element.
func roiAlignF32(ctx *registry.Context) error {
	x, rois, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	scale := ctx.Attrs["spatial_scale"].(float32)
	sampling := max(ctx.Attrs["sampling_ratio"].(int), 0)
	aligned := uint32(0)
	if ctx.Attrs["aligned"].(bool) {
		aligned = 1
	}
	d, err := dev()
	if err != nil {
		return err
	}
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	params, err := d.Uniform(uint32(x.Dim(1)), uint32(x.Dim(2)), uint32(x.Dim(3)), uint32(out.Dim(2)),
		uint32(out.Dim(3)), uint32(sampling), aligned, f32bits(scale))
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "roi_align", []wgpudev.Binding{rd(raw(x)), rd(raw(rois)), rw(raw(out)), uni(params)}, n)
}

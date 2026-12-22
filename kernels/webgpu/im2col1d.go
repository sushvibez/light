//go:build !nowebgpu

package webgpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
)

func init() {
	registry.Register(registry.Key{Op: "im2col1d", Dev: device.KindWebGPU, DType: dtype.F32}, im2col1d)
}

// im2col1d is ops.Im2Col1d in one dispatch (the k shifted views
// concatenated took one copy region per channel and tap).
func im2col1d(ctx *registry.Context) error {
	a := ctx.Attrs
	C, L, k, dil, pad, start, n := a["C"].(int), a["L"].(int), a["k"].(int), a["dil"].(int), a["pad"].(int), a["start"].(int), a["n"].(int)
	d, err := dev()
	if err != nil {
		return err
	}
	p0, err := d.Uniform(uint32(C), uint32(L), uint32(n), uint32(k))
	if err != nil {
		return err
	}
	defer p0.Release()
	p1, err := d.Uniform(uint32(dil), uint32(pad), uint32(start), 0)
	if err != nil {
		return err
	}
	defer p1.Release()
	return run1D(d, "im2col1d", []wgpudev.Binding{rd(raw(ctx.Inputs[0])), rw(raw(ctx.Output)), uni(p0), uni(p1)}, ctx.Output.NumElements())
}

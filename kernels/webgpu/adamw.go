//go:build !nowebgpu

package webgpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
)

func init() {
	registry.Register(registry.Key{Op: "adamw_update", Dev: device.KindWebGPU, DType: dtype.F32}, adamwUpdateF32)
}

// adamwUpdateF32: ops.AdamWUpdate on WebGPU (shaders/adamw.wgsl), one
// dispatch per parameter, or per binding-sized window of a parameter larger
// than the device's storage binding limit.
//
//	Inputs: g, m, v (written); Output: p (written). Attrs["h"]: [10]float32
//	{β1, β2, 1-β1, 1-β2, bc1, bc2, ε, lr, decay, wd != 0}.
func adamwUpdateF32(ctx *registry.Context) error {
	p, g, m, v := ctx.Output, ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2]
	d, err := dev()
	if err != nil {
		return err
	}
	h := ctx.Attrs["h"].([10]float32)
	wd := uint32(0)
	if h[9] != 0 {
		wd = 1
	}
	n := uint64(p.NumElements())
	// Windows start on 256-byte boundaries (the largest storage offset
	// alignment WebGPU allows).
	win := d.MaxStorageBufferBindingSize / 4 / 64 * 64
	for off := uint64(0); off < n; off += win {
		cnt := min(win, n-off)
		params, err := d.Uniform(uint32(cnt), wd, 0, 0,
			f32bits(h[0]), f32bits(h[1]), f32bits(h[2]), f32bits(h[3]),
			f32bits(h[4]), f32bits(h[5]), f32bits(h[6]), f32bits(h[7]),
			f32bits(h[8]), 0, 0, 0)
		if err != nil {
			return err
		}
		bo, bs := off*4, cnt*4
		err = run1D(d, "adamw", []wgpudev.Binding{
			{Kind: wgpudev.ReadWriteStorage, Buf: raw(p), Offset: bo, Size: bs},
			{Kind: wgpudev.ReadStorage, Buf: raw(g), Offset: bo, Size: bs},
			{Kind: wgpudev.ReadWriteStorage, Buf: raw(m), Offset: bo, Size: bs},
			{Kind: wgpudev.ReadWriteStorage, Buf: raw(v), Offset: bo, Size: bs},
			uni(params),
		}, int(cnt))
		params.Release()
		if err != nil {
			return err
		}
	}
	return nil
}

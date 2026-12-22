//go:build !nowebgpu

package webgpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
)

func init() {
	registry.Register(registry.Key{Op: "kv_ring_write", Dev: device.KindWebGPU, DType: dtype.F32}, kvRingWriteF32)
}

// kvRingWriteF32: ops.KVRingWrite. src (B, H, T, D) with element strides
// sb / sh / st and a contiguous last axis, read from its offset; position t
// goes to ring slot (slot0 + t) mod Cap of the contiguous ring (B, H, Cap, D).
func kvRingWriteF32(ctx *registry.Context) error {
	src, ring := ctx.Inputs[0], ctx.Output
	B, H, T, D, Cap := src.Dim(0), src.Dim(1), src.Dim(2), src.Dim(3), ring.Dim(2)
	n := B * H * T * D
	if n == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	a := func(k string) uint32 { return uint32(ctx.Attrs[k].(int)) }
	params, err := d.Uniform(uint32(n), uint32(H), uint32(T), uint32(D),
		uint32(Cap), a("slot0"), a("sb"), a("sh"),
		a("st"), uint32(src.Offset()), 0, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "kv_ring_write", []wgpudev.Binding{rd(raw(src)), rw(raw(ring)), uni(params)}, n)
}

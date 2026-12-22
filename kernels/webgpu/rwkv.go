//go:build !nowebgpu

package webgpu

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
)

func init() {
	registry.Register(registry.Key{Op: "rwkv_wkv", Dev: device.KindWebGPU, DType: dtype.F32}, rwkvWKVF32)
}

// rwkvWKVF32: ops.WKV on WebGPU, a workgroup per (batch, head).
//
//	Inputs: r, k, v (B,T,C), w (B,T,C) or (C,) when "static", u (C,),
//	        state, final (B,H,N,N)
//	Output: (B,T,C)
func rwkvWKVF32(ctx *registry.Context) error {
	r := ctx.Inputs[0]
	H, static := ctx.Attrs["heads"].(int), ctx.Attrs["static"].(bool)
	B, T, C := r.Dim(0), r.Dim(1), r.Dim(2)
	N := C / H
	if N > 64 {
		return fmt.Errorf("webgpu rwkv_wkv: head size %d (up to 64 supported)", N)
	}
	if B*H == 0 || T == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	st := uint32(0)
	if static {
		st = 1
	}
	params, err := d.Uniform(uint32(B*H), uint32(T), uint32(H), uint32(N)|st<<8)
	if err != nil {
		return err
	}
	defer params.Release()
	binds := make([]wgpudev.Binding, 0, 9)
	for _, t := range ctx.Inputs[:6] {
		c, err := contig(t)
		if err != nil {
			return err
		}
		binds = append(binds, rd(raw(c)))
	}
	binds = append(binds, rw(raw(ctx.Inputs[6])), rw(raw(ctx.Output)), uni(params))
	return d.Run("rwkv_wkv", shader("rwkv_wkv"), binds, uint32(B*H), 1, 1)
}
